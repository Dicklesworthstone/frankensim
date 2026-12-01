//! P1 tetrahedral FEM discretisation of the canonical [`ScalarDiffusionOperator`]
//! defined in `fs-thermal::diffusion`.
//!
//! Boundary and source sign semantics are owned by `fs-thermal/CONTRACT.md`
//! (outward normal flux `(-K grad u) . n = q_n`, positive leaving `Omega`).
//! This adapter lowers that single operator description onto `fs-conduction`'s
//! existing P1 tetrahedral mesh (`fixtures::structured_tets`), steady solver
//! ([`crate::solve::solve`]), and transient theta march ([`crate::transient::march`]).
//! Heat, moisture, species and charge share this exact path and differ only in
//! the operator's constitutive laws and SI units.

use fs_exec::Cx;
use fs_thermal::diffusion::finite_cell::CartesianGrid;
use fs_thermal::diffusion::{
    BoundaryTerm, BoxFace, FluxLaw, ScalarDiffusionOperator, StorageLaw, VolumetricSource,
};

use crate::bc::{ThermalBc, ThermalBoundary, ThermalBoundaryBuilder};
use crate::field::ScalarField;
use crate::fixtures::structured_tets;
use crate::material::{ConductivityModel, ConductivityTable};
use crate::mesh::{BoundaryFace, ConductionMesh};
use crate::solve::{
    ConductionProblem, EnergyBalance, LinearConfig, SolveConfig, solve as solve_conduction,
};
use crate::transient::{TransientConfig, TransientProblem, VolumetricHeatCapacity, march};
use crate::ConductionError;

/// Result of solving a [`ScalarDiffusionOperator`] with P1 tetrahedral FEM.
#[derive(Debug, Clone, PartialEq)]
pub struct FemDiffusionSolution {
    /// Vertex coordinates of the Kuhn-subdivided box mesh.
    pub positions: Vec<[f64; 3]>,
    /// Nodal P1 potential over all mesh vertices.
    pub nodal_potential: Vec<f64>,
    /// P1 potential at each [`CartesianGrid`] cell center, in canonical
    /// `(z * ny + y) * nx + x` order.
    pub cell_center_potential: Vec<f64>,
    /// Integrated outward boundary rate per box face (`BoxFace::ALL` order),
    /// evaluated from the FEM weak-form / boundary rows for steady solves.
    pub steady_energy: Option<EnergyBalance>,
    /// Final simulated time (`0.0` for steady solves).
    pub time_s: f64,
}

/// Build the conforming Kuhn-subdivided tetrahedral [`ConductionMesh`] for a
/// [`CartesianGrid`] (uniform or graded).
///
/// # Errors
/// Propagates [`ConductionMesh::new`] geometry refusals.
pub fn build_box_mesh(grid: &CartesianGrid) -> Result<ConductionMesh, ConductionError> {
    let faces = grid.axis_faces();
    let (complex, positions) = structured_tets(grid.dims(), &|i, j, k| {
        [faces[0][i], faces[1][j], faces[2][k]]
    });
    ConductionMesh::new(complex, positions)
}

/// Sample a nodal P1 field on a [`CartesianGrid`] Kuhn mesh at every cell center.
#[must_use]
pub fn sample_cell_centers(grid: &CartesianGrid, nodal: &[f64]) -> Vec<f64> {
    let [nx, ny, nz] = grid.dims();
    let py = ny + 1;
    let pz = nz + 1;
    let v_idx = |i: usize, j: usize, k: usize| i * py * pz + j * pz + k;
    let mut out = vec![0.0; grid.cell_count()];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                // All six Kuhn tets share this body diagonal. The cell center
                // lies halfway along it, even when adjacent cells are graded.
                out[grid.index(x, y, z)] = nodal[v_idx(x, y, z)]
                    .midpoint(nodal[v_idx(x + 1, y + 1, z + 1)]);
            }
        }
    }
    out
}

fn face_matches(face: &BoundaryFace, target: BoxFace) -> bool {
    let n = face.outward_normal;
    let t = target.outward_normal();
    n[0] * t[0] + n[1] * t[1] + n[2] * t[2] > 0.5
}

fn lower_conductivity(flux: &FluxLaw) -> Result<ConductivityModel, ConductionError> {
    match flux {
        FluxLaw::IsotropicConstant(k) => ConductivityModel::isotropic_declared(*k),
        FluxLaw::TensorConstant(k) => ConductivityModel::constant_tensor(*k),
        FluxLaw::IsotropicTabulated { knots, .. } => {
            let table = ConductivityTable::declared_curve(knots.clone())?;
            Ok(ConductivityModel::isotropic(table))
        }
        FluxLaw::TensorScaled { base, scale_knots } => {
            ConductivityModel::declared_scaled_tensor(*base, scale_knots.clone())
        }
    }
}

fn lower_boundary(
    mesh: &ConductionMesh,
    op: &ScalarDiffusionOperator,
) -> Result<ThermalBoundary, ConductionError> {
    let mut builder = ThermalBoundaryBuilder::new(mesh);
    for face in BoxFace::ALL {
        let term = op.faces[face.index()];
        let bc = match term {
            BoundaryTerm::Dirichlet { potential } => ThermalBc::dirichlet(potential)?,
            BoundaryTerm::Flux { outward_flux } => ThermalBc::neumann(outward_flux)?,
            BoundaryTerm::Robin {
                coefficient,
                reference_potential,
            } => {
                if coefficient == 0.0 {
                    ThermalBc::adiabatic()
                } else {
                    ThermalBc::robin(coefficient, reference_potential)?
                }
            }
            BoundaryTerm::Contact {
                conductance,
                partner_potential,
            } => {
                if conductance == 0.0 {
                    ThermalBc::adiabatic()
                } else {
                    ThermalBc::robin(conductance, partner_potential)?
                }
            }
            BoundaryTerm::Radiation { .. } => {
                return Err(ConductionError::Radiation {
                    surface: face.name().to_string(),
                    what: "nonlinear surface radiation requires fs_conduction::radiation::solve_with_ambient_radiation".into(),
                    fix: "linearize the radiating face or invoke the ambient-radiation driver directly".into(),
                });
            }
        };
        builder = builder.region(face.name(), |bf| face_matches(bf, face), bc)?;
    }
    builder.finish()
}

fn lower_source(
    grid: &CartesianGrid,
    mesh: &ConductionMesh,
    source: &VolumetricSource,
) -> Result<ScalarField, ConductionError> {
    match source {
        VolumetricSource::Zero => Ok(ScalarField::Uniform(0.0)),
        VolumetricSource::Uniform(q) => ScalarField::uniform("diffusion source", *q),
        VolumetricSource::LinearFeedback { .. } => Err(ConductionError::Config {
            parameter: "source",
            what: "linear volumetric source feedback is not supported by fs-conduction's steady/theta assembly".into(),
        }),
        VolumetricSource::CellValues(vals) => {
            if vals.len() != grid.cell_count() {
                return Err(ConductionError::FieldLength {
                    field: "cell source values",
                    expected: grid.cell_count(),
                    found: vals.len(),
                });
            }
            let [nx, ny, nz] = grid.dims();
            let (px, py, pz) = (nx + 1, ny + 1, nz + 1);
            let mut sum = vec![0.0; mesh.vertex_count()];
            let mut weight = vec![0.0; mesh.vertex_count()];
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let c = grid.index(x, y, z);
                        let vol = grid.volume(c);
                        let q = vals[c];
                        for dx in 0..=1 {
                            for dy in 0..=1 {
                                for dz in 0..=1 {
                                    let v = (x + dx) * py * pz + (y + dy) * pz + (z + dz);
                                    sum[v] += vol * q;
                                    weight[v] += vol;
                                }
                            }
                        }
                    }
                }
            }
            let nodal: Vec<f64> = sum
                .into_iter()
                .zip(weight)
                .map(|(s, w)| if w > 0.0 { s / w } else { 0.0 })
                .collect();
            debug_assert_eq!(nodal.len(), px * py * pz);
            ScalarField::nodal("diffusion source", mesh.vertex_count(), nodal)
        }
    }
}

/// Solve a stationary [`ScalarDiffusionOperator`] using P1 tetrahedral FEM on `grid`.
///
/// # Errors
/// Refuses invalid operators, interior face contacts (use `fs_conduction::interface`
/// with duplicated traces for FEM internal contacts), unsupported source feedback,
/// or underlying FEM solver refusals.
pub fn solve_steady(
    grid: &CartesianGrid,
    op: &ScalarDiffusionOperator,
    config: &SolveConfig,
    cx: &Cx<'_>,
) -> Result<FemDiffusionSolution, ConductionError> {
    solve_steady_with_nodal_source(grid, op, None, config, cx)
}

/// Solve a stationary [`ScalarDiffusionOperator`] with an optional exact nodal P1
/// volumetric source field (useful for manufactured-solution verification).
///
/// # Errors
/// Same admission and solver refusals as [`solve_steady`].
pub fn solve_steady_with_nodal_source(
    grid: &CartesianGrid,
    op: &ScalarDiffusionOperator,
    nodal_source: Option<ScalarField>,
    config: &SolveConfig,
    cx: &Cx<'_>,
) -> Result<FemDiffusionSolution, ConductionError> {
    op.validate().map_err(|e| ConductionError::Config {
        parameter: "diffusion operator",
        what: e.to_string(),
    })?;
    if !op.face_contacts.is_empty() {
        return Err(ConductionError::Interface {
            interface: "face_contacts".into(),
            what: "Cartesian cell-pair face contacts cannot lower onto a conforming single-trace tet mesh".into(),
            fix: "use fs_conduction::interface::ThermalInterfaces on a duplicated-trace mesh, or finite-cell / voxel discretisations".into(),
        });
    }
    let mesh = build_box_mesh(grid)?;
    let boundary = lower_boundary(&mesh, op)?;
    let material = lower_conductivity(&op.flux)?;
    let source = match nodal_source {
        Some(field) => field,
        None => lower_source(grid, &mesh, &op.source)?,
    };
    let problem = ConductionProblem {
        mesh: &mesh,
        boundary: &boundary,
        material: &material,
        element_materials: None,
        source: &source,
    };
    let solution = solve_conduction(cx, problem, config.clone())?;
    let cell_center_potential = sample_cell_centers(grid, &solution.temperature);
    Ok(FemDiffusionSolution {
        positions: mesh.positions().to_vec(),
        nodal_potential: solution.temperature,
        cell_center_potential,
        steady_energy: Some(solution.report.energy),
        time_s: 0.0,
    })
}

/// March a linear transient [`ScalarDiffusionOperator`] for `steps` steps of `dt_s`
/// using the theta method (`theta in [0.5, 1.0]`, e.g. `1.0` for backward Euler or
/// `0.5` for Crank-Nicolson) on the P1 tetrahedral mesh.
///
/// `initial_nodal` supplies one initial potential per vertex of [`build_box_mesh`].
///
/// # Errors
/// Refuses non-linear storage (`Steady` / `Tabulated`), state-dependent conductivity,
/// interior face contacts, invalid theta/dt, or underlying transient FEM refusals.
#[allow(clippy::too_many_arguments)]
pub fn advance_theta(
    grid: &CartesianGrid,
    op: &ScalarDiffusionOperator,
    initial_nodal: &[f64],
    theta: f64,
    dt_s: f64,
    steps: usize,
    linear: LinearConfig,
    cx: &Cx<'_>,
) -> Result<FemDiffusionSolution, ConductionError> {
    op.validate().map_err(|e| ConductionError::Config {
        parameter: "diffusion operator",
        what: e.to_string(),
    })?;
    if !op.face_contacts.is_empty() {
        return Err(ConductionError::Interface {
            interface: "face_contacts".into(),
            what: "Cartesian cell-pair face contacts cannot lower onto a conforming single-trace tet mesh".into(),
            fix: "use finite-cell or voxel discretisations for cell-pair contacts".into(),
        });
    }
    let capacity_val = match op.storage {
        StorageLaw::Linear {
            capacity_per_m3, ..
        } => capacity_per_m3,
        StorageLaw::Steady => {
            return Err(ConductionError::Config {
                parameter: "storage",
                what: "transient FEM requires StorageLaw::Linear (not Steady)".into(),
            });
        }
        StorageLaw::Tabulated { .. } => {
            return Err(ConductionError::Config {
                parameter: "storage",
                what: "tabulated nonlinear storage is not supported by linear theta FEM; use finite_cell".into(),
            });
        }
    };
    let mesh = build_box_mesh(grid)?;
    let boundary = lower_boundary(&mesh, op)?;
    let material = lower_conductivity(&op.flux)?;
    let source = lower_source(grid, &mesh, &op.source)?;
    let capacity = VolumetricHeatCapacity::declared(capacity_val)?;
    let config = TransientConfig::new(theta, dt_s, linear)?;
    let problem = TransientProblem {
        mesh: &mesh,
        boundary: &boundary,
        material: &material,
        source: &source,
        capacity,
    };
    let sol = march(cx, problem, &config, initial_nodal, steps)?;
    let cell_center_potential = sample_cell_centers(grid, &sol.temperature);
    Ok(FemDiffusionSolution {
        positions: mesh.positions().to_vec(),
        nodal_potential: sol.temperature,
        cell_center_potential,
        steady_energy: None,
        time_s: sol.time_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::{LinearConfig, Nonlinearity};
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
    use fs_thermal::diffusion::{DiffusionCarrier, ScalarDiffusionOperator};

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            f(&Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 7,
                    kernel_id: 74,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        })
    }

    #[test]
    fn cell_centers_interpolate_the_shared_kuhn_edge() {
        let grid = CartesianGrid::graded([vec![1.0, 3.0], vec![2.0, 1.0], vec![1.0]]).unwrap();
        let mesh = build_box_mesh(&grid).unwrap();
        // A trilinear corner average agrees on affine fields and would hide
        // the wrong shape functions. Interpolate non-affine nodal data.
        let nodal: Vec<f64> = mesh.positions().iter().map(|p| p[0] * p[1]).collect();
        // x changes fastest in the returned cell array, unlike the vertex array.
        assert_eq!(sample_cell_centers(&grid, &nodal), [1.0, 4.0, 1.5, 7.0]);
    }

    #[test]
    fn fem_mms_achieves_second_order_spatial_convergence_and_rotated_tensor_exactness() {
        with_cx(|cx| {
        let cfg = SolveConfig {
            nonlinearity: Nonlinearity::FixedPoint {
                relaxation: 1.0,
                max_backtracks: 4,
            },
            linear: LinearConfig {
                tolerance: 1e-13,
                ..LinearConfig::default()
            },
            ..SolveConfig::default()
        };

        // 1. Spatial MMS: u(x, y) = 1 + sin(pi x) cos(pi y / 2) on unit cube.
        // Measured in true volume-weighted L^2(Omega) norm over cells (never an
        // unweighted vertex average diluted by Dirichlet zeros) and L^inf norm.
        let pi = core::f64::consts::PI;
        let k = 2.5;
        // Evaluate the observed order on meshes in the asymptotic range.
        let ns = [6usize, 12, 16];
        let mut l2_errors = Vec::new();
        for n in ns {
            let grid = CartesianGrid::uniform([n, n, n], [1.0, 1.0, 1.0]).unwrap();
            let mesh = build_box_mesh(&grid).unwrap();
            let q_nodal: Vec<f64> = mesh
                .positions()
                .iter()
                .map(|p| {
                    let s = fs_math::det::sin(pi * p[0]) * fs_math::det::cos(0.5 * pi * p[1]);
                    k * 1.25 * pi * pi * s
                })
                .collect();
            let source_field =
                ScalarField::nodal("mms source", mesh.vertex_count(), q_nodal).unwrap();
            let mut faces = [BoundaryTerm::zero_flux(); 6];
            faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 1.0 };
            faces[BoxFace::XMax.index()] = BoundaryTerm::Dirichlet { potential: 1.0 };
            faces[BoxFace::YMax.index()] = BoundaryTerm::Dirichlet { potential: 1.0 };
            let op = ScalarDiffusionOperator::heat(
                StorageLaw::Steady,
                FluxLaw::IsotropicConstant(k),
                VolumetricSource::Zero,
                faces,
            )
            .unwrap();
            let sol =
                solve_steady_with_nodal_source(&grid, &op, Some(source_field), &cfg, &cx).unwrap();
            let energy = sol.steady_energy.unwrap();
            assert!(energy.relative_closure() < 1e-11);
            let mut l2_sq = 0.0;
            for c in 0..grid.cell_count() {
                let p = grid.center(c);
                let exact = 1.0 + fs_math::det::sin(pi * p[0]) * fs_math::det::cos(0.5 * pi * p[1]);
                let e = sol.cell_center_potential[c] - exact;
                l2_sq += grid.volume(c) * e * e;
            }
            l2_errors.push(fs_math::det::sqrt(l2_sq));
        }
        let order1 = fs_math::det::ln(l2_errors[0] / l2_errors[1]) / fs_math::det::ln(2.0);
        let order2 = fs_math::det::ln(l2_errors[1] / l2_errors[2])
            / fs_math::det::ln(ns[2] as f64 / ns[1] as f64);
        assert!(order1 > 1.9, "expected O(h^2) on P1 FEM, got order1={order1:.3}");
        assert!(order2 > 1.95, "expected O(h^2) on P1 FEM, got order2={order2:.3}");

        // 2. Rotated full SPD 3x3 tensor with Charge carrier: exact affine field u = 20 + 4x.
        let k_rot = [[5.0, 1.5, -0.7], [1.5, 4.0, 0.8], [-0.7, 0.8, 3.5]];
        let grid = CartesianGrid::uniform([3, 3, 3], [1.0, 1.0, 1.0]).unwrap();
        let faces = [
            BoundaryTerm::Dirichlet { potential: 20.0 },
            BoundaryTerm::Dirichlet { potential: 24.0 },
            BoundaryTerm::Flux { outward_flux: 6.0 },
            BoundaryTerm::Flux { outward_flux: -6.0 },
            BoundaryTerm::Flux { outward_flux: -2.8 },
            BoundaryTerm::Flux { outward_flux: 2.8 },
        ];
        let op_charge = ScalarDiffusionOperator::new(
            DiffusionCarrier::Charge,
            StorageLaw::Steady,
            FluxLaw::TensorConstant(k_rot),
            VolumetricSource::Zero,
            faces,
        )
        .unwrap();
        let sol_charge = solve_steady(&grid, &op_charge, &cfg, &cx).unwrap();
        for (p, &v) in sol_charge.positions.iter().zip(&sol_charge.nodal_potential) {
            let exact = 20.0 + 4.0 * p[0];
            assert!((v - exact).abs() < 1e-11, "got {v}, exact {exact}");
        }
        });
    }

    #[test]
    fn scaled_anisotropic_steady_diffusion_reproduces_affine_potential() {
        with_cx(|cx| {
            // u = 1 + 2x, K = (1 + x) B. Then div(-K grad u) = -6
            // and the transverse faces are insulated.
            let grid = CartesianGrid::graded([vec![0.1, 0.3, 0.6], vec![0.4, 0.6], vec![1.0]])
                .unwrap();
            let mut faces = [BoundaryTerm::zero_flux(); 6];
            faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 1.0 };
            faces[BoxFace::XMax.index()] = BoundaryTerm::Dirichlet { potential: 3.0 };
            let op = ScalarDiffusionOperator::new(
                DiffusionCarrier::Charge,
                StorageLaw::Steady,
                FluxLaw::TensorScaled {
                    base: [[3.0, 0.0, 0.0], [0.0, 2.0, 0.6], [0.0, 0.6, 1.5]],
                    scale_knots: vec![(0.0, 0.5), (4.0, 2.5)],
                },
                VolumetricSource::Uniform(-6.0),
                faces,
            )
            .unwrap();
            let solution = solve_steady(&grid, &op, &SolveConfig::default(), cx).unwrap();
            for (point, u) in solution.positions.iter().zip(solution.nodal_potential) {
                assert!((u - (1.0 + 2.0 * point[0])).abs() < 1e-9);
            }
            assert!(solution.steady_energy.unwrap().relative_closure() < 1e-9);
        });
    }

    #[test]
    fn fem_transient_moisture_and_species_advance_cleanly() {
        with_cx(|cx| {
        let grid = CartesianGrid::uniform([6, 2, 2], [0.2, 0.1, 0.1]).unwrap();
        let mesh = build_box_mesh(&grid).unwrap();
        let mut faces = [BoundaryTerm::zero_flux(); 6];
        faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 0.2 };
        faces[BoxFace::XMax.index()] = BoundaryTerm::Robin {
            coefficient: 1e-3,
            reference_potential: 0.2,
        };
        let op = ScalarDiffusionOperator::moisture(
            StorageLaw::Linear {
                capacity_per_m3: 500.0,
                reference_potential: 0.0,
            },
            FluxLaw::IsotropicConstant(500.0 * 1e-8),
            VolumetricSource::Zero,
            faces,
        )
        .unwrap();
        let init = vec![0.05; mesh.vertex_count()];
        let sol = advance_theta(
            &grid,
            &op,
            &init,
            1.0,
            100.0,
            5,
            LinearConfig::default(),
            &cx,
        )
        .unwrap();
        assert!((sol.time_s - 500.0).abs() < 1e-12);
        // Interior moisture must strictly rise toward 0.2 without exceeding 0.2.
        for &m in &sol.cell_center_potential {
            assert!(m > 0.05 && m <= 0.2 + 1e-12, "unexpected moisture {m}");
        }
        });
    }
}
