//! E4 gauged 3-D `H(curl)` magnetostatics verification:
//! - Gauge invariance across Tree–Cotree (CG & FGMRES), Coulomb Saddle (`BlockOperator2` +
//!   `PminresState` + `HiptmairXuPreconditioner`), HX-regularized SPD/FGMRES, and coexact lanes
//! - 3-D MMS convergence order fit (`B_exact = [-0.5*mu*J0*y, 0.5*mu*J0*x, 0]`)
//! - Multiply-connected torus (`beta_1 = 1`) cohomology compatibility refusal + handle circulation
//! - Saturating steel block in a uniform drive (`SpatialNonlinearVectorMagnetostatics`)
//! - TEAM problem 13 against its published measurements (`team_13`)
//! - Release no-mock E4 gate (`e4.em_3d_gauged`) for `frankensim-ext-em-3d-gauged-b547`.

mod common;

use common::material;
use fs_em::spatial::{
    SpatialMagneticMaterial,
    nonlinear::SpatialNonlinearMaterial,
    vector_potential::{
        SpatialVectorMagnetostatics, VectorMagneticBoundary, VectorMagneticControls,
        VectorPotentialFace,
        gauged::{
            GaugeLane, GaugedMagneticControls, GaugedMagneticError, GaugedSpdSolver,
            SourceIncompatibilityKind,
        },
        nonlinear::{NonlinearVectorControls, SpatialNonlinearVectorMagnetostatics},
    },
};
use fs_evidence::ValidityDomain;
use fs_feec::{
    betti_numbers, circulation, harmonic_basis,
    weighted::WeightedAssemblyLimits,
    whitney::{ElementGeometry, try_element_geometry},
};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::{
    field_storage::{
        nonlinear::{REVERSIBLE_FIELD_STRENGTH_PROPERTY, ReversibleMagneticMaterial},
        permanent::{FIELD_STRENGTH_DIMS, FLUX_DENSITY_DIMS},
    },
    state_point::MaterialPropertySelection,
};
use fs_qty::QuantitySpec;
use fs_solver::{CheckedCgConfig, LinearSolverKind};
use std::collections::BTreeSet;

fn limits() -> WeightedAssemblyLimits {
    WeightedAssemblyLimits {
        max_cells: 8_000,
        max_dofs: 40_000,
        max_triplets: 400_000,
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn grid(
    nx: usize,
    ny: usize,
    nz: usize,
    spacing: f64,
    hole: bool,
) -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
    let mut p = Vec::new();
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                p.push([
                    i as f64 * spacing,
                    j as f64 * spacing,
                    k as f64 * spacing,
                ]);
            }
        }
    }
    let id = |i, j, k| ((k * (ny + 1) + j) * (nx + 1) + i) as u32;
    let mut t = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                if hole && i == 1 && j == 1 {
                    continue;
                }
                let (a, b, c, d) = (
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i, j + 1, k),
                    id(i + 1, j + 1, k),
                );
                let (e, f, g, h) = (
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i, j + 1, k + 1),
                    id(i + 1, j + 1, k + 1),
                );
                t.extend([
                    [a, b, d, h],
                    [a, d, c, h],
                    [a, c, g, h],
                    [a, g, e, h],
                    [a, e, f, h],
                    [a, f, b, h],
                ]);
            }
        }
    }
    (p, t)
}

fn cube_problem(n: usize, mu: f64) -> SpatialVectorMagnetostatics {
    let (p, t) = grid(n, n, n, 1.0 / n as f64, false);
    let m = vec![SpatialMagneticMaterial::Linear(material(mu)); t.len()];
    SpatialVectorMagnetostatics::new(p, t, m, limits(), &mut || false).unwrap()
}

fn exterior_boundary_from_edges(
    problem: &SpatialVectorMagnetostatics,
    edge_vals: &[f64],
) -> VectorMagneticBoundary {
    VectorMagneticBoundary {
        potential: problem
            .exterior_faces()
            .into_iter()
            .map(|face| VectorPotentialFace {
                face,
                edge_integrals_wb: problem.face_edges(face).unwrap().map(|e| edge_vals[e]),
            })
            .collect(),
    }
}

/// Exact edge integrals for `A(x,y,z) = [0, 0, -0.25 * mu * j0 * (x^2 + y^2)] + grad(psi)`
/// whose curl is `B(x,y,z) = [-0.5 * mu * j0 * y, 0.5 * mu * j0 * x, 0]` and `curl(B/mu) = [0, 0, j0]`.
fn mms_edge_integrals(
    problem: &SpatialVectorMagnetostatics,
    mu: f64,
    j0: f64,
    gauge_shift: bool,
) -> Vec<f64> {
    let psi = |v: usize| {
        if gauge_shift {
            0.07 * (((v * 13) % 19) as f64 - 9.0)
        } else {
            0.0
        }
    };
    problem
        .mesh()
        .edges
        .iter()
        .map(|&[u, v]| {
            let pu = problem.positions_m()[u as usize];
            let pv = problem.positions_m()[v as usize];
            let pm = [
                0.5 * (pu[0] + pv[0]),
                0.5 * (pu[1] + pv[1]),
                0.5 * (pu[2] + pv[2]),
            ];
            let az = |p: [f64; 3]| -0.25 * mu * j0 * (p[0] * p[0] + p[1] * p[1]);
            // Simpson's rule is exact for quadratic polynomials along the straight edge.
            let dz = pv[2] - pu[2];
            let edge_int = dz * (az(pu) + 4.0 * az(pm) + az(pv)) / 6.0;
            edge_int + psi(v as usize) - psi(u as usize)
        })
        .collect()
}

fn current_from_edge_field(
    problem: &SpatialVectorMagnetostatics,
    geometry: &ElementGeometry,
    field: &[f64],
) -> Vec<[f64; 3]> {
    problem
        .mesh()
        .tets
        .iter()
        .enumerate()
        .map(|(cell, tet)| {
            let mut current = [0.0; 3];
            for a in 0..4 {
                for b in a + 1..4 {
                    let (a, b) = if tet[a] < tet[b] { (a, b) } else { (b, a) };
                    let edge = problem
                        .mesh()
                        .edges
                        .binary_search(&[tet[a], tet[b]])
                        .unwrap();
                    let curl = cross3(geometry.grads[cell][a], geometry.grads[cell][b]);
                    for k in 0..3 {
                        current[k] += 2.0 * field[edge] * curl[k];
                    }
                }
            }
            current
        })
        .collect()
}

fn max_b_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(u, v)| {
            ((u[0] - v[0]).powi(2) + (u[1] - v[1]).powi(2) + (u[2] - v[2]).powi(2)).sqrt()
        })
        .fold(0.0_f64, f64::max)
}

#[test]
fn g0_gauge_invariance_across_tree_cotree_coulomb_saddle_hx_and_coexact_lanes() {
    let mu = 2.5;
    let j0 = 1.6;
    let problem = cube_problem(2, mu);
    let current = vec![[0.0, 0.0, j0]; problem.mesh().tets.len()];
    let trace_plain = exterior_boundary_from_edges(&problem, &mms_edge_integrals(&problem, mu, j0, false));
    let trace_shifted = exterior_boundary_from_edges(&problem, &mms_edge_integrals(&problem, mu, j0, true));

    // Reference coexact metric solve from SpatialVectorMagnetostatics::solve.
    let coexact_ctrl = VectorMagneticControls {
        field: CheckedCgConfig {
            tolerance: 1.0e-12,
            max_iterations: 2_500,
            max_corrections: 2,
        },
        gauge: CheckedCgConfig {
            tolerance: 1.0e-12,
            max_iterations: 2_500,
            max_corrections: 2,
        },
        maximum_gauge_product_terms: 2_000_000,
        current_tolerance_a: 1.0e-8,
        flux_tolerance_wb: 1.0e-9,
        energy_tolerance_j: 1.0e-8,
    };
    let ref_coexact = problem
        .solve(&current, &trace_plain, coexact_ctrl, &mut || false)
        .unwrap();

    // 1. Tree-Cotree (CG) with plain AND gauge-shifted Dirichlet trace.
    let tc_cg_ctrl = GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
        solver: GaugedSpdSolver::Cg,
    });
    let f_tc = problem
        .solve_gauged(&current, &trace_plain, &[], tc_cg_ctrl, &mut || false)
        .unwrap();
    let f_tc_shifted = problem
        .solve_gauged(&current, &trace_shifted, &[], tc_cg_ctrl, &mut || false)
        .unwrap();
    let f_tc_replay = problem
        .solve_gauged(&current, &trace_plain, &[], tc_cg_ctrl, &mut || false)
        .unwrap();

    assert_eq!(f_tc.receipt().admission.kind(), LinearSolverKind::Cg);
    assert_eq!(
        f_tc.receipt().tree_cotree_identity,
        f_tc_replay.receipt().tree_cotree_identity
    );
    assert_eq!(
        f_tc.potential_wb().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f_tc_replay
            .potential_wb()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "TreeCotree solve must be bit-identical on replay"
    );
    // Gauge invariance: A changed under trace shift, B = curl(A) and energy did NOT!
    let a_shift_diff: f64 = f_tc
        .potential_wb()
        .iter()
        .zip(f_tc_shifted.potential_wb())
        .map(|(u, v)| (u - v).abs())
        .fold(0.0, f64::max);
    assert!(a_shift_diff > 1.0e-2, "gauge shift must actually perturb A");
    assert!(
        max_b_diff(f_tc.flux_density_t(), f_tc_shifted.flux_density_t()) < 1.0e-9,
        "B = curl(A) must be gauge invariant under A -> A + d0 psi"
    );
    assert!(
        (f_tc.stored_energy_j() - f_tc_shifted.stored_energy_j()).abs() < 1.0e-9,
        "stored magnetic energy must be gauge invariant"
    );

    // 2. Tree-Cotree (FGMRES).
    let tc_fgmres_ctrl = GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
        solver: GaugedSpdSolver::Fgmres {
            restart: 30,
            max_cycles: 40,
        },
    });
    let f_tc_fg = problem
        .solve_gauged(&current, &trace_plain, &[], tc_fgmres_ctrl, &mut || false)
        .unwrap();
    assert_eq!(
        f_tc_fg.receipt().admission.kind(),
        LinearSolverKind::Fgmres
    );

    // 3. Coulomb-gauge saddle (`BlockOperator2` + `PminresState` + `HiptmairXuPreconditioner`).
    let saddle_ctrl = GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle);
    let f_saddle = problem
        .solve_gauged(&current, &trace_plain, &[], saddle_ctrl, &mut || false)
        .unwrap();
    assert_eq!(
        f_saddle.receipt().admission.kind(),
        LinearSolverKind::Minres
    );
    assert!(f_saddle.receipt().hx_assumptions.is_some());
    assert!(f_saddle.receipt().coulomb_divergence_inf.unwrap() < 1.0e-8);
    assert!(f_saddle.receipt().multiplier_norm.unwrap() < 1.0e-8);

    // 4. HX-regularized SPD CG and FGMRES lanes.
    let hx_cg_ctrl = GaugedMagneticControls::for_lane(GaugeLane::HxRegularized {
        mass_gauge_m_h: 1.0e-7,
        solver: GaugedSpdSolver::Cg,
    });
    let f_hx_cg = problem
        .solve_gauged(&current, &trace_plain, &[], hx_cg_ctrl, &mut || false)
        .unwrap();
    assert_eq!(f_hx_cg.receipt().admission.kind(), LinearSolverKind::Cg);
    assert!(f_hx_cg.receipt().linear_iterations <= 25);

    let hx_fg_ctrl = GaugedMagneticControls::for_lane(GaugeLane::HxRegularized {
        mass_gauge_m_h: 1.0e-7,
        solver: GaugedSpdSolver::Fgmres {
            restart: 25,
            max_cycles: 10,
        },
    });
    let f_hx_fg = problem
        .solve_gauged(&current, &trace_plain, &[], hx_fg_ctrl, &mut || false)
        .unwrap();
    assert_eq!(
        f_hx_fg.receipt().admission.kind(),
        LinearSolverKind::Fgmres
    );

    // Cross-lane physical equivalence: ALL lanes agree on B = curl(A) and energy!
    let d_tc = max_b_diff(ref_coexact.flux_density_t(), f_tc.flux_density_t());
    let d_tc_fg = max_b_diff(ref_coexact.flux_density_t(), f_tc_fg.flux_density_t());
    let d_saddle = max_b_diff(ref_coexact.flux_density_t(), f_saddle.flux_density_t());
    let d_hx_cg = max_b_diff(ref_coexact.flux_density_t(), f_hx_cg.flux_density_t());
    let d_hx_fg = max_b_diff(ref_coexact.flux_density_t(), f_hx_fg.flux_density_t());
    assert!(d_tc < 1.0e-9, "TreeCotree CG vs Coexact B diff={d_tc:e}");
    assert!(
        d_tc_fg < 1.0e-9,
        "TreeCotree FGMRES vs Coexact B diff={d_tc_fg:e}"
    );
    assert!(
        d_saddle < 1.0e-8,
        "CoulombSaddle MINRES vs Coexact B diff={d_saddle:e}"
    );
    assert!(
        d_hx_cg < 1.0e-5,
        "HxRegularized(1e-7) CG vs Coexact B diff={d_hx_cg:e}"
    );
    assert!(
        d_hx_fg < 1.0e-5,
        "HxRegularized(1e-7) FGMRES vs Coexact B diff={d_hx_fg:e}"
    );

    // Cancellation & invalid control refusals publish no field.
    assert!(matches!(
        problem.solve_gauged(&current, &trace_plain, &[], tc_cg_ctrl, &mut || true),
        Err(GaugedMagneticError::Cancelled)
    ));
    let bad_ctrl = GaugedMagneticControls::for_lane(GaugeLane::HxRegularized {
        mass_gauge_m_h: 0.0,
        solver: GaugedSpdSolver::Cg,
    });
    assert!(matches!(
        problem.solve_gauged(&current, &trace_plain, &[], bad_ctrl, &mut || false),
        Err(GaugedMagneticError::InvalidControl(_))
    ));
}

#[test]
fn g1_3d_mms_convergence_order_fit_for_curl_curl() {
    let mu = 1.8;
    let j0 = 2.4;
    let mut errs_tc = Vec::new();
    let mut errs_saddle = Vec::new();
    let grids = [2usize, 3, 4];

    for n in grids {
        let problem = cube_problem(n, mu);
        let current = vec![[0.0, 0.0, j0]; problem.mesh().tets.len()];
        let boundary =
            exterior_boundary_from_edges(&problem, &mms_edge_integrals(&problem, mu, j0, false));

        let f_tc = problem
            .solve_gauged(
                &current,
                &boundary,
                &[],
                GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
                    solver: GaugedSpdSolver::Cg,
                }),
                &mut || false,
            )
            .unwrap();
        let f_saddle = problem
            .solve_gauged(
                &current,
                &boundary,
                &[],
                GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
                &mut || false,
            )
            .unwrap();

        let l2_err = |b_field: &[[f64; 3]]| -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (cell, tet) in problem.mesh().tets.iter().enumerate() {
                let mut c = [0.0; 3];
                for &v in tet {
                    for axis in 0..3 {
                        c[axis] += 0.25 * problem.positions_m()[v as usize][axis];
                    }
                }
                let b_ex = [-0.5 * mu * j0 * c[1], 0.5 * mu * j0 * c[0], 0.0];
                let vol = problem.cell_volume_m3(cell).unwrap();
                let diff_sq = (0..3).map(|k| (b_field[cell][k] - b_ex[k]).powi(2)).sum::<f64>();
                let ex_sq = dot3(b_ex, b_ex);
                num += vol * diff_sq;
                den += vol * ex_sq;
            }
            (num / den).sqrt()
        };

        errs_tc.push(l2_err(f_tc.flux_density_t()));
        errs_saddle.push(l2_err(f_saddle.flux_density_t()));
        assert!(max_b_diff(f_tc.flux_density_t(), f_saddle.flux_density_t()) < 1.0e-8);
    }

    let order_23 = (errs_tc[0] / errs_tc[1]).ln() / (3.0_f64 / 2.0).ln();
    let order_34 = (errs_tc[1] / errs_tc[2]).ln() / (4.0_f64 / 3.0).ln();
    println!(
        "EM_3D_MMS grids={grids:?} l2_errs_tc={errs_tc:?} l2_errs_saddle={errs_saddle:?} orders=({order_23:.3}, {order_34:.3})"
    );
    assert!(
        order_23 > 0.85 && order_34 > 0.85 && errs_tc[2] < errs_tc[1] && errs_tc[1] < errs_tc[0],
        "3-D Whitney curl-curl MMS must show O(h) L2 convergence in B: errs={errs_tc:?}, orders=({order_23}, {order_34})"
    );
}

#[test]
fn g1_multiply_connected_torus_cohomology_and_source_incompatibility_refusal() {
    let (p, t) = grid(3, 3, 1, 1.0, true);
    let m = vec![SpatialMagneticMaterial::Linear(material(2.0)); t.len()];
    let problem = SpatialVectorMagnetostatics::new(p, t, m, limits(), &mut || false).unwrap();
    let betti = betti_numbers(problem.mesh());
    assert_eq!(betti, [1, 1, 0, 0], "hollow 3x3x1 ring must have beta_1 = 1");
    let geo = try_element_geometry(problem.mesh(), problem.positions_m()).unwrap();
    let harmonics = harmonic_basis(problem.mesh(), problem.positions_m(), &geo, 1, 3);
    assert_eq!(harmonics.len(), 1);

    // Closed edge cycle looping around the central hole (z = 0).
    let find_v = |target: [f64; 3]| -> u32 {
        problem
            .positions_m()
            .iter()
            .position(|&q| {
                (q[0] - target[0]).abs() < 1.0e-9
                    && (q[1] - target[1]).abs() < 1.0e-9
                    && (q[2] - target[2]).abs() < 1.0e-9
            })
            .expect("ring corner") as u32
    };
    let loop_verts = [
        find_v([1.0, 1.0, 0.0]),
        find_v([2.0, 1.0, 0.0]),
        find_v([2.0, 2.0, 0.0]),
        find_v([1.0, 2.0, 0.0]),
    ];
    let mut cycle = Vec::new();
    for k in 0..4 {
        let u = loop_verts[k];
        let v = loop_verts[(k + 1) % 4];
        let (key, sign) = if u < v { ([u, v], 1.0) } else { ([v, u], -1.0) };
        let e = problem.mesh().edges.binary_search(&key).unwrap();
        cycle.push((e, sign));
    }

    // 1. Compatible interior curl current (supported strictly inside ring).
    let exterior: BTreeSet<_> = problem
        .exterior_faces()
        .into_iter()
        .flat_map(|f| problem.face_edges(f).unwrap())
        .collect();
    let interior_edge = (0..problem.mesh().edges.len())
        .find(|e| !exterior.contains(e))
        .unwrap();
    let mut seed_edge_field = vec![0.0; problem.mesh().edges.len()];
    seed_edge_field[interior_edge] = 0.4;
    let compatible_current = current_from_edge_field(&problem, &geo, &seed_edge_field);

    let f_tc = problem
        .solve_gauged(
            &compatible_current,
            &VectorMagneticBoundary::default(),
            &[],
            GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
                solver: GaugedSpdSolver::Cg,
            }),
            &mut || false,
        )
        .unwrap();
    let f_saddle = problem
        .solve_gauged(
            &compatible_current,
            &VectorMagneticBoundary::default(),
            &[],
            GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
            &mut || false,
        )
        .unwrap();
    assert_eq!(f_tc.receipt().betti_1, 1);
    assert_eq!(f_tc.receipt().cohomology_dim, 1);
    assert_eq!(f_saddle.receipt().betti_1, 1);
    assert_eq!(f_saddle.receipt().cohomology_dim, 1);
    assert!(
        max_b_diff(f_tc.flux_density_t(), f_saddle.flux_density_t()) < 1.0e-8,
        "TreeCotree and CoulombSaddle must agree on multiply-connected torus B"
    );

    // 2. Explicit imposed cohomology handle weight adds circulation without altering B or K A = j.
    let weight = 2.5_f64;
    let base_circ = circulation(f_saddle.potential_wb(), &cycle);
    let f_imposed = problem
        .solve_gauged(
            &compatible_current,
            &VectorMagneticBoundary::default(),
            &[weight],
            GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
            &mut || false,
        )
        .unwrap();
    let expected_circ = base_circ + weight * circulation(&harmonics[0], &cycle);
    let got_circ = circulation(f_imposed.potential_wb(), &cycle);
    let circ_rel = (got_circ - expected_circ).abs() / expected_circ.abs();
    assert!(
        circ_rel < 1.0e-8,
        "imposed handle circulation must match cohomology weight: got={got_circ:.12e} exp={expected_circ:.12e}"
    );
    assert!(max_b_diff(f_saddle.flux_density_t(), f_imposed.flux_density_t()) < 1.0e-8);

    // 3. Incompatible solenoidal current circulating through the handle MUST be refused with CohomologyHandle!
    let psi: Vec<f64> = problem
        .positions_m()
        .iter()
        .map(|q| {
            if (q[0] == 1.0 || q[0] == 2.0) && (q[1] == 1.0 || q[1] == 2.0) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let handle_current: Vec<[f64; 3]> = problem
        .mesh()
        .tets
        .iter()
        .enumerate()
        .map(|(cell, tet)| {
            let grad: [f64; 3] = std::array::from_fn(|k| {
                (0..4)
                    .map(|a| psi[tet[a] as usize] * geo.grads[cell][a][k])
                    .sum()
            });
            [grad[1], -grad[0], 0.0]
        })
        .collect();
    for lane in [
        GaugeLane::TreeCotree {
            solver: GaugedSpdSolver::Cg,
        },
        GaugeLane::CoulombSaddle,
        GaugeLane::HxRegularized {
            mass_gauge_m_h: 1.0e-6,
            solver: GaugedSpdSolver::Cg,
        },
    ] {
        let Err(err) = problem.solve_gauged(
            &handle_current,
            &VectorMagneticBoundary::default(),
            &[],
            GaugedMagneticControls::for_lane(lane),
            &mut || false,
        ) else {
            panic!("handle-circulating current under natural BC must be refused on {lane:?}");
        };
        assert!(
            matches!(
                err,
                GaugedMagneticError::SourceIncompatible {
                    kind: SourceIncompatibilityKind::CohomologyHandle,
                    constraint_index: 0,
                    defect_a,
                    ..
                } if defect_a > 1.0e-2
            ),
            "handle-circulating current under natural BC must be refused as CohomologyHandle on {lane:?}, got {err:?}"
        );
    }

    // 4. Unclosed current exiting a natural exterior face MUST be refused as InterfaceCurrentFlux!
    let unclosed = vec![[0.0, 0.0, 1.0]; problem.mesh().tets.len()];
    let Err(err_unclosed) = problem.solve_gauged(
        &unclosed,
        &VectorMagneticBoundary::default(),
        &[],
        GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
            solver: GaugedSpdSolver::Cg,
        }),
        &mut || false,
    ) else {
        panic!("unclosed current must be refused");
    };
    assert!(matches!(
        err_unclosed,
        GaugedMagneticError::SourceIncompatible {
            kind: SourceIncompatibilityKind::InterfaceCurrentFlux,
            ..
        }
    ));

    // 5. Partial single-face (contractible) Dirichlet patch on torus: relative cohomology
    //    dimension MUST remain 1 (cannot drop the handle mode just because boundary is non-empty!).
    let one_face = problem.exterior_faces()[0];
    let partial_bnd = VectorMagneticBoundary {
        potential: vec![VectorPotentialFace {
            face: one_face,
            edge_integrals_wb: [0.0; 3],
        }],
    };
    let f_part_tc = problem
        .solve_gauged(
            &compatible_current,
            &partial_bnd,
            &[],
            GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
                solver: GaugedSpdSolver::Cg,
            }),
            &mut || false,
        )
        .unwrap();
    let f_part_saddle = problem
        .solve_gauged(
            &compatible_current,
            &partial_bnd,
            &[],
            GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
            &mut || false,
        )
        .unwrap();
    assert_eq!(f_part_tc.receipt().cohomology_dim, 1);
    assert_eq!(f_part_saddle.receipt().cohomology_dim, 1);
    assert!(
        max_b_diff(f_part_tc.flux_density_t(), f_part_saddle.flux_density_t()) < 1.0e-8,
        "partial-BC torus TreeCotree and CoulombSaddle must agree on B"
    );
    let Err(err_part_handle) = problem.solve_gauged(
        &handle_current,
        &partial_bnd,
        &[],
        GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
        &mut || false,
    ) else {
        panic!("handle current on partial-BC torus must still be refused");
    };
    assert!(matches!(
        err_part_handle,
        GaugedMagneticError::SourceIncompatible {
            kind: SourceIncompatibilityKind::CohomologyHandle,
            ..
        }
    ));
}

#[test]
fn g1_disconnected_dirichlet_patches_and_zero_rhs_across_all_lanes() {
    let problem = cube_problem(2, 2.0);
    // Disconnected Dirichlet patches: z = 0 (bottom) and z = 1 (top), natural n x H = 0 on sides.
    let mut z_faces = Vec::new();
    for face in problem.exterior_faces() {
        let verts = problem.mesh().faces[face];
        let z_mean = verts
            .iter()
            .map(|&v| problem.positions_m()[v as usize][2])
            .sum::<f64>()
            / 3.0;
        if z_mean < 1.0e-9 || (z_mean - 1.0).abs() < 1.0e-9 {
            z_faces.push(VectorPotentialFace {
                face,
                edge_integrals_wb: [0.0; 3],
            });
        }
    }
    let disconnected_bnd = VectorMagneticBoundary { potential: z_faces };

    // 1. Uniform net through-current from z=0 to z=1 violates Ampere's law under natural side
    //    walls (relative gradient g_rel = d0(1_{z=1}) pairings != 0) -> MUST refuse!
    let net_through = vec![[0.0, 0.0, 1.0]; problem.mesh().tets.len()];
    let Err(err_net) = problem.solve_gauged(
        &net_through,
        &disconnected_bnd,
        &[],
        GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
            solver: GaugedSpdSolver::Cg,
        }),
        &mut || false,
    ) else {
        panic!("net through-current between disconnected Dirichlet patches must be refused");
    };
    assert!(
        matches!(
            err_net,
            GaugedMagneticError::SourceIncompatible {
                kind: SourceIncompatibilityKind::GradientDivergence,
                defect_a,
                ..
            } if defect_a > 0.5
        ),
        "expected GradientDivergence refusal for net through-current, got {err_net:?}"
    );

    // 2. Balanced return current (+1 on x < 0.5, -1 on x > 0.5) has zero net flux into z=1,
    //    so BOTH TreeCotree and CoulombSaddle must remain strictly non-singular and agree on B!
    let balanced: Vec<[f64; 3]> = problem
        .mesh()
        .tets
        .iter()
        .map(|tet| {
            let cx = tet
                .iter()
                .map(|&v| problem.positions_m()[v as usize][0])
                .sum::<f64>()
                / 4.0;
            if cx < 0.5 {
                [0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, -1.0]
            }
        })
        .collect();
    let f_tc = problem
        .solve_gauged(
            &balanced,
            &disconnected_bnd,
            &[],
            GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
                solver: GaugedSpdSolver::Cg,
            }),
            &mut || false,
        )
        .unwrap();
    let f_saddle = problem
        .solve_gauged(
            &balanced,
            &disconnected_bnd,
            &[],
            GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
            &mut || false,
        )
        .unwrap();
    assert!(
        max_b_diff(f_tc.flux_density_t(), f_saddle.flux_density_t()) < 1.0e-8,
        "TreeCotree and CoulombSaddle must agree on disconnected-Dirichlet balanced-return problem"
    );

    // 3. Exact zero RHS across all lanes must return exact zero field with 0 iterations (no NaN).
    let zero_j = vec![[0.0; 3]; problem.mesh().tets.len()];
    for lane in [
        GaugeLane::TreeCotree {
            solver: GaugedSpdSolver::Cg,
        },
        GaugeLane::TreeCotree {
            solver: GaugedSpdSolver::Fgmres {
                restart: 16,
                max_cycles: 4,
            },
        },
        GaugeLane::CoulombSaddle,
        GaugeLane::HxRegularized {
            mass_gauge_m_h: 1.0e-6,
            solver: GaugedSpdSolver::Cg,
        },
        GaugeLane::HxRegularized {
            mass_gauge_m_h: 1.0e-6,
            solver: GaugedSpdSolver::Fgmres {
                restart: 16,
                max_cycles: 4,
            },
        },
    ] {
        let f_zero = problem
            .solve_gauged(
                &zero_j,
                &disconnected_bnd,
                &[],
                GaugedMagneticControls::for_lane(lane),
                &mut || false,
            )
            .unwrap();
        assert_eq!(f_zero.receipt().linear_iterations, 0);
        assert_eq!(f_zero.stored_energy_j(), 0.0);
        assert!(f_zero.potential_wb().iter().all(|&v| v == 0.0));
    }
}

/// An invented low-carbon steel: mu_r ~ 1000 below 1.2 T, saturating sharply past
/// 1.6-2.0 T toward the slope of free space.
fn block_steel_curve() -> ReversibleMagneticMaterial {
    let mu0 = 4.0 * core::f64::consts::PI * 1.0e-7;
    let knots = vec![
        (0.0, 0.0),
        (0.4, 0.4 / (1_000.0 * mu0)),
        (0.8, 0.8 / (1_000.0 * mu0)),
        (1.2, 1.2 / (900.0 * mu0)),
        (1.5, 1.5 / (400.0 * mu0)),
        (1.8, 1.8 / (80.0 * mu0)),
        (2.1, 2.1 / (15.0 * mu0)),
        (6.0, 2.1 / (15.0 * mu0) + (6.0 - 2.1) / mu0),
    ];
    saturating_steel(
        "low-carbon-steel-block",
        "invented saturating steel",
        knots,
        6.0,
    )
}

/// A reversible steel from (flux density [T], field strength [A/m]) knots.
fn saturating_steel(
    name: &str,
    source: &str,
    knots: Vec<(f64, f64)>,
    maximum_t: f64,
) -> ReversibleMagneticMaterial {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(REVERSIBLE_FIELD_STRENGTH_PROPERTY, FIELD_STRENGTH_DIMS),
            value: PropertyValue::Curve {
                abscissa: "B".into(),
                abscissa_dims: FLUX_DENSITY_DIMS,
                knots,
                dims: FIELD_STRENGTH_DIMS,
            },
            validity: ValidityDomain::unconstrained().with_quantity(
                "B",
                QuantitySpec::dimensional(FLUX_DENSITY_DIMS),
                0.0,
                maximum_t,
            ),
            interpolation: InterpolationPolicy::LinearInside,
            uncertainty: UncertaintyModel::Unstated,
            observations: vec![],
            provenance: Provenance {
                source: source.into(),
                license: "test-only".into(),
                artifact: None,
            },
        })
        .unwrap();
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: name.into(),
            phase: "solid".into(),
            process: "pinned-envelope".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap();
    let query = QueryPoint::new()
        .with_quantity("B", QuantitySpec::dimensional(FLUX_DENSITY_DIMS), 0.0)
        .unwrap();
    ReversibleMagneticMaterial::resolve(
        &card,
        &query,
        "B",
        maximum_t,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap()
}

/// Drives a saturating steel block in a 3 x 3 x 2 box of air at a low and a high flux density,
/// returning `(b_low_mean_t, b_high_mean_t, saturation_ratio, newton_iters_high)`.
fn run_saturating_block() -> (f64, f64, f64, usize) {
    let mu0 = 4.0 * core::f64::consts::PI * 1.0e-7;
    // 3x3x2 domain (0.06 m x 0.06 m x 0.04 m) with central saturating steel plate in i==1, j==1
    // surrounded by air, driven by uniform tangential flux excitation at two operating points:
    // low (linear steel regime) vs high (deeply saturated past the 1.5 T steel knee).
    let (p, t) = grid(3, 3, 2, 0.02, false);
    let steel = block_steel_curve();
    let air = material(mu0);
    let mut is_steel = Vec::with_capacity(t.len());
    let mut mats = Vec::with_capacity(t.len());
    for tet in &t {
        let mut c = [0.0; 3];
        for &v in tet {
            for k in 0..3 {
                c[k] += 0.25 * p[v as usize][k];
            }
        }
        let steel_cell = c[0] > 0.02 && c[0] < 0.04 && c[1] > 0.02 && c[1] < 0.04;
        is_steel.push(steel_cell);
        if steel_cell {
            mats.push(SpatialNonlinearMaterial::Reversible(steel.clone()));
        } else {
            mats.push(SpatialNonlinearMaterial::Linear(air.clone()));
        }
    }
    let problem =
        SpatialNonlinearVectorMagnetostatics::new(p, t, mats, limits(), &mut || false).unwrap();
    let zero_j = vec![[0.0; 3]; problem.mesh().tets.len()];

    let make_drive = |b_drive_t: f64| -> (Vec<f64>, VectorMagneticBoundary) {
        let b_vec = [0.0, 0.0, b_drive_t];
        let a_edges: Vec<f64> = problem
            .mesh()
            .edges
            .iter()
            .map(|&[u, v]| {
                let pu = problem.positions_m()[u as usize];
                let pv = problem.positions_m()[v as usize];
                let mid = [
                    0.5 * (pu[0] + pv[0]),
                    0.5 * (pu[1] + pv[1]),
                    0.5 * (pu[2] + pv[2]),
                ];
                let delta = [pv[0] - pu[0], pv[1] - pu[1], pv[2] - pu[2]];
                0.5 * dot3(cross3(b_vec, mid), delta)
            })
            .collect();
        let boundary = VectorMagneticBoundary {
            potential: problem
                .exterior_faces()
                .into_iter()
                .map(|face| VectorPotentialFace {
                    face,
                    edge_integrals_wb: problem.face_edges(face).unwrap().map(|e| a_edges[e]),
                })
                .collect(),
        };
        (a_edges, boundary)
    };

    let nl_ctrl = NonlinearVectorControls {
        field: VectorMagneticControls {
            field: CheckedCgConfig {
                tolerance: 1.0e-11,
                max_iterations: 3_000,
                max_corrections: 2,
            },
            gauge: CheckedCgConfig {
                tolerance: 1.0e-12,
                max_iterations: 3_000,
                max_corrections: 2,
            },
            maximum_gauge_product_terms: 2_000_000,
            current_tolerance_a: 1.0e-6,
            flux_tolerance_wb: 1.0e-8,
            energy_tolerance_j: 1.0e-6,
        },
        relative_residual_tolerance: 1.0e-9,
        maximum_newton_iterations: 35,
        maximum_backtracks: 35,
    };

    let b_drive_low = 0.20_f64;
    let b_drive_high = 1.60_f64; // 8x excitation pushes central steel core deep into saturation!
    let (a_low_init, bnd_low) = make_drive(b_drive_low);
    let (a_high_init, bnd_high) = make_drive(b_drive_high);
    let f_low = problem
        .solve(&zero_j, &bnd_low, &a_low_init, nl_ctrl, &mut || false)
        .unwrap();
    let f_high = problem
        .solve(&zero_j, &bnd_high, &a_high_init, nl_ctrl, &mut || false)
        .unwrap();

    assert!(f_low.legendre_defect_j <= 1.0e-7);
    assert!(f_high.legendre_defect_j <= 1.0e-7);
    assert!(f_low.maximum_divergence_flux_wb <= 1.0e-9);
    assert!(f_high.maximum_divergence_flux_wb <= 1.0e-9);

    let mean_steel_bz = |field_b: &[[f64; 3]]| -> f64 {
        let mut num = 0.0_f64;
        let mut vol_sum = 0.0_f64;
        for (cell, &flag) in is_steel.iter().enumerate() {
            if flag {
                let vol = problem.cell_volume_m3(cell).unwrap();
                num += vol * field_b[cell][2];
                vol_sum += vol;
            }
        }
        num / vol_sum
    };
    let b_low = mean_steel_bz(f_low.flux_density_t());
    let b_high = mean_steel_bz(f_high.flux_density_t());
    // Effective flux concentration factor (B_steel / B_drive) drops sharply in saturation.
    let gain_low = b_low / b_drive_low;
    let gain_high = b_high / b_drive_high;
    let sat_ratio = gain_high / gain_low;
    assert!(
        gain_low > 1.3 && b_high > 1.5 && sat_ratio < 0.85,
        "the steel block must concentrate flux at low drive ({gain_low:.3}x) and saturate strongly at high drive (b_high={b_high:.3} T, sat_ratio={sat_ratio:.3})"
    );
    (b_low, b_high, sat_ratio, f_high.report.newton_iterations)
}

#[test]
fn saturating_steel_block_gathers_less_flux_when_driven_hard() {
    let (b_low, b_high, sat_ratio, newton_iters) = run_saturating_block();
    println!(
        "SATURATING_BLOCK b_low_t={b_low:.4} b_high_t={b_high:.4} sat_ratio={sat_ratio:.4} newton_iters={newton_iters}"
    );
}

#[test]
fn e4_em_3d_gauged_end_to_end_gate() {
    // 1. 3-D MMS order fit (n = 2, 3) + cross-lane gauge invariance + replay hash.
    let mu = 1.8;
    let j0 = 2.4;
    let mut errs = Vec::new();
    let mut gauge_b_diff = 0.0_f64;
    let mut saddle_iters = 0usize;
    let mut hx_iters = 0usize;
    let mut replay_exact = true;

    for n in [2usize, 3] {
        let problem = cube_problem(n, mu);
        let current = vec![[0.0, 0.0, j0]; problem.mesh().tets.len()];
        let boundary =
            exterior_boundary_from_edges(&problem, &mms_edge_integrals(&problem, mu, j0, false));
        let f_tc = problem
            .solve_gauged(
                &current,
                &boundary,
                &[],
                GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
                    solver: GaugedSpdSolver::Cg,
                }),
                &mut || false,
            )
            .unwrap();
        let f_tc_rep = problem
            .solve_gauged(
                &current,
                &boundary,
                &[],
                GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
                    solver: GaugedSpdSolver::Cg,
                }),
                &mut || false,
            )
            .unwrap();
        replay_exact &= f_tc.receipt().tree_cotree_identity == f_tc_rep.receipt().tree_cotree_identity
            && f_tc
                .potential_wb()
                .iter()
                .zip(f_tc_rep.potential_wb())
                .all(|(a, b)| a.to_bits() == b.to_bits());

        let f_saddle = problem
            .solve_gauged(
                &current,
                &boundary,
                &[],
                GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
                &mut || false,
            )
            .unwrap();
        let f_hx = problem
            .solve_gauged(
                &current,
                &boundary,
                &[],
                GaugedMagneticControls::for_lane(GaugeLane::HxRegularized {
                    mass_gauge_m_h: 1.0e-7,
                    solver: GaugedSpdSolver::Cg,
                }),
                &mut || false,
            )
            .unwrap();

        gauge_b_diff = gauge_b_diff.max(max_b_diff(f_tc.flux_density_t(), f_saddle.flux_density_t()));
        saddle_iters = f_saddle.receipt().linear_iterations;
        hx_iters = f_hx.receipt().linear_iterations;

        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (cell, tet) in problem.mesh().tets.iter().enumerate() {
            let mut c = [0.0; 3];
            for &v in tet {
                for k in 0..3 {
                    c[k] += 0.25 * problem.positions_m()[v as usize][k];
                }
            }
            let b_ex = [-0.5 * mu * j0 * c[1], 0.5 * mu * j0 * c[0], 0.0];
            let vol = problem.cell_volume_m3(cell).unwrap();
            let d2 = (0..3)
                .map(|k| (f_tc.flux_density_t()[cell][k] - b_ex[k]).powi(2))
                .sum::<f64>();
            num += vol * d2;
            den += vol * dot3(b_ex, b_ex);
        }
        errs.push((num / den).sqrt());
    }
    let mms_order = (errs[0] / errs[1]).ln() / (3.0_f64 / 2.0).ln();
    assert!(mms_order > 0.85 && gauge_b_diff < 1.0e-8 && replay_exact);

    // 2. Multiply-connected torus cohomology + 3/3 hostile refusals.
    let (pt, tt) = grid(3, 3, 1, 1.0, true);
    let mt = vec![SpatialMagneticMaterial::Linear(material(2.0)); tt.len()];
    let torus = SpatialVectorMagnetostatics::new(pt, tt, mt, limits(), &mut || false).unwrap();
    let geo = try_element_geometry(torus.mesh(), torus.positions_m()).unwrap();
    let harmonics = harmonic_basis(torus.mesh(), torus.positions_m(), &geo, 1, 3);
    let find_v = |target: [f64; 3]| -> u32 {
        torus
            .positions_m()
            .iter()
            .position(|&q| {
                (q[0] - target[0]).abs() < 1.0e-9
                    && (q[1] - target[1]).abs() < 1.0e-9
                    && (q[2] - target[2]).abs() < 1.0e-9
            })
            .unwrap() as u32
    };
    let lv = [
        find_v([1.0, 1.0, 0.0]),
        find_v([2.0, 1.0, 0.0]),
        find_v([2.0, 2.0, 0.0]),
        find_v([1.0, 2.0, 0.0]),
    ];
    let cycle: Vec<(usize, f64)> = (0..4)
        .map(|k| {
            let (u, v) = (lv[k], lv[(k + 1) % 4]);
            let (key, s) = if u < v { ([u, v], 1.0) } else { ([v, u], -1.0) };
            (torus.mesh().edges.binary_search(&key).unwrap(), s)
        })
        .collect();
    let exterior: BTreeSet<_> = torus
        .exterior_faces()
        .into_iter()
        .flat_map(|f| torus.face_edges(f).unwrap())
        .collect();
    let int_e = (0..torus.mesh().edges.len())
        .find(|e| !exterior.contains(e))
        .unwrap();
    let mut seed_f = vec![0.0; torus.mesh().edges.len()];
    seed_f[int_e] = 0.4;
    let comp_j = current_from_edge_field(&torus, &geo, &seed_f);
    let f_t0 = torus
        .solve_gauged(
            &comp_j,
            &VectorMagneticBoundary::default(),
            &[],
            GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
            &mut || false,
        )
        .unwrap();
    let f_t1 = torus
        .solve_gauged(
            &comp_j,
            &VectorMagneticBoundary::default(),
            &[2.5],
            GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
            &mut || false,
        )
        .unwrap();
    let exp_circ = circulation(f_t0.potential_wb(), &cycle) + 2.5 * circulation(&harmonics[0], &cycle);
    let torus_circ_rel = (circulation(f_t1.potential_wb(), &cycle) - exp_circ).abs() / exp_circ.abs();
    assert!(torus_circ_rel < 1.0e-8);

    // Hostile twins (3/3 refused):
    let psi: Vec<f64> = torus
        .positions_m()
        .iter()
        .map(|q| {
            if (q[0] == 1.0 || q[0] == 2.0) && (q[1] == 1.0 || q[1] == 2.0) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let handle_j: Vec<[f64; 3]> = torus
        .mesh()
        .tets
        .iter()
        .enumerate()
        .map(|(cell, tet)| {
            let g: [f64; 3] = std::array::from_fn(|k| {
                (0..4).map(|a| psi[tet[a] as usize] * geo.grads[cell][a][k]).sum()
            });
            [g[1], -g[0], 0.0]
        })
        .collect();
    let h1_refused = matches!(
        torus.solve_gauged(
            &handle_j,
            &VectorMagneticBoundary::default(),
            &[],
            GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
            &mut || false,
        ),
        Err(GaugedMagneticError::SourceIncompatible {
            kind: SourceIncompatibilityKind::CohomologyHandle,
            ..
        })
    );
    let h2_refused = matches!(
        torus.solve_gauged(
            &vec![[0.0, 0.0, 1.0]; torus.mesh().tets.len()],
            &VectorMagneticBoundary::default(),
            &[],
            GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
                solver: GaugedSpdSolver::Cg,
            }),
            &mut || false,
        ),
        Err(GaugedMagneticError::SourceIncompatible {
            kind: SourceIncompatibilityKind::InterfaceCurrentFlux,
            ..
        })
    );
    let h3_refused = matches!(
        torus.solve_gauged(
            &comp_j,
            &VectorMagneticBoundary::default(),
            &[1.0, 2.0],
            GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle),
            &mut || false,
        ),
        Err(GaugedMagneticError::InvalidControl(_))
    );
    assert!(h1_refused && h2_refused && h3_refused);

    // 3. Saturating steel block.
    let (_b_low, _b_high, sat_ratio, _nl_iters) = run_saturating_block();

    println!(
        "E4_EM_3D_GAUGED_OK case=e4.em_3d_gauged seed=0 mms_order={mms_order:.4} gauge_b_diff={gauge_b_diff:.3e} saddle_iters={saddle_iters} hx_iters={hx_iters} torus_circ_rel={torus_circ_rel:.3e} block_sat_ratio={sat_ratio:.4} replay_exact={replay_exact} hostile_refused=3/3"
    );
}

/// TEAM problem 13 (G2): the published coil, plate and channels, against the
/// measured flux densities. The steel curve and the measurements are read from
/// `data/validation/published`, and `docs/PUBLISHED_BENCHMARKS.md` shows the
/// numbers computed here.
mod team_13 {
    use super::*;
    use std::time::Instant;

    const FILE: &str = include_str!("../../../data/validation/published/team-13.tsv");
    const PAGE: &str = include_str!("../../../docs/PUBLISHED_BENCHMARKS.md");
    const MU0: f64 = 4.0e-7 * core::f64::consts::PI;
    const AMPERE_TURNS: f64 = 1000.0;
    type V = [f64; 3];

    fn sub(a: V, b: V) -> V {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn rows<'a>(file: &'a str, kind: &str) -> Vec<Vec<&'a str>> {
        file.lines()
            .filter_map(|line| line.strip_prefix(kind)?.strip_prefix('\t'))
            .map(|rest| rest.split('\t').collect())
            .collect()
    }
    fn number(text: &str) -> f64 {
        text.parse().unwrap()
    }

    /// The published table, then the published law above 1.8 T:
    /// B = mu0 H + a H^2 + b H + c up to 2.22 T, and B = mu0 H + 2.16 beyond.
    fn steel() -> ReversibleMagneticMaterial {
        let mut knots: Vec<(f64, f64)> = rows(FILE, "bh")
            .iter()
            .map(|row| (number(row[0]), number(row[1])))
            .collect();
        let law = &rows(FILE, "high-field")[0];
        let (a, b, c) = (number(law[0]), number(law[1]) + MU0, number(law[2]));
        for i in 1..21 {
            let flux = 1.8 + 0.02 * f64::from(i);
            let root = (b * b - 4.0 * a * (c - flux)).sqrt();
            knots.push((flux, (root - b) / (2.0 * a)));
        }
        for flux in [2.22, 5.0] {
            knots.push((flux, (flux - 2.16) / MU0));
        }
        saturating_steel(
            "team-13-steel",
            "TEAM problem 13, Fig. 3 and Eq. (1)",
            knots,
            5.0,
        )
    }

    /// Grid lines [mm] of the half z >= 0. `x` and `y` are mirrored about zero.
    struct Grid {
        name: &'static str,
        x: &'static [f64],
        y: &'static [f64],
        z: &'static [f64],
    }
    /// Small enough for an unoptimised test build; it has 12 of the 25 sections.
    const SMALL: Grid = Grid {
        name: "small",
        x: &[1.6, 2.1, 20.0, 75.0, 100.0, 122.1, 125.3, 200.0],
        y: &[15.0, 25.0, 65.0, 75.0, 100.0, 200.0],
        z: &[0.0, 30.0, 50.0, 60.0, 63.2, 100.0, 200.0],
    };
    /// The lines crowd around the 0.5 mm gap, where plate and channel overlap
    /// by 10 mm and much of the flux crosses at the edges.
    const MEDIUM: Grid = Grid {
        name: "medium",
        x: &[
            1.6, 2.1, 4.5, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 75.0, 80.0, 100.0, 110.0, 122.1,
            125.3, 150.0, 200.0, 300.0,
        ],
        y: &[
            12.0, 15.0, 20.0, 25.0, 28.0, 40.0, 65.0, 75.0, 100.0, 150.0, 300.0,
        ],
        z: &[
            0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 57.0, 60.0, 63.2, 66.0, 75.0, 100.0, 150.0, 300.0,
        ],
    };
    const FINE: Grid = Grid {
        name: "fine",
        x: &[
            1.6, 2.1, 3.0, 4.5, 6.5, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 75.0, 80.0, 100.0,
            110.0, 122.1, 125.3, 150.0, 200.0, 300.0,
        ],
        y: &[
            5.0, 12.0, 14.0, 15.0, 17.0, 20.0, 23.0, 25.0, 26.0, 28.0, 32.0, 40.0, 60.0, 65.0,
            68.0, 75.0, 100.0, 150.0, 300.0,
        ],
        z: &[
            0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 55.0, 57.0, 59.0, 60.0, 61.6, 63.2, 64.2, 66.0,
            70.0, 75.0, 100.0, 150.0, 300.0,
        ],
    };

    fn is_steel(c: V) -> bool {
        // The two channels map onto each other under half a turn about z.
        let u = if c[0] > 0.0 { c } else { [-c[0], -c[1], c[2]] };
        let within = |v: f64, lo: f64, hi: f64| v > lo && v < hi;
        let plate = c[0].abs() < 1.6 && c[1].abs() < 25.0 && c[2] < 63.2;
        let flat = within(u[0], 2.1, 125.3) && within(u[2], 60.0, 63.2);
        let upright = within(u[0], 122.1, 125.3) && u[2] < 63.2;
        plate || (within(u[1], 15.0, 65.0) && (flat || upright))
    }

    /// The winding as a stream function T = T_z(x, y) z for |z| < 50 mm, with
    /// current density curl T: full inside the bore, falling to zero across the
    /// 25 mm winding. Taking edge integrals of T makes the current of every cell
    /// exactly divergence-free on the mesh. `a` and `b` are the ends of an edge [m].
    fn stream_integral(a: V, b: V) -> f64 {
        const GAUSS: [(f64, f64); 3] = [
            (-0.774_596_669_241_483_4, 5.0 / 18.0),
            (0.0, 8.0 / 18.0),
            (0.774_596_669_241_483_4, 5.0 / 18.0),
        ];
        let rise = b[2] - a[2];
        if rise == 0.0 || 0.5 * (a[2] + b[2]) > 0.05 {
            return 0.0;
        }
        let stream = |t: f64| {
            let beyond = |k: usize| {
                let v = 0.5 * (a[k] + b[k]) + 0.5 * t * (b[k] - a[k]);
                (v.abs() - 0.05).max(0.0)
            };
            let turn = ((0.05 - beyond(0).hypot(beyond(1))) / 0.025).clamp(0.0, 1.0);
            AMPERE_TURNS / 0.1 * turn
        };
        rise * GAUSS.iter().map(|(t, w)| w * stream(*t)).sum::<f64>()
    }

    /// Curl of the lowest-order edge field with those edge integrals, in one cell.
    fn current_density(q: [V; 4]) -> V {
        let (a, b, c) = (sub(q[1], q[0]), sub(q[2], q[0]), sub(q[3], q[0]));
        let six_volumes = dot3(a, cross3(b, c));
        let g = [cross3(b, c), cross3(c, a), cross3(a, b)].map(|g| g.map(|v| v / six_volumes));
        let g = [
            core::array::from_fn(|k| -g[0][k] - g[1][k] - g[2][k]),
            g[0],
            g[1],
            g[2],
        ];
        let mut j = [0.0; 3];
        for m in 0..4 {
            for n in m + 1..4 {
                let edge = stream_integral(q[m], q[n]);
                let turn = cross3(g[m], g[n]);
                for k in 0..3 {
                    j[k] += 2.0 * edge * turn[k];
                }
            }
        }
        j
    }

    /// Average flux density across each published section whose plane is a grid
    /// plane: the flux through that plane's triangles over their area [T].
    fn sections(grid: &Grid) -> Vec<Option<f64>> {
        let mirrored = |half: &[f64]| -> Vec<f64> {
            half.iter()
                .rev()
                .map(|v| -v)
                .chain(half.iter().copied())
                .collect()
        };
        let lines = [mirrored(grid.x), mirrored(grid.y), grid.z.to_vec()];
        let [nx, ny, nz] = [0, 1, 2].map(|k| lines[k].len());
        let mut positions = Vec::new();
        for z in &lines[2] {
            for y in &lines[1] {
                for x in &lines[0] {
                    positions.push([x, y, z].map(|v| v * 1e-3));
                }
            }
        }
        // Six tetrahedra around the diagonal of every brick.
        let mut tets: Vec<[u32; 4]> = Vec::new();
        for k in 0..nz - 1 {
            for j in 0..ny - 1 {
                for i in 0..nx - 1 {
                    let at = |a: usize, b: usize, c: usize| {
                        u32::try_from(((k + c) * ny + j + b) * nx + i + a).unwrap()
                    };
                    let (near, far) = (at(0, 0, 0), at(1, 1, 1));
                    let ring = [
                        at(1, 0, 0),
                        at(1, 1, 0),
                        at(0, 1, 0),
                        at(0, 1, 1),
                        at(0, 0, 1),
                        at(1, 0, 1),
                    ];
                    tets.extend((0..6).map(|s| [near, ring[s], ring[(s + 1) % 6], far]));
                }
            }
        }
        let (steel, air) = (steel(), material(MU0));
        let materials = tets
            .iter()
            .map(|t| {
                let centre: V = core::array::from_fn(|k| {
                    t.iter().map(|&v| positions[v as usize][k]).sum::<f64>() * 250.0
                });
                if is_steel(centre) {
                    SpatialNonlinearMaterial::Reversible(steel.clone())
                } else {
                    SpatialNonlinearMaterial::Linear(air.clone())
                }
            })
            .collect();
        let budget = WeightedAssemblyLimits {
            max_cells: 200_000,
            max_dofs: 400_000,
            max_triplets: 20_000_000,
        };
        let problem = SpatialNonlinearVectorMagnetostatics::new(
            positions,
            tets,
            materials,
            budget,
            &mut || false,
        )
        .unwrap();
        let corners = |t: &[u32; 4]| t.map(|v| problem.positions_m()[v as usize]);
        let current: Vec<V> = problem
            .mesh()
            .tets
            .iter()
            .map(|t| current_density(corners(t)))
            .collect();
        // Flux stays inside the far walls. On z = 0 it crosses at right angles,
        // which is the natural condition, so that wall carries no value.
        let far = |face: usize| {
            let corners = problem.mesh().faces[face].iter();
            corners
                .into_iter()
                .any(|&v| problem.positions_m()[v as usize][2] > 0.0)
        };
        let walls = VectorMagneticBoundary {
            potential: problem
                .exterior_faces()
                .into_iter()
                .filter(|&face| far(face))
                .map(|face| VectorPotentialFace {
                    face,
                    edge_integrals_wb: [0.0; 3],
                })
                .collect(),
        };
        let krylov = |tolerance| CheckedCgConfig {
            tolerance,
            max_iterations: 60_000,
            max_corrections: 4,
        };
        let controls = NonlinearVectorControls {
            field: VectorMagneticControls {
                field: krylov(1.0e-8),
                gauge: krylov(1.0e-10),
                maximum_gauge_product_terms: 100_000_000,
                current_tolerance_a: 1.0e-3,
                flux_tolerance_wb: 1.0e-9,
                energy_tolerance_j: 1.0e-4,
            },
            relative_residual_tolerance: 1.0e-6,
            maximum_newton_iterations: 60,
            maximum_backtracks: 30,
        };
        let rest = vec![0.0; problem.mesh().edges.len()];
        let field = problem
            .solve(&current, &walls, &rest, controls, &mut || false)
            .unwrap();

        rows(FILE, "value")
            .iter()
            .map(|row| {
                let (axis, at) = (if row[1] == "x" { 0 } else { 2 }, number(row[2]));
                let on_plane = |v: f64| (v * 1.0e3 - at).abs() < 1.0e-7;
                if !lines[axis].iter().any(|v| (v - at).abs() < 1.0e-9) {
                    return None;
                }
                // Sections 1-7 cut the plate, 8-18 the flat limb, 19-25 the upright one.
                let inside = |p: V| match number(row[0]) as usize {
                    1..=7 => p[0].abs() < 1.6 && p[1].abs() < 25.0,
                    8..=18 => p[1] > 15.0 && p[1] < 65.0 && p[2] > 60.0 && p[2] < 63.2,
                    _ => p[0] > 122.1 && p[0] < 125.3 && p[1] > 15.0 && p[1] < 65.0,
                };
                let (mut flux, mut area) = (0.0, 0.0);
                for (cell, t) in problem.mesh().tets.iter().enumerate() {
                    let q = corners(t);
                    let face: Vec<V> = q.iter().copied().filter(|p| on_plane(p[axis])).collect();
                    let above = q.iter().all(|p| p[axis] * 1.0e3 > at - 1.0e-7);
                    if face.len() != 3 || !above {
                        continue;
                    }
                    let centre = core::array::from_fn(|k| {
                        (face[0][k] + face[1][k] + face[2][k]) / 3.0 * 1.0e3
                    });
                    if inside(centre) {
                        let normal = cross3(sub(face[1], face[0]), sub(face[2], face[0]));
                        let size = 0.5 * dot3(normal, normal).sqrt();
                        flux += size * field.flux_density_t()[cell][axis];
                        area += size;
                    }
                }
                Some((flux / area).abs())
            })
            .collect()
    }

    /// Mean of |ours / measured - 1| over the sections the grid has.
    fn mean_difference(file: &str, ours: &[Option<f64>]) -> f64 {
        let differences: Vec<f64> = rows(file, "value")
            .iter()
            .zip(ours)
            .filter_map(|(row, b)| Some((b.as_ref()? / number(row[3]) - 1.0).abs()))
            .collect();
        differences.iter().sum::<f64>() / differences.len() as f64
    }

    fn run(grid: &Grid) -> (Vec<Option<f64>>, f64) {
        let clock = Instant::now();
        let ours = sections(grid);
        let difference = mean_difference(FILE, &ours);
        println!(
            "TEAM 13 (COMPUMAG, 2018 file), 1000 ampere-turns, {} grid: mean difference {:.1} % over {} sections, {ours:.4?} T, {:.1} s",
            grid.name,
            100.0 * difference,
            ours.iter().flatten().count(),
            clock.elapsed().as_secs_f64()
        );
        (ours, difference)
    }

    #[test]
    fn small_grid_reproduces_the_measured_magnet_roughly() {
        let (ours, difference) = run(&SMALL);
        assert_eq!(ours.iter().flatten().count(), 12);
        assert!(difference < 0.30, "mean difference {difference}");
        // The flux a channel carries grows along the limb, away from the gap.
        assert!(ours[7] < ours[9] && ours[9] < ours[15] && ours[15] < ours[24]);
        let altered = FILE.replace("\t0.9", "\t1.9");
        assert!(mean_difference(&altered, &ours) > 0.30);
    }

    #[test]
    #[ignore = "release only: 57,330 and 163,836 cells, 4 minutes of one core and 2 GB"]
    fn finer_grids_approach_the_measured_magnet() {
        let measured = |section: usize| number(rows(FILE, "value")[section - 1][3]);
        let mut differences = Vec::new();
        for (grid, cells) in [(&MEDIUM, "57,330"), (&FINE, "163,836")] {
            let (ours, difference) = run(grid);
            let mut lines = Vec::new();
            for (section, place) in [(1, "plate at mid-height"), (25, "channel at mid-height")] {
                let (b, m) = (ours[section - 1].unwrap(), measured(section));
                lines.push(format!(
                    "| Magnet with thin steel (TEAM 13), flux density in the {place} | {b:.3} T | {m:.3} T | {:+.1} % | {cells} cells |",
                    100.0 * (b / m - 1.0),
                ));
            }
            for line in lines {
                println!("{line}");
                assert!(PAGE.contains(&line), "the benchmark page lacks:\n{line}");
            }
            differences.push(difference);
        }
        assert!(
            differences[1] < differences[0] && differences[1] < 0.03,
            "{differences:?}"
        );
    }
}
