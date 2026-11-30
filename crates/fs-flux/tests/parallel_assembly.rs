//! Bitwise thread-count invariance and bounded release scaling sweep for tiled
//! parallel BDM1–P0 Navier–Stokes / Stokes assembly and sparse FGMRES solves
//! (`frankensim-rc-1109-root-3gc12.15.2`).

use fs_flux::ns::{assembly_workers, with_assembly_workers, with_parallel_workers};
use fs_flux::trimesh::TriMesh;
use fs_flux::{BrinkmanCell, FluxParams, FluxSystem, StokesBoundary};
use fs_material::porous::permeability::IntrinsicPermeability;
use fs_solid::Mesh2;
use fs_sparse::Csr;

fn unit_mesh(n: usize) -> TriMesh {
    TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, n, n))
}

fn csr_bits(m: &Csr) -> (usize, usize, Vec<usize>, Vec<u64>) {
    let mut cols_all = Vec::with_capacity(m.nnz());
    let mut vals_bits = Vec::with_capacity(m.nnz());
    for r in 0..m.nrows() {
        let (cs, vs) = m.row(r);
        cols_all.extend_from_slice(cs);
        vals_bits.extend(vs.iter().map(|v| v.to_bits()));
    }
    (m.nrows(), m.ncols(), cols_all, vals_bits)
}

fn vec_bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn body_force(x: [f64; 2]) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    [
        (pi * x[0]).sin() * (2.0 * pi * x[1]).cos(),
        -(2.0 * pi * x[0]).cos() * (pi * x[1]).sin(),
    ]
}

fn boundary_velocity(x: [f64; 2]) -> [f64; 2] {
    // Nonzero inflow/outflow + tangential lid velocity to exercise weak SIP
    // boundary terms and upwind DG convection inflow/outflow branches.
    let pi = std::f64::consts::PI;
    let lid = if x[1] > 1.0 - 1e-12 {
        (pi * x[0]).sin().powi(2)
    } else {
        0.0
    };
    [lid + 0.15 * (pi * x[1]).sin(), 0.0]
}

fn variable_viscosity(_cell: usize, x: [f64; 2]) -> f64 {
    0.05 + 0.03 * (std::f64::consts::PI * x[0]).sin().powi(2) + 0.02 * x[1]
}

#[test]
fn tiled_stokes_transient_convection_and_variable_viscosity_are_bitwise_across_workers() {
    // 20x20x2 = 800 triangles (> 3 tiles of 256), ~1,240 edges (> 4 face tiles).
    let mesh = unit_mesh(20);
    assert!(mesh.tris.len() > 512);
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        nu: 0.04,
        sigma: 10.0,
        tol: 1e-10,
        max_iters: 4000,
    };

    // Synthetic advecting velocity + previous-step velocity.
    let advect: Vec<f64> = (0..system.n_u)
        .map(|i| 0.35 * ((i as f64) * 0.17).sin() - 0.12 * ((i as f64) * 0.05).cos())
        .collect();
    let uprev: Vec<f64> = (0..system.n_u)
        .map(|i| 0.20 * ((i as f64) * 0.11).cos())
        .collect();

    // 1. Steady Stokes.
    let (a_stokes_1, b_stokes_1) = system.assemble(params, &body_force, &boundary_velocity, None);
    let stokes_k1 = csr_bits(&a_stokes_1);
    let stokes_b1 = vec_bits(&b_stokes_1);

    // 2. Transient BDF1 + upwind DG convection (Navier-Stokes).
    let (a_ns_1, b_ns_1) = system.assemble_transient(
        params,
        &body_force,
        &boundary_velocity,
        Some(&advect),
        25.0,
        Some(&uprev),
    );
    let ns_k1 = csr_bits(&a_ns_1);
    let ns_b1 = vec_bits(&b_ns_1);

    // 3. Variable-viscosity symmetric-stress transient Navier-Stokes.
    let (a_visc_1, b_visc_1) = system.assemble_viscous_transient(
        params,
        &variable_viscosity,
        &body_force,
        &boundary_velocity,
        Some(&advect),
        25.0,
        Some(&uprev),
    );
    let visc_k1 = csr_bits(&a_visc_1);
    let visc_b1 = vec_bits(&b_visc_1);

    // 4. Sparse FGMRES solve reference at 1 worker.
    let sol_1 = with_parallel_workers(1, || system.solve_sparse(&a_ns_1, &b_ns_1, params));
    assert!(sol_1.converged(params.tol), "serial sparse solve converged");
    let sol_x1 = vec_bits(&sol_1.x);

    for workers in [1usize, 2, 4, 8] {
        let (a_st, b_st) = with_assembly_workers(workers, || {
            system.assemble(params, &body_force, &boundary_velocity, None)
        });
        assert_eq!(csr_bits(&a_st), stokes_k1, "stokes A w={workers}");
        assert_eq!(vec_bits(&b_st), stokes_b1, "stokes rhs w={workers}");

        let (a_ns, b_ns, sol) = with_parallel_workers(workers, || {
            let (a, b) = system.assemble_transient(
                params,
                &body_force,
                &boundary_velocity,
                Some(&advect),
                25.0,
                Some(&uprev),
            );
            let s = system.solve_sparse(&a, &b, params);
            (a, b, s)
        });
        assert_eq!(csr_bits(&a_ns), ns_k1, "ns A w={workers}");
        assert_eq!(vec_bits(&b_ns), ns_b1, "ns rhs w={workers}");
        assert!(sol.converged(params.tol));
        assert_eq!(vec_bits(&sol.x), sol_x1, "solve_sparse x w={workers}");

        let (a_v, b_v) = with_assembly_workers(workers, || {
            system.assemble_viscous_transient(
                params,
                &variable_viscosity,
                &body_force,
                &boundary_velocity,
                Some(&advect),
                25.0,
                Some(&uprev),
            )
        });
        assert_eq!(csr_bits(&a_v), visc_k1, "viscous A w={workers}");
        assert_eq!(vec_bits(&b_v), visc_b1, "viscous rhs w={workers}");
    }

    // Panic-safe RAII worker-scope restoration.
    assert_eq!(assembly_workers(), 1);
    let _ = std::panic::catch_unwind(|| {
        with_parallel_workers(4, || {
            assert_eq!(assembly_workers(), 4);
            panic!("unwind check");
        });
    });
    assert_eq!(assembly_workers(), 1);
}

#[test]
fn tiled_coriolis_traction_slip_and_brinkman_are_bitwise_across_workers() {
    // 16x16x2 = 512 triangles (> CELL_TILE = 256 -> 2 cell tiles, 3 face tiles).
    let mesh = unit_mesh(16);
    assert!(mesh.tris.len() > fs_flux::ns::CELL_TILE);
    let system = FluxSystem::new(&mesh)
        .with_coriolis_parameter(3.5)
        .expect("coriolis");
    let params = FluxParams {
        nu: 0.05,
        sigma: 10.0,
        tol: 1e-10,
        max_iters: 4000,
    };

    // 1. Coriolis transient assembly bitwise parity across workers.
    let advect: Vec<f64> = (0..system.n_u)
        .map(|i| 0.25 * ((i as f64) * 0.19).sin())
        .collect();
    let uprev: Vec<f64> = (0..system.n_u)
        .map(|i| 0.18 * ((i as f64) * 0.07).cos())
        .collect();
    let (cor_a1, cor_b1) = system.assemble_transient(
        params,
        &body_force,
        &boundary_velocity,
        Some(&advect),
        15.0,
        Some(&uprev),
    );
    let cor_a1_bits = csr_bits(&cor_a1);
    let cor_b1_bits = vec_bits(&cor_b1);
    for workers in [2usize, 4, 8] {
        let (a, b) = with_assembly_workers(workers, || {
            system.assemble_transient(
                params,
                &body_force,
                &boundary_velocity,
                Some(&advect),
                15.0,
                Some(&uprev),
            )
        });
        assert_eq!(csr_bits(&a), cor_a1_bits, "coriolis A w={workers}");
        assert_eq!(vec_bits(&b), cor_b1_bits, "coriolis rhs w={workers}");
    }

    // 2. Mixed Brinkman porous drag + TotalTraction + NavierSlip + Velocity BCs
    //    (covers all face branches + Darcy drag matrix/load).
    let perm = IntrinsicPermeability::orthotropic(
        [0.004, 0.001, 0.005],
        [[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
    )
    .expect("permeability");
    let cells: Vec<BrinkmanCell> = (0..mesh.tris.len())
        .map(|t| {
            if t % 3 == 0 {
                BrinkmanCell::free_fluid()
            } else {
                BrinkmanCell::try_new(perm, 1.0).expect("brinkman cell")
            }
        })
        .collect();
    let traction = |x: [f64; 2], normal: [f64; 2]| {
        let p = 5.0 - 2.0 * x[0] + 0.5 * x[1];
        [-p * normal[0], -p * normal[1]]
    };
    let slip_wall = |_x: [f64; 2]| [0.3, 0.0];
    let no_slip = |_x: [f64; 2]| [0.0, 0.0];
    let boundaries: Vec<StokesBoundary<'_>> = mesh
        .edges
        .iter()
        .enumerate()
        .filter(|(edge, _)| mesh.is_boundary(*edge))
        .map(|(edge, e)| {
            if e.mid[0] > 1.0 - 1e-12 {
                StokesBoundary::TotalTraction {
                    edge,
                    value: &traction,
                }
            } else if e.mid[1] > 1.0 - 1e-12 {
                StokesBoundary::NavierSlip {
                    edge,
                    value: &slip_wall,
                    tangential_resistance_m_s: 2.5,
                }
            } else if e.mid[1] < 1e-12 {
                StokesBoundary::NavierSlip {
                    edge,
                    value: &no_slip,
                    tangential_resistance_m_s: 0.0,
                }
            } else {
                StokesBoundary::Velocity {
                    edge,
                    value: &no_slip,
                }
            }
        })
        .collect();

    let brink_1 = system
        .assemble_brinkman_mixed(params, &cells, &body_force, &boundaries)
        .expect("serial brinkman");
    let sol_1 = brink_1.solve().expect("serial brinkman solve");
    let sol_1_bits = vec_bits(&sol_1.field.x);
    for workers in [2usize, 4, 8] {
        let sol_w = with_parallel_workers(workers, || {
            let asm = system
                .assemble_brinkman_mixed(params, &cells, &body_force, &boundaries)
                .expect("parallel brinkman");
            asm.solve().expect("parallel brinkman solve")
        });
        assert_eq!(vec_bits(&sol_w.field.x), sol_1_bits, "brinkman x w={workers}");
    }
}

/// Bounded release-mode scaling benchmark (strictly <= 8 workers, < 512 MiB RAM)
/// proving measured speed-up with bitwise identity across 1, 2, 4, and 8
/// workers for BDM1–P0 transient Navier–Stokes assembly (volume + SIP + upwind
/// convection + CSR finalization) (`frankensim-rc-1109-root-3gc12.15.2`).
#[test]
#[ignore = "release scaling benchmark; run with --release -- --ignored --nocapture"]
fn scaling_sweep_bdm1_p0_assembly() {
    use std::time::Instant;

    // 96x96x2 = 18,432 triangles, 27,840 edges, 74,112 total DOFs.
    let mesh = unit_mesh(96);
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        nu: 0.02,
        sigma: 10.0,
        tol: 1e-10,
        max_iters: 4000,
    };
    let advect: Vec<f64> = (0..system.n_u)
        .map(|i| 0.30 * ((i as f64) * 0.13).sin())
        .collect();
    let uprev: Vec<f64> = (0..system.n_u)
        .map(|i| 0.15 * ((i as f64) * 0.07).cos())
        .collect();

    // Warmup + serial reference
    let (ref_a, ref_b) = system.assemble_transient(
        params,
        &body_force,
        &boundary_velocity,
        Some(&advect),
        20.0,
        Some(&uprev),
    );
    let ref_a_bits = csr_bits(&ref_a);
    let ref_b_bits = vec_bits(&ref_b);

    let (ref_va, ref_vb) = system.assemble_viscous_transient(
        params,
        &variable_viscosity,
        &body_force,
        &boundary_velocity,
        Some(&advect),
        20.0,
        Some(&uprev),
    );
    let ref_va_bits = csr_bits(&ref_va);
    let ref_vb_bits = vec_bits(&ref_vb);

    println!(
        "mesh: tris={} edges={} dofs={} ns_nnz={}",
        mesh.tris.len(),
        mesh.edges.len(),
        system.n,
        ref_a.nnz()
    );

    let (mut base_ns, mut base_visc) = (0.0_f64, 0.0_f64);
    for workers in [1usize, 2, 4, 8] {
        let mut best_ns = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            let (a, b) = with_assembly_workers(workers, || {
                system.assemble_transient(
                    params,
                    &body_force,
                    &boundary_velocity,
                    Some(&advect),
                    20.0,
                    Some(&uprev),
                )
            });
            best_ns = best_ns.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(csr_bits(&a), ref_a_bits);
            assert_eq!(vec_bits(&b), ref_b_bits);
        }

        let mut best_visc = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            let (a, b) = with_assembly_workers(workers, || {
                system.assemble_viscous_transient(
                    params,
                    &variable_viscosity,
                    &body_force,
                    &boundary_velocity,
                    Some(&advect),
                    20.0,
                    Some(&uprev),
                )
            });
            best_visc = best_visc.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(csr_bits(&a), ref_va_bits);
            assert_eq!(vec_bits(&b), ref_vb_bits);
        }

        if workers == 1 {
            base_ns = best_ns;
            base_visc = best_visc;
        }
        println!(
            "{{\"workers\":{workers},\"ns_assemble_ms\":{best_ns:.2},\"ns_speedup\":{:.2},\"visc_ns_assemble_ms\":{best_visc:.2},\"visc_ns_speedup\":{:.2},\"bitwise_equal\":true}}",
            base_ns / best_ns,
            base_visc / best_visc,
        );
    }
}
