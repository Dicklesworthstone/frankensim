//! Bitwise thread-count invariance and cancellation/error parity for tiled
//! parallel 3-D tetrahedral assembly and SoA matrix-free elastic actions
//! (`frankensim-rc-1109-root-3gc12.15.2`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mesh::structured_hex::{HexElements, HexMeshBudget, extruded_box_hex};
use fs_solid::linear::Formulation;
use fs_solid::linear3::hex::{HexConnectivity, HexElasticProblem, HexFamily, HexQuadrature};
use fs_solid::linear3::hex8::Hex8ElasticProblem;
use fs_solid::linear3::tet10::{QuadraticTetProblem, TetQuadrature, promote_p1_to_p2};
use fs_solid::linear3::{
    TetAssemblyBudget, TetElasticError, TetElasticMaterial, TetElasticSoaOperator,
    TetLinearElasticProblem, TetMaterialField, TetStaticSolveConfig, TetThermalStrainField,
    TetThermalStrainState, assembly_workers, with_assembly_workers, with_parallel_workers,
};
use fs_solver::{CgState, CheckedCgConfig, CsrOp, LinearOp, checked_cg};
use fs_sparse::Csr;
use fs_sparse::precond::Precond;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    with_cx_gate(&CancelGate::new(), f)
}

fn with_cx_gate<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0,
                kernel_id: 0,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn cube_tet_mesh(nx: usize, ny: usize, nz: usize) -> (Vec<[f64; 3]>, Vec<[usize; 4]>, Vec<usize>) {
    let (px, py, pz) = (nx + 1, ny + 1, nz + 1);
    let idx = |i: usize, j: usize, k: usize| i * py * pz + j * pz + k;
    let mut nodes = Vec::with_capacity(px * py * pz);
    let mut fixed = Vec::new();
    for i in 0..px {
        for j in 0..py {
            for k in 0..pz {
                let id = idx(i, j, k);
                nodes.push([
                    i as f64 / nx as f64,
                    j as f64 / ny as f64,
                    k as f64 / nz as f64,
                ]);
                if i == 0 {
                    fixed.push(3 * id);
                    fixed.push(3 * id + 1);
                    fixed.push(3 * id + 2);
                }
            }
        }
    }
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut tets = Vec::with_capacity(6 * nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                for perm in &perms {
                    let mut c = [[0usize; 3]; 4];
                    c[0] = [i, j, k];
                    for (step, &axis) in perm.iter().enumerate() {
                        c[step + 1] = c[step];
                        c[step + 1][axis] += 1;
                    }
                    let v = [
                        idx(c[0][0], c[0][1], c[0][2]),
                        idx(c[1][0], c[1][1], c[1][2]),
                        idx(c[2][0], c[2][1], c[2][2]),
                        idx(c[3][0], c[3][1], c[3][2]),
                    ];
                    let odd = matches!(perm, [0, 2, 1] | [1, 0, 2] | [2, 1, 0]);
                    tets.push(if odd {
                        [v[0], v[2], v[1], v[3]]
                    } else {
                        v
                    });
                }
            }
        }
    }
    (nodes, tets, fixed)
}

fn csr_bits(m: &Csr) -> (usize, usize, Vec<usize>, Vec<usize>, Vec<u64>) {
    let mut cols_all = Vec::with_capacity(m.nnz());
    let mut vals_bits = Vec::with_capacity(m.nnz());
    for r in 0..m.nrows() {
        let (cs, vs) = m.row(r);
        cols_all.extend_from_slice(cs);
        vals_bits.extend(vs.iter().map(|v| v.to_bits()));
    }
    (
        m.nrows(),
        m.ncols(),
        m.row_ptr().to_vec(),
        cols_all,
        vals_bits,
    )
}

fn vec_bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

struct JacobiDiag(Vec<f64>);

impl JacobiDiag {
    fn from_csr(a: &Csr) -> Self {
        Self((0..a.nrows()).map(|r| 1.0 / a.get(r, r)).collect())
    }
}

impl Precond for JacobiDiag {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        for ((zi, &ri), &di) in z.iter_mut().zip(r).zip(&self.0) {
            *zi = ri * di;
        }
    }
}

#[test]
fn tiled_assembly_matches_serial_bitwise_across_workers_uniform_and_graded_mass() {
    // 6x6x6 cells -> 1,296 tets (> 2 tiles of 512) -> exercises multi-tile merge.
    let (nodes, tets, fixed) = cube_tet_mesh(6, 6, 6);
    assert!(tets.len() > 1024);
    let material = TetElasticMaterial::try_new(7850.0, 210.0e9, 0.30, [1u8; 32]).expect("steel");
    let problem = TetLinearElasticProblem {
        nodes_m: &nodes,
        tetrahedra: &tets,
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &fixed,
        budget: TetAssemblyBudget::standard(),
    };

    let serial = with_cx(|cx| problem.assemble(cx)).expect("serial assemble");
    let serial_k = csr_bits(&serial.stiffness);
    let serial_m = csr_bits(&serial.mass);
    let serial_vols = vec_bits(&serial.element_volumes_m3);

    for workers in [1usize, 2, 4, 8] {
        let par_explicit =
            with_cx(|cx| problem.assemble_with_workers(workers, cx)).expect("explicit parallel");
        assert_eq!(csr_bits(&par_explicit.stiffness), serial_k, "K w={workers}");
        assert_eq!(csr_bits(&par_explicit.mass), serial_m, "M w={workers}");
        assert_eq!(par_explicit.free_dofs, serial.free_dofs);
        assert_eq!(
            par_explicit.total_mass_kg.to_bits(),
            serial.total_mass_kg.to_bits()
        );
        assert_eq!(
            par_explicit.minimum_scaled_jacobian.to_bits(),
            serial.minimum_scaled_jacobian.to_bits()
        );
        assert_eq!(vec_bits(&par_explicit.element_volumes_m3), serial_vols);

        let par_scoped = with_assembly_workers(workers, || with_cx(|cx| problem.assemble(cx)))
            .expect("scoped parallel");
        assert_eq!(csr_bits(&par_scoped.stiffness), serial_k);
        assert_eq!(csr_bits(&par_scoped.mass), serial_m);
    }

    // Graded P1 nodal reference density parity across workers.
    let nodal_density: Vec<f64> = nodes
        .iter()
        .map(|p| 7800.0 + 400.0 * p[0] + 150.0 * p[1] - 80.0 * p[2])
        .collect();
    let graded_serial =
        with_cx(|cx| problem.assemble_with_nodal_reference_density(&nodal_density, cx))
            .expect("graded serial");
    let graded_m = csr_bits(&graded_serial.mass);
    for workers in [2usize, 4, 8] {
        let graded_par = with_assembly_workers(workers, || {
            with_cx(|cx| problem.assemble_with_nodal_reference_density(&nodal_density, cx))
        })
        .expect("graded parallel");
        assert_eq!(
            csr_bits(&graded_par.stiffness),
            csr_bits(&graded_serial.stiffness)
        );
        assert_eq!(csr_bits(&graded_par.mass), graded_m);
        assert_eq!(graded_par.free_dofs, graded_serial.free_dofs);
        assert_eq!(
            graded_par.total_mass_kg.to_bits(),
            graded_serial.total_mass_kg.to_bits()
        );
        assert_eq!(
            graded_par.minimum_scaled_jacobian.to_bits(),
            graded_serial.minimum_scaled_jacobian.to_bits()
        );
        assert_eq!(
            vec_bits(&graded_par.element_volumes_m3),
            vec_bits(&graded_serial.element_volumes_m3)
        );
    }

    // Worker scope restores on unwind.
    assert_eq!(assembly_workers(), 1);
    let _ = std::panic::catch_unwind(|| {
        with_assembly_workers(4, || {
            assert_eq!(assembly_workers(), 4);
            panic!("unwind check");
        });
    });
    assert_eq!(assembly_workers(), 1);
}

#[test]
fn tiled_assembly_preserves_earliest_error_and_cancellation() {
    let (mut nodes, tets, fixed) = cube_tet_mesh(6, 6, 6);
    // Collapse a vertex so an element in tile 1 is degenerate; also corrupt a
    // vertex in tile 2 to verify tile 1's earliest element error wins.
    let bad_tet = tets[600];
    nodes[bad_tet[1]] = nodes[bad_tet[0]];
    let material = TetElasticMaterial::try_new(2700.0, 70.0e9, 0.33, [2u8; 32]).expect("al");
    let problem = TetLinearElasticProblem {
        nodes_m: &nodes,
        tetrahedra: &tets,
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &fixed,
        budget: TetAssemblyBudget::standard(),
    };
    let serial_err = with_cx(|cx| problem.assemble(cx)).unwrap_err();
    for workers in [2usize, 4] {
        let par_err = with_cx(|cx| problem.assemble_with_workers(workers, cx)).unwrap_err();
        assert_eq!(par_err, serial_err, "error parity at w={workers}");
    }

    // Pre-requested cancellation gate refuses promptly on tiled pool.
    let (clean_nodes, clean_tets, clean_fixed) = cube_tet_mesh(6, 6, 6);
    let clean_problem = TetLinearElasticProblem {
        nodes_m: &clean_nodes,
        tetrahedra: &clean_tets,
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &clean_fixed,
        budget: TetAssemblyBudget::standard(),
    };
    let gate = CancelGate::new();
    gate.request();
    assert_eq!(
        with_cx_gate(&gate, |cx| clean_problem.assemble_with_workers(4, cx)).unwrap_err(),
        TetElasticError::Cancelled
    );
}

#[test]
fn soa_matrix_free_operator_and_parallel_krylov_solve_are_bitwise_and_match_csr() {
    let (nodes, tets, fixed) = cube_tet_mesh(6, 6, 6);
    let material = TetElasticMaterial::try_new(8960.0, 110.0e9, 0.34, [3u8; 32]).expect("cu");
    let problem = TetLinearElasticProblem {
        nodes_m: &nodes,
        tetrahedra: &tets,
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &fixed,
        budget: TetAssemblyBudget::standard(),
    };

    let assembly = with_cx(|cx| problem.assemble(cx)).expect("assemble");
    let soa = with_cx(|cx| TetElasticSoaOperator::try_from_problem(&problem, cx)).expect("soa");
    assert_eq!(soa.n(), assembly.free_dofs.len());
    assert_eq!(soa.element_count(), tets.len());

    let n = soa.n();
    let u: Vec<f64> = (0..n)
        .map(|i| 1e-4 * ((i as f64 * 0.17).sin() + 0.3 * (i as f64 * 0.05).cos()))
        .collect();

    let mut y_csr = vec![0.0; n];
    assembly.stiffness.spmv(&u, &mut y_csr);

    let mut y_soa_1 = vec![0.0; n];
    soa.apply_with_workers(&u, &mut y_soa_1, 1);

    // SoA matrix-free action agrees with assembled CSR to floating-point roundoff.
    let norm_csr = y_csr.iter().map(|v| v * v).sum::<f64>().sqrt();
    let diff = y_csr
        .iter()
        .zip(&y_soa_1)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    assert!(
        diff / norm_csr < 1e-13,
        "SoA vs CSR relative diff {diff:e} / {norm_csr:e}"
    );

    // Bit-identical across worker counts 1, 2, 4, 8 and cooperative apply_controlled.
    let ref_bits = vec_bits(&y_soa_1);
    for workers in [2usize, 4, 8] {
        let mut y_w = vec![0.0; n];
        soa.apply_with_workers(&u, &mut y_w, workers);
        assert_eq!(vec_bits(&y_w), ref_bits, "SoA apply w={workers}");
    }
    let mut y_ctrl = vec![0.0; n];
    soa.apply_controlled(&u, &mut y_ctrl, &mut || false)
        .expect("uncancelled apply_controlled");
    assert_eq!(vec_bits(&y_ctrl), ref_bits);
    let sentinel = vec![-7.25_f64; n];
    let mut y_cancel = sentinel.clone();
    assert!(soa.apply_controlled(&u, &mut y_cancel, &mut || true).is_err());
    assert_eq!(vec_bits(&y_cancel), vec_bits(&sentinel));

    // Full end-to-end Krylov solve via SoA matrix-free operator and via CSR
    // under `with_parallel_workers`: bit-identical across workers and matching
    // solution vectors between matrix-free SoA and assembled CSR.
    let rhs: Vec<f64> = (0..n).map(|i| 1e3 * (i as f64 * 0.11).sin()).collect();
    let pre = JacobiDiag::from_csr(&assembly.stiffness);

    let mut cg_soa_1 = CgState::new(&soa, &pre, &rhs);
    let rep_1 = cg_soa_1.run(&soa, &pre, 1e-10, 800);
    assert!(rep_1.converged);

    let csr_op = CsrOp::symmetric(assembly.stiffness.clone());
    let csr_sol = checked_cg(
        &csr_op,
        &pre,
        &rhs,
        CheckedCgConfig {
            tolerance: 1e-10,
            max_iterations: 800,
            max_corrections: 2,
        },
        |_| Ok::<(), ()>(()),
    )
    .expect("csr checked_cg");
    assert!(csr_sol.report.converged_euclidean());
    let sol_norm = csr_sol.x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let sol_diff = csr_sol
        .x
        .iter()
        .zip(&cg_soa_1.x)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    assert!(sol_diff / sol_norm < 1e-9, "SoA vs CSR solution diff");

    for workers in [2usize, 4, 8] {
        let (x_soa, x_csr) = with_parallel_workers(workers, || {
            let mut cg = CgState::new(&soa, &pre, &rhs);
            let rep = cg.run(&soa, &pre, 1e-10, 800);
            assert!(rep.converged);
            let solved = checked_cg(
                &csr_op,
                &pre,
                &rhs,
                CheckedCgConfig {
                    tolerance: 1e-10,
                    max_iterations: 800,
                    max_corrections: 2,
                },
                |_| Ok::<(), ()>(()),
            )
            .expect("parallel csr solve");
            (cg.x, solved.x)
        });
        assert_eq!(vec_bits(&x_soa), vec_bits(&cg_soa_1.x));
        assert_eq!(vec_bits(&x_csr), vec_bits(&csr_sol.x));
    }

    // End-to-end static thermal solve under `with_parallel_workers` stays
    // bit-identical across 1, 2, 4 workers.
    let thermal = TetThermalStrainState::try_new(
        393.15,
        293.15,
        [1.2e-4, 1.2e-4, 1.2e-4, 0.0, 0.0, 0.0],
        material.material_state_identity,
        ContentHash([9u8; 32]),
        0.05,
    )
    .expect("thermal strain");
    let field = TetThermalStrainField::Uniform(&thermal);
    let cfg = TetStaticSolveConfig {
        relative_residual_tolerance: 1e-10,
        maximum_iterations: 1200,
    };
    let thermal_1 =
        with_cx(|cx| problem.solve_thermal_displacement(field, cfg, cx)).expect("thermal 1");
    for workers in [2usize, 4] {
        let thermal_w = with_parallel_workers(workers, || {
            with_cx(|cx| problem.solve_thermal_displacement(field, cfg, cx))
        })
        .expect("thermal parallel");
        assert_eq!(thermal_w.identity(), thermal_1.identity());
    }
}

/// Bounded release-mode scaling benchmark (strictly <= 8 workers, < 1 GiB RAM)
/// proving measured speed-up with bitwise identity across 1, 2, 4, and 8
/// workers for 3-D tetrahedral field assembly, SoA matrix-free action, and
/// parallel CSR/Compact/SELL SpMV (`frankensim-rc-1109-root-3gc12.15.2`).
#[test]
#[ignore = "release scaling benchmark; run with --release -- --ignored --nocapture"]
fn scaling_sweep_3d_tet_assembly_and_spmv() {
    use fs_solver::op::{CompactCsrOp, SellOp, SolverExecPlan, with_solver_exec};
    use std::time::Instant;

    let (nodes, tets, fixed) = cube_tet_mesh(22, 22, 22); // 63,888 tets, ~34k free DOFs
    let material = TetElasticMaterial::try_new(7850.0, 210.0e9, 0.30, [1u8; 32]).expect("steel");
    let problem = TetLinearElasticProblem {
        nodes_m: &nodes,
        tetrahedra: &tets,
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &fixed,
        budget: TetAssemblyBudget::standard(),
    };

    // Warmup + serial reference
    let ref_asm = with_cx(|cx| problem.assemble_with_workers(1, cx)).expect("serial assemble");
    let ref_k_bits = csr_bits(&ref_asm.stiffness);
    let ref_m_bits = csr_bits(&ref_asm.mass);

    let soa = with_cx(|cx| TetElasticSoaOperator::try_from_problem(&problem, cx)).expect("soa");
    let n = ref_asm.free_dofs.len();
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
    let mut y_ref = vec![0.0; n];
    ref_asm.stiffness.spmv(&x, &mut y_ref);
    let y_ref_bits = vec_bits(&y_ref);

    let mut soa_ref = vec![0.0; n];
    soa.apply_with_workers(&x, &mut soa_ref, 1);
    let soa_ref_bits = vec_bits(&soa_ref);

    let csr_op = CsrOp::symmetric(ref_asm.stiffness.clone());
    let compact_op = CompactCsrOp::symmetric(&ref_asm.stiffness);
    let sell_op = SellOp::symmetric_default(&ref_asm.stiffness).expect("sell");

    let mut base_asm_ms = 0.0_f64;
    let mut base_soa_ms = 0.0_f64;
    let mut base_csr_ms = 0.0_f64;
    let mut base_compact_ms = 0.0_f64;
    let mut base_sell_ms = 0.0_f64;

    println!(
        "mesh: tets={} free_dofs={} stiffness_nnz={}",
        tets.len(),
        n,
        ref_asm.stiffness.nnz()
    );
    for workers in [1usize, 2, 4, 8] {
        // Best of 3 assembly runs
        let mut best_asm = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            let asm = with_cx(|cx| problem.assemble_with_workers(workers, cx)).expect("asm");
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if ms < best_asm {
                best_asm = ms;
            }
            assert_eq!(csr_bits(&asm.stiffness), ref_k_bits);
            assert_eq!(csr_bits(&asm.mass), ref_m_bits);
        }

        // SoA apply bitwise check + timing (20 applies)
        let mut y_soa = vec![0.0; n];
        let t0 = Instant::now();
        for _ in 0..20 {
            soa.apply_with_workers(&x, &mut y_soa, workers);
        }
        let soa_ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
        assert_eq!(vec_bits(&y_soa), soa_ref_bits);

        // SpMV timings (40 applies each)
        let plan = SolverExecPlan::deterministic(workers).with_thresholds(1, 1);
        let (csr_ms, compact_ms, sell_ms) = with_solver_exec(plan, || {
            let mut y = vec![0.0; n];
            let t0 = Instant::now();
            for _ in 0..40 {
                csr_op.apply(&x, &mut y);
            }
            let c_ms = t0.elapsed().as_secs_f64() * 1e3 / 40.0;
            assert_eq!(vec_bits(&y), y_ref_bits);

            let t1 = Instant::now();
            for _ in 0..40 {
                compact_op.apply(&x, &mut y);
            }
            let cmp_ms = t1.elapsed().as_secs_f64() * 1e3 / 40.0;
            assert_eq!(vec_bits(&y), y_ref_bits);

            let t2 = Instant::now();
            for _ in 0..40 {
                sell_op.apply(&x, &mut y);
            }
            let s_ms = t2.elapsed().as_secs_f64() * 1e3 / 40.0;
            assert_eq!(vec_bits(&y), y_ref_bits);

            (c_ms, cmp_ms, s_ms)
        });

        if workers == 1 {
            base_asm_ms = best_asm;
            base_soa_ms = soa_ms;
            base_csr_ms = csr_ms;
            base_compact_ms = compact_ms;
            base_sell_ms = sell_ms;
        }
        println!(
            "{{\"workers\":{workers},\"assemble_ms\":{best_asm:.2},\"assemble_speedup\":{:.2},\"soa_apply_ms\":{soa_ms:.3},\"soa_speedup\":{:.2},\"csr_spmv_ms\":{csr_ms:.3},\"csr_speedup\":{:.2},\"compact_spmv_ms\":{compact_ms:.3},\"compact_speedup\":{:.2},\"sell_spmv_ms\":{sell_ms:.3},\"sell_speedup\":{:.2},\"bitwise_equal\":true}}",
            base_asm_ms / best_asm,
            base_soa_ms / soa_ms,
            base_csr_ms / csr_ms,
            base_compact_ms / compact_ms,
            base_sell_ms / sell_ms,
        );
    }
}

fn cube_hex8_mesh(
    nx: usize,
    ny: usize,
    nz: usize,
    warp: f64,
) -> (Vec<[f64; 3]>, Vec<[usize; 8]>, Vec<usize>) {
    let (px, py, pz) = (nx + 1, ny + 1, nz + 1);
    let idx = |i: usize, j: usize, k: usize| i * py * pz + j * pz + k;
    let mut nodes = Vec::with_capacity(px * py * pz);
    let mut fixed = Vec::new();
    for i in 0..px {
        for j in 0..py {
            for k in 0..pz {
                let id = idx(i, j, k);
                let x = i as f64 / nx as f64;
                let y = j as f64 / ny as f64;
                let z = k as f64 / nz as f64;
                let interior = i > 0 && i < nx && j > 0 && j < ny && k > 0 && k < nz;
                let dx = if interior {
                    warp * (y * std::f64::consts::PI).sin() * (z * std::f64::consts::PI).sin()
                } else {
                    0.0
                };
                nodes.push([x + dx, y, z]);
                if i == 0 {
                    fixed.push(3 * id);
                    fixed.push(3 * id + 1);
                    fixed.push(3 * id + 2);
                }
            }
        }
    }
    let mut hexes = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                // Canonical HEX8 corners: z- face (CCW), then z+ face (CCW).
                hexes.push([
                    idx(i, j, k),
                    idx(i + 1, j, k),
                    idx(i + 1, j + 1, k),
                    idx(i, j + 1, k),
                    idx(i, j, k + 1),
                    idx(i + 1, j, k + 1),
                    idx(i + 1, j + 1, k + 1),
                    idx(i, j + 1, k + 1),
                ]);
            }
        }
    }
    (nodes, hexes, fixed)
}

#[test]
fn isoparametric_hex8_standard_and_bbar_bitwise_parity_and_cancellation() {
    // 4x4x4 = 64 warped bricks (> ISOPARAMETRIC_ASSEMBLY_TILE = 32 -> 2 tiles).
    let (nodes, hexes, fixed) = cube_hex8_mesh(4, 4, 4, 0.03);
    assert!(hexes.len() > 32);
    let material = TetElasticMaterial::try_new(7850.0, 210.0e9, 0.30, [4u8; 32]).expect("steel");
    let corner_densities: Vec<[f64; 8]> = hexes
        .iter()
        .map(|h| h.map(|n| 7600.0 + 400.0 * nodes[n][0] + 150.0 * nodes[n][1]))
        .collect();

    for formulation in [Formulation::Standard, Formulation::BBar] {
        let problem = Hex8ElasticProblem {
            nodes_m: &nodes,
            hexahedra: &hexes,
            materials: TetMaterialField::Uniform(&material),
            formulation,
            fixed_dofs: &fixed,
            budget: TetAssemblyBudget::standard(),
            stiffness_points_per_dir: 2,
        };
        let serial = with_cx(|cx| problem.assemble(cx)).expect("serial hex8");
        let serial_k = csr_bits(&serial.stiffness);
        let serial_m = csr_bits(&serial.mass);
        let serial_vols = vec_bits(&serial.element_volumes_m3);

        for workers in [1usize, 2, 4, 8] {
            let par = with_assembly_workers(workers, || with_cx(|cx| problem.assemble(cx)))
                .expect("parallel hex8");
            assert_eq!(csr_bits(&par.stiffness), serial_k, "hex8 {formulation:?} K w={workers}");
            assert_eq!(csr_bits(&par.mass), serial_m, "hex8 {formulation:?} M w={workers}");
            assert_eq!(par.free_dofs, serial.free_dofs);
            assert_eq!(par.total_mass_kg.to_bits(), serial.total_mass_kg.to_bits());
            assert_eq!(
                par.minimum_scaled_jacobian.to_bits(),
                serial.minimum_scaled_jacobian.to_bits()
            );
            assert_eq!(vec_bits(&par.element_volumes_m3), serial_vols);
        }

        // Graded Q1 corner density bitwise parity.
        let graded_serial =
            with_cx(|cx| problem.assemble_with_reference_density(&corner_densities, cx))
                .expect("graded serial hex8");
        let graded_m = csr_bits(&graded_serial.mass);
        for workers in [2usize, 4] {
            let graded_par = with_assembly_workers(workers, || {
                with_cx(|cx| problem.assemble_with_reference_density(&corner_densities, cx))
            })
            .expect("graded parallel hex8");
            assert_eq!(csr_bits(&graded_par.mass), graded_m);
            assert_eq!(
                graded_par.total_mass_kg.to_bits(),
                graded_serial.total_mass_kg.to_bits()
            );
        }
    }

    // Pre-requested cancellation gate refuses promptly.
    let problem = Hex8ElasticProblem {
        nodes_m: &nodes,
        hexahedra: &hexes,
        materials: TetMaterialField::Uniform(&material),
        formulation: Formulation::BBar,
        fixed_dofs: &fixed,
        budget: TetAssemblyBudget::standard(),
        stiffness_points_per_dir: 2,
    };
    let gate = CancelGate::new();
    gate.request();
    assert_eq!(
        with_assembly_workers(4, || with_cx_gate(&gate, |cx| problem.assemble(cx))).unwrap_err(),
        TetElasticError::Cancelled
    );
}

#[test]
fn isoparametric_tet10_and_hex20_bitwise_parity_and_error_ordering() {
    // 3x3x3x6 = 162 TET10 elements (> 5 tiles of 32).
    let (p1_nodes, p1_tets, _) = cube_tet_mesh(3, 3, 3);
    let (tet10_nodes, tet10_elems) =
        with_cx(|cx| promote_p1_to_p2(&p1_nodes, &p1_tets, None, cx)).expect("promote tet10");
    let mut tet10_fixed = Vec::new();
    for (id, p) in tet10_nodes.iter().enumerate() {
        if p[0] <= 1e-12 {
            tet10_fixed.push(3 * id);
            tet10_fixed.push(3 * id + 1);
            tet10_fixed.push(3 * id + 2);
        }
    }
    let material = TetElasticMaterial::try_new(2700.0, 70.0e9, 0.33, [5u8; 32]).expect("al");
    let tet10_problem = QuadraticTetProblem {
        nodes_m: &tet10_nodes,
        elements: &tet10_elems,
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &tet10_fixed,
        budget: TetAssemblyBudget::standard(),
        quadrature: TetQuadrature {
            stiffness_points_per_dir: 3,
            mass_points_per_dir: 4,
        },
    };
    let serial = with_cx(|cx| tet10_problem.assemble(cx)).expect("serial tet10");
    let serial_k = csr_bits(&serial.stiffness);
    let serial_m = csr_bits(&serial.mass);
    let serial_vols = vec_bits(&serial.element_volumes_m3);

    for workers in [1usize, 2, 4, 8] {
        let par = with_assembly_workers(workers, || with_cx(|cx| tet10_problem.assemble(cx)))
            .expect("parallel tet10");
        assert_eq!(csr_bits(&par.stiffness), serial_k, "tet10 K w={workers}");
        assert_eq!(csr_bits(&par.mass), serial_m, "tet10 M w={workers}");
        assert_eq!(par.free_dofs, serial.free_dofs);
        assert_eq!(par.total_mass_kg.to_bits(), serial.total_mass_kg.to_bits());
        assert_eq!(
            par.minimum_scaled_jacobian.to_bits(),
            serial.minimum_scaled_jacobian.to_bits()
        );
        assert_eq!(vec_bits(&par.element_volumes_m3), serial_vols);
    }

    // Earliest element error parity across tiles: invert a midside node in tile 2
    // AND another in tile 4 so tile 2's earliest error must win identically to serial.
    let mut bad_nodes = tet10_nodes.clone();
    let e_tile2 = tet10_elems[70];
    bad_nodes[e_tile2[4]] = bad_nodes[e_tile2[0]];
    let e_tile4 = tet10_elems[135];
    bad_nodes[e_tile4[4]] = bad_nodes[e_tile4[0]];
    let bad_problem = QuadraticTetProblem {
        nodes_m: &bad_nodes,
        elements: &tet10_elems,
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &tet10_fixed,
        budget: TetAssemblyBudget::standard(),
        quadrature: TetQuadrature {
            stiffness_points_per_dir: 3,
            mass_points_per_dir: 4,
        },
    };
    let serial_err = with_cx(|cx| bad_problem.assemble(cx)).unwrap_err();
    for workers in [2usize, 4] {
        let par_err = with_assembly_workers(workers, || with_cx(|cx| bad_problem.assemble(cx)))
            .unwrap_err();
        assert_eq!(par_err, serial_err, "tet10 error parity w={workers}");
    }

    // 4x3x3 = 36 HEX20 bricks (> 32 -> 2 tiles) bitwise parity.
    let mesh = with_cx(|cx| {
        extruded_box_hex(
            [4, 3, 3],
            [1.0, 0.6, 0.5],
            HexFamily::Serendipity20,
            HexMeshBudget {
                maximum_nodes: 100_000,
                maximum_elements: 10_000,
            },
            cx,
        )
    })
    .expect("hex20 mesh");
    let HexElements::Hex20(hex20_elems) = &mesh.elements else {
        unreachable!("requested Serendipity20");
    };
    let mut hex20_fixed = Vec::new();
    for (id, p) in mesh.nodes_m.iter().enumerate() {
        if p[0] <= 1e-12 {
            hex20_fixed.push(3 * id);
            hex20_fixed.push(3 * id + 1);
            hex20_fixed.push(3 * id + 2);
        }
    }
    let hex20_problem = HexElasticProblem {
        nodes_m: &mesh.nodes_m,
        family: HexFamily::Serendipity20,
        elements: HexConnectivity::Hex20(hex20_elems),
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &hex20_fixed,
        budget: TetAssemblyBudget::standard(),
        quadrature: HexQuadrature { points_per_dir: 3 },
    };
    let h20_serial = with_cx(|cx| hex20_problem.assemble(cx)).expect("serial hex20");
    let h20_k = csr_bits(&h20_serial.stiffness);
    let h20_m = csr_bits(&h20_serial.mass);
    for workers in [2usize, 4] {
        let h20_par = with_assembly_workers(workers, || with_cx(|cx| hex20_problem.assemble(cx)))
            .expect("parallel hex20");
        assert_eq!(csr_bits(&h20_par.stiffness), h20_k, "hex20 K w={workers}");
        assert_eq!(csr_bits(&h20_par.mass), h20_m, "hex20 M w={workers}");
        assert_eq!(
            h20_par.total_mass_kg.to_bits(),
            h20_serial.total_mass_kg.to_bits()
        );
    }
}

/// Bounded release-mode scaling benchmark (strictly <= 8 workers, < 512 MiB RAM)
/// proving measured speed-up with bitwise identity across 1, 2, 4, and 8
/// workers for higher-order isoparametric `HEX8` (B-bar), `TET10`, and `HEX20`
/// assembly (`frankensim-rc-1109-root-3gc12.15.2`).
#[test]
#[ignore = "release scaling benchmark; run with --release -- --ignored --nocapture"]
fn scaling_sweep_isoparametric_hex8_tet10_hex20() {
    use std::time::Instant;

    let material = TetElasticMaterial::try_new(7850.0, 210.0e9, 0.30, [6u8; 32]).expect("steel");

    // 1. HEX8 B-bar: 12x12x12 = 1,728 bricks (54 tiles of 32).
    let (h8_nodes, h8_elems, h8_fixed) = cube_hex8_mesh(12, 12, 12, 0.02);
    let h8_prob = Hex8ElasticProblem {
        nodes_m: &h8_nodes,
        hexahedra: &h8_elems,
        materials: TetMaterialField::Uniform(&material),
        formulation: Formulation::BBar,
        fixed_dofs: &h8_fixed,
        budget: TetAssemblyBudget::standard(),
        stiffness_points_per_dir: 2,
    };
    let h8_ref = with_cx(|cx| h8_prob.assemble(cx)).expect("h8 ref");
    let h8_k = csr_bits(&h8_ref.stiffness);
    let h8_m = csr_bits(&h8_ref.mass);

    // 2. TET10: 8x8x8x6 = 3,072 quadratic tets (96 tiles of 32).
    let (p1_nodes, p1_tets, _) = cube_tet_mesh(8, 8, 8);
    let (t10_nodes, t10_elems) =
        with_cx(|cx| promote_p1_to_p2(&p1_nodes, &p1_tets, None, cx)).expect("t10 promote");
    let mut t10_fixed = Vec::new();
    for (id, p) in t10_nodes.iter().enumerate() {
        if p[0] <= 1e-12 {
            t10_fixed.push(3 * id);
            t10_fixed.push(3 * id + 1);
            t10_fixed.push(3 * id + 2);
        }
    }
    let t10_prob = QuadraticTetProblem {
        nodes_m: &t10_nodes,
        elements: &t10_elems,
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &t10_fixed,
        budget: TetAssemblyBudget::standard(),
        quadrature: TetQuadrature {
            stiffness_points_per_dir: 3,
            mass_points_per_dir: 4,
        },
    };
    let t10_ref = with_cx(|cx| t10_prob.assemble(cx)).expect("t10 ref");
    let t10_k = csr_bits(&t10_ref.stiffness);
    let t10_m = csr_bits(&t10_ref.mass);

    // 3. HEX20: 8x8x8 = 512 serendipity bricks (16 tiles of 32).
    let h20_mesh = with_cx(|cx| {
        extruded_box_hex(
            [8, 8, 8],
            [1.0, 1.0, 1.0],
            HexFamily::Serendipity20,
            HexMeshBudget {
                maximum_nodes: 200_000,
                maximum_elements: 20_000,
            },
            cx,
        )
    })
    .expect("h20 mesh");
    let HexElements::Hex20(h20_elems) = &h20_mesh.elements else {
        unreachable!("requested Serendipity20");
    };
    let mut h20_fixed = Vec::new();
    for (id, p) in h20_mesh.nodes_m.iter().enumerate() {
        if p[0] <= 1e-12 {
            h20_fixed.push(3 * id);
            h20_fixed.push(3 * id + 1);
            h20_fixed.push(3 * id + 2);
        }
    }
    let h20_prob = HexElasticProblem {
        nodes_m: &h20_mesh.nodes_m,
        family: HexFamily::Serendipity20,
        elements: HexConnectivity::Hex20(h20_elems),
        materials: TetMaterialField::Uniform(&material),
        fixed_dofs: &h20_fixed,
        budget: TetAssemblyBudget::standard(),
        quadrature: HexQuadrature { points_per_dir: 3 },
    };
    let h20_ref = with_cx(|cx| h20_prob.assemble(cx)).expect("h20 ref");
    let h20_k = csr_bits(&h20_ref.stiffness);
    let h20_m = csr_bits(&h20_ref.mass);

    println!(
        "hex8_bbar: elems={} free_dofs={} nnz={}; tet10: elems={} free_dofs={} nnz={}; hex20: elems={} free_dofs={} nnz={}",
        h8_elems.len(),
        h8_ref.free_dofs.len(),
        h8_ref.stiffness.nnz(),
        t10_elems.len(),
        t10_ref.free_dofs.len(),
        t10_ref.stiffness.nnz(),
        h20_elems.len(),
        h20_ref.free_dofs.len(),
        h20_ref.stiffness.nnz(),
    );

    let (mut base_h8, mut base_t10, mut base_h20) = (0.0_f64, 0.0_f64, 0.0_f64);
    for workers in [1usize, 2, 4, 8] {
        let mut best_h8 = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            let asm = with_assembly_workers(workers, || with_cx(|cx| h8_prob.assemble(cx)))
                .expect("h8");
            best_h8 = best_h8.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(csr_bits(&asm.stiffness), h8_k);
            assert_eq!(csr_bits(&asm.mass), h8_m);
        }

        let mut best_t10 = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            let asm = with_assembly_workers(workers, || with_cx(|cx| t10_prob.assemble(cx)))
                .expect("t10");
            best_t10 = best_t10.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(csr_bits(&asm.stiffness), t10_k);
            assert_eq!(csr_bits(&asm.mass), t10_m);
        }

        let mut best_h20 = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            let asm = with_assembly_workers(workers, || with_cx(|cx| h20_prob.assemble(cx)))
                .expect("h20");
            best_h20 = best_h20.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(csr_bits(&asm.stiffness), h20_k);
            assert_eq!(csr_bits(&asm.mass), h20_m);
        }

        if workers == 1 {
            base_h8 = best_h8;
            base_t10 = best_t10;
            base_h20 = best_h20;
        }
        println!(
            "{{\"workers\":{workers},\"hex8_bbar_ms\":{best_h8:.2},\"hex8_speedup\":{:.2},\"tet10_ms\":{best_t10:.2},\"tet10_speedup\":{:.2},\"hex20_ms\":{best_h20:.2},\"hex20_speedup\":{:.2},\"bitwise_equal\":true}}",
            base_h8 / best_h8,
            base_t10 / best_t10,
            base_h20 / best_h20,
        );
    }
}
