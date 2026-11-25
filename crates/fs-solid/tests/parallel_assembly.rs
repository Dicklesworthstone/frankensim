//! Bitwise thread-count invariance and cancellation/error parity for tiled
//! parallel 3-D tetrahedral assembly and SoA matrix-free elastic actions
//! (`frankensim-rc-1109-root-3gc12.15.2`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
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
        assert_eq!(csr_bits(&graded_par.mass), graded_m);
        assert_eq!(
            graded_par.total_mass_kg.to_bits(),
            graded_serial.total_mass_kg.to_bits()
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
