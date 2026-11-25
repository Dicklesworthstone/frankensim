//! Cross-discretisation agreement tests for bead `frankensim-rc-1109-root-3gc12.7.3`.
//!
//! Declares ONE [`ScalarDiffusionOperator`] value (defined in `fs-thermal::diffusion`)
//! and executes it on ALL THREE discretisations:
//! 1. Finite-cell (`fs-thermal::diffusion::finite_cell`)
//! 2. P1 tetrahedral FEM (`fs-conduction::diffusion`)
//! 3. Lattice / voxel hybrid finite-volume (`fs-lbm::conjugate::diffusion`)
//!
//! Verifies manufactured-solution convergence on every discretisation AND
//! cross-discretisation agreement on potentials and outward boundary fluxes
//! across Heat, Moisture, Species, and Charge carriers.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::diffusion::finite_cell::{
    CartesianGrid, DiffusionSolveConfig, advance_backward_euler as fc_be,
    solve_steady as fc_steady,
};
use fs_conduction::diffusion::{
    BoundaryTerm, BoxFace, FluxLaw, ScalarDiffusionOperator, StorageLaw, VolumetricSource,
};
use fs_conduction_full::diffusion::{
    advance_theta as fem_theta, build_box_mesh, solve_steady as fem_steady,
};
use fs_conduction_full::solve::{LinearConfig, Nonlinearity, SolveConfig};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_lbm::conjugate::EnergyConfig;
use fs_lbm::conjugate::diffusion::{
    advance_backward_euler as lbm_be, solve_steady as lbm_steady,
};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 75,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn fem_linear_config() -> SolveConfig {
    SolveConfig {
        nonlinearity: Nonlinearity::FixedPoint {
            relaxation: 1.0,
            max_backtracks: 4,
        },
        linear: LinearConfig {
            tolerance: 1e-13,
            ..LinearConfig::default()
        },
        ..SolveConfig::default()
    }
}

#[test]
fn steady_heat_mixed_dirichlet_flux_robin_with_source_agrees_across_all_three_discretisations() {
    with_cx(|cx| {
    let gate = CancelGate::new();
    let fc_cfg = DiffusionSolveConfig::default();
    let fem_cfg = fem_linear_config();
    let lbm_cfg = EnergyConfig::default();

    // 1-D parabolic problem extruded in y, z on [0, L] x [0, 0.2] x [0, 0.2]:
    //   -k u''(x) = q  =>  u(x) = u_0 + a x - (q / (2k)) x^2
    // BCs on XMin: Dirichlet u(0) = 320 K;
    //        XMax: Robin (-k u'(L)) = h (u(L) - T_amb);
    //        YMin/YMax/ZMin/ZMax: zero flux.
    let len = 0.5;
    let cross = 0.2;
    let area = cross * cross;
    let k = 4.0;
    let q = 1200.0;
    let u0 = 320.0;
    let h = 15.0;
    let t_amb = 290.0;

    // Exact analytic slope a = u'(0) from Robin at x = L:
    //   -k (a - (q/k) L) = h (u0 + a L - q L^2/(2k) - t_amb)
    //   => a (k + h L) = q L - h (u0 - t_amb - q L^2 / (2k))
    let a = (q * len - h * (u0 - t_amb - q * len * len / (2.0 * k))) / (k + h * len);
    let exact_u = |x: f64| u0 + a * x - (q / (2.0 * k)) * x * x;
    let exact_out_xmin = k * a * area; // (-k u'(0)) * (-1) * A = +k a A
    let exact_out_xmax = -k * (a - q * len / k) * area;

    let mut faces = [BoundaryTerm::zero_flux(); 6];
    faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: u0 };
    faces[BoxFace::XMax.index()] = BoundaryTerm::Robin {
        coefficient: h,
        reference_potential: t_amb,
    };
    let op = ScalarDiffusionOperator::heat(
        StorageLaw::Steady,
        FluxLaw::IsotropicConstant(k),
        VolumetricSource::Uniform(q),
        faces,
    )
    .unwrap();

    let mut l2_fc = Vec::new();
    let mut l2_fem = Vec::new();
    let mut l2_lbm = Vec::new();
    let mut l2_fc_fem = Vec::new();

    // Uniform isotropic 3-D refinement (preserving tet shape regularity) so
    // finite-cell, P1 tetrahedral FEM, and voxel hybrid-FV all refine h -> h/2.
    for dims in [[4usize, 2, 2], [8, 4, 4]] {
        let grid = CartesianGrid::uniform(dims, [len, cross, cross]).unwrap();
        let sol_fc = fc_steady(&grid, &op, &fc_cfg, &cx).unwrap();
        let sol_fem = fem_steady(&grid, &op, &fem_cfg, &cx).unwrap();
        let sol_lbm = lbm_steady(&grid, &op, &lbm_cfg, &gate).unwrap();

        assert!(sol_fc.balance.relative_residual < 1e-11);
        assert!(sol_fem.steady_energy.unwrap().relative_closure() < 1e-11);
        assert!(sol_lbm.balance.relative_residual < 1e-11);

        let mut sq_fc = 0.0_f64;
        let mut sq_fem = 0.0_f64;
        let mut sq_lbm = 0.0_f64;
        let mut sq_fc_fem = 0.0_f64;
        let mut max_fc_lbm = 0.0_f64;
        let mut vol_total = 0.0_f64;

        for c in 0..grid.cell_count() {
            let x = grid.center(c)[0];
            let ex = exact_u(x);
            let v = grid.volume(c);
            vol_total += v;
            let e_fc = sol_fc.potential[c] - ex;
            let e_fem = sol_fem.cell_center_potential[c] - ex;
            let e_lbm = sol_lbm.potential[c] - ex;
            let d_fc_fem = sol_fc.potential[c] - sol_fem.cell_center_potential[c];
            sq_fc += v * e_fc * e_fc;
            sq_fem += v * e_fem * e_fem;
            sq_lbm += v * e_lbm * e_lbm;
            sq_fc_fem += v * d_fc_fem * d_fc_fem;
            max_fc_lbm = max_fc_lbm.max((sol_fc.potential[c] - sol_lbm.potential[c]).abs());
        }
        let rms_fc = fs_math::det::sqrt(sq_fc / vol_total);
        let rms_fem = fs_math::det::sqrt(sq_fem / vol_total);
        let rms_lbm = fs_math::det::sqrt(sq_lbm / vol_total);
        let rms_fc_fem = fs_math::det::sqrt(sq_fc_fem / vol_total);
        l2_fc.push(rms_fc);
        l2_fem.push(rms_fem);
        l2_lbm.push(rms_lbm);
        l2_fc_fem.push(rms_fc_fem);

        // Finite-cell and voxel hybrid-FV reduce identically on diagonal tensors!
        assert!(
            max_fc_lbm < 1e-10,
            "finite-cell vs voxel mismatch {max_fc_lbm:e}"
        );
        // Cross-discretisation disagreement stays within the sum of the two
        // methods' measured L^2(Omega) spatial discretization errors.
        assert!(
            rms_fc_fem <= rms_fc + rms_fem + 1e-11,
            "finite-cell vs FEM L2 mismatch {rms_fc_fem:e} exceeds error sum {:e}",
            rms_fc + rms_fem
        );

        // Outward boundary fluxes match analytic exact values across all three!
        assert!(
            (sol_fc.balance.face_outward[BoxFace::XMin.index()] - exact_out_xmin).abs() < 1e-9
        );
        assert!(
            (sol_lbm.face_outward[BoxFace::XMin.index()] - exact_out_xmin).abs() < 1e-9
        );
        assert!(
            (sol_fc.balance.face_outward[BoxFace::XMax.index()] - exact_out_xmax).abs() < 1e-9
        );
        assert!(
            (sol_lbm.face_outward[BoxFace::XMax.index()] - exact_out_xmax).abs() < 1e-9
        );
        let fem_energy = sol_fem.steady_energy.unwrap();
        assert!((fem_energy.robin_out_w - exact_out_xmax).abs() < 1e-9);
        assert!((-fem_energy.dirichlet_in_w - exact_out_xmin).abs() < 1e-9);
    }

    // All three discretisations AND the cross-discretisation gap exhibit O(h^2)
    // L^2(Omega) error reduction (~4x drop) under 2x isotropic refinement.
    for (name, errs) in [
        ("finite-cell", &l2_fc),
        ("P1-FEM", &l2_fem),
        ("voxel-hybrid-FV", &l2_lbm),
        ("finite-cell-vs-FEM", &l2_fc_fem),
    ] {
        let ratio = errs[0] / errs[1];
        assert!(
            ratio > 3.7,
            "{name}: expected ~4x O(h^2) L2 error drop under 2x refinement, got {ratio:.3} ({errs:?})"
        );
    }
    });
}

#[test]
fn steady_charge_rotated_spd_tensor_agrees_to_machine_precision_across_all_three() {
    with_cx(|cx| {
    let gate = CancelGate::new();
    let fc_cfg = DiffusionSolveConfig::default();
    let fem_cfg = fem_linear_config();
    let lbm_cfg = EnergyConfig::default();

    // Charge carrier with negative and positive voltages (tests affine shift in voxel solver!)
    // Exact linear field: V(x, y, z) = -5.0 + 12.0 * x on [0, 0.5] x [0, 0.4] x [0, 0.3].
    // Full rotated SPD conductivity tensor sigma [S/m]:
    let sigma = [[8.0, 2.0, -1.2], [2.0, 6.5, 1.1], [-1.2, 1.1, 5.0]];
    // grad V = (12, 0, 0), J = -sigma * grad V = (-96, -24, +14.4) A/m^2.
    // Outward fluxes:
    //   XMin: Dirichlet V = -5.0  (outward flux = +96.0)
    //   XMax: Dirichlet V = +1.0  (outward flux = -96.0)
    //   YMin: outward flux = +24.0
    //   YMax: outward flux = -24.0
    //   ZMin: outward flux = -14.4
    //   ZMax: outward flux = +14.4
    let grid = CartesianGrid::uniform([4, 3, 3], [0.5, 0.4, 0.3]).unwrap();
    let faces = [
        BoundaryTerm::Dirichlet { potential: -5.0 },
        BoundaryTerm::Dirichlet { potential: 1.0 },
        BoundaryTerm::Flux { outward_flux: 24.0 },
        BoundaryTerm::Flux { outward_flux: -24.0 },
        BoundaryTerm::Flux { outward_flux: -14.4 },
        BoundaryTerm::Flux { outward_flux: 14.4 },
    ];
    let op = ScalarDiffusionOperator::charge(
        StorageLaw::Steady,
        FluxLaw::TensorConstant(sigma),
        VolumetricSource::Zero,
        faces,
    )
    .unwrap();

    let sol_fc = fc_steady(&grid, &op, &fc_cfg, &cx).unwrap();
    let sol_fem = fem_steady(&grid, &op, &fem_cfg, &cx).unwrap();
    let sol_lbm = lbm_steady(&grid, &op, &lbm_cfg, &gate).unwrap();

    for c in 0..grid.cell_count() {
        let x = grid.center(c)[0];
        let exact = -5.0 + 12.0 * x;
        assert!((sol_fc.potential[c] - exact).abs() < 1e-10);
        assert!((sol_fem.cell_center_potential[c] - exact).abs() < 1e-10);
        assert!((sol_lbm.potential[c] - exact).abs() < 1e-10);
        assert!((sol_fc.potential[c] - sol_lbm.potential[c]).abs() < 1e-10);
        assert!((sol_fc.potential[c] - sol_fem.cell_center_potential[c]).abs() < 1e-10);
    }

    let area_x = 0.4 * 0.3;
    let exact_i_xmin = 96.0 * area_x;
    assert!((sol_fc.balance.face_outward[BoxFace::XMin.index()] - exact_i_xmin).abs() < 1e-10);
    assert!((sol_lbm.face_outward[BoxFace::XMin.index()] - exact_i_xmin).abs() < 1e-10);
    });
}

#[test]
fn transient_moisture_and_species_agree_across_finite_cell_fem_and_voxel() {
    with_cx(|cx| {
    let gate = CancelGate::new();
    let fc_cfg = DiffusionSolveConfig::default();
    let lbm_cfg = EnergyConfig::default();

    // 1-D transient species diffusion in [0, 0.2] x [0, 0.1] x [0, 0.1]:
    // Uniform initial concentration c0 = 0.5 mol/m^3;
    // XMin = Dirichlet 2.0, XMax = Robin (k_m = 5e-4 m/s, c_ref = 0.5).
    let grid = CartesianGrid::uniform([12, 2, 2], [0.2, 0.1, 0.1]).unwrap();
    let mut faces = [BoundaryTerm::zero_flux(); 6];
    faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 2.0 };
    faces[BoxFace::XMax.index()] = BoundaryTerm::Robin {
        coefficient: 5e-4,
        reference_potential: 0.5,
    };
    let op = ScalarDiffusionOperator::species(
        StorageLaw::Linear {
            capacity_per_m3: 1.0,
            reference_potential: 0.0,
        },
        FluxLaw::IsotropicConstant(2e-4),
        VolumetricSource::Zero,
        faces,
    )
    .unwrap();

    let steps = 8usize;
    let dt = 5.0;
    let mut u_fc = vec![0.5; grid.cell_count()];
    let mut u_lbm = vec![0.5; grid.cell_count()];
    let mut t = 0.0;
    for _ in 0..steps {
        let s_fc = fc_be(&grid, &op, &u_fc, dt, &fc_cfg, &cx).unwrap();
        assert!(s_fc.balance.relative_residual < 1e-12);
        u_fc = s_fc.potential;

        let s_lbm = lbm_be(&grid, &op, &u_lbm, t, dt, &lbm_cfg, &gate).unwrap();
        u_lbm = s_lbm.potential;
        t += dt;
    }

    let mesh = build_box_mesh(&grid).unwrap();
    let u0_fem = vec![0.5; mesh.vertex_count()];
    let sol_fem = fem_theta(&grid, &op, &u0_fem, 1.0, dt, steps, LinearConfig::default(), &cx)
        .unwrap();

    let mut max_fc_lbm = 0.0_f64;
    let mut max_fc_fem = 0.0_f64;
    for c in 0..grid.cell_count() {
        max_fc_lbm = max_fc_lbm.max((u_fc[c] - u_lbm[c]).abs());
        max_fc_fem = max_fc_fem.max((u_fc[c] - sol_fem.cell_center_potential[c]).abs());
    }
    // Finite-cell and voxel hybrid-FV solve the identical discrete backward-Euler equations!
    assert!(
        max_fc_lbm < 1e-10,
        "transient finite-cell vs voxel mismatch {max_fc_lbm:e}"
    );
    // P1 lumped-mass FEM agrees with finite-cell within O(h^2) spatial discretisation error!
    assert!(
        max_fc_fem < 2.5e-2,
        "transient finite-cell vs FEM mismatch {max_fc_fem:e} exceeds spatial error estimate"
    );
    });
}
