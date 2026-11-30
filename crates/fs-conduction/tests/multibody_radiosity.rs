//! Positive and planted-negative verification of mesh-independent multi-body
//! gray and N-band spectral radiosity exchange (`fs_conduction::radiation::multibody`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::ConductionError;
use fs_conduction::radiation::{
    BlackbodyBand, STEFAN_BOLTZMANN_W_M2_K4 as SIGMA, ViewFactorEvidence, ViewFactorMatrix,
    ViewFactorTolerance, solve_multibody_gray_radiosity,
    solve_multibody_gray_radiosity_with_tangent, solve_multibody_spectral_radiosity,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

fn with_cx<T>(f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 42,
                kernel_id: 401,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

#[test]
fn isothermal_enclosure_has_zero_net_flux_and_zero_entropy_generation() {
    let vf = ViewFactorMatrix::admit(
        vec![1.5, 2.5, 4.0],
        vec![
            vec![0.0, 0.4, 0.6],
            vec![0.24, 0.0, 0.76],
            vec![0.225, 0.475, 0.3],
        ],
        ViewFactorEvidence::Analytic {
            geometry: "three-surface-kitchen-cavity-test".into(),
        },
        ViewFactorTolerance::default(),
    )
    .expect("valid closed reciprocal 3-surface view factors");

    with_cx(|cx| {
        let sol = solve_multibody_gray_radiosity_with_tangent(
            cx,
            &vf,
            &[450.0, 450.0, 450.0],
            &[0.20, 0.88, 0.65],
        )
        .expect("isothermal gray solve succeeds");
        for (i, &q) in sol.report.net_outward_flux_w_m2.iter().enumerate() {
            assert!(
                q.abs() < 1e-12,
                "surface {i} isothermal net flux {q:e} must be < 1e-12 W/m^2"
            );
        }
        assert!(sol.report.enclosure_energy_closure_w.abs() < 1e-12);
        assert!(sol.entropy_generation_rate_w_k.abs() < 1e-15);

        // Spectral 2-band isothermal check.
        let bands = [
            BlackbodyBand::new(0.2e-6, 3.0e-6).unwrap(),
            BlackbodyBand::new(3.0e-6, 100.0e-6).unwrap(),
        ];
        let eps_near = [0.45, 0.90, 0.55];
        let eps_far = [0.20, 0.85, 0.75];
        let spectral = solve_multibody_spectral_radiosity(
            cx,
            &vf,
            &[450.0, 450.0, 450.0],
            &bands,
            &[&eps_near, &eps_far],
            true,
        )
        .expect("isothermal spectral solve succeeds");
        for &q in &spectral.net_outward_flux_w_m2 {
            assert!(q.abs() < 1e-12);
        }
        assert!(spectral.enclosure_energy_closure_w.abs() < 1e-12);
        assert!(spectral.entropy_generation_rate_w_k.abs() < 1e-15);
    });
}

#[test]
fn gray_parallel_plates_cylinders_and_spheres_match_closed_form_oracles() {
    let t1 = 750.0_f64;
    let t2 = 350.0_f64;
    let t1_4 = (t1 * t1) * (t1 * t1);
    let t2_4 = (t2 * t2) * (t2 * t2);
    let e1 = 0.82_f64;
    let e2 = 0.25_f64;

    with_cx(|cx| {
        // 1. Infinite parallel plates: Q1 = A * sigma * (T1^4 - T2^4) / (1/e1 + 1/e2 - 1).
        let area = 0.48_f64;
        let vf_plates = ViewFactorMatrix::infinite_parallel_plates(area).unwrap();
        let sol_plates =
            solve_multibody_gray_radiosity(cx, &vf_plates, &[t1, t2], &[e1, e2]).unwrap();
        let q_exact_plates = area * SIGMA * (t1_4 - t2_4) / (1.0 / e1 + 1.0 / e2 - 1.0);
        assert!(
            (sol_plates.report.net_outward_heat_w[0] - q_exact_plates).abs()
                < 1e-10 * q_exact_plates.abs()
        );
        assert!(
            (sol_plates.report.net_outward_heat_w[1] + q_exact_plates).abs()
                < 1e-10 * q_exact_plates.abs()
        );
        assert!(sol_plates.report.relative_energy_closure() < 1e-13);
        let s_exact = q_exact_plates * (1.0 / t2 - 1.0 / t1);
        assert!((sol_plates.entropy_generation_rate_w_k - s_exact).abs() < 1e-12 * s_exact);

        // 2. Concentric cylinders: Q1 = A1 * sigma * (T1^4 - T2^4) / (1/e1 + (r1/r2)*(1/e2 - 1)).
        let r1 = 0.08_f64;
        let r2 = 0.20_f64;
        let length = 0.60_f64;
        let vf_cyl = ViewFactorMatrix::concentric_cylinders(r1, r2, length).unwrap();
        let sol_cyl = solve_multibody_gray_radiosity(cx, &vf_cyl, &[t1, t2], &[e1, e2]).unwrap();
        let a1 = 2.0 * core::f64::consts::PI * r1 * length;
        let q_exact_cyl = a1 * SIGMA * (t1_4 - t2_4) / (1.0 / e1 + (r1 / r2) * (1.0 / e2 - 1.0));
        assert!(
            (sol_cyl.report.net_outward_heat_w[0] - q_exact_cyl).abs() < 1e-10 * q_exact_cyl.abs()
        );
        assert!(
            (sol_cyl.report.net_outward_heat_w[1] + q_exact_cyl).abs() < 1e-10 * q_exact_cyl.abs()
        );
        assert!(sol_cyl.entropy_generation_rate_w_k > 0.0);

        // 3. Concentric spheres: Q1 = A1 * sigma * (T1^4 - T2^4) / (1/e1 + (r1/r2)^2*(1/e2 - 1)).
        let vf_sph = ViewFactorMatrix::concentric_spheres(r1, r2).unwrap();
        let sol_sph = solve_multibody_gray_radiosity(cx, &vf_sph, &[t1, t2], &[e1, e2]).unwrap();
        let a1_sph = 4.0 * core::f64::consts::PI * r1 * r1;
        let q_exact_sph =
            a1_sph * SIGMA * (t1_4 - t2_4) / (1.0 / e1 + (r1 / r2).powi(2) * (1.0 / e2 - 1.0));
        assert!(
            (sol_sph.report.net_outward_heat_w[0] - q_exact_sph).abs() < 1e-10 * q_exact_sph.abs()
        );
    });
}

#[test]
fn dynamic_emissivity_and_two_band_spectral_kitchen_ir_exchange() {
    let vf = ViewFactorMatrix::admit(
        vec![0.25, 0.50, 1.25],
        vec![
            vec![0.0, 0.50, 0.50],
            vec![0.25, 0.0, 0.75],
            vec![0.10, 0.30, 0.60],
        ],
        ViewFactorEvidence::Analytic {
            geometry: "quartz-lamp-food-pan-cavity".into(),
        },
        ViewFactorTolerance::default(),
    )
    .unwrap();

    // Surface 0: 1100 K quartz IR lamp; Surface 1: 350 K food/pan; Surface 2: 330 K stainless hood/cavity.
    let temps = [1100.0, 350.0, 330.0];
    let near_ir = BlackbodyBand::new(0.2e-6, 3.0e-6).unwrap();
    // 0.2..200 um captures 99.951% of 330 K blackbody emission (150 um omits 0.113% at 330 K).
    let far_ir = BlackbodyBand::new(3.0e-6, 200.0e-6).unwrap();
    let bands = [near_ir, far_ir];

    with_cx(|cx| {
        // Dynamic gray emissivity transition: bare SS304 (0.20) vs seasoned cast iron (0.88).
        let bare = solve_multibody_gray_radiosity(cx, &vf, &temps, &[0.90, 0.20, 0.25]).unwrap();
        let seasoned =
            solve_multibody_gray_radiosity(cx, &vf, &temps, &[0.90, 0.88, 0.25]).unwrap();
        assert!(
            seasoned.report.net_outward_heat_w[1] < bare.report.net_outward_heat_w[1],
            "higher pan emissivity must absorb strictly more radiative power (more negative outward heat)"
        );

        // 2-band spectral: selective glass/food surface absorbs strongly in far-IR (0.92), moderately in near-IR (0.55).
        let eps_near = [0.92, 0.55, 0.35];
        let eps_far = [0.92, 0.92, 0.20];
        let selective = solve_multibody_spectral_radiosity(
            cx,
            &vf,
            &temps,
            &bands,
            &[&eps_near, &eps_far],
            true,
        )
        .unwrap();
        assert_eq!(selective.bands.len(), 2);
        assert!(selective.relative_energy_closure() < 1e-12);
        assert!(selective.entropy_generation_rate_w_k > 0.0);
        assert!(
            selective.maximum_omitted_blackbody_fraction < 1e-3,
            "0.2..200 um window should capture >99.9% of 330..1100 K blackbody emission"
        );
        // Near-IR band carries substantial flux from the 1100 K lamp (Wien peak ~2.63 um).
        assert!(selective.bands[0].net_outward_heat_w[0] > 0.2 * selective.net_outward_heat_w[0]);

        // Gray-limit recovery: identical emissivities across a broad window recover gray solve.
        let eps_gray = [0.90, 0.72, 0.30];
        let gray = solve_multibody_gray_radiosity(cx, &vf, &temps, &eps_gray).unwrap();
        let spectral_gray = solve_multibody_spectral_radiosity(
            cx,
            &vf,
            &temps,
            &bands,
            &[&eps_gray, &eps_gray],
            false,
        )
        .unwrap();
        for i in 0..3 {
            let rel = (spectral_gray.net_outward_heat_w[i] - gray.report.net_outward_heat_w[i])
                .abs()
                / gray.report.net_outward_heat_w[i].abs().max(1.0);
            assert!(
                rel < 1e-3,
                "surface {i} broad-window gray limit mismatch: rel={rel:e}"
            );
        }
    });
}

#[test]
fn gray_and_spectral_jacobians_match_finite_differences_symmetry_and_conservation() {
    let vf = ViewFactorMatrix::admit(
        vec![0.4, 0.8, 1.2],
        vec![
            vec![0.0, 0.5, 0.5],
            vec![0.25, 0.0, 0.75],
            vec![0.5 / 3.0, 0.5, 1.0 / 3.0],
        ],
        ViewFactorEvidence::Analytic {
            geometry: "three-surface-jacobian-oracle".into(),
        },
        ViewFactorTolerance::default(),
    )
    .unwrap();
    let temps = [820.0, 510.0, 340.0];
    let eps = [0.85, 0.42, 0.67];
    let step = 1e-4_f64;

    with_cx(|cx| {
        // Gray Jacobian check.
        let sol = solve_multibody_gray_radiosity_with_tangent(cx, &vf, &temps, &eps).unwrap();
        let jac = sol
            .heat_temperature_jacobian_w_k
            .as_ref()
            .expect("tangent requested");

        for j in 0..3 {
            let mut t_plus = temps;
            let mut t_minus = temps;
            t_plus[j] += step;
            t_minus[j] -= step;
            let q_plus = solve_multibody_gray_radiosity(cx, &vf, &t_plus, &eps)
                .unwrap()
                .report
                .net_outward_heat_w;
            let q_minus = solve_multibody_gray_radiosity(cx, &vf, &t_minus, &eps)
                .unwrap()
                .report
                .net_outward_heat_w;
            let mut col_sum = 0.0;
            for i in 0..3 {
                let fd = (q_plus[i] - q_minus[i]) / (2.0 * step);
                let scale = fd.abs().max(1.0);
                assert!(
                    (jac[i][j] - fd).abs() < 1e-8 * scale,
                    "gray dQ_{i}/dT_{j}: analytic {} != fd {}",
                    jac[i][j],
                    fd
                );
                col_sum += jac[i][j];
            }
            assert!(
                col_sum.abs() < 1e-11,
                "gray Jacobian column {j} must sum to zero (energy conservation): {col_sum:e}"
            );
        }

        // Gebhart symmetry: K_ij = (dQ_i/dT_j) / (4 sigma T_j^3) must be symmetric.
        for i in 0..3 {
            for j in (i + 1)..3 {
                let k_ij = jac[i][j] / (4.0 * SIGMA * temps[j].powi(3));
                let k_ji = jac[j][i] / (4.0 * SIGMA * temps[i].powi(3));
                assert!(
                    (k_ij - k_ji).abs() < 1e-13 * k_ij.abs().max(1.0),
                    "Gebhart matrix not symmetric: K[{i}][{j}]={k_ij} != K[{j}][{i}]={k_ji}"
                );
            }
        }

        // 2-band spectral Jacobian check against central finite differences.
        let bands = [
            BlackbodyBand::new(0.2e-6, 3.0e-6).unwrap(),
            BlackbodyBand::new(3.0e-6, 120.0e-6).unwrap(),
        ];
        let e_near = [0.90, 0.35, 0.50];
        let e_far = [0.75, 0.85, 0.25];
        let spec =
            solve_multibody_spectral_radiosity(cx, &vf, &temps, &bands, &[&e_near, &e_far], true)
                .unwrap();
        let sjac = spec
            .heat_temperature_jacobian_w_k
            .as_ref()
            .expect("spectral tangent requested");
        for j in 0..3 {
            let mut t_plus = temps;
            let mut t_minus = temps;
            t_plus[j] += step;
            t_minus[j] -= step;
            let q_plus = solve_multibody_spectral_radiosity(
                cx,
                &vf,
                &t_plus,
                &bands,
                &[&e_near, &e_far],
                false,
            )
            .unwrap()
            .net_outward_heat_w;
            let q_minus = solve_multibody_spectral_radiosity(
                cx,
                &vf,
                &t_minus,
                &bands,
                &[&e_near, &e_far],
                false,
            )
            .unwrap()
            .net_outward_heat_w;
            let mut col_sum = 0.0;
            for i in 0..3 {
                let fd = (q_plus[i] - q_minus[i]) / (2.0 * step);
                let scale = fd.abs().max(1.0);
                assert!(
                    (sjac[i][j] - fd).abs() < 1e-8 * scale,
                    "spectral dQ_{i}/dT_{j}: analytic {} != fd {}",
                    sjac[i][j],
                    fd
                );
                col_sum += sjac[i][j];
            }
            assert!(col_sum.abs() < 1e-11);
        }
    });
}

#[test]
fn planted_negative_domain_geometry_spectral_and_cancellation_refusals() {
    // 1. View-factor closure violation (sum_j F_ij != 1) refused.
    assert!(
        ViewFactorMatrix::admit(
            vec![1.0, 1.0],
            vec![vec![0.0, 0.9], vec![0.9, 0.0]],
            ViewFactorEvidence::Analytic {
                geometry: "unclosed-row".into(),
            },
            ViewFactorTolerance::default(),
        )
        .is_err()
    );

    // 2. Non-reciprocal matrix (A_i F_ij != A_j F_ji) refused.
    assert!(
        ViewFactorMatrix::admit(
            vec![1.0, 2.0],
            vec![vec![0.0, 1.0], vec![0.8, 0.2]],
            ViewFactorEvidence::Analytic {
                geometry: "non-reciprocal".into(),
            },
            ViewFactorTolerance::default(),
        )
        .is_err()
    );

    // 3. Invalid concentric cylinder dimensions refused.
    assert!(ViewFactorMatrix::concentric_cylinders(0.0, 1.0, 1.0).is_err());
    assert!(ViewFactorMatrix::concentric_cylinders(1.0, 1.0, 1.0).is_err());
    assert!(ViewFactorMatrix::concentric_cylinders(0.5, 1.0, -1.0).is_err());

    let vf = ViewFactorMatrix::infinite_parallel_plates(1.0).unwrap();

    with_cx(|cx| {
        // 4. Non-positive or non-finite temperatures refused.
        for bad_t in [0.0, -10.0, f64::NAN, f64::INFINITY] {
            assert!(solve_multibody_gray_radiosity(cx, &vf, &[bad_t, 300.0], &[0.8, 0.8]).is_err());
        }

        // 5. Invalid emissivities refused.
        for bad_e in [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY] {
            assert!(
                solve_multibody_gray_radiosity(cx, &vf, &[400.0, 300.0], &[bad_e, 0.8]).is_err()
            );
        }

        // 6. Mismatched lengths refused.
        assert!(solve_multibody_gray_radiosity(cx, &vf, &[400.0], &[0.8, 0.8]).is_err());
        assert!(solve_multibody_gray_radiosity(cx, &vf, &[400.0, 300.0], &[0.8]).is_err());

        // 7. Empty, gapped, or overlapping spectral bands refused.
        let eps = [0.8, 0.6];
        assert!(
            solve_multibody_spectral_radiosity(cx, &vf, &[500.0, 300.0], &[], &[], false).is_err()
        );
        let b1 = BlackbodyBand::new(0.5e-6, 3.0e-6).unwrap();
        let b_gap = BlackbodyBand::new(4.0e-6, 50.0e-6).unwrap();
        let b_overlap = BlackbodyBand::new(2.0e-6, 50.0e-6).unwrap();
        assert!(
            solve_multibody_spectral_radiosity(
                cx,
                &vf,
                &[500.0, 300.0],
                &[b1, b_gap],
                &[&eps, &eps],
                false,
            )
            .is_err()
        );
        assert!(
            solve_multibody_spectral_radiosity(
                cx,
                &vf,
                &[500.0, 300.0],
                &[b1, b_overlap],
                &[&eps, &eps],
                false,
            )
            .is_err()
        );
    });

    // 8. Pre-cancelled Cx must return ConductionError::Cancelled without solving.
    let gate = CancelGate::new();
    gate.request();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let err = solve_multibody_gray_radiosity(&cx, &vf, &[500.0, 300.0], &[0.8, 0.8])
            .expect_err("cancelled Cx must refuse");
        assert!(matches!(err, ConductionError::Cancelled { .. }));
    });
}
