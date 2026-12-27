//! Regression tests for steady conduction on refined thin-fin plate heat sinks
//! (bead `frankensim-w6oy9`).
//!
//! Geometry reproduces the RF-7 plate-fin heat sink from
//! `examples/blind-heatsink-prediction/make_heatsinks.py`:
//! - Base plate: 50 x 50 x 3 mm (`x ∈ [85, 135]`, `y ∈ [-25, 25]`, `z ∈ [-3, 0]` mm)
//! - 7 plate fins standing inside `x ∈ [92, 128]`, `y ∈ [-18, 18]`, `z ∈ [0, 38]` mm
//!   with total fin volume 19,200 mm³ (`t ≈ 2.005 mm`).
//! - Constant AlSi12 conductivity `k = 145 W/(m·K)` (and a temperature-dependent
//!   nonlinear `k(T)` variant), 24.35 W heat input on the bottom (`z = -3 mm`),
//!   adiabatic base edges (`z ≤ 0`), and pure Robin convection
//!   (`h = 31.5 W/(m²·K)`, `T_ref = 294.65 K`, no Dirichlet faces) on the wetted
//!   exterior.

mod support;

use std::collections::BTreeMap;

use fs_conduction::{
    ConductionError, ConductionMesh, ConductionProblem, ConductivityModel, ConductivityTable,
    ElementMaterials, InitialGuess, LinearConfig, MaterialId, MaterialTable, ScalarField,
    SolveConfig, ThermalBc, ThermalBoundary, ThermalBoundaryBuilder, solve,
};
use fs_mesh::{
    AuditedLabeledTetComplex, LabeledTetComplex, RecoveryOptions, RefinementOptions, RegionId,
    RegionKind, RegionSpec, UnverifiedPlc, VolumetricPolicy, volumetricize,
};
use fs_rep_mesh::TetComplex;
use support::with_cx;

/// Build the exact RF-7 7-fin plate heat sink surface mesh (308 triangles, metres).
fn rf7_surface_mesh() -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    const MM: f64 = 1e-3;
    let base_x = (85.0, 135.0);
    let base_y = (-25.0, 25.0);
    let base_z = (-3.0, 0.0);
    let fin_x = (92.0, 128.0);
    let fin_y = (-18.0, 18.0);
    let height = 38.0;
    let solid_above = 19200.0;

    let t = solid_above / (7.0 * height * (fin_x.1 - fin_x.0));
    let pitch = (fin_y.1 - fin_y.0 - t) / 6.0;
    let fins: Vec<(f64, f64)> = (0..7)
        .map(|k| {
            let y0 = fin_y.0 + (k as f64) * pitch;
            (y0, y0 + t)
        })
        .collect();

    let xs = vec![base_x.0, fin_x.0, fin_x.1, base_x.1];
    let mut ys = vec![base_y.0, base_y.1];
    for &(a, b) in &fins {
        ys.push(a);
        ys.push(b);
    }
    ys.sort_by(f64::total_cmp);
    ys.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
    let zs = vec![base_z.0, base_z.1, height];

    let is_solid = |i: isize, j: isize, k: isize| -> bool {
        if i < 0
            || j < 0
            || k < 0
            || (i as usize) + 1 >= xs.len()
            || (j as usize) + 1 >= ys.len()
            || (k as usize) + 1 >= zs.len()
        {
            return false;
        }
        if k == 0 {
            return true;
        }
        let xm = 0.5 * (xs[i as usize] + xs[i as usize + 1]);
        let ym = 0.5 * (ys[j as usize] + ys[j as usize + 1]);
        xm > fin_x.0 && xm < fin_x.1 && fins.iter().any(|&(a, b)| ym > a && ym < b)
    };

    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut lookup: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut intern = |p: [f64; 3]| -> u32 {
        let key = [
            (p[0] * 1e7).round() as i64,
            (p[1] * 1e7).round() as i64,
            (p[2] * 1e7).round() as i64,
        ];
        if let Some(&idx) = lookup.get(&key) {
            idx
        } else {
            let idx = u32::try_from(verts.len()).expect("vertex count fits u32");
            verts.push([p[0] * MM, p[1] * MM, p[2] * MM]);
            lookup.insert(key, idx);
            idx
        }
    };

    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut add_quad = |p: [f64; 3], q: [f64; 3], r: [f64; 3], s: [f64; 3]| {
        let a = intern(p);
        let b = intern(q);
        let c = intern(r);
        let d = intern(s);
        tris.push([a, b, c]);
        tris.push([a, c, d]);
    };

    for i in 0..(xs.len() - 1) {
        for j in 0..(ys.len() - 1) {
            for k in 0..(zs.len() - 1) {
                let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                if !is_solid(ii, jj, kk) {
                    continue;
                }
                let (x0, x1) = (xs[i], xs[i + 1]);
                let (y0, y1) = (ys[j], ys[j + 1]);
                let (z0, z1) = (zs[k], zs[k + 1]);
                if !is_solid(ii - 1, jj, kk) {
                    add_quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]);
                }
                if !is_solid(ii + 1, jj, kk) {
                    add_quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]);
                }
                if !is_solid(ii, jj - 1, kk) {
                    add_quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]);
                }
                if !is_solid(ii, jj + 1, kk) {
                    add_quad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]);
                }
                if !is_solid(ii, jj, kk - 1) {
                    add_quad([x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]);
                }
                if !is_solid(ii, jj, kk + 1) {
                    add_quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]);
                }
            }
        }
    }
    (verts, tris)
}

fn volumetricize_rf7() -> AuditedLabeledTetComplex {
    let (verts, tris) = rf7_surface_mesh();
    assert_eq!(tris.len(), 308, "RF-7 surface facet count");
    let regions = vec![RegionSpec {
        id: RegionId(1),
        kind: RegionKind::Solid,
        seed: [0.11, 0.0, -0.0015],
        triangles: tris,
    }];
    let policy = VolumetricPolicy {
        length_unit: "m".to_string(),
        recovery: RecoveryOptions::default(),
        max_vertices: verts.len(),
        max_tets: 1_000_000,
        refinement: Some(RefinementOptions::default()),
    };
    with_cx(|cx| volumetricize(UnverifiedPlc::new(verts, regions), policy, cx).expect("rf7 volume"))
}

fn build_rf7_conduction_mesh(labeled: &LabeledTetComplex) -> ConductionMesh {
    let complex = TetComplex::from_tets(labeled.positions().len(), labeled.tets().to_vec());
    ConductionMesh::new(complex, labeled.positions().to_vec()).expect("conduction mesh")
}

fn build_rf7_boundary(mesh: &ConductionMesh) -> ThermalBoundary {
    const TOL: f64 = 1e-6;
    const POWER_W: f64 = 24.35;
    const HEATER_AREA: f64 = 0.050 * 0.050;
    const HTC_W_M2_K: f64 = 31.5;
    const T_REF_K: f64 = 294.65;

    ThermalBoundaryBuilder::new(mesh)
        .region(
            "heater",
            |f| (f.centroid[2] - (-0.003)).abs() <= TOL && f.outward_normal[2] < -0.5,
            ThermalBc::neumann(-POWER_W / HEATER_AREA).expect("heater flux"),
        )
        .expect("heater")
        .region(
            "edge-upstream",
            |f| {
                (f.centroid[0] - 0.085).abs() <= TOL
                    && f.centroid[2] <= TOL
                    && f.outward_normal[0] < -0.5
            },
            ThermalBc::adiabatic(),
        )
        .expect("edge-upstream")
        .region(
            "edge-downstream",
            |f| {
                (f.centroid[0] - 0.135).abs() <= TOL
                    && f.centroid[2] <= TOL
                    && f.outward_normal[0] > 0.5
            },
            ThermalBc::adiabatic(),
        )
        .expect("edge-downstream")
        .region(
            "edge-right",
            |f| {
                (f.centroid[1] - (-0.025)).abs() <= TOL
                    && f.centroid[2] <= TOL
                    && f.outward_normal[1] < -0.5
            },
            ThermalBc::adiabatic(),
        )
        .expect("edge-right")
        .region(
            "edge-left",
            |f| {
                (f.centroid[1] - 0.025).abs() <= TOL
                    && f.centroid[2] <= TOL
                    && f.outward_normal[1] > 0.5
            },
            ThermalBc::adiabatic(),
        )
        .expect("edge-left")
        .region(
            "convection",
            |f| {
                let on_heater =
                    (f.centroid[2] - (-0.003)).abs() <= TOL && f.outward_normal[2] < -0.5;
                let on_edge = f.centroid[2] <= TOL
                    && ((f.centroid[0] - 0.085).abs() <= TOL && f.outward_normal[0] < -0.5
                        || (f.centroid[0] - 0.135).abs() <= TOL && f.outward_normal[0] > 0.5
                        || (f.centroid[1] - (-0.025)).abs() <= TOL && f.outward_normal[1] < -0.5
                        || (f.centroid[1] - 0.025).abs() <= TOL && f.outward_normal[1] > 0.5);
                !on_heater && !on_edge
            },
            ThermalBc::robin(HTC_W_M2_K, T_REF_K).expect("robin"),
        )
        .expect("convection")
        .finish()
        .expect("complete boundary")
}

fn rf7_cli_config() -> SolveConfig {
    let mut cfg = SolveConfig::default();
    cfg.stop.residual_rtol = 1e-6;
    cfg.linear = LinearConfig {
        tolerance: 1e-8,
        max_iterations: 20_000,
        restart: 60,
    };
    cfg.initial = InitialGuess::Uniform(295.15);
    cfg
}

fn sampled_constant_alsi12_materials(mesh: &ConductionMesh) -> (ConductivityModel, ElementMaterials) {
    // Mirrors fs-cli's constant-k matdb table sampled across [273.15, 373.15] K.
    let table = ConductivityTable::declared_curve(vec![(273.15, 145.0), (373.15, 145.0)])
        .expect("sampled constant curve");
    let model = ConductivityModel::isotropic(table);
    assert!(
        !model.is_temperature_dependent(),
        "flat sampled AlSi12 curve must be detected as constant"
    );
    let mat_table = MaterialTable::new([(MaterialId(1), model.clone())]).expect("table");
    let assigned = ElementMaterials::new(mat_table, vec![MaterialId(1); mesh.element_count()])
        .expect("assigned");
    assert!(
        !assigned.is_temperature_dependent(),
        "constant element materials must be detected as temperature-independent"
    );
    (model, assigned)
}

#[test]
fn rf7_rung0_and_rung1_default_newton_route_linear_operator_to_spd_pcg() {
    let audited = volumetricize_rf7();
    let mut labeled = audited.labeled().clone();
    let source = ScalarField::Uniform(0.0);

    for rung in 0..=1 {
        if rung > 0 {
            labeled = labeled.refine_uniform();
        }
        let mesh = build_rf7_conduction_mesh(&labeled);
        let boundary = build_rf7_boundary(&mesh);
        let (fallback, assigned) = sampled_constant_alsi12_materials(&mesh);
        let problem = ConductionProblem {
            mesh: &mesh,
            boundary: &boundary,
            material: &fallback,
            element_materials: Some(&assigned),
            source: &source,
        };
        let sol = with_cx(|cx| solve(cx, problem, rf7_cli_config())).expect("rung must solve");
        assert_eq!(sol.report.iterations, 1, "linear solve takes 1 outer step");
        assert_eq!(sol.report.linear.len(), 1);
        let lin = &sol.report.linear[0];
        assert_eq!(
            lin.method, "pcg",
            "constant-k Newton must route to SPD PCG instead of restarted FGMRES"
        );
        assert!(lin.converged_true && lin.true_relative_residual < 1e-8);
        assert!(
            lin.iterations <= 300,
            "rung {rung} took {} PCG iters (expected <= 300)",
            lin.iterations
        );
        assert!(
            sol.report.energy.relative_closure() < 1e-8,
            "rung {rung} energy closure = {:e}",
            sol.report.energy.relative_closure()
        );
        let t_max = sol
            .temperature
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (325.0..=345.0).contains(&t_max),
            "rung {rung} physical T_max out of expected range: {t_max} K"
        );
        eprintln!(
            "RF-7 rung {rung} ({} tets, {} verts): method={}, iters={}, true_rel={:.3e}, T_max={t_max:.4} K",
            mesh.element_count(),
            mesh.vertex_count(),
            lin.method,
            lin.iterations,
            lin.true_relative_residual,
        );
    }
}

#[test]
fn rf7_rung1_nonlinear_temperature_dependent_k_converges_with_sa_amg_fgmres() {
    let audited = volumetricize_rf7();
    let labeled = audited.labeled().refine_uniform();
    let mesh = build_rf7_conduction_mesh(&labeled);
    let boundary = build_rf7_boundary(&mesh);
    let source = ScalarField::Uniform(0.0);

    // Strongly temperature-dependent k(T): 170 W/(m·K) at 273.15 K down to 120 W/(m·K) at 373.15 K.
    let curve = ConductivityTable::declared_curve(vec![(273.15, 170.0), (373.15, 120.0)])
        .expect("nonlinear curve");
    let material = ConductivityModel::isotropic(curve);
    assert!(material.is_temperature_dependent());

    let problem = ConductionProblem {
        mesh: &mesh,
        boundary: &boundary,
        material: &material,
        element_materials: None,
        source: &source,
    };
    let sol = with_cx(|cx| solve(cx, problem, rf7_cli_config()))
        .expect("nonlinear temperature-dependent RF-7 rung 1 must solve");
    assert!(
        sol.report.iterations >= 2 && sol.report.iterations <= 6,
        "quadratic Newton convergence expected, got {} iterations",
        sol.report.iterations
    );
    for lin in &sol.report.linear {
        assert_eq!(lin.method, "fgmres");
        assert!(lin.converged_true && lin.true_relative_residual < 1e-8);
        assert!(
            lin.iterations <= 180,
            "SA-AMG-preconditioned FGMRES must not stagnate (took {} iters)",
            lin.iterations
        );
    }
    assert!(sol.report.energy.relative_closure() < 1e-8);
    eprintln!(
        "RF-7 rung 1 nonlinear k(T): outer={}, linear_iters={:?}, closure={:.3e}",
        sol.report.iterations,
        sol.report
            .linear
            .iter()
            .map(|l| (l.method, l.iterations, l.true_relative_residual))
            .collect::<Vec<_>>(),
        sol.report.energy.relative_closure(),
    );
}

#[test]
fn rf7_rung0_respects_strict_linear_iteration_cap() {
    let audited = volumetricize_rf7();
    let mesh = build_rf7_conduction_mesh(audited.labeled());
    let boundary = build_rf7_boundary(&mesh);
    let (fallback, assigned) = sampled_constant_alsi12_materials(&mesh);
    let source = ScalarField::Uniform(0.0);
    let mut cfg = rf7_cli_config();
    cfg.linear.max_iterations = 1;
    let problem = ConductionProblem {
        mesh: &mesh,
        boundary: &boundary,
        material: &fallback,
        element_materials: Some(&assigned),
        source: &source,
    };
    let err = with_cx(|cx| solve(cx, problem, cfg)).expect_err("1-iter cap must refuse");
    assert!(
        matches!(
            err,
            ConductionError::LinearSolveFailed {
                krylov_iterations: 1,
                ..
            }
        ),
        "expected LinearSolveFailed with krylov_iterations=1, got {err:?}"
    );
}

#[test]
#[ignore = "full 74k-tet RF-7 rung 2 proof (~35s in debug, <1s in release); run with --include-ignored"]
fn rf7_rung2_full_scale_solves_to_1e8_without_stalling() {
    let audited = volumetricize_rf7();
    let labeled = audited.labeled().refine_uniform().refine_uniform();
    let mesh = build_rf7_conduction_mesh(&labeled);
    let boundary = build_rf7_boundary(&mesh);
    let (fallback, assigned) = sampled_constant_alsi12_materials(&mesh);
    let source = ScalarField::Uniform(0.0);
    assert!(
        mesh.element_count() >= 70_000 && mesh.vertex_count() >= 15_000,
        "expected full rung 2 mesh, got {} tets / {} verts",
        mesh.element_count(),
        mesh.vertex_count()
    );

    let t0 = std::time::Instant::now();
    let problem = ConductionProblem {
        mesh: &mesh,
        boundary: &boundary,
        material: &fallback,
        element_materials: Some(&assigned),
        source: &source,
    };
    let sol = with_cx(|cx| solve(cx, problem, rf7_cli_config()))
        .expect("RF-7 rung 2 must solve to 1e-8 without stalling");
    let elapsed = t0.elapsed().as_secs_f64();

    assert_eq!(sol.report.iterations, 1);
    let lin = &sol.report.linear[0];
    assert_eq!(lin.method, "pcg");
    assert!(lin.converged_true && lin.true_relative_residual < 1e-8);
    assert!(
        lin.iterations <= 200,
        "RF-7 rung 2 with SA-AMG PCG took {} iters (expected <= 200)",
        lin.iterations
    );
    assert!(sol.report.energy.relative_closure() < 1e-8);
    let t_max = sol
        .temperature
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        (325.0..=345.0).contains(&t_max),
        "rung 2 T_max out of range: {t_max} K"
    );
    eprintln!(
        "RF-7 rung 2 ({} tets, {} verts): method={}, iters={}, true_rel={:.3e}, closure={:.3e}, T_max={t_max:.4} K ({elapsed:.2}s)",
        mesh.element_count(),
        mesh.vertex_count(),
        lin.method,
        lin.iterations,
        lin.true_relative_residual,
        sol.report.energy.relative_closure(),
    );
}
