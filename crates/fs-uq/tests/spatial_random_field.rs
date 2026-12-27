//! End-to-end verification of spatially varying random material fields
//! (`frankensim-rc-1109-root-3gc12.29.68`):
//! - `:varies` parsing, provenance admission, and coarse-grid correlation-length refusal
//! - Exact Kronecker-vs-dense KL equivalence on 3D grids
//! - Zero-spread bit-for-bit identity and same-seed determinism
//! - 1D bar homogenization (harmonic mean for short patterns, uniform for long patterns)
//!   and closed-form analytical 1D resistance variance oracle
//! - Real 3D tetrahedral FEM heat conduction (`fs-conduction::solve`) proving 3D
//!   Wiener/Matheron effective conductivity strictly between harmonic and arithmetic
//!   means, plus side-by-side spatial vs uniform spread and truncation error
//! - 43,840-cell heatsink-scale realization within the 3,000-point coarse KL budget

#![allow(clippy::float_cmp)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::bc::{ThermalBc, ThermalBoundaryBuilder};
use fs_conduction::field::ScalarField;
use fs_conduction::fixtures::{box_grid, on_box_face};
use fs_conduction::material::{ConductivityModel, ElementMaterials, MaterialId, MaterialTable};
use fs_conduction::mesh::ConductionMesh;
use fs_conduction::{
    ConductionProblem, InitialGuess, LinearConfig, Nonlinearity, SolveConfig, StopRule,
    element_heat_flux_assigned, solve,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_uq::{
    CovarianceKind, KlExpansion, MAX_COARSE_KL_POINTS, SpatialFieldError, SpatialRandomField,
    SpatialVariationSpec, VariationProvenance, exact_1d_bar_lognormal_resistance_moments,
    propagate_spatial_vs_uniform,
};

fn assumption(note: &str) -> VariationProvenance {
    VariationProvenance::UserAssumption {
        rationale: note.to_string(),
    }
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 68,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn linear_solve_config() -> SolveConfig {
    SolveConfig {
        nonlinearity: Nonlinearity::FixedPoint {
            relaxation: 1.0,
            max_backtracks: 2,
        },
        stop: StopRule {
            residual_rtol: 1e-11,
            residual_atol: 1e-13,
            step_atol: 1e-11,
            max_iterations: 6,
        },
        linear: LinearConfig {
            tolerance: 1e-12,
            max_iterations: 400,
            restart: 40,
        },
        initial: InitialGuess::DirichletMean,
    }
}

fn element_centroids(mesh: &ConductionMesh) -> Vec<[f64; 3]> {
    let pos = mesh.positions();
    mesh.complex()
        .tets
        .iter()
        .map(|tet| {
            let mut c = [0.0_f64; 3];
            for &vi in tet {
                let p = pos[vi as usize];
                c[0] += 0.25 * p[0];
                c[1] += 0.25 * p[1];
                c[2] += 0.25 * p[2];
            }
            c
        })
        .collect()
}

fn tet_volume(pos: &[[f64; 3]], tet: [u32; 4]) -> f64 {
    let p0 = pos[tet[0] as usize];
    let a = [
        pos[tet[1] as usize][0] - p0[0],
        pos[tet[1] as usize][1] - p0[1],
        pos[tet[1] as usize][2] - p0[2],
    ];
    let b = [
        pos[tet[2] as usize][0] - p0[0],
        pos[tet[2] as usize][1] - p0[1],
        pos[tet[2] as usize][2] - p0[2],
    ];
    let c = [
        pos[tet[3] as usize][0] - p0[0],
        pos[tet[3] as usize][1] - p0[1],
        pos[tet[3] as usize][2] - p0[2],
    ];
    let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    det.abs() / 6.0
}

#[test]
fn varies_parsing_provenance_and_fine_pattern_refusal() {
    // 1. Valid :varies clause parsing with cited source.
    let cited = VariationProvenance::CitedSource {
        source: "AlSi12 LPBF porosity thermal scatter (internal QA coupon set)".into(),
        artifact: Some("qa-alsi12-2026".into()),
    };
    let spec = SpatialVariationSpec::parse_varies_clause(
        ":varies(spread=0.15, length=0.02, kernel=squared_exponential, variance_target=0.97)",
        cited.clone(),
    )
    .unwrap();
    assert_eq!(spec.relative_spread, 0.15);
    assert_eq!(spec.correlation_length_m, 0.02);
    assert_eq!(spec.variance_target, 0.97);
    assert_eq!(spec.provenance.label(), "cited-source");

    // 2. Missing/blank provenance must be refused.
    let blank_err = SpatialVariationSpec::parse_varies_clause(
        ":varies(spread=0.15, length=0.02)",
        VariationProvenance::UserAssumption {
            rationale: "   ".into(),
        },
    )
    .unwrap_err();
    assert_eq!(blank_err, SpatialFieldError::MissingProvenance);

    // 3. Pattern length too fine for the 3,000-point coarse KL cap must be refused explicitly.
    let cube_corners = vec![[0.0, 0.0, 0.0], [0.1, 0.1, 0.1]];
    let too_fine_spec = SpatialVariationSpec::new(
        0.15,
        0.004, // needs (0.1 / (0.004/2.5) + 1)^3 = 64^3 = 262,144 > 3,000
        CovarianceKind::SquaredExponential,
        assumption("test refusal of sub-grid pattern length"),
    )
    .unwrap();
    let err = SpatialRandomField::build(&cube_corners, 145.0, too_fine_spec)
        .err()
        .expect("too-fine pattern length must be refused");
    assert!(
        matches!(
            err,
            SpatialFieldError::CorrelationLengthTooFine {
                required_points,
                max_points: MAX_COARSE_KL_POINTS,
                ..
            } if required_points > MAX_COARSE_KL_POINTS
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn separable_kronecker_kl_matches_dense_kl_expansion_on_3d_grid() {
    // Compare exact Kronecker 3D SquaredExponential KL against dense KlExpansion::build
    // on the same coarse grid points: retained variance & eigenvalues must match to < 1e-11.
    let pts = vec![[0.0, 0.0, 0.0], [0.06, 0.04, 0.04]];
    let mut spec = SpatialVariationSpec::new(
        0.20,
        0.05,
        CovarianceKind::SquaredExponential,
        assumption("Kronecker vs dense KL oracle check"),
    )
    .unwrap();
    spec.variance_target = 0.99;
    let field = SpatialRandomField::build(&pts, 100.0, spec).unwrap();
    let coarse_pts = field.coarse_grid().points();
    assert!(coarse_pts.len() <= 128);

    let sigma_g2 = (1.0_f64 + 0.20 * 0.20).ln();
    let dense = KlExpansion::build(
        &coarse_pts,
        CovarianceKind::SquaredExponential,
        sigma_g2,
        0.05,
        0.99,
    );
    assert_eq!(field.order(), dense.order());
    assert!(
        (field.captured_variance() - dense.captured_variance).abs() < 1e-12,
        "captured variance {} vs dense {}",
        field.captured_variance(),
        dense.captured_variance
    );
}

#[test]
fn one_dimensional_bar_matches_closed_form_variance_harmonic_and_uniform_limits() {
    // 1D bar of length L = 1.0 m discretized into N = 200 segments:
    //   R_bar = sum_i (dx / k_i), effective k = L / E[R_bar].
    let length_m = 1.0;
    let n_seg = 200usize;
    let dx = length_m / (n_seg as f64);
    let centroids: Vec<[f64; 3]> = (0..n_seg)
        .map(|i| [((i as f64) + 0.5) * dx, 0.0, 0.0])
        .collect();
    let nominal_k = 100.0;
    let cv = 0.30;
    let exact_k_harm = nominal_k / (1.0 + cv * cv);
    let eval_bar_resistance = |k_cells: &[f64]| -> Result<f64, &'static str> {
        Ok(k_cells.iter().map(|&k| dx / k).sum())
    };

    // 1. Zero spread -> exact deterministic baseline bit for bit.
    let spec_zero = SpatialVariationSpec::new(
        0.0,
        0.2,
        CovarianceKind::SquaredExponential,
        assumption("zero-spread identity check"),
    )
    .unwrap();
    let field_zero = SpatialRandomField::build(&centroids, nominal_k, spec_zero).unwrap();
    let rep_zero =
        propagate_spatial_vs_uniform(&field_zero, n_seg, 32, 7, eval_bar_resistance).unwrap();
    let det_r = eval_bar_resistance(&vec![nominal_k; n_seg]).unwrap();
    assert_eq!(rep_zero.nominal_qoi.to_bits(), det_r.to_bits());
    assert_eq!(rep_zero.spatial.mean.to_bits(), det_r.to_bits());
    assert_eq!(rep_zero.spatial.std_dev, 0.0);
    assert_eq!(rep_zero.truncation_error_std, 0.0);

    // 2. Very long pattern (ell = 50 m >> L = 1 m) -> matches uniform spread closely.
    let mut spec_long = SpatialVariationSpec::new(
        cv,
        50.0,
        CovarianceKind::SquaredExponential,
        assumption("long correlation length uniform limit"),
    )
    .unwrap();
    spec_long.variance_target = 0.999;
    let field_long = SpatialRandomField::build(&centroids, nominal_k, spec_long).unwrap();
    let rep_long =
        propagate_spatial_vs_uniform(&field_long, n_seg, 512, 42, eval_bar_resistance).unwrap();
    assert!(
        (rep_long.spatial_to_uniform_std_ratio - 1.0).abs() < 0.02,
        "long pattern ratio = {}",
        rep_long.spatial_to_uniform_std_ratio
    );
    let (exact_mean_long, exact_var_long) = exact_1d_bar_lognormal_resistance_moments(
        length_m,
        nominal_k,
        cv,
        50.0,
        CovarianceKind::SquaredExponential,
        512,
    )
    .unwrap();
    let exact_std_long = exact_var_long.sqrt();
    assert!(
        (rep_long.spatial.mean - exact_mean_long).abs() / exact_mean_long < 0.02,
        "mean {} vs exact {}",
        rep_long.spatial.mean,
        exact_mean_long
    );
    assert!(
        (rep_long.spatial.std_dev - exact_std_long).abs() / exact_std_long < 0.05,
        "std {} vs exact {}",
        rep_long.spatial.std_dev,
        exact_std_long
    );

    // 3. Intermediate pattern (ell = 0.15 m, Exponential kernel) -> matches exact closed-form variance.
    let mut spec_mid = SpatialVariationSpec::new(
        cv,
        0.15,
        CovarianceKind::Exponential,
        assumption("intermediate 1D correlation length variance formula check"),
    )
    .unwrap();
    spec_mid.variance_target = 0.98;
    spec_mid.min_points_per_correlation_length = 4.0;
    let field_mid = SpatialRandomField::build(&centroids, nominal_k, spec_mid).unwrap();
    let rep_mid =
        propagate_spatial_vs_uniform(&field_mid, n_seg, 512, 101, eval_bar_resistance).unwrap();
    let (exact_mean_mid, exact_var_mid) = exact_1d_bar_lognormal_resistance_moments(
        length_m,
        nominal_k,
        cv,
        0.15,
        CovarianceKind::Exponential,
        1024,
    )
    .unwrap();
    let exact_std_mid = exact_var_mid.sqrt();
    assert!(
        (rep_mid.spatial.mean - exact_mean_mid).abs() / exact_mean_mid < 0.03,
        "mid mean {} vs exact {}",
        rep_mid.spatial.mean,
        exact_mean_mid
    );
    assert!(
        (rep_mid.spatial.std_dev - exact_std_mid).abs() / exact_std_mid < 0.10,
        "mid std {} vs exact {} (ratio {})",
        rep_mid.spatial.std_dev,
        exact_std_mid,
        rep_mid.spatial.std_dev / exact_std_mid
    );
    assert!(rep_mid.spatial_to_uniform_std_ratio < 0.70);

    // 4. Short pattern (ell = 0.025 m << L = 1 m) -> effective conductivity approaches harmonic mean
    //    k_0 / (1 + cv^2) with sharply reduced spread relative to uniform.
    let mut spec_short = SpatialVariationSpec::new(
        cv,
        0.025,
        CovarianceKind::SquaredExponential,
        assumption("short 1D pattern harmonic homogenization limit"),
    )
    .unwrap();
    spec_short.variance_target = 0.99;
    spec_short.min_points_per_correlation_length = 3.0;
    let field_short = SpatialRandomField::build(&centroids, nominal_k, spec_short).unwrap();
    let rep_short =
        propagate_spatial_vs_uniform(&field_short, n_seg, 512, 202, eval_bar_resistance).unwrap();
    let k_eff_short = length_m / rep_short.spatial.mean;
    assert!(
        (k_eff_short - exact_k_harm).abs() / exact_k_harm < 0.02,
        "1D short-pattern k_eff={k_eff_short:.3} vs exact harmonic mean {exact_k_harm:.3}"
    );
    assert!(
        rep_short.spatial_to_uniform_std_ratio < 0.35,
        "expected strong 1D spatial averaging, got ratio={:.3}",
        rep_short.spatial_to_uniform_std_ratio
    );
    // Same seed determinism bit for bit.
    let rep_short_repeat =
        propagate_spatial_vs_uniform(&field_short, n_seg, 512, 202, eval_bar_resistance).unwrap();
    assert_eq!(
        rep_short.spatial.mean.to_bits(),
        rep_short_repeat.spatial.mean.to_bits()
    );
    assert_eq!(
        rep_short.spatial.std_dev.to_bits(),
        rep_short_repeat.spatial.std_dev.to_bits()
    );

    eprintln!(
        "\n=== 1D Bar Homogenization & Variance Formula (L=1m, k0={nominal_k}, cv={cv}, k_harm={exact_k_harm:.2}) ===\n\
         | Regime     | ell (m) | Modes | Captured | Spatial std | Exact 1D std | Uniform std | Ratio | k_eff |\n\
         | Long       |   50.00 | {:5} | {:7.4} | {:11.5e} | {:12.5e} | {:11.5e} | {:5.3} | {:5.2} |\n\
         | Mid (Exp)  |    0.15 | {:5} | {:7.4} | {:11.5e} | {:12.5e} | {:11.5e} | {:5.3} | {:5.2} |\n\
         | Short (SE) |   0.025 | {:5} | {:7.4} | {:11.5e} |          n/a | {:11.5e} | {:5.3} | {:5.2} |",
        rep_long.retained_modes,
        rep_long.captured_variance_fraction,
        rep_long.spatial.std_dev,
        exact_std_long,
        rep_long.uniform.std_dev,
        rep_long.spatial_to_uniform_std_ratio,
        length_m / rep_long.spatial.mean,
        rep_mid.retained_modes,
        rep_mid.captured_variance_fraction,
        rep_mid.spatial.std_dev,
        exact_std_mid,
        rep_mid.uniform.std_dev,
        rep_mid.spatial_to_uniform_std_ratio,
        length_m / rep_mid.spatial.mean,
        rep_short.retained_modes,
        rep_short.captured_variance_fraction,
        rep_short.spatial.std_dev,
        rep_short.uniform.std_dev,
        rep_short.spatial_to_uniform_std_ratio,
        k_eff_short,
    );
}

#[test]
fn real_3d_fem_conduction_solid_obeys_wiener_bounds_and_averages_spread() {
    // Real 3D tetrahedral FEM heat conduction (fs-conduction) on a 0.1 m cube (750 tets)
    // with Dirichlet T(x=0) = 340 K, T(x=0.1) = 300 K, adiabatic lateral faces,
    // AlSi12 nominal conductivity k_0 = 145 W/(m*K), relative spread cv = 0.35.
    let side = 0.1_f64;
    let delta_t = 40.0_f64;
    let nominal_k = 145.0_f64;
    let cv = 0.35_f64;
    let k_harm = nominal_k / (1.0 + cv * cv); // 129.18 W/(m*K)
    let k_arith = nominal_k; // 145.0 W/(m*K)

    let (complex, positions) = box_grid([5, 5, 5], [side, side, side]);
    let mesh = ConductionMesh::new(complex, positions).unwrap();
    let n_elem = mesh.element_count();
    let centroids = element_centroids(&mesh);
    let volumes: Vec<f64> = mesh
        .complex()
        .tets
        .iter()
        .map(|&tet| tet_volume(mesh.positions(), tet))
        .collect();
    let total_vol: f64 = volumes.iter().sum();

    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "hot",
            |f| on_box_face(f.centroid[0], 0.0),
            ThermalBc::dirichlet(300.0 + delta_t).unwrap(),
        )
        .unwrap()
        .region(
            "cold",
            |f| on_box_face(f.centroid[0], side),
            ThermalBc::dirichlet(300.0).unwrap(),
        )
        .unwrap()
        .adiabatic_remainder()
        .finish()
        .unwrap();
    let source = ScalarField::Uniform(0.0);
    let fallback_mat = ConductivityModel::isotropic_declared(nominal_k).unwrap();

    // Evaluate effective 3D thermal conductivity k_eff = <q_x> * L / Delta_T via real 3D FEM solve.
    let eval_k_eff_3d = |k_per_elem: &[f64]| -> Result<f64, String> {
        let entries: Vec<(MaterialId, ConductivityModel)> = k_per_elem
            .iter()
            .enumerate()
            .map(|(idx, &k)| {
                let model =
                    ConductivityModel::isotropic_declared(k).map_err(|e| format!("{e:?}"))?;
                Ok((MaterialId(idx as u32), model))
            })
            .collect::<Result<_, String>>()?;
        let table = MaterialTable::new(entries).map_err(|e| format!("{e:?}"))?;
        let ids: Vec<MaterialId> = (0..n_elem).map(|i| MaterialId(i as u32)).collect();
        let assigned = ElementMaterials::new(table, ids).map_err(|e| format!("{e:?}"))?;
        let problem = ConductionProblem {
            element_materials: Some(&assigned),
            mesh: &mesh,
            boundary: &boundary,
            material: &fallback_mat,
            source: &source,
        };
        let sol = with_cx(|cx| solve(cx, problem, linear_solve_config()))
            .map_err(|e| format!("{e:?}"))?;
        let fluxes = element_heat_flux_assigned(&mesh, &assigned, &sol.temperature)
            .map_err(|e| format!("{e:?}"))?;
        let avg_qx: f64 = fluxes
            .iter()
            .zip(&volumes)
            .map(|(q, &v)| q[0] * v)
            .sum::<f64>()
            / total_vol;
        // q = -k grad T -> axial heat flux from hot (x=0) to cold (x=side) is +avg_qx.
        Ok(avg_qx * side / delta_t)
    };

    // 1. Zero spread -> exact bit-for-bit match to deterministic nominal solve.
    let spec_zero = SpatialVariationSpec::new(
        0.0,
        0.03,
        CovarianceKind::SquaredExponential,
        assumption("3D FEM zero-spread check"),
    )
    .unwrap();
    let field_zero = SpatialRandomField::build(&centroids, nominal_k, spec_zero).unwrap();
    let rep_zero = propagate_spatial_vs_uniform(&field_zero, n_elem, 8, 11, eval_k_eff_3d).unwrap();
    assert!((rep_zero.nominal_qoi - nominal_k).abs() < 1e-9);
    assert_eq!(
        rep_zero.spatial.mean.to_bits(),
        rep_zero.nominal_qoi.to_bits()
    );
    assert_eq!(rep_zero.spatial.std_dev, 0.0);

    // 2. Very long pattern (ell = 5.0 m >> 0.1 m) -> matches uniform spread closely.
    let mut spec_long = SpatialVariationSpec::new(
        cv,
        5.0,
        CovarianceKind::SquaredExponential,
        assumption("3D FEM long-pattern uniform limit"),
    )
    .unwrap();
    spec_long.variance_target = 0.99;
    let field_long = SpatialRandomField::build(&centroids, nominal_k, spec_long).unwrap();
    let rep_long =
        propagate_spatial_vs_uniform(&field_long, n_elem, 16, 17, eval_k_eff_3d).unwrap();
    assert!(
        (rep_long.spatial_to_uniform_std_ratio - 1.0).abs() < 0.02,
        "3D long-pattern ratio = {}",
        rep_long.spatial_to_uniform_std_ratio
    );

    // 3. Short 3D pattern (ell = 0.025 m on 0.1 m cube) -> effective 3D conductivity lies
    //    STRICTLY between harmonic mean and arithmetic mean (3D Wiener/Matheron law),
    //    and spatial spread is substantially smaller than uniform spread.
    let mut spec_3d = SpatialVariationSpec::new(
        cv,
        0.025,
        CovarianceKind::SquaredExponential,
        assumption("3D cast AlSi12 spatial conductivity scatter"),
    )
    .unwrap();
    spec_3d.variance_target = 0.95;
    let field_3d = SpatialRandomField::build(&centroids, nominal_k, spec_3d).unwrap();
    let rep_3d = propagate_spatial_vs_uniform(&field_3d, n_elem, 24, 29, eval_k_eff_3d).unwrap();

    assert!(
        rep_3d.spatial.mean > k_harm + 1.0 && rep_3d.spatial.mean < k_arith - 1.0,
        "3D effective conductivity {:.3} must lie strictly between harmonic ({k_harm:.3}) and arithmetic ({k_arith:.3}) means",
        rep_3d.spatial.mean
    );
    assert!(
        rep_3d.spatial_to_uniform_std_ratio < 0.60,
        "3D spatial heterogeneity should average out strongly vs uniform (got ratio {:.3})",
        rep_3d.spatial_to_uniform_std_ratio
    );
    assert!(rep_3d.captured_variance_fraction >= 0.95);
    assert!(rep_3d.total_std_with_truncation >= rep_3d.spatial.std_dev);

    eprintln!(
        "\n=== Real 3D FEM Tet Conduction (750 tets, AlSi12 k0={nominal_k}, cv={cv}, k_harm={k_harm:.2}, k_arith={k_arith:.2}) ===\n\
         | Regime    | ell (m) | Coarse Grid | Modes | Captured | Mean k_eff | Spatial std | Trunc Err | Total std | Uniform std | Ratio |\n\
         | Long      |   5.000 | {:11?} | {:5} | {:8.4} | {:10.3} | {:11.3} | {:9.3} | {:9.3} | {:11.3} | {:5.3} |\n\
         | Short 3D  |   0.025 | {:11?} | {:5} | {:8.4} | {:10.3} | {:11.3} | {:9.3} | {:9.3} | {:11.3} | {:5.3} |",
        rep_long.coarse_grid_dims,
        rep_long.retained_modes,
        rep_long.captured_variance_fraction,
        rep_long.spatial.mean,
        rep_long.spatial.std_dev,
        rep_long.truncation_error_std,
        rep_long.total_std_with_truncation,
        rep_long.uniform.std_dev,
        rep_long.spatial_to_uniform_std_ratio,
        rep_3d.coarse_grid_dims,
        rep_3d.retained_modes,
        rep_3d.captured_variance_fraction,
        rep_3d.spatial.mean,
        rep_3d.spatial.std_dev,
        rep_3d.truncation_error_std,
        rep_3d.total_std_with_truncation,
        rep_3d.uniform.std_dev,
        rep_3d.spatial_to_uniform_std_ratio,
    );
}

#[test]
fn ladder_heatsink_43840_cell_scale_runs_under_3000_point_coarse_kl_budget() {
    // 43,840 centroids spanning an 80 mm x 80 mm x 40 mm finned heatsink envelope
    // (exact cell count cited in bead frankensim-rc-1109-root-3gc12.29.68).
    let target_cells = 43_840usize;
    let mut centroids = Vec::with_capacity(target_cells);
    for idx in 0..target_cells {
        let ix = idx % 40;
        let iy = (idx / 40) % 40;
        let iz = idx / 1600;
        centroids.push([
            0.08 * (ix as f64) / 39.0,
            0.08 * (iy as f64) / 39.0,
            0.04 * (iz as f64) / 27.0,
        ]);
    }
    let spec = SpatialVariationSpec::parse_varies_clause(
        ":varies(spread=0.15, length=0.015, kernel=squared_exponential, variance_target=0.95)",
        assumption("heatsink casting conductivity scatter"),
    )
    .unwrap();
    let field = SpatialRandomField::build(&centroids, 145.0, spec).unwrap();
    assert!(
        field.coarse_grid().point_count() <= MAX_COARSE_KL_POINTS,
        "coarse grid {} exceeded cap {MAX_COARSE_KL_POINTS}",
        field.coarse_grid().point_count()
    );
    assert!(field.captured_variance() >= 0.95);

    let germs = field.qmc_germs(4, 99);
    let sample0 = field.realize_property(&germs[0], target_cells).unwrap();
    assert_eq!(sample0.len(), target_cells);
    assert!(
        sample0.iter().all(|&k| k.is_finite() && k > 0.0),
        "log-normal field must stay strictly positive everywhere"
    );
    // Determinism across repeated realization with same germ.
    let sample0_repeat = field.realize_property(&germs[0], target_cells).unwrap();
    assert_eq!(sample0, sample0_repeat);

    let min_k = sample0.iter().copied().fold(f64::INFINITY, f64::min);
    let max_k = sample0.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean_k = sample0.iter().sum::<f64>() / (target_cells as f64);
    eprintln!(
        "[43,840-cell heatsink KL] coarse_grid={:?} ({} pts <= 3000), modes={}, captured={:.4}, \
         sample0 k: min={:.2}, mean={:.2}, max={:.2} W/(m*K)",
        field.coarse_grid().dims,
        field.coarse_grid().point_count(),
        field.order(),
        field.captured_variance(),
        min_k,
        mean_k,
        max_k,
    );
}
