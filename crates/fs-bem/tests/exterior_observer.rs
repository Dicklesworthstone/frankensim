//! Unified exterior-observer service tests:
//! - Pulsating and oscillating sphere against exact closed-form impedance and
//!   exterior receiver pressure (analytic AND 3D closed-body BEM);
//! - Reciprocity and strict passivity including compact low-ka bending/quadrupole
//!   modes (variational Gram-positive Galerkin handling, never artificial damping);
//! - Content-addressed cache bitwise-exact hit replay and corruption recovery;
//! - Passivity-preserving pole order reduction with explicit error term and
//!   recorded step-cost reduction on a baffled multi-mode membrane.

use core::f64::consts::TAU;

use fs_bem::exterior_observer::{
    AnalyticSphereMode, ExteriorBackendChoice, ExteriorBackendPreference, ExteriorCacheStatus,
    ExteriorLoadRealization, ExteriorObserverError, ExteriorObserverOptions,
    ExteriorObserverService, ExteriorSurfaceSpec, InMemoryExteriorCache, ListenerPoint,
    ListenerSet, analytic_oscillating_sphere_impedance, analytic_oscillating_sphere_transfer,
    analytic_pulsating_sphere_impedance, analytic_pulsating_sphere_transfer,
};
use fs_bem::helmholtz::Medium;
use fs_bem::helmholtz::rayleigh_modal::AreaSample;
use fs_bem::panel3d::SpherePanels;
use fs_bem::reciprocal_radiation;
use fs_math::c64::C64;
use fs_vfit::mimo::MimoModel;
use fs_vfit::model::PoleTerm;

fn log_omegas(f_min_hz: f64, f_max_hz: f64, count: usize) -> Vec<f64> {
    let ln_lo = (TAU * f_min_hz).ln();
    let ln_hi = (TAU * f_max_hz).ln();
    (0..count)
        .map(|i| {
            let frac = (i as f64) / ((count - 1) as f64);
            (ln_lo + frac * (ln_hi - ln_lo)).exp()
        })
        .collect()
}

#[test]
fn pulsating_and_oscillating_sphere_match_closed_form_on_analytic_and_3d_bem() {
    let radius_m = 0.10;
    let medium = Medium::air();
    let omegas = log_omegas(150.0, 1200.0, 18); // ka in ~[0.27, 2.2]
    let listeners = ListenerSet {
        points: vec![
            ListenerPoint {
                id: "axis-z-1m".into(),
                position_m: [0.0, 0.0, 1.0],
            },
            ListenerPoint {
                id: "equator-x-1m".into(),
                position_m: [1.0, 0.0, 0.0],
            },
        ],
    };

    // 1. Exact AnalyticSphere backend: monopole + z-dipole.
    let analytic_spec = ExteriorSurfaceSpec::AnalyticSphere {
        radius_m,
        modes: vec![
            AnalyticSphereMode::Monopole,
            AnalyticSphereMode::Dipole {
                axis: [0.0, 0.0, 1.0],
            },
        ],
    };
    let analytic_bundle = ExteriorObserverService::prepare(
        &analytic_spec,
        medium,
        &omegas,
        &listeners,
        ExteriorObserverOptions {
            backend: ExteriorBackendPreference::Auto,
            fit_order: 4,
            fit_iterations: 15,
            max_matrix_entries: 100_000,
        },
        None,
        || false,
    )
    .expect("analytic sphere bundle");

    assert_eq!(
        analytic_bundle.validity.backend,
        ExteriorBackendChoice::AnalyticSpherical
    );
    assert_eq!(analytic_bundle.validity.max_reciprocity_defect, 0.0);
    assert!(analytic_bundle.validity.min_sampled_resistance_eig > 0.0);
    assert!(
        analytic_bundle.validity.fit_max_relative_error < 1.0e-5,
        "exact rational sphere fit should be < 1e-5, got {}",
        analytic_bundle.validity.fit_max_relative_error
    );
    assert!(analytic_bundle.load.kyp.min_storage_eig >= 0.0);
    assert!(analytic_bundle.load.kyp.min_dissipation_rel_eig >= -1.0e-9);

    for (k, &w) in omegas.iter().enumerate() {
        let z = &analytic_bundle.sampled_impedances[k];
        let z0_ref = analytic_pulsating_sphere_impedance(radius_m, w, medium);
        let z1_ref = analytic_oscillating_sphere_impedance(radius_m, w, medium);
        assert!((z[0] - z0_ref).abs() < 1.0e-12 * z0_ref.abs());
        assert_eq!(z[1], C64::ZERO);
        assert_eq!(z[2], C64::ZERO);
        assert!((z[3] - z1_ref).abs() < 1.0e-12 * z1_ref.abs());

        // Check receiver transfers at on-axis and equatorial nodal microphones.
        let p_mono = analytic_bundle
            .receiver_pressures_at_freq(k, &[C64::ONE, C64::ZERO])
            .unwrap();
        let h0_ref = analytic_pulsating_sphere_transfer(radius_m, [0.0, 0.0, 1.0], w, medium);
        assert!((p_mono[0] - h0_ref).abs() < 1.0e-12 * h0_ref.abs());
        assert!((p_mono[1] - h0_ref).abs() < 1.0e-12 * h0_ref.abs());

        let p_dip = analytic_bundle
            .receiver_pressures_at_freq(k, &[C64::ZERO, C64::ONE])
            .unwrap();
        let h1_ref =
            analytic_oscillating_sphere_transfer(radius_m, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], w, medium);
        assert!((p_dip[0] - h1_ref).abs() < 1.0e-12 * h1_ref.abs());
        assert!(
            p_dip[1].abs() < 1.0e-14,
            "dipole nodal plane x-axis must have zero pressure, got {:?}",
            p_dip[1]
        );
    }

    // 2. Real 3D closed-body BEM on an 80-panel icosphere (subdivisions = 1):
    //    monopole v_n = 1 and z-dipole v_n = n_z compared directly against closed form!
    let sphere = SpherePanels::icosphere(radius_m, 1).expect("80-panel icosphere");
    let np = sphere.areas().len();
    let mode_mono = vec![1.0; np];
    let mode_dip: Vec<f64> = sphere.normals().iter().map(|n| n[2]).collect();
    let modes = [mode_mono, mode_dip];
    let bem_omegas = log_omegas(180.0, 650.0, 8); // ka in ~[0.33, 1.2], below slab Dirichlet bound

    let bem_spec = ExteriorSurfaceSpec::ClosedBody {
        surface: &sphere,
        mode_shapes: &modes,
        reciprocal_budget: Some(reciprocal_radiation::Budget {
            maximum_unknowns: 1024,
            maximum_cache_bytes: 32 * 1024 * 1024,
            maximum_work: 2_000_000_000,
            angular_refinement: 1,
        }),
    };
    let bem_bundle = ExteriorObserverService::prepare(
        &bem_spec,
        medium,
        &bem_omegas,
        &listeners,
        ExteriorObserverOptions {
            backend: ExteriorBackendPreference::Auto,
            fit_order: 4,
            fit_iterations: 12,
            max_matrix_entries: 100_000,
        },
        None,
        || false,
    )
    .expect("3D BEM sphere bundle");

    assert_eq!(
        bem_bundle.validity.backend,
        ExteriorBackendChoice::ClosedBodyReciprocalGalerkin
    );
    assert!(
        bem_bundle.validity.max_reciprocity_defect < 1.0e-11,
        "BEM reciprocity defect {}",
        bem_bundle.validity.max_reciprocity_defect
    );
    assert!(bem_bundle.validity.min_sampled_resistance_eig > 0.0);
    assert!(bem_bundle.load.kyp.min_storage_eig >= 0.0);
    assert!(bem_bundle.load.kyp.min_dissipation_rel_eig >= -1.0e-9);

    // Compare 80-panel BEM impedance & receiver pressure against closed-form sphere
    // (80-panel icosphere has area ratio ~0.95 of smooth sphere, so <15% tolerance).
    let mid_idx = bem_omegas.len() / 2;
    let w_mid = bem_omegas[mid_idx];
    let z_bem = &bem_bundle.sampled_impedances[mid_idx];
    let z0_exact = analytic_pulsating_sphere_impedance(radius_m, w_mid, medium);
    let z1_exact = analytic_oscillating_sphere_impedance(radius_m, w_mid, medium);
    let rel_z0 = (z_bem[0] - z0_exact).abs() / z0_exact.abs();
    let rel_z1 = (z_bem[3] - z1_exact).abs() / z1_exact.abs();
    let cross_rel = z_bem[1].abs() / z0_exact.abs();
    assert!(rel_z0 < 0.15, "80-panel BEM monopole error {rel_z0}");
    assert!(rel_z1 < 0.20, "80-panel BEM dipole error {rel_z1}");
    assert!(cross_rel < 1.0e-6, "monopole-dipole orthogonality defect {cross_rel}");
    assert!((z_bem[1] - z_bem[2]).abs() <= 1.0e-11 * z0_exact.abs());

    let p_bem_mono = bem_bundle
        .receiver_pressures_at_freq(mid_idx, &[C64::ONE, C64::ZERO])
        .unwrap();
    let h0_exact = analytic_pulsating_sphere_transfer(radius_m, [0.0, 0.0, 1.0], w_mid, medium);
    let rel_p0 = (p_bem_mono[0] - h0_exact).abs() / h0_exact.abs();
    assert!(rel_p0 < 0.15, "80-panel BEM monopole receiver pressure error {rel_p0}");

    let p_bem_dip = bem_bundle
        .receiver_pressures_at_freq(mid_idx, &[C64::ZERO, C64::ONE])
        .unwrap();
    let h1_exact =
        analytic_oscillating_sphere_transfer(radius_m, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], w_mid, medium);
    let rel_p1 = (p_bem_dip[0] - h1_exact).abs() / h1_exact.abs();
    assert!(rel_p1 < 0.20, "80-panel BEM dipole receiver pressure error {rel_p1}");
    assert!(p_bem_dip[1].abs() < 1.0e-6 * h1_exact.abs());
}

#[test]
fn compact_quadrupole_mode_is_passive_without_fabricated_damping_and_active_models_refuse() {
    let radius_m = 0.08;
    let medium = Medium::air();
    let sphere = SpherePanels::icosphere(radius_m, 1).expect("80-panel icosphere");
    // Compact zero-volume-flow quadrupole/bending mode v_n = n_x * n_y at very low ka ~ 0.07..0.29.
    // Collocation BEM can hit a negative-power floor here; variational P1/P0 Galerkin
    // keeps Gram-positive outgoing resistance without fabricating bulk damping.
    let mode_quad: Vec<f64> = sphere.normals().iter().map(|n| n[0] * n[1]).collect();
    let modes = [mode_quad];
    let omegas = log_omegas(50.0, 200.0, 8);
    let spec = ExteriorSurfaceSpec::ClosedBody {
        surface: &sphere,
        mode_shapes: &modes,
        reciprocal_budget: Some(reciprocal_radiation::Budget {
            maximum_unknowns: 1024,
            maximum_cache_bytes: 32 * 1024 * 1024,
            maximum_work: 2_000_000_000,
            angular_refinement: 1,
        }),
    };
    let bundle = ExteriorObserverService::prepare(
        &spec,
        medium,
        &omegas,
        &ListenerSet::default(),
        ExteriorObserverOptions {
            backend: ExteriorBackendPreference::ClosedBodyReciprocalGalerkin,
            fit_order: 2,
            fit_iterations: 12,
            max_matrix_entries: 100_000,
        },
        None,
        || false,
    )
    .expect("compact quadrupole mode must admit passively via reciprocal Galerkin");

    assert!(
        bundle.validity.min_sampled_resistance_eig >= 0.0,
        "compact mode sampled resistance must be nonnegative: {}",
        bundle.validity.min_sampled_resistance_eig
    );
    assert!(bundle.load.kyp.min_storage_eig >= 0.0);
    assert!(bundle.load.kyp.min_dissipation_rel_eig >= -1.0e-9);

    // Verify an explicitly active (negative real part) rational model is strictly REFUSED.
    let active_model = MimoModel {
        ports: 1,
        poles: vec![PoleTerm::Real {
            pole: -100.0,
            residue: 0.0,
        }],
        residues: vec![vec![C64::from_re(-500.0)]],
        d: vec![1.0], // Z(0) = 1 - 500/100 = -4 < 0 (active!)
        e: vec![0.0],
        reciprocal: true,
    };
    assert!(matches!(
        ExteriorLoadRealization::from_passive_model(active_model, (10.0, 1000.0)),
        Err(ExteriorObserverError::NonPassiveLoad { .. })
    ));
}

#[test]
fn content_addressed_cache_reproduces_bitwise_and_recovers_from_corruption() {
    let radius_m = 0.12;
    let medium = Medium::air();
    let sphere = SpherePanels::icosphere(radius_m, 1).unwrap();
    let mode0 = vec![1.0; sphere.areas().len()];
    let modes = [mode0];
    let omegas = log_omegas(150.0, 600.0, 8);
    let listeners = ListenerSet {
        points: vec![ListenerPoint {
            id: "cello-front-1.5m".into(),
            position_m: [0.0, 0.0, 1.5],
        }],
    };
    let spec = ExteriorSurfaceSpec::ClosedBody {
        surface: &sphere,
        mode_shapes: &modes,
        reciprocal_budget: Some(reciprocal_radiation::Budget {
            maximum_unknowns: 1024,
            maximum_cache_bytes: 32 * 1024 * 1024,
            maximum_work: 2_000_000_000,
            angular_refinement: 1,
        }),
    };
    let opts = ExteriorObserverOptions {
        backend: ExteriorBackendPreference::Auto,
        fit_order: 3,
        fit_iterations: 12,
        max_matrix_entries: 100_000,
    };
    let cache = InMemoryExteriorCache::new();

    // 1. Cold miss computes and caches the bundle.
    let cold = ExteriorObserverService::prepare_cached(
        &spec,
        medium,
        &omegas,
        &listeners,
        opts,
        &cache,
        || false,
    )
    .unwrap();
    assert_eq!(cold.cache_status, ExteriorCacheStatus::MissComputed);
    assert_eq!(cache.miss_count(), 1);
    assert_eq!(cache.hit_count(), 0);
    assert_eq!(cache.len(), 1);

    // 2. Warm hit reproduces EVERY bit identically without re-running BEM.
    let warm = ExteriorObserverService::prepare_cached(
        &spec,
        medium,
        &omegas,
        &listeners,
        opts,
        &cache,
        || false,
    )
    .unwrap();
    assert_eq!(warm.cache_status, ExteriorCacheStatus::Hit);
    assert_eq!(cache.hit_count(), 1);
    assert_eq!(cold.to_sealed_bytes(), warm.to_sealed_bytes());
    assert_eq!(cold.sampled_impedances, warm.sampled_impedances);
    assert_eq!(cold.receiver_transfers, warm.receiver_transfers);
    assert_eq!(cold.load, warm.load);

    // 3. Corrupting the stored bytes triggers verified recovery and recovers exact bits.
    let mut corrupted = cold.to_sealed_bytes();
    let mid_byte = corrupted.len() / 2;
    corrupted[mid_byte] ^= 0x5A;
    cache.put_raw_for_test(cold.cache_key_digest, corrupted);
    let recovered = ExteriorObserverService::prepare_cached(
        &spec,
        medium,
        &omegas,
        &listeners,
        opts,
        &cache,
        || false,
    )
    .unwrap();
    assert_eq!(
        recovered.cache_status,
        ExteriorCacheStatus::CorruptRecomputed
    );
    assert_eq!(cache.corrupt_recompute_count(), 1);
    assert_eq!(cold.to_sealed_bytes(), recovered.to_sealed_bytes());

    // 4. Changing medium sound speed invalidates key and produces a distinct cache entry.
    let warm_air = Medium {
        density: medium.density,
        sound_speed: medium.sound_speed + 5.0,
    };
    let shifted = ExteriorObserverService::prepare_cached(
        &spec,
        warm_air,
        &omegas,
        &listeners,
        opts,
        &cache,
        || false,
    )
    .unwrap();
    assert_eq!(shifted.cache_status, ExteriorCacheStatus::MissComputed);
    assert_ne!(shifted.cache_key_digest, cold.cache_key_digest);
    assert_eq!(cache.len(), 2);
}

#[test]
fn baffled_membrane_order_reduction_preserves_passivity_with_error_and_cost_speedup() {
    // Timpani-like baffled circular membrane (radius 0.30 m, 9x9 grid clipped to circle,
    // >= 7.3 cells/wavelength at 700 Hz) with 2 orthogonal modes: breathing (0,1) and dipole (1,1).
    let radius_m = 0.30;
    let n_grid = 9;
    let step = (2.0 * radius_m) / (n_grid as f64);
    let cell_area = step * step;
    let mut samples = Vec::new();
    for iy in 0..n_grid {
        let y = -radius_m + (iy as f64 + 0.5) * step;
        for ix in 0..n_grid {
            let x = -radius_m + (ix as f64 + 0.5) * step;
            let r = (x * x + y * y).sqrt();
            if r < radius_m {
                let m0 = (1.0 - (r / radius_m).powi(2)).max(0.0);
                let m1 = (x / radius_m) * m0;
                samples.push(AreaSample {
                    position_m: [x, y],
                    area_m2: cell_area,
                    mode_shape: vec![m0, m1],
                });
            }
        }
    }
    let medium = Medium::air();
    let omegas = log_omegas(80.0, 700.0, 22);
    let listeners = ListenerSet {
        points: vec![ListenerPoint {
            id: "timpani-overhead-1.5m".into(),
            position_m: [0.0, 0.0, 1.5],
        }],
    };
    let spec = ExteriorSurfaceSpec::PlanarBaffled { samples: &samples };
    let bundle = ExteriorObserverService::prepare(
        &spec,
        medium,
        &omegas,
        &listeners,
        ExteriorObserverOptions {
            backend: ExteriorBackendPreference::Auto,
            fit_order: 8,
            fit_iterations: 15,
            max_matrix_entries: 200_000,
        },
        None,
        || false,
    )
    .expect("baffled timpani membrane bundle");

    assert_eq!(
        bundle.validity.backend,
        ExteriorBackendChoice::PlanarBaffledRayleigh
    );
    assert!(bundle.validity.max_reciprocity_defect < 1.0e-11);
    assert!(bundle.validity.min_sampled_resistance_eig > 0.0);
    assert!(bundle.load.kyp.min_storage_eig >= 0.0);
    assert!(
        bundle.validity.fit_max_relative_error < 0.02,
        "baffled membrane passive fit must be accurate (no passivity-repair blowup), got {}",
        bundle.validity.fit_max_relative_error
    );

    let full_order = bundle.load.pole_order();
    assert!(full_order >= 4);

    // Reduce pole order to 2 (strictly smaller state count, >= 4x estimated dense step speedup)
    // while strictly certifying passivity and reporting exact impedance discrepancy!
    let (red2, rep2) = bundle.reduce_load_order(2).expect("order-2 reduction");
    assert!(rep2.passive);
    assert!(rep2.reduced_order <= 2);
    assert!(rep2.state_count_after < rep2.state_count_before);
    assert!(rep2.estimated_step_cost_speedup >= 4.0);
    assert!(red2.kyp.min_storage_eig >= 0.0);
    assert!(red2.kyp.min_dissipation_rel_eig >= -1.0e-9);
    assert!(
        rep2.max_relative_impedance_error < 0.08,
        "order-2 baffled membrane error too high: {}",
        rep2.max_relative_impedance_error
    );

    // Tolerance-driven reduction picks the smallest passive order meeting <= 1% impedance error.
    let (red_tol, rep_tol) = bundle
        .reduce_load_to_tolerance(0.01)
        .expect("tolerance-driven reduction <= 1%");
    assert!(rep_tol.passive);
    assert!(rep_tol.max_relative_impedance_error <= 0.01);
    assert!(red_tol.kyp.min_storage_eig >= 0.0);
    assert!(red_tol.kyp.min_dissipation_rel_eig >= -1.0e-9);

    // Overhead microphone sees symmetric breathing mode strongly and cancels anti-symmetric dipole mode.
    let p_m0 = bundle
        .receiver_pressures_at_freq(10, &[C64::ONE, C64::ZERO])
        .unwrap();
    let p_m1 = bundle
        .receiver_pressures_at_freq(10, &[C64::ZERO, C64::ONE])
        .unwrap();
    assert!(p_m0[0].abs() > 1.0e-2);
    assert!(p_m1[0].abs() < 1.0e-12 * p_m0[0].abs());

    eprintln!(
        "timpani baffled membrane: full order={} ({} states, fit_err={:.3e}) -> tol(1%) order={} ({} states, speedup={:.1}x, err={:.3e}) -> order={} ({} states, speedup={:.1}x, err={:.3e})",
        full_order,
        bundle.load.state_dim(),
        bundle.validity.fit_max_relative_error,
        rep_tol.reduced_order,
        rep_tol.state_count_after,
        rep_tol.estimated_step_cost_speedup,
        rep_tol.max_relative_impedance_error,
        rep2.reduced_order,
        rep2.state_count_after,
        rep2.estimated_step_cost_speedup,
        rep2.max_relative_impedance_error,
    );
}
