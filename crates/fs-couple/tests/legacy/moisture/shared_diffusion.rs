//! Regression suite verifying that `MoistureSlab` lowered onto the shared
//! `fs-thermal::diffusion::ScalarDiffusionOperator` finite-cell path reproduces
//! the legacy moisture solver across Dirichlet, finite surface-exchange (Robin),
//! nonlinear implicit Harmonic `D(M)`, and degenerate Kirchhoff `D(0) = 0` wetting.

use super::*;
use fs_thermal::diffusion::{BoxFace, DiffusionCarrier};

#[test]
fn shared_diffusion_matches_legacy_slab_for_dirichlet_and_sealed_boundaries() {
    with_cx(|cx| {
        let initial = slab(card([1.5e-8; 2], 0.3), 0.1, vec![0.06; 16], cx);
        let faces = [
            MoistureFace::PrescribedDryBasis(0.22),
            MoistureFace::Sealed,
        ];
        let cfg = config();
        let dt = 3600.0;

        let op = initial.to_diffusion_operator(&faces, cx).unwrap();
        assert_eq!(op.carrier, DiffusionCarrier::Moisture);

        let (legacy_next, legacy_report) = initial.advance(dt, &faces, cfg, cx).unwrap();
        let (shared_next, shared_sol) =
            initial.advance_shared_diffusion(dt, &faces, cfg, cx).unwrap();

        assert_eq!(legacy_next.moisture().len(), shared_next.moisture().len());
        let mut max_diff = 0.0_f64;
        for (&a, &b) in legacy_next.moisture().iter().zip(shared_next.moisture()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff < 1e-12,
            "shared finite-cell moisture diverged from legacy slab by {max_diff:e}"
        );

        // Sign convention check: legacy `boundary_water_kg` is INWARD (+entering);
        // canonical `face_outward` is OUTWARD (+leaving) in kg/s.
        let shared_in_left = -dt * shared_sol.balance.face_outward[BoxFace::XMin.index()];
        let shared_in_right = -dt * shared_sol.balance.face_outward[BoxFace::XMax.index()];
        assert!((shared_in_left - legacy_report.boundary_water_kg[0]).abs() < 1e-12);
        assert!(shared_in_right.abs() < 1e-15);
        assert!(shared_sol.balance.relative_residual < 1e-12);
    });
}

#[test]
fn shared_diffusion_matches_legacy_slab_for_finite_surface_exchange_robin_and_sdirk2() {
    with_cx(|cx| {
        let initial = slab(card([2.0e-8; 2], 0.3), 0.1, vec![0.05; 12], cx);
        let law = surface::law([1.5e-6; 2]);
        let faces = [
            MoistureFace::SourceSorption {
                law: law.clone(),
                relative_humidity: 0.8,
            },
            MoistureFace::SourceSorption {
                law,
                relative_humidity: 0.4,
            },
        ];
        let cfg = config();
        let dt = 1800.0;

        let (legacy_next, legacy_report) = initial.advance(dt, &faces, cfg, cx).unwrap();
        let (shared_next, shared_sol) =
            initial.advance_shared_diffusion(dt, &faces, cfg, cx).unwrap();

        for (&a, &b) in legacy_next.moisture().iter().zip(shared_next.moisture()) {
            assert!((a - b).abs() < 1e-12, "Robin moisture mismatch: {a} vs {b}");
        }
        let shared_in_left = -dt * shared_sol.balance.face_outward[BoxFace::XMin.index()];
        let shared_in_right = -dt * shared_sol.balance.face_outward[BoxFace::XMax.index()];
        assert!((shared_in_left - legacy_report.boundary_water_kg[0]).abs() < 1e-12);
        assert!((shared_in_right - legacy_report.boundary_water_kg[1]).abs() < 1e-12);
        assert!(shared_sol.balance.relative_residual < 1e-12);

        // SDIRK2 on the shared path also conserves mass to machine precision.
        let (sdirk_next, sdirk_sol) = initial.advance_shared_sdirk2(dt, &faces, cfg, cx).unwrap();
        assert!(sdirk_sol.balance.relative_residual < 1e-12);
        assert!((sdirk_next.water_mass_kg() - initial.water_mass_kg() - sdirk_sol.balance.stored_change).abs() < 1e-12);
    });
}

#[test]
fn shared_diffusion_matches_legacy_nonlinear_implicit_harmonic_and_kirchhoff_wetting() {
    with_cx(|cx| {
        let nl = MoistureNonlinearConfig {
            relative_tolerance: 1e-12,
            maximum_iterations: 128,
            relaxation: 1.0,
        };
        let cfg = config();
        let dt = 2400.0;

        // 1. Moisture-dependent implicit Harmonic diffusivity D(M): 1e-8 -> 4e-8
        let initial_harm = slab(card([1.0e-8, 4.0e-8], 0.3), 0.1, vec![0.04; 10], cx)
            .with_implicit_diffusivity(nl)
            .unwrap();
        let faces = [
            MoistureFace::PrescribedDryBasis(0.24),
            MoistureFace::PrescribedDryBasis(0.12),
        ];
        let (leg_h, leg_h_rep) = initial_harm.advance(dt, &faces, cfg, cx).unwrap();
        let (sh_h, sh_h_sol) = initial_harm
            .advance_shared_diffusion(dt, &faces, cfg, cx)
            .unwrap();
        for (&a, &b) in leg_h.moisture().iter().zip(sh_h.moisture()) {
            assert!(
                (a - b).abs() < 1e-10,
                "implicit harmonic mismatch: legacy {a} vs shared {b}"
            );
        }
        let sh_in_0 = -dt * sh_h_sol.balance.face_outward[BoxFace::XMin.index()];
        assert!((sh_in_0 - leg_h_rep.boundary_water_kg[0]).abs() < 1e-10);
        assert!(sh_h_sol.balance.relative_residual < 1e-11);

        // 2. Degenerate dry wetting D(0) = 0 -> D(0.3) = 3e-8 via Kirchhoff path integral!
        let geom = MoistureSlabGeometry {
            length_m: 0.1,
            cross_section_m2: 1.0,
            maximum_moisture: 0.3,
            maximum_cells: 64,
        };
        let initial_kirch = MoistureSlab::new_kirchhoff(
            card([0.0, 3.0e-8], 0.3),
            point(0.1),
            "moisture_diffusivity",
            MaterialPropertySelection::SingleClaimOnly,
            geom,
            vec![0.0; 10],
            nl,
            cx,
        )
        .unwrap();
        let wet_faces = [
            MoistureFace::PrescribedDryBasis(0.24),
            MoistureFace::Sealed,
        ];
        let (leg_k, leg_k_rep) = initial_kirch.advance(dt, &wet_faces, cfg, cx).unwrap();
        let (sh_k, sh_k_sol) = initial_kirch
            .advance_shared_diffusion(dt, &wet_faces, cfg, cx)
            .unwrap();
        for (&a, &b) in leg_k.moisture().iter().zip(sh_k.moisture()) {
            assert!(
                (a - b).abs() < 1e-10,
                "Kirchhoff degenerate-dry wetting mismatch: legacy {a} vs shared {b}"
            );
        }
        assert!(sh_k.moisture()[0] > 0.0, "Kirchhoff front must wet cell 0 from D(0)=0");
        let sh_k_in = -dt * sh_k_sol.balance.face_outward[BoxFace::XMin.index()];
        assert!((sh_k_in - leg_k_rep.boundary_water_kg[0]).abs() < 1e-10);
        assert!(sh_k_sol.balance.relative_residual < 1e-11);
    });
}
