//! Offline F1704 wall-canopy hood CFD generator & non-F1704 free-plume
//! validation tests (`#[cfg(feature = "hood-lbm")]`, bead `frankensim-jm0o9.4.1`).

#![cfg(feature = "hood-lbm")]

use std::time::Instant;

use fs_exec::CancelGate;
use fs_lbm::hood_plume::HoodLbmError;
use fs_lbm::hood_plume::f1704::{
    F1704_CFD_BASIS, F1704_CFD_NON_BLIND_DISCLOSURE, F1704WallCanopyConfig,
    FREE_PLUME_VALIDATED_NU_T_M2_S, FreePlumeConfig, NonF1704CaptureCriterion,
    bisect_f1704_suction_3d, build_f1704_wall_canopy_domain, plume_eddy_viscosity_m2_s,
    run_f1704_wall_canopy_3d, run_free_plume_3d,
};

/// Step 2 (mandatory non-F1704 basis, C091): evaluate the unobstructed free
/// buoyant plume (no hood) against published 1977 experimental air-plume
/// measurements (*Journal of Fluid Mechanics*, 1977; *International Journal
/// of Heat and Mass Transfer*, 1977) across candidate `nu_t` values.
#[test]
fn free_plume_nu_t_validation_against_1977_measurements() {
    let gate = CancelGate::new();
    let candidates = [0.004, 0.006, 0.008, 0.012, 0.025];
    let mut best_nu_t = 0.025;
    let mut best_err = f64::INFINITY;
    let mut err_at_default = f64::NAN;
    let mut re_at_default = f64::NAN;
    let mut err_at_validated = f64::NAN;
    let mut re_at_validated = f64::NAN;

    for nu_t in candidates {
        let cfg = FreePlumeConfig::standard_heated_plate(nu_t);
        let t0 = Instant::now();
        let rep = match run_free_plume_3d(&cfg, &gate) {
            Ok(rep) => rep,
            Err(err) => {
                eprintln!(
                    "case=free-plume-1977 nu_t={nu_t:.4} UNCONVERGED err={err} wall_s={:.2}",
                    t0.elapsed().as_secs_f64()
                );
                continue;
            }
        };
        let wall_s = t0.elapsed().as_secs_f64();
        assert!(
            rep.energy_balance_relative_residual < 1.0e-5,
            "nu_t={nu_t}: energy balance residual {}",
            rep.energy_balance_relative_residual
        );
        assert!(
            rep.max_divergence_m3_s < 1.0e-5,
            "nu_t={nu_t}: max divergence {}",
            rep.max_divergence_m3_s
        );
        eprintln!(
            "case=free-plume-1977 nu_t={nu_t:.4} cells={} rms_rel_err={:.4} Re_eff={:.1} \
             w_max={:.3} couplings={} sweeps={} energy_res={:.2e} wall_s={wall_s:.2}",
            rep.cell_count,
            rep.combined_rms_rel_err,
            rep.effective_plume_reynolds,
            rep.max_upward_velocity_m_s,
            rep.couplings,
            rep.sweeps,
            rep.energy_balance_relative_residual
        );
        for s in &rep.samples {
            eprintln!(
                "  z={:.2}m cfd_w={:.3} meas_w={:.3} (err={:+.1}%) cfd_dT={:.2}K meas_dT={:.2}K (err={:+.1}%)",
                s.height_above_plate_m,
                s.cfd_velocity_m_s,
                s.measured_velocity_m_s,
                100.0 * s.velocity_rel_err,
                s.cfd_delta_t_k,
                s.measured_delta_t_k,
                100.0 * s.delta_t_rel_err
            );
        }
        if rep.combined_rms_rel_err < best_err {
            best_err = rep.combined_rms_rel_err;
            best_nu_t = nu_t;
        }
        if (nu_t - 0.025).abs() < 1.0e-9 {
            err_at_default = rep.combined_rms_rel_err;
            re_at_default = rep.effective_plume_reynolds;
        }
        if (nu_t - FREE_PLUME_VALIDATED_NU_T_M2_S).abs() < 1.0e-9 {
            err_at_validated = rep.combined_rms_rel_err;
            re_at_validated = rep.effective_plume_reynolds;
        }
    }
    eprintln!(
        "case=free-plume-1977-summary best_nu_t={best_nu_t:.4} best_err={best_err:.4} \
         validated_nu_t={FREE_PLUME_VALIDATED_NU_T_M2_S:.4} err_validated={err_at_validated:.4} \
         err_default_0.025={err_at_default:.4} Re_validated={re_at_validated:.1} Re_default={re_at_default:.1}"
    );
    assert!(
        err_at_validated < err_at_default,
        "free-plume validated nu_t ({FREE_PLUME_VALIDATED_NU_T_M2_S}) must beat old 0.025 default \
         against 1977 measurements: {err_at_validated:.4} vs {err_at_default:.4}"
    );
    assert!(
        re_at_validated > re_at_default,
        "free-plume validated nu_t must raise effective plume Re above the overly diffusive 0.025 default"
    );
}

/// Step 3 & Step 4: verify wall-canopy rig geometry (back wall, 6 in setback,
/// heated surface, graded grid finer at front lip, side panels reduce spill),
/// deterministic replay, and fail-closed refusal of F1704/holdout criteria.
#[test]
fn f1704_wall_canopy_geometry_graded_lip_side_panels_and_criterion_guard() {
    // 1. Criterion guard refuses any F1704/holdout provenance.
    for bad in [
        "F1704 schlieren threshold",
        "holdout calibration",
        "TR-106493-V17 table",
        "e89759e0 diagnostic",
        "graded capture level",
        "   ",
    ] {
        assert!(
            matches!(
                NonF1704CaptureCriterion::new(0.95, bad),
                Err(HoodLbmError::InvalidInput { .. })
            ),
            "must refuse holdout-tainted criterion provenance {bad:?}"
        );
    }
    let valid_crit = NonF1704CaptureCriterion::new(
        0.84,
        "fs-airflow phi=1 model-definition 84% plume-heat capture reference",
    )
    .expect("valid criterion");
    assert_eq!(valid_crit.target_heat_capture_fraction(), 0.84);

    // 2. Graded lip mesh is strictly finer near the canopy front lip than in the outer room.
    let mut cfg =
        F1704WallCanopyConfig::f1704_electric_hot_top_22kw(FREE_PLUME_VALIDATED_NU_T_M2_S, 4.0);
    cfg.coarse_dx_m = 0.28;
    cfg.lip_fine_dx_m = 0.14;
    let built = build_f1704_wall_canopy_domain(&cfg).expect("build wall canopy");
    assert!(
        !built.domain.is_uniform(),
        "lip-refined grid must be graded"
    );
    assert!(
        built.min_front_lip_dy_m < built.max_room_dy_m * 0.85,
        "front-lip dy ({:.3} m) must be strictly finer than outer room dy ({:.3} m)",
        built.min_front_lip_dy_m,
        built.max_room_dy_m
    );
    assert!(built.duct_cells > 0);
    assert!(built.solid_voxels > 0);
    // Heated surface sits strictly at setback >= 6 in from back wall and strictly above cook surface.
    assert!(built.heated_surface_box_m[2] >= cfg.setback_m - 1.0e-9);
    assert!(built.heated_surface_box_m[4] >= cfg.cook_surface_m - built.max_room_dy_m);

    // 3. Deterministic replay & side-panel spill reduction on a fast coarse-graded rig.
    let gate = CancelGate::new();
    let open_a = run_f1704_wall_canopy_3d(&cfg, &gate).expect("open canopy solve A");
    let open_b = run_f1704_wall_canopy_3d(&cfg, &gate).expect("open canopy solve B");
    assert_eq!(
        open_a, open_b,
        "wall-canopy CFD solve must be bit-deterministic"
    );
    assert_eq!(open_a.basis, F1704_CFD_BASIS);
    assert!(!open_a.is_blind);
    assert_eq!(open_a.non_blind_disclosure, F1704_CFD_NON_BLIND_DISCLOSURE);
    assert!(open_a.energy_balance_relative_residual < 1.0e-5);
    assert!(open_a.max_divergence_m3_s < 1.0e-5);

    // Adding solid side panels under cross-draft increases capture and cuts lateral spill.
    let mut cd_open = cfg.clone();
    cd_open.exhaust_suction_pa = 3.0;
    cd_open.crossdraft_velocity_m_s = 0.4;
    let rep_cd_open = run_f1704_wall_canopy_3d(&cd_open, &gate).expect("crossdraft open");
    let mut cd_panels = cd_open.clone();
    cd_panels.include_side_panels = true;
    let rep_cd_panels = run_f1704_wall_canopy_3d(&cd_panels, &gate).expect("crossdraft paneled");
    eprintln!(
        "case=f1704-side-panels open_eta={:.4} open_side_w={:.1} panel_eta={:.4} panel_side_w={:.1}",
        rep_cd_open.heat_capture_fraction,
        rep_cd_open.side_spill_w,
        rep_cd_panels.heat_capture_fraction,
        rep_cd_panels.side_spill_w
    );
    assert!(
        rep_cd_panels.heat_capture_fraction >= rep_cd_open.heat_capture_fraction,
        "solid side panels must not worsen capture under cross-draft"
    );
    assert!(
        rep_cd_panels.side_spill_w < rep_cd_open.side_spill_w,
        "solid side panels must reduce lateral thermal spillage"
    );
}

/// Step 5 & Step 6: Non-blind three-rig F1704 wall-canopy evaluation and
/// suction bisection using the free-plume-validated `nu_t` and an explicit
/// non-F1704 diagnostic target (`0.84` = fs-airflow `phi=1` model definition).
#[test]
fn f1704_non_blind_three_rig_evaluation_and_suction_bisection() {
    let gate = CancelGate::new();
    let criterion = NonF1704CaptureCriterion::new(
        0.84,
        "fs-airflow phi=1 model-definition 84% plume-heat capture reference",
    )
    .expect("diagnostic criterion");

    let mut rigs = [
        F1704WallCanopyConfig::f1704_electric_hot_top_22kw(plume_eddy_viscosity_m2_s(3_536.0), 4.0),
        F1704WallCanopyConfig::f1704_gas_hot_top_80k(plume_eddy_viscosity_m2_s(8_323.0), 4.0),
        F1704WallCanopyConfig::f1704_gas_broiler_96k(plume_eddy_viscosity_m2_s(16_549.0), 4.0),
    ];
    // Graded lip-refined mesh (0.28 m outer room, 0.14 m front lip).
    for r in &mut rigs {
        r.coarse_dx_m = 0.28;
        r.lip_fine_dx_m = 0.14;
        r.velocity_relaxation = 0.22;
        r.max_couplings = 1_600;
    }

    let mut converged_scfm = Vec::with_capacity(3);
    for rig in &rigs {
        let t0 = Instant::now();
        let bis = bisect_f1704_suction_3d(rig, criterion.clone(), 0.8, 28.0, 0.02, 7, &gate)
            .expect("suction bisection");
        assert_eq!(bis.basis, "ungraded");
        assert!(!bis.is_blind);
        assert!(bis.converged_report.energy_balance_relative_residual < 1.0e-5);
        assert!(bis.converged_report.max_divergence_m3_s < 1.0e-5);
        assert!(
            (bis.converged_report.heat_capture_fraction - 0.84).abs() <= 0.04,
            "{}: bisection did not approach 0.84 (got {:.4})",
            rig.rig_id,
            bis.converged_report.heat_capture_fraction
        );
        eprintln!(
            "case=f1704-non-blind-bisect rig={} nu_t={:.4} cells={} lip_dy={:.3}m \
             dp_pa={:.2} scfm={:.1} eta={:.4} front_spill={:.4} Re_eff={:.1} evals={} wall_s={:.2}",
            rig.rig_id,
            rig.eddy_kinematic_viscosity_m2_s,
            bis.converged_report.cell_count,
            bis.converged_report.min_front_lip_dy_m,
            bis.converged_suction_pa,
            bis.converged_report.exhaust_scfm,
            bis.converged_report.heat_capture_fraction,
            bis.converged_report.front_lip_spill_fraction,
            bis.converged_report.effective_plume_reynolds,
            bis.trace.len(),
            t0.elapsed().as_secs_f64()
        );
        converged_scfm.push(bis.converged_report.exhaust_scfm);
    }
    // Pre-registered prediction: electric hot top < gas hot top < gas underfired broiler.
    assert!(
        converged_scfm[0] < converged_scfm[1] && converged_scfm[1] < converged_scfm[2],
        "expected monotonic non-blind CFD exhaust ranking across rigs: electric={:.1} < gas_top={:.1} < broiler={:.1}",
        converged_scfm[0],
        converged_scfm[1],
        converged_scfm[2]
    );
}

/// Step 1 timing pilot (run explicitly in `--release -- --ignored --nocapture`):
/// one steady `dx = 0.10 m` (20,250-cell) F1704 wall-canopy rig solve bounding U01 wall time.
#[test]
#[ignore = "Release timing pilot for dx=0.10 m (20,250 cells); run explicitly with --release -- --ignored"]
fn f1704_dx_0p1m_release_timing_pilot() {
    let gate = CancelGate::new();
    let mut cfg =
        F1704WallCanopyConfig::f1704_electric_hot_top_22kw(FREE_PLUME_VALIDATED_NU_T_M2_S, 4.0);
    cfg.coarse_dx_m = 0.10;
    cfg.lip_fine_dx_m = 0.10;
    let t0 = Instant::now();
    let rep = run_f1704_wall_canopy_3d(&cfg, &gate).expect("dx=0.1m timing pilot solve");
    let wall_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "case=f1704-timing-pilot-dx0.1m rig={} nu_t={:.4} cells={} dp_pa={:.1} scfm={:.1} \
         eta={:.4} front_spill={:.4} Re_eff={:.1} couplings={} sweeps={} energy_res={:.2e} \
         max_div={:.2e} wall_s={wall_s:.2}",
        rep.rig_id,
        rep.eddy_kinematic_viscosity_m2_s,
        rep.cell_count,
        rep.exhaust_suction_pa,
        rep.exhaust_scfm,
        rep.heat_capture_fraction,
        rep.front_lip_spill_fraction,
        rep.effective_plume_reynolds,
        rep.couplings,
        rep.sweeps,
        rep.energy_balance_relative_residual,
        rep.max_divergence_m3_s
    );
    assert!(rep.cell_count >= 18_000);
    assert!(rep.energy_balance_relative_residual < 1.0e-5);
    assert!(rep.max_divergence_m3_s < 1.0e-5);
    assert!(
        wall_s < 3_600.0,
        "timing pilot must stay well under RULE 1.1 1 h cap"
    );
}
