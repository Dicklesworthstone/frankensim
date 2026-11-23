//! Feature-gated `[F]` 3D Boussinesq buoyant exhaust-hood plume capture benchmark
//! tests (`#[cfg(feature = "hood-lbm")]`, KM4.4).
//!
//! All tests run on a compact `12 x 8 x 10` (`dx = 0.20 m`) steady eddy-viscous
//! Boussinesq grid completing in well under 10 seconds (strictly inside RULE 1.1).

#![cfg(feature = "hood-lbm")]

use fs_exec::CancelGate;
use fs_lbm::hood_plume::{
    HOOD_LBM_AUTHORITY_TAG, HOOD_LBM_FIDELITY_RUNG, HOOD_LBM_NO_CERTIFICATION_NOTICE,
    HoodLbmConfig, HoodLbmError, run_crossdraft_sweep_3d, run_hood_capture_3d,
};

#[test]
fn hood_capture_3d_calm_suction_energy_conservation_and_s_vs_f_audit() {
    assert_eq!(HOOD_LBM_FIDELITY_RUNG, "[F]");
    assert_eq!(HOOD_LBM_AUTHORITY_TAG, "PreOperationalDesignScreen");
    for cert in ["UL 710", "UL 1046", "NFPA 96", "UL 300", "OSHA"] {
        assert!(
            HOOD_LBM_NO_CERTIFICATION_NOTICE.contains(cert),
            "no-certification notice must mention {cert}"
        );
    }

    let gate = CancelGate::new();
    let strong_cfg = HoodLbmConfig::standard_medium_duty(2.5, 0.0, false);
    let strong = run_hood_capture_3d(strong_cfg, &gate).expect("strong suction 3D solve");

    assert!(
        strong.exhaust_volume_flow_m3_s > 0.20,
        "strong suction must drive positive exhaust flow, got {}",
        strong.exhaust_volume_flow_m3_s
    );
    assert!(
        strong.eta_capture_3d > 0.75,
        "calm strong suction must achieve high 3D capture efficiency, got {}",
        strong.eta_capture_3d
    );
    assert!(
        strong.energy_balance_relative_residual < 1.0e-7,
        "3D energy balance must close tightly: rel_res={}",
        strong.energy_balance_relative_residual
    );
    assert!(
        strong.max_divergence_m3_s < 1.0e-6,
        "projected 3D flow must be divergence-free: max_div={}",
        strong.max_divergence_m3_s
    );
    // In calm conditions (all open faces are ThermalFace::Outflow), advective exhaust + lateral
    // spill must match total convective heat rate Q_c cleanly.
    let total_measured = strong.captured_power_w + strong.lateral_advective_spill_w;
    let rel_heat_gap = (total_measured - strong_cfg.convective_heat_rate_w).abs()
        / strong_cfg.convective_heat_rate_w;
    assert!(
        rel_heat_gap < 1.0e-3,
        "calm 3D advective exhaust ({}) + lateral spill ({}) must conserve Q_c ({}), gap={}",
        strong.captured_power_w,
        strong.lateral_advective_spill_w,
        strong_cfg.convective_heat_rate_w,
        rel_heat_gap
    );
    // Verify [S]-vs-[F] discrepancy is finite and bounded in the calm well-captured regime.
    assert!(strong.s_vs_f_discrepancy.is_finite());
    assert!(
        strong.s_vs_f_abs_discrepancy < 0.35,
        "[S] ({:.3}) and [F] ({:.3}) should agree within 35 percentage points in calm capture",
        strong.eta_capture_s_model,
        strong.eta_capture_3d
    );
    assert!(
        strong.boussinesq_beta_delta_t > 0.0 && strong.boussinesq_beta_delta_t < 0.35,
        "Boussinesq buoyancy parameter beta*dT must stay physical, got {}",
        strong.boussinesq_beta_delta_t
    );

    // Lower suction reduces exhaust flow at calm conditions and loses capture under cross-draft.
    let starved_cfg = HoodLbmConfig::standard_medium_duty(0.0, 0.0, false);
    let starved = run_hood_capture_3d(starved_cfg, &gate).expect("zero-suction buoyancy solve");
    assert!(
        strong.exhaust_volume_flow_m3_s > starved.exhaust_volume_flow_m3_s,
        "positive suction must exhaust more flow than pure natural buoyancy"
    );

    let weak_cd = run_hood_capture_3d(HoodLbmConfig::standard_medium_duty(0.2, 0.6, false), &gate)
        .expect("weak suction under cross-draft");
    let strong_cd =
        run_hood_capture_3d(HoodLbmConfig::standard_medium_duty(3.0, 0.6, false), &gate)
            .expect("strong suction under cross-draft");
    assert!(
        strong_cd.eta_capture_3d > weak_cd.eta_capture_3d + 0.05,
        "stronger hood suction must recover 3D capture under 0.6 m/s cross-draft: strong={:.3} vs weak={:.3}",
        strong_cd.eta_capture_3d,
        weak_cd.eta_capture_3d
    );
}

#[test]
fn hood_capture_3d_crossdraft_sweep_degrades_capture_monotonically() {
    let gate = CancelGate::new();
    let base = HoodLbmConfig::standard_medium_duty(1.5, 0.0, false);
    let sweep =
        run_crossdraft_sweep_3d(base, &[0.0, 0.6, 1.5], &gate).expect("3D cross-draft sweep");
    assert_eq!(sweep.len(), 3);

    let eta_calm = sweep[0].report.eta_capture_3d;
    let eta_mid = sweep[1].report.eta_capture_3d;
    let eta_high = sweep[2].report.eta_capture_3d;

    assert!(
        eta_calm > eta_mid && eta_mid > eta_high,
        "3D cross-draft sweep must degrade capture monotonically: calm={eta_calm:.3}, mid={eta_mid:.3}, high={eta_high:.3}"
    );
    assert!(
        eta_calm - eta_high > 0.15,
        "1.5 m/s cross-draft must induce measurable 3D plume spillage (>15 pts): calm={eta_calm:.3} vs high={eta_high:.3}"
    );
    // Both [S] and [F] capture curves trend downward under strong cross-draft.
    assert!(
        sweep[0].report.eta_capture_s_model > sweep[2].report.eta_capture_s_model,
        "[S] reference must also drop from calm ({:.3}) to 1.5 m/s cross-draft ({:.3})",
        sweep[0].report.eta_capture_s_model,
        sweep[2].report.eta_capture_s_model
    );
    for point in &sweep {
        assert!(
            point.report.energy_balance_relative_residual < 1.0e-7,
            "v_cd={} energy balance must close: {}",
            point.crossdraft_velocity_m_s,
            point.report.energy_balance_relative_residual
        );
        assert!(
            point.report.max_divergence_m3_s < 1.0e-6,
            "v_cd={} divergence must stay near zero: {}",
            point.crossdraft_velocity_m_s,
            point.report.max_divergence_m3_s
        );
    }
}

#[test]
fn hood_capture_3d_side_panels_and_deterministic_replay() {
    let gate = CancelGate::new();
    let open_cfg = HoodLbmConfig::standard_medium_duty(1.5, 0.8, false);
    let panel_cfg = HoodLbmConfig::standard_medium_duty(1.5, 0.8, true);

    let open_a = run_hood_capture_3d(open_cfg, &gate).expect("open cross-draft run A");
    let open_b = run_hood_capture_3d(open_cfg, &gate).expect("open cross-draft run B");
    assert_eq!(
        open_a, open_b,
        "identical 3D hood runs must be bit-identical on deterministic replay"
    );

    let paneled = run_hood_capture_3d(panel_cfg, &gate).expect("side-panel cross-draft run");
    assert!(
        paneled.energy_balance_relative_residual < 1.0e-7,
        "side-panel 3D energy balance must close: {}",
        paneled.energy_balance_relative_residual
    );
    assert!(
        paneled.eta_capture_3d >= open_a.eta_capture_3d,
        "side panels must protect or improve 3D cross-draft capture: paneled={:.3} vs open={:.3}",
        paneled.eta_capture_3d,
        open_a.eta_capture_3d
    );
}

#[test]
fn hood_capture_3d_planted_negatives_and_cancellation() {
    let gate = CancelGate::new();

    // 1. Undersized grid must refuse.
    let mut tiny = HoodLbmConfig::standard_medium_duty(1.5, 0.0, false);
    tiny.dims = [4, 4, 4];
    assert!(matches!(
        run_hood_capture_3d(tiny, &gate),
        Err(HoodLbmError::InvalidInput { field: "dims", .. })
    ));

    // 2. Negative cross-draft velocity must refuse.
    let bad_cd = HoodLbmConfig::standard_medium_duty(1.5, -0.5, false);
    assert!(matches!(
        run_hood_capture_3d(bad_cd, &gate),
        Err(HoodLbmError::InvalidInput {
            field: "crossdraft_velocity_m_s",
            ..
        })
    ));

    // 3. Negative suction pressure must refuse.
    let bad_suction = HoodLbmConfig::standard_medium_duty(-1.0, 0.0, false);
    assert!(matches!(
        run_hood_capture_3d(bad_suction, &gate),
        Err(HoodLbmError::InvalidInput {
            field: "exhaust_suction_pa",
            ..
        })
    ));

    // 4. Non-positive convective heat rate must refuse.
    let mut bad_q = HoodLbmConfig::standard_medium_duty(1.5, 0.0, false);
    bad_q.convective_heat_rate_w = 0.0;
    assert!(matches!(
        run_hood_capture_3d(bad_q, &gate),
        Err(HoodLbmError::InvalidInput {
            field: "convective_heat_rate_w",
            ..
        })
    ));

    // 5. Tripped CancelGate must refuse immediately with HoodLbmError::Cancelled.
    let cancelled = CancelGate::new();
    cancelled.request();
    assert!(matches!(
        run_hood_capture_3d(
            HoodLbmConfig::standard_medium_duty(1.5, 0.0, false),
            &cancelled
        ),
        Err(HoodLbmError::Cancelled)
    ));
}
