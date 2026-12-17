//! E4 sampled-data control runtime with stability artifacts
//! (`frankensim-ext-control-runtime-0a1k`, `e4.control_runtime`):
//! - Full 16-combination Clarke/Park convention battery + instantaneous power identity + mismatch refusals
//! - SuperdenseTime multirate clock scheduling + UniformQuantizer + Q16.16 fixed-point anti-windup replay
//! - IPMSM MTPA + voltage-ellipse field weakening composed with `SynchronousCurrentController` & `SpeedController`
//! - Observability rank refusal, Angle PLL tracking/fault isolation, Joseph-form Kalman observer + bias fault receipt
//! - PO-23 Stability Honesty signature fixture: local LTI margins PASS, yet saturated loop diverges outside RoA
//!   (caught & refused by nonlinear reachability audit), plus Poincare/Floquet multiplier audit.

use fs_control::{
    runtime::{
        AbcSignal, AngleDomain, AnglePllObserver, ClarkeParkConvention, FixedPointPiQ16,
        IpmsmParameters, KalmanObserver2, MultirateClock, MultirateTaskSpec, PhaseOrder,
        QuadratureSign, RuntimeControlError, SaturatedLoopAuditSpec, SaturatedStabilityVerdict,
        SuperdenseTimestamp, TaggedAngle, TransformNormalization, UniformQuantizer,
        allocate_mtpa_field_weakening, analyze_lti_discrete_2x2, audit_poincare_floquet_2d,
        audit_saturated_closed_loop, certify_saturated_closed_loop, clarke_forward, clarke_inverse,
        park_forward, park_inverse, three_phase_dq_power_w, verify_observability_rank,
    },
    speed::{ShaftPowerLimits, SpeedCommand, SpeedController, SpeedControllerParameters, SpeedControllerState},
    synchronous::{
        CurrentControllerParameters, CurrentControllerState, SynchronousCurrentController,
        SynchronousMeasurement,
    },
};

#[test]
fn g1_clarke_park_full_16_convention_battery_power_identity_and_mismatch_refusal() {
    let normalizations = [
        TransformNormalization::PowerInvariant,
        TransformNormalization::AmplitudeInvariant,
    ];
    let orders = [PhaseOrder::AbcPositive, PhaseOrder::AcbNegative];
    let domains = [
        AngleDomain::MechanicalRad { pole_pairs: 4 },
        AngleDomain::ElectricalRad,
    ];
    let q_signs = [QuadratureSign::QLeadsD, QuadratureSign::QLagsD];

    // Deliberately unbalanced 3-phase voltage & current (nonzero zero-sequence!) to prove exact 3-D invertibility & power!
    let v_abc_raw = [180.0, -95.0, -70.0];
    let i_abc_raw = [12.5, -8.2, -3.1];
    let p_abc_exact = v_abc_raw[0] * i_abc_raw[0]
        + v_abc_raw[1] * i_abc_raw[1]
        + v_abc_raw[2] * i_abc_raw[2];

    let mut tested = 0usize;
    for &normalization in &normalizations {
        for &phase_order in &orders {
            for &angle_domain in &domains {
                for &quadrature_sign in &q_signs {
                    let conv = ClarkeParkConvention {
                        normalization,
                        phase_order,
                        angle_domain,
                        quadrature_sign,
                    };
                    let angle = match angle_domain {
                        AngleDomain::MechanicalRad { pole_pairs } => {
                            TaggedAngle::mechanical(0.37, pole_pairs).unwrap()
                        }
                        AngleDomain::ElectricalRad => TaggedAngle::electrical(1.48).unwrap(),
                    };
                    let v_abc = AbcSignal {
                        phases: v_abc_raw,
                        convention: conv,
                    };
                    let i_abc = AbcSignal {
                        phases: i_abc_raw,
                        convention: conv,
                    };
                    let v_ab = clarke_forward(&v_abc).unwrap();
                    let i_ab = clarke_forward(&i_abc).unwrap();
                    let v_dq = park_forward(&v_ab, angle).unwrap();
                    let i_dq = park_forward(&i_ab, angle).unwrap();

                    // Exact round-trip dq -> ab -> abc to < 1e-12:
                    let v_ab_rt = park_inverse(&v_dq, angle, conv).unwrap();
                    let v_abc_rt = clarke_inverse(&v_ab_rt, conv).unwrap();
                    for k in 0..3 {
                        assert!(
                            (v_abc_rt.phases[k] - v_abc_raw[k]).abs() < 1.0e-12,
                            "round-trip failed for {conv:?} phase {k}"
                        );
                    }
                    // Exact three-phase instantaneous power identity for BOTH power-invariant and amplitude-invariant!
                    let p_dq = three_phase_dq_power_w(&v_dq, &i_dq).unwrap();
                    assert!(
                        (p_dq - p_abc_exact).abs() < 1.0e-11,
                        "dq power mismatch for {conv:?}: p_dq={p_dq}, p_abc={p_abc_exact}"
                    );
                    tested += 1;
                }
            }
        }
    }
    assert_eq!(tested, 16);

    // Typed refusal on EVERY classic bug class:
    let conv_pwr_4p = ClarkeParkConvention::power_invariant_mechanical(4);
    let conv_amp_4p = ClarkeParkConvention {
        normalization: TransformNormalization::AmplitudeInvariant,
        ..conv_pwr_4p
    };
    let ab = clarke_forward(&AbcSignal {
        phases: v_abc_raw,
        convention: conv_pwr_4p,
    })
    .unwrap();
    // 1. Power-invariant vs amplitude-invariant sqrt(3/2) mismatch refused:
    assert!(matches!(
        clarke_inverse(&ab, conv_amp_4p),
        Err(RuntimeControlError::ConventionMismatch { .. })
    ));
    // 2. Electrical angle passed into MechanicalRad convention refused:
    assert!(matches!(
        park_forward(&ab, TaggedAngle::electrical(0.5).unwrap()),
        Err(RuntimeControlError::AngleDomainMismatch { .. })
    ));
    // 3. Wrong pole-pair count refused:
    assert!(matches!(
        park_forward(&ab, TaggedAngle::mechanical(0.5, 2).unwrap()),
        Err(RuntimeControlError::AngleDomainMismatch { .. })
    ));
}

#[test]
fn g1_multirate_superdense_clock_fixed_point_antiwindup_and_mtpa_field_weakening() {
    // 1. Superdense multirate clock: 100 us current loop (prio 0), 200 us observer (prio 1), 500 us speed loop (prio 2).
    let mut clock = MultirateClock::new(vec![
        MultirateTaskSpec {
            task_id: "speed_loop".to_string(),
            period_ns: 500_000,
            priority: 2,
        },
        MultirateTaskSpec {
            task_id: "current_loop".to_string(),
            period_ns: 100_000,
            priority: 0,
        },
        MultirateTaskSpec {
            task_id: "observer".to_string(),
            period_ns: 200_000,
            priority: 1,
        },
    ])
    .unwrap();
    let f0 = clock.next_firing().unwrap();
    let f1 = clock.next_firing().unwrap();
    let f2 = clock.next_firing().unwrap();
    assert_eq!((f0.task_id.as_str(), f0.timestamp), ("current_loop", SuperdenseTimestamp { time_ns: 0, micro_step: 0 }));
    assert_eq!((f1.task_id.as_str(), f1.timestamp), ("observer", SuperdenseTimestamp { time_ns: 0, micro_step: 1 }));
    assert_eq!((f2.task_id.as_str(), f2.timestamp), ("speed_loop", SuperdenseTimestamp { time_ns: 0, micro_step: 2 }));
    // Next firing at 100_000 ns must reset micro_step to 0:
    let f3 = clock.next_firing().unwrap();
    assert_eq!((f3.task_id.as_str(), f3.timestamp), ("current_loop", SuperdenseTimestamp { time_ns: 100_000, micro_step: 0 }));

    // 2. Q16.16 fixed-point PI anti-windup matches f64 PI with bit-exact replay and bounded anti-windup recovery!
    let kp = 2.0;
    let ki = 40.0;
    let ts = 0.001;
    let taw = 0.005;
    let mut q_pi1 = FixedPointPiQ16::new(kp, ki, ts, taw, -10.0, 10.0).unwrap();
    let mut q_pi2 = FixedPointPiQ16::new(kp, ki, ts, taw, -10.0, 10.0).unwrap();
    let mut z_f64 = 0.0_f64;
    let track = ts / (taw + ts);
    let mut max_q16_err = 0.0_f64;
    for step in 0..80 {
        // Large positive step saturates, then sign reversal tests anti-windup recovery!
        let err = if step < 40 { 15.0 } else { -2.0 };
        let (u_q1, _) = q_pi1.step(err).unwrap();
        let (u_q2, _) = q_pi2.step(err).unwrap();
        assert_eq!(u_q1.to_bits(), u_q2.to_bits());

        let z_pred = z_f64 + ki * ts * err;
        let u_unsat = kp * err + z_pred;
        let u_sat = u_unsat.clamp(-10.0, 10.0);
        z_f64 = z_pred + track * (u_sat - u_unsat);
        max_q16_err = max_q16_err.max((u_q1 - u_sat).abs());
    }
    assert!(max_q16_err < 2.0e-3, "Q16.16 PI replay diverged from f64: {max_q16_err:e}");
    assert_eq!(q_pi1.integrator_q16_raw(), q_pi2.integrator_q16_raw());

    // Uniform quantizer check:
    let quant = UniformQuantizer { lsb: 0.01, min_val: -5.0, max_val: 5.0 };
    assert!((quant.quantize(1.234).unwrap() - 1.23).abs() < 1.0e-12);
    assert!((quant.quantize(9.9).unwrap() - 5.0).abs() < 1.0e-12);

    // 3. Exact IPMSM MTPA + Voltage-Ellipse Field Weakening!
    let ipm = IpmsmParameters {
        pole_pairs: 4,
        lambda_pm_wb: 0.12,
        ld_h: 0.0008,
        lq_h: 0.0022, // strong interior-PM saliency (Lq > Ld)
        rs_ohm: 0.08,
        i_max_a: 120.0,
    };
    // Low speed (omega_e = 100 rad/s, V_max = 220 V): pure MTPA!
    let mtpa = allocate_mtpa_field_weakening(&ipm, 45.0, 100.0, 220.0, &mut || false).unwrap();
    assert!(!mtpa.field_weakening_active);
    assert!(mtpa.current_dq_a[0] < -5.0, "IPM MTPA must use negative id for reluctance torque: id={}", mtpa.current_dq_a[0]);
    assert!((mtpa.achieved_torque_nm - 45.0).abs() < 1.0e-4);
    // Metamorphic optimality check: same current magnitude at id = 0 produces STRICTLY LESS torque!
    let i_mag = (mtpa.current_dq_a[0] * mtpa.current_dq_a[0]
        + mtpa.current_dq_a[1] * mtpa.current_dq_a[1])
        .sqrt();
    let t_zero_id = ipm.torque_nm(0.0, i_mag);
    assert!(
        mtpa.achieved_torque_nm > t_zero_id + 1.0,
        "MTPA must outperform id=0 at equal current norm: mtpa={:.3} vs id=0 {:.3}",
        mtpa.achieved_torque_nm,
        t_zero_id
    );

    // High speed (omega_e = 2600 rad/s, V_max = 220 V): back-EMF alone is 2600*0.12 = 312 V > 220 V!
    // Field weakening MUST activate, push id further negative, and keep steady voltage <= 220 V!
    let fw = allocate_mtpa_field_weakening(&ipm, 25.0, 2600.0, 220.0, &mut || false).unwrap();
    assert!(fw.field_weakening_active && fw.voltage_limited);
    assert!(fw.current_dq_a[0] < mtpa.current_dq_a[0]);
    assert!(fw.steady_voltage_v <= 220.0 + 1.0e-6, "field weakening exceeded voltage ellipse: {}", fw.steady_voltage_v);
    assert!(fw.achieved_torque_nm > 10.0, "field weakening must preserve positive drive torque: {}", fw.achieved_torque_nm);

    // Zero-torque coasting at high speed (2600 rad/s) MUST command ~0 torque (never full max torque!):
    let fw_coast = allocate_mtpa_field_weakening(&ipm, 0.0, 2600.0, 220.0, &mut || false).unwrap();
    assert!(fw_coast.field_weakening_active && fw_coast.steady_voltage_v <= 220.0 + 1.0e-6);
    assert!(
        fw_coast.achieved_torque_nm.abs() < 1.0e-6,
        "zero-torque high-speed coasting must produce ~0 torque, got {}",
        fw_coast.achieved_torque_nm
    );
    // Regenerative braking at high speed (negative torque):
    let fw_regen = allocate_mtpa_field_weakening(&ipm, -20.0, 2600.0, 220.0, &mut || false).unwrap();
    assert!(fw_regen.field_weakening_active && fw_regen.steady_voltage_v <= 220.0 + 1.0e-6);
    assert!(fw_regen.achieved_torque_nm < -10.0, "high-speed regen must produce negative braking torque");
}

#[test]
fn g1_observers_observability_refusal_and_sensor_fault_isolation_receipts() {
    // 1. Unobservable system strictly refused (state x1 invisible to C = [1, 0] when A is diagonal):
    let a_unobs = [0.9, 0.0, 0.0, 0.8];
    let c_unobs = [1.0, 0.0];
    assert!(matches!(
        verify_observability_rank(&a_unobs, &c_unobs, 2, 1, 1.0e-10),
        Err(RuntimeControlError::UnobservableSystem { state_dim: 2, rank: 1 })
    ));
    // Scale-invariant observability check on tiny sensor scaling (1e-12):
    assert_eq!(
        verify_observability_rank(&[1.0, 0.01, 0.0, 1.0], &[1.0e-12, 0.0], 2, 1, 1.0e-10).unwrap(),
        2
    );

    // 2. Angle PLL tracks constant electrical speed & isolates injected angle-sensor jump fault:
    let dt = 0.001;
    let mut pll = AnglePllObserver::new("resolver_ch0", 120.0, 3600.0, dt, 0.35, 3).unwrap();
    let omega_true = 50.0;
    for k in 0..300 {
        let theta_true = omega_true * (k as f64) * dt;
        let ts = SuperdenseTimestamp { time_ns: (k as u64) * 1_000_000, micro_step: 0 };
        pll.update(theta_true, ts).unwrap();
    }
    assert!(
        (pll.omega_hat_rad_s() - omega_true).abs() < 1.0,
        "PLL failed to lock speed: hat={:.3}, true={omega_true}",
        pll.omega_hat_rad_s()
    );
    // Inject a persistent +1.2 rad encoder slip fault:
    let mut isolated_receipt = None;
    for k in 300..310 {
        let theta_bad = omega_true * (k as f64) * dt + 1.2;
        let ts = SuperdenseTimestamp { time_ns: (k as u64) * 1_000_000, micro_step: 0 };
        if let Err(RuntimeControlError::SensorFaultIsolated(rcpt)) = pll.update(theta_bad, ts) {
            isolated_receipt = Some(rcpt);
            break;
        }
    }
    let pll_rcpt = isolated_receipt.expect("PLL must isolate persistent phase-slip fault");
    assert_eq!(pll_rcpt.channel_id, "resolver_ch0");
    assert_eq!(pll_rcpt.fault_kind, "pll_phase_slip");
    assert!(pll_rcpt.isolated && pll.is_isolated());
    // Latched isolation MUST remain active even if the faulty sensor momentarily returns an in-range sample:
    let theta_before_latch = pll.theta_hat_rad();
    let latch_res = pll.update(
        theta_before_latch,
        SuperdenseTimestamp { time_ns: 320_000_000, micro_step: 0 },
    );
    assert!(matches!(latch_res, Err(RuntimeControlError::SensorFaultIsolated(_))));
    // 180-degree inverted encoder fault (sin(pi) == 0!) MUST still be caught by wrapped phase error:
    let mut pll_inv = AnglePllObserver::new("resolver_inv", 120.0, 3600.0, dt, 0.35, 1).unwrap();
    assert!(matches!(
        pll_inv.update(core::f64::consts::PI, SuperdenseTimestamp { time_ns: 0, micro_step: 0 }),
        Err(RuntimeControlError::SensorFaultIsolated(_))
    ));

    // 3. Joseph-form 2-state Kalman observer (angle + speed integrator) converges then isolates bias fault:
    let a = [[1.0, dt], [0.0, 1.0]];
    let b = [0.5 * dt * dt, dt];
    let c = [1.0, 0.0];
    let q = [[1.0e-6, 0.0], [0.0, 1.0e-3]];
    let r_var = 1.0e-4;
    let p0 = [[0.1, 0.0], [0.0, 10.0]];
    let mut kf = KalmanObserver2::new("speed_enc_0", a, b, c, q, r_var, p0, 25.0, 3).unwrap();
    let mut x_true = [0.0_f64, 20.0_f64];
    for k in 0..200 {
        let u = 2.0;
        x_true = [x_true[0] + dt * x_true[1] + 0.5 * dt * dt * u, x_true[1] + dt * u];
        let ts = SuperdenseTimestamp { time_ns: (k as u64) * 1_000_000, micro_step: 0 };
        kf.step(u, x_true[0], ts).unwrap();
    }
    assert!((kf.state_estimate()[1] - x_true[1]).abs() < 0.2);
    // Covariance must remain strictly symmetric PSD:
    let p_cov = kf.covariance();
    assert!((p_cov[0][1] - p_cov[1][0]).abs() < 1.0e-15);
    assert!(p_cov[0][0] > 0.0 && p_cov[1][1] > 0.0 && p_cov[0][0] * p_cov[1][1] >= p_cov[0][1] * p_cov[1][0]);

    // Inject sudden +0.5 rad sensor bias fault -> must isolate cleanly without corrupting x_hat!
    let mut kf_fault = None;
    for k in 200..210 {
        let u = 2.0;
        x_true = [x_true[0] + dt * x_true[1] + 0.5 * dt * dt * u, x_true[1] + dt * u];
        let ts = SuperdenseTimestamp { time_ns: (k as u64) * 1_000_000, micro_step: 0 };
        if let Err(RuntimeControlError::SensorFaultIsolated(rcpt)) = kf.step(u, x_true[0] + 0.5, ts) {
            kf_fault = Some(rcpt);
            break;
        }
    }
    let kf_rcpt = kf_fault.expect("Kalman observer must isolate bias fault");
    assert_eq!(kf_rcpt.fault_kind, "innovation_chi2_exceeded");
    assert!(kf_rcpt.statistic > 25.0 && kf_rcpt.isolated && kf.is_isolated());
    // Once isolated, even an in-range flicker remains isolated until clear_isolation():
    assert!(matches!(
        kf.step(2.0, kf.state_estimate()[0], SuperdenseTimestamp { time_ns: 220_000_000, micro_step: 0 }),
        Err(RuntimeControlError::SensorFaultIsolated(_))
    ));
}

#[test]
fn g1_po23_stability_honesty_lti_passes_yet_saturated_loop_diverges_and_floquet_audit() {
    // Signature PO-23 Honesty Fixture:
    // Unstable open-loop plant (eigenvalues 1.25 and 0.90) stabilized locally by K = [1.2, 0.2]
    // => closed-loop A_cl = [[1.25 - 0.6, 0.1 - 0.1], [0.0, 0.90]] = [[0.65, 0.0], [0.0, 0.90]]
    // => local LTI spectral radius rho = 0.90 (passes LTI margins cleanly!),
    // YET with saturation |u| <= 1.0, for x0 = [5.0, 0.0], max restoring step is 0.5*1.0 = 0.5 < 0.25*5.0 = 1.25
    // so x_k escapes to +infinity!!
    let a = [[1.25, 0.10], [0.0, 0.90]];
    let b = [0.50, 0.0];
    let k_gain = [1.20, 0.20];

    let lti = analyze_lti_discrete_2x2(a, b, k_gain).unwrap();
    assert!(lti.schur_stable && lti.spectral_radius < 0.91);
    assert!(lti.scope.certifies_local_lti && !lti.scope.certifies_saturated_loop);

    // Claimed operating box radius = 3.0 (extends beyond the true RoA boundary |x0| < 2.0!):
    let unsafe_spec = SaturatedLoopAuditSpec {
        a,
        b,
        k_gain,
        u_max: 1.0,
        delay_steps: 0,
        quantizer_lsb: Some(0.01),
        operating_radius: 3.0,
        escape_radius: 50.0,
        settling_radius: 0.05,
        horizon_steps: 120,
    };
    let audit_unsafe = audit_saturated_closed_loop(&unsafe_spec, &mut || false).unwrap();
    assert_eq!(audit_unsafe.verdict, SaturatedStabilityVerdict::LtiPassesButSaturatedUnstable);
    assert!(audit_unsafe.first_divergence_step.is_some());
    assert!(!audit_unsafe.earned_scope.certifies_saturated_loop);
    assert!(
        audit_unsafe.safe_roa_radius_lower_bound > 1.0 && audit_unsafe.safe_roa_radius_lower_bound < 2.05,
        "empirical safe RoA bound should reflect true boundary ~2.0: got {:.4}",
        audit_unsafe.safe_roa_radius_lower_bound
    );
    // Strict certification gate MUST REFUSE promoting this LTI-passing loop!
    assert!(matches!(
        certify_saturated_closed_loop(&unsafe_spec, &mut || false),
        Err(RuntimeControlError::StabilityRefused {
            reason: "lti_margins_pass_but_saturated_loop_unstable_in_operating_box",
            ..
        })
    ));

    // Inside the safe RoA (operating_radius = 1.0 < 2.0), certification PASSES honestly!
    let safe_spec = SaturatedLoopAuditSpec {
        operating_radius: 1.0,
        ..unsafe_spec
    };
    let cert_safe = certify_saturated_closed_loop(&safe_spec, &mut || false).unwrap();
    assert_eq!(cert_safe.verdict, SaturatedStabilityVerdict::VerifiedInOperatingBox);
    assert!(cert_safe.earned_scope.certifies_saturated_loop);

    // Poincare/Floquet multiplier audit: contracting periodic orbit passes, expanding orbit flagged unstable!
    let stable_orbit = audit_poincare_floquet_2d(
        |x| Ok([0.7 * x[0] - 0.2 * x[1], 0.2 * x[0] + 0.7 * x[1]]),
        [0.0, 0.0],
        1.0e-5,
        1.0e-9,
    )
    .unwrap();
    assert!(stable_orbit.orbit_stable && (stable_orbit.max_floquet_modulus - (0.49_f64 + 0.04).sqrt()).abs() < 1.0e-6);

    let unstable_orbit = audit_poincare_floquet_2d(
        |x| Ok([1.15 * x[0], 0.6 * x[1]]),
        [0.0, 0.0],
        1.0e-5,
        1.0e-9,
    )
    .unwrap();
    assert!(!unstable_orbit.orbit_stable && (unstable_orbit.max_floquet_modulus - 1.15).abs() < 1.0e-6);
}

#[test]
fn e4_control_runtime_end_to_end_gate() {
    // Full closed-loop drive-cycle execution composing SpeedController + MTPA/FW + SynchronousCurrentController
    // + Superdense MultirateClock + bit-exact replay + PO-23 honesty + 3/3 hostile twin refusals!
    let ipm = IpmsmParameters {
        pole_pairs: 4,
        lambda_pm_wb: 0.12,
        ld_h: 0.0008,
        lq_h: 0.0020,
        rs_ohm: 0.08,
        i_max_a: 100.0,
    };
    let speed_ctrl = SpeedController::new(SpeedControllerParameters {
        sample_period_s: 0.001,
        proportional_gain_nm_s_per_rad: 0.5,
        integral_gain_nm_per_rad: 4.0,
        anti_windup_time_s: 0.01,
    })
    .unwrap();
    let curr_ctrl = SynchronousCurrentController::new(CurrentControllerParameters {
        sample_period_s: 0.0001,
        pole_pairs: 4,
        proportional_gain_ohm: [1.2, 2.4],
        integral_gain_ohm_per_s: [80.0, 160.0],
        anti_windup_time_s: [0.002, 0.002],
        winding_resistance_ohm: 0.08,
        current_limit_a: 100.0,
    })
    .unwrap();

    let run_drive_cycle = || -> ([f64; 3], f64, bool) {
        let mut s_state = SpeedControllerState::default();
        let mut c_state = CurrentControllerState::default();
        let mut clock = MultirateClock::new(vec![
            MultirateTaskSpec { task_id: "current".into(), period_ns: 100_000, priority: 0 },
            MultirateTaskSpec { task_id: "speed".into(), period_ns: 1_000_000, priority: 1 },
        ])
        .unwrap();
        let mut omega_m = 200.0_f64;
        let mut theta_m = 0.0_f64;
        let mut idq = [0.0_f64, 0.0_f64];
        let mut idq_ref = [0.0_f64, 0.0_f64];
        let mut last_duty = [0.5_f64; 3];
        let mut fw_seen = false;
        let conv = ClarkeParkConvention::power_invariant_mechanical(4);

        for _ in 0..44 {
            let firing = clock.next_firing().unwrap();
            if firing.task_id == "speed" {
                let demand = speed_ctrl
                    .demand_controlled(
                        &s_state,
                        [omega_m, 0.0],
                        SpeedCommand { relative_speed_rad_s: 550.0, feedforward_torque_nm: 0.0 },
                        ShaftPowerLimits {
                            positive_torque_limit_nm: 40.0,
                            negative_torque_limit_nm: 40.0,
                            motoring_power_w: 25_000.0,
                            regeneration_power_w: 25_000.0,
                        },
                        || false,
                    )
                    .unwrap();
                let alloc = allocate_mtpa_field_weakening(
                    &ipm,
                    demand.requested_torque_nm,
                    4.0 * omega_m,
                    220.0,
                    &mut || false,
                )
                .unwrap();
                fw_seen |= alloc.field_weakening_active;
                idq_ref = alloc.current_dq_a;
                let s_prop = demand.finish_controlled(alloc.achieved_torque_nm, || false).unwrap();
                s_state = s_prop.next_state;
            } else {
                let angle = TaggedAngle::mechanical(theta_m, 4).unwrap();
                let i_ab = park_inverse(
                    &fs_control::runtime::DqSignal { d: idq[0], q: idq[1], zero: 0.0, convention: conv },
                    angle,
                    conv,
                )
                .unwrap();
                let lam_ab = park_inverse(
                    &fs_control::runtime::DqSignal {
                        d: ipm.ld_h * idq[0] + ipm.lambda_pm_wb,
                        q: ipm.lq_h * idq[1],
                        zero: 0.0,
                        convention: conv,
                    },
                    angle,
                    conv,
                )
                .unwrap();
                let prop = curr_ctrl
                    .propose_controlled(
                        &c_state,
                        &SynchronousMeasurement {
                            current_alpha_beta_a: [i_ab.alpha, i_ab.beta],
                            flux_alpha_beta_wb: [lam_ab.alpha, lam_ab.beta],
                            relative_mechanical_angle_rad: theta_m,
                            shaft_speed_rad_s: [omega_m, 0.0],
                            dc_bus_voltage_v: 400.0,
                        },
                        idq_ref,
                        || false,
                    )
                    .unwrap();
                c_state = prop.next_state;
                last_duty = prop.duty_high_fraction;
                // Simple RL + inertia plant advance for closed-loop trajectory:
                let dt = 0.0001;
                let vd = prop.commanded_voltage_dq_v[0];
                let vq = prop.commanded_voltage_dq_v[1];
                let we = 4.0 * omega_m;
                let did = (vd - ipm.rs_ohm * idq[0] + we * ipm.lq_h * idq[1]) / ipm.ld_h;
                let diq = (vq - ipm.rs_ohm * idq[1] - we * (ipm.ld_h * idq[0] + ipm.lambda_pm_wb)) / ipm.lq_h;
                idq[0] += dt * did;
                idq[1] += dt * diq;
                let torque = ipm.torque_nm(idq[0], idq[1]);
                omega_m += dt * (torque / 0.02);
                theta_m += dt * omega_m;
            }
        }
        (last_duty, omega_m, fw_seen)
    };

    let (d1, w1, _fw) = run_drive_cycle();
    let (d2, w2, _) = run_drive_cycle();
    let replay_exact = d1.iter().zip(&d2).all(|(a, b)| a.to_bits() == b.to_bits())
        && w1.to_bits() == w2.to_bits();
    assert!(replay_exact && w1 > 200.0);

    // 3/3 hostile twin refusals:
    // H1: Clarke/Park normalization mismatch refused!
    let conv_p = ClarkeParkConvention::power_invariant_mechanical(4);
    let conv_a = ClarkeParkConvention { normalization: TransformNormalization::AmplitudeInvariant, ..conv_p };
    let ab = clarke_forward(&AbcSignal { phases: [10.0, -5.0, -5.0], convention: conv_p }).unwrap();
    let h1 = matches!(clarke_inverse(&ab, conv_a), Err(RuntimeControlError::ConventionMismatch { .. }));
    // H2: PO-23 LTI-passing yet saturated-unstable loop refused!
    let h2 = matches!(
        certify_saturated_closed_loop(
            &SaturatedLoopAuditSpec {
                a: [[1.25, 0.1], [0.0, 0.9]],
                b: [0.5, 0.0],
                k_gain: [1.2, 0.2],
                u_max: 1.0,
                delay_steps: 0,
                quantizer_lsb: None,
                operating_radius: 3.0,
                escape_radius: 50.0,
                settling_radius: 0.05,
                horizon_steps: 100,
            },
            &mut || false,
        ),
        Err(RuntimeControlError::StabilityRefused { .. })
    );
    // H3: Unobservable observer matrix refused!
    let h3 = matches!(
        verify_observability_rank(&[0.9, 0.0, 0.0, 0.8], &[1.0, 0.0], 2, 1, 1.0e-10),
        Err(RuntimeControlError::UnobservableSystem { .. })
    );
    assert!(h1 && h2 && h3);

    println!(
        "E4_CONTROL_RUNTIME_OK case=e4.control_runtime seed=0 omega_end={w1:.4} duty_a={:.6} replay_exact={replay_exact} hostile_refused=3/3",
        d1[0]
    );
}

#[test]
fn pass1_regressions_fdi_debounce_gating_mtpa_infeasible_refusal_and_roa_escape_box() {
    // 1. FDI debounce gating on KalmanObserver2: a single huge +1000.0 spike with trigger_count=3
    //    must be GATED (held open-loop) so x_hat is NOT poisoned, and recovers on the next good sample!
    let dt = 0.001;
    let a = [[1.0, dt], [0.0, 1.0]];
    let b = [0.5 * dt * dt, dt];
    let c = [1.0, 0.0];
    let q = [[1.0e-6, 0.0], [0.0, 1.0e-3]];
    let r_var = 1.0e-4;
    let p0 = [[0.1, 0.0], [0.0, 10.0]];
    let mut kf = KalmanObserver2::new("enc_fdi", a, b, c, q, r_var, p0, 25.0, 3).unwrap();
    let mut x_true = [0.0_f64, 20.0_f64];
    for k in 0..100 {
        x_true = [x_true[0] + dt * x_true[1], x_true[1]];
        kf.step(0.0, x_true[0], SuperdenseTimestamp { time_ns: (k as u64) * 1_000_000, micro_step: 0 }).unwrap();
    }
    // Single massive +1000.0 spike (1 < trigger_count=3): must NOT corrupt x_hat or trip isolation!
    x_true = [x_true[0] + dt * x_true[1], x_true[1]];
    let (spike_out, spike_nis) = kf
        .step(0.0, x_true[0] + 1000.0, SuperdenseTimestamp { time_ns: 100_000_000, micro_step: 0 })
        .unwrap();
    assert!(spike_nis > 25.0);
    assert!(
        (spike_out[0] - x_true[0]).abs() < 0.05 && (spike_out[1] - x_true[1]).abs() < 0.5,
        "suspect glitch sample must be gated, not fused into x_hat: got {spike_out:?} vs true {x_true:?}"
    );
    assert!(!kf.is_isolated());
    // Next healthy sample resets debounce and keeps accurate tracking:
    x_true = [x_true[0] + dt * x_true[1], x_true[1]];
    let (recov_out, _recov_nis) = kf
        .step(0.0, x_true[0], SuperdenseTimestamp { time_ns: 101_000_000, micro_step: 0 })
        .unwrap();
    assert!((recov_out[0] - x_true[0]).abs() < 0.05);
    // 3 consecutive huge +1000.0 spikes MUST reliably isolate (previously failed when sample 1 pulled x_hat to +1000!):
    for k in 102..104 {
        x_true = [x_true[0] + dt * x_true[1], x_true[1]];
        assert!(kf.step(0.0, x_true[0] + 1000.0, SuperdenseTimestamp { time_ns: (k as u64) * 1_000_000, micro_step: 0 }).is_ok());
    }
    x_true = [x_true[0] + dt * x_true[1], x_true[1]];
    assert!(matches!(
        kf.step(0.0, x_true[0] + 1000.0, SuperdenseTimestamp { time_ns: 104_000_000, micro_step: 0 }),
        Err(RuntimeControlError::SensorFaultIsolated(_))
    ));

    // 2. AnglePllObserver debounce gating: single +1.5 rad spike must not corrupt omega_hat:
    let mut pll = AnglePllObserver::new("res_fdi", 120.0, 3600.0, dt, 0.35, 3).unwrap();
    for k in 0..200 {
        pll.update(50.0 * (k as f64) * dt, SuperdenseTimestamp { time_ns: (k as u64) * 1_000_000, micro_step: 0 }).unwrap();
    }
    let omega_before = pll.omega_hat_rad_s();
    let (_, omega_after_spike, _) = pll
        .update(50.0 * 200.0 * dt + 1.5, SuperdenseTimestamp { time_ns: 200_000_000, micro_step: 0 })
        .unwrap();
    assert!(
        (omega_after_spike - omega_before).abs() < 1.0e-12,
        "PLL must gate suspect spike instead of corrupting omega_hat: before={omega_before}, after={omega_after_spike}"
    );

    // 3. MTPA/FW must fail closed when voltage ellipse is infeasible within I_max:
    let ipm = IpmsmParameters {
        pole_pairs: 4,
        lambda_pm_wb: 0.12,
        ld_h: 0.0008,
        lq_h: 0.0020,
        rs_ohm: 0.08,
        i_max_a: 100.0,
    };
    // At omega_e = 5000 rad/s, min back-EMF at i_d = -100 A is 5000 * (0.12 - 0.08) = 200 V >> v_max = 10 V!
    assert!(matches!(
        allocate_mtpa_field_weakening(&ipm, 10.0, 5000.0, 10.0, &mut || false),
        Err(RuntimeControlError::InvalidParameter(_))
    ));

    // 4. Saturated loop audit must refuse escape_radius <= sqrt(2) * operating_radius (corner of operating box):
    let bad_escape = SaturatedLoopAuditSpec {
        a: [[0.8, 0.0], [0.0, 0.8]],
        b: [0.5, 0.0],
        k_gain: [0.2, 0.0],
        u_max: 1.0,
        delay_steps: 0,
        quantizer_lsb: None,
        operating_radius: 10.0,
        escape_radius: 12.0, // <= sqrt(2) * 10 = 14.142!
        settling_radius: 0.1,
        horizon_steps: 20,
    };
    assert!(matches!(
        audit_saturated_closed_loop(&bad_escape, &mut || false),
        Err(RuntimeControlError::InvalidParameter(_))
    ));

    // 5. Pass-2 regression: trimmed duplicate task_id refused in MultirateClock, and
    //    ultra-small SPD P0 covariance (1e-170) admitted in KalmanObserver2 without underflow.
    assert!(matches!(
        MultirateClock::new(vec![
            MultirateTaskSpec { task_id: "curr".into(), period_ns: 100_000, priority: 0 },
            MultirateTaskSpec { task_id: " curr ".into(), period_ns: 200_000, priority: 1 },
        ]),
        Err(RuntimeControlError::InvalidParameter(_))
    ));
    let tiny_kf = KalmanObserver2::new(
        "tiny_spd",
        [[1.0, 0.001], [0.0, 1.0]],
        [0.0, 0.001],
        [1.0, 0.0],
        [[1.0e-170, 0.0], [0.0, 1.0e-170]],
        1.0e-6,
        [[1.0e-170, 0.5e-170], [0.5e-170, 1.0e-170]],
        16.0,
        3,
    );
    assert!(tiny_kf.is_ok(), "scale-free SPD check should admit tiny valid P0 covariance");
}
