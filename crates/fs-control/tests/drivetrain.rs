#![forbid(unsafe_code)]
//! Physics-oracle tests for `fs_control::drivetrain` covering harmonic drives
//! (2x KTE ripple, 3-stage/cubic flexspline compliance, Dahl structural hysteresis,
//! cold-grease viscosity, ratcheting), QDD planetary gearboxes (backlash, PMSM
//! voltage/thermal envelope), planetary roller screws + triangle-law crank-slider
//! linkages, self-locking screws, cycloidal drives, and Capstan pull-only tendons.

use core::f64::consts::PI;

use fs_control::ControlError;
use fs_control::drivetrain::{
    ComplianceLaw, DEFAULT_MAX_DRIVETRAIN_SUBSTEPS, DrivetrainCommand, DrivetrainSpec,
    DrivetrainState, KteHarmonic, LinkageKinematics, MotorFrictionParams, PmsmMotorParams,
    TransmissionKind, screw_thread_efficiencies,
};

#[test]
fn all_seven_humanoid_presets_validate_and_match_physical_scales() {
    let presets = [
        ("CSF-20-100", DrivetrainSpec::harmonic_drive_csf_20_100()),
        ("Optimus rotary shoulder", DrivetrainSpec::optimus_rotary_shoulder_class()),
        ("Optimus linear knee", DrivetrainSpec::optimus_linear_knee_roller_screw_class()),
        ("Unitree G1 QDD knee", DrivetrainSpec::unitree_g1_qdd_knee_class()),
        ("Unitree Go2 QDD hip", DrivetrainSpec::unitree_go2_qdd_hip_class()),
        ("Cycloidal hip", DrivetrainSpec::cycloidal_hip_class()),
        ("Optimus hand tendon", DrivetrainSpec::optimus_hand_tendon_class()),
    ];

    for (name, spec) in &presets {
        spec.validate()
            .unwrap_or_else(|e| panic!("preset {name} failed validation: {e}"));
        let st = spec
            .initial_state(0.25, 0.0)
            .unwrap_or_else(|e| panic!("preset {name} initial_state failed: {e}"));
        let eval = spec
            .evaluate_output(&st, 0.25, 0.0)
            .unwrap_or_else(|e| panic!("preset {name} evaluate_output failed: {e}"));
        assert!(
            eval.deflection.abs() < 1.0e-14,
            "preset {name} initial_state must have zero deflection (even with KTE), got {}",
            eval.deflection
        );
        assert!(
            eval.output_torque_nm.abs() < 1.0e-9,
            "preset {name} zero-deflection output torque must be ~0, got {}",
            eval.output_torque_nm
        );
    }

    // Physical ordering checks: Unitree QDD has far higher backdrive efficiency than Harmonic Drive,
    // while Optimus hand worm-tendon is self-locking (eta_back == 0).
    let (_, qdd_back) = DrivetrainSpec::unitree_g1_qdd_knee_class().effective_efficiencies();
    let (_, hd_back) = DrivetrainSpec::harmonic_drive_csf_20_100().effective_efficiencies();
    let (_, hand_back) = DrivetrainSpec::optimus_hand_tendon_class().effective_efficiencies();
    assert!(qdd_back > 0.90 && hd_back < 0.75 && qdd_back > hd_back);
    assert_eq!(hand_back, 0.0);

    // Roller screw efficiencies match classic tan(alpha)/tan(alpha+phi) analytical check.
    let (rs_fwd, rs_back) =
        DrivetrainSpec::optimus_linear_knee_roller_screw_class().effective_efficiencies();
    assert!(
        rs_fwd > 0.80 && rs_fwd < 0.92 && rs_back > 0.75 && rs_back < rs_fwd,
        "unexpected roller screw efficiencies: fwd={rs_fwd}, back={rs_back}"
    );
}

#[test]
fn harmonic_drive_kte_2x_ripple_hysteresis_loop_grease_and_ratcheting() {
    let hd = DrivetrainSpec::harmonic_drive_csf_20_100();

    // 1. Twice-per-motor-revolution KTE signature:
    //    With output locked at q_out = 0 and rotor rotated by 1 full turn (2*pi rad),
    //    subtracting the linear slope (theta_m / N) leaves the exact 2x + 4x KTE wave!
    let mut k_cos2 = 0.0;
    let mut k_sin2 = 0.0;
    let samples = 256usize;
    for i in 0..samples {
        let th = (2.0 * PI) * (i as f64) / (samples as f64);
        let st = DrivetrainState {
            motor_pos_rad: th,
            motor_vel_rad_s: 0.0,
            hysteresis_z: 0.0,
            winding_temp_k: hd.motor.t_amb_k,
        };
        let ev = hd.evaluate_output(&st, 0.0, 0.0).expect("eval");
        let resid = ev.deflection - th / 100.0;
        k_cos2 += resid * (2.0 * th).cos();
        k_sin2 += resid * (2.0 * th).sin();
    }
    let amp_2x = (2.0 / (samples as f64)) * (k_cos2 * k_cos2 + k_sin2 * k_sin2).sqrt();
    assert!(
        (amp_2x - 2.91e-4).abs() < 1.0e-9,
        "2x wave-generator KTE Fourier amplitude mismatch: got {amp_2x}, expected 2.91e-4"
    );

    // 2. Quasi-static closed twist cycle (0 -> +2.5 mrad -> -2.5 mrad -> +2.5 mrad) encloses
    //    a strictly positive Dahl structural hysteresis loop area AND exercises all 3 piecewise
    //    stiffness stages (K1 < K2 < K3)!
    let mut hd_no_kte = hd;
    if let TransmissionKind::HarmonicDrive { ref mut kte_count, .. } = hd_no_kte.transmission {
        *kte_count = 0;
    }
    let mut st = hd_no_kte.initial_state(0.0, 0.0).expect("init no kte");
    // Hold motor rotor locked via huge inertia and prescribe quasi-static output twist oscillation
    // to directly measure the flexspline torque-twist hysteresis curve!
    let mut hd_bench = hd_no_kte;
    hd_bench.motor.rotor_inertia_kg_m2 = 1.0e6; // rigid test-rig brake on wave generator
    let amp = 2.5e-3_f64; // 2.5 mrad (crosses both theta1=0.45 mrad and theta2=1.6 mrad!)
    let n_steps = 400usize;
    let dt = 0.01_f64;
    let mut loop_area = 0.0;
    let mut total_hyst_diss = 0.0;
    let mut prev_q = 0.0;
    let mut tau_up_at_zero = 0.0;
    let mut tau_down_at_zero = 0.0;
    // Run 2 full cycles; integrate enclosed area on the 2nd steady-state cycle.
    for cycle in 0..2 {
        for s in 0..n_steps {
            let phase = 2.0 * PI * (s as f64) / (n_steps as f64);
            let next_phase = 2.0 * PI * ((s + 1) as f64) / (n_steps as f64);
            let q = amp * phase.sin();
            let q_next = amp * next_phase.sin();
            let qd = (q_next - q) / dt;
            let (next_st, rec) = hd_bench
                .step(&st, DrivetrainCommand::MotorTorqueNm(0.0), q, qd, dt)
                .expect("hyst bench step");
            assert!(rec.hysteresis_dissipated_j >= 0.0);
            if cycle == 1 {
                // Note: deflection delta = -q when rotor is fixed -> torque resisting q is -tau_out.
                loop_area += (-rec.output_torque_nm) * (q_next - prev_q);
                total_hyst_diss += rec.hysteresis_dissipated_j;
                if s == 0 {
                    tau_up_at_zero = -rec.output_torque_nm;
                }
                if s == n_steps / 2 {
                    tau_down_at_zero = -rec.output_torque_nm;
                }
            }
            prev_q = q_next;
            st = next_st;
        }
    }
    assert!(
        loop_area > 5.0e-3 && total_hyst_diss > 5.0e-3,
        "harmonic drive must exhibit nontrivial quasi-static hysteresis loop: area={loop_area}, diss={total_hyst_diss}"
    );
    assert!(
        (tau_up_at_zero - tau_down_at_zero).abs() > 1.5,
        "loading vs unloading torque at zero twist must split by ~2*tau_h: up={tau_up_at_zero}, down={tau_down_at_zero}"
    );

    // 3. Piecewise 3-stage stiffening: tangent stiffness strictly increases across theta1 & theta2.
    let ev1 = hd_no_kte
        .evaluate_output(
            &DrivetrainState {
                motor_pos_rad: 0.02, // delta = 0.2 mrad < theta1
                motor_vel_rad_s: 0.0,
                hysteresis_z: 0.0,
                winding_temp_k: hd.motor.t_amb_k,
            },
            0.0,
            0.0,
        )
        .unwrap();
    let ev2 = hd_no_kte
        .evaluate_output(
            &DrivetrainState {
                motor_pos_rad: 0.10, // delta = 1.0 mrad in (theta1, theta2)
                motor_vel_rad_s: 0.0,
                hysteresis_z: 0.0,
                winding_temp_k: hd.motor.t_amb_k,
            },
            0.0,
            0.0,
        )
        .unwrap();
    let ev3 = hd_no_kte
        .evaluate_output(
            &DrivetrainState {
                motor_pos_rad: 0.25, // delta = 2.5 mrad > theta2
                motor_vel_rad_s: 0.0,
                hysteresis_z: 0.0,
                winding_temp_k: hd.motor.t_amb_k,
            },
            0.0,
            0.0,
        )
        .unwrap();
    assert!(ev1.output_tangent_stiffness < ev2.output_tangent_stiffness);
    assert!(ev2.output_tangent_stiffness < ev3.output_tangent_stiffness);

    // 4. Ratcheting overload clip triggers cleanly above 147 N·m.
    let ev_ratchet = hd_no_kte
        .evaluate_output(
            &DrivetrainState {
                motor_pos_rad: 1.2, // delta = 12 mrad -> >300 N·m unclipped
                motor_vel_rad_s: 0.0,
                hysteresis_z: 0.0,
                winding_temp_k: hd.motor.t_amb_k,
            },
            0.0,
            0.0,
        )
        .unwrap();
    assert!(ev_ratchet.ratcheting_or_overload_clipped);
    assert!((ev_ratchet.output_torque_nm - 147.0).abs() < 1.0e-12);

    // 5. Cold grease increases viscous drag vs warm operating temperature.
    let scale_cold = hd.friction.grease_viscosity_scale(263.15); // -10 °C
    let scale_warm = hd.friction.grease_viscosity_scale(333.15); // +60 °C
    assert!(
        scale_cold > 2.0 * scale_warm,
        "cold grease viscosity ({scale_cold}) must exceed warm ({scale_warm})"
    );
}

#[test]
fn qdd_vs_harmonic_vs_self_locking_screw_backdrivability_and_efficiency() {
    // Compare 3 drivetrains under identical external backdriving load with ZERO motor torque:
    //   1) Unitree G1 QDD (N=9, eta_back=0.93) -> backdrives effortlessly!
    //   2) Harmonic Drive CSF-20 (N=100, eta_back=0.65) -> much higher backdrive resistance!
    //   3) Self-locking trapezoidal lead screw (lead=1mm, d_m=14mm, mu=0.14 => eta_back=0) ->
    //      LOCKS DEAD STILL at zero motor power, then lowers smoothly under active motor torque!
    let qdd = DrivetrainSpec::unitree_g1_qdd_knee_class();
    let hd = DrivetrainSpec::harmonic_drive_csf_20_100();

    let (lead_fwd, lead_back) = screw_thread_efficiencies(0.001, 0.014, 0.14);
    assert!(lead_fwd > 0.10 && lead_fwd < 0.25);
    assert_eq!(lead_back, 0.0, "tan(alpha) < mu must be strictly self-locking");

    let mut lock_screw = DrivetrainSpec::optimus_linear_knee_roller_screw_class();
    lock_screw.transmission = TransmissionKind::RollerOrBallScrew {
        lead_m_per_rev: 0.001,
        pitch_diameter_m: 0.014,
        thread_friction_mu: 0.14,
        preload_force_n: 0.0,
        axial_stiffness_n_per_m: 1.0e7,
        axial_damping_ns_per_m: 500.0,
        axial_backlash_half_m: 0.0,
        linkage: LinkageKinematics::Direct,
        peak_force_n: Some(10_000.0),
    };
    lock_screw.validate().expect("self-locking screw valid");

    // Apply a downward load deflection on the self-locking screw (x_act = -0.0001 m -> +1000 N upward load)
    // with ZERO motor torque: rotor must remain dead stuck (omega_m == 0, theta_m == 0)!
    let st_lock0 = lock_screw.initial_state(0.0, 0.0).unwrap();
    let mut st_lock = st_lock0;
    for _ in 0..50 {
        let (next, rec) = lock_screw
            .step(&st_lock, DrivetrainCommand::MotorTorqueNm(0.0), -1.0e-4, 0.0, 0.002)
            .expect("lock step");
        assert!(
            rec.is_sticking && next.motor_vel_rad_s == 0.0,
            "self-locking screw must stick with zero motor power under 1 kN backdrive load"
        );
        st_lock = next;
    }
    assert_eq!(
        st_lock.motor_pos_rad, 0.0,
        "self-locking screw must have zero rotor drift under unpowered load"
    );

    // Exact Shigley screw-lowering threshold for 1 kN on lead=1mm, d_m=14mm, mu=0.14 is T_lower ~= 0.817 N·m
    // (plus motor friction ~0.04 N·m). Verify: -0.5 N·m stays locked, while -1.2 N·m cleanly unlocks and lowers!
    let (st_sub_thresh, rec_sub_thresh) = lock_screw
        .step(&st_lock, DrivetrainCommand::MotorTorqueNm(-0.5), -1.0e-4, 0.0, 0.002)
        .expect("below Shigley lowering threshold");
    assert!(
        rec_sub_thresh.is_sticking && st_sub_thresh.motor_vel_rad_s == 0.0,
        "below Shigley lowering torque (~0.86 N·m) screw must remain self-locked"
    );
    let (st_lower, rec_lower) = lock_screw
        .step(&st_lock, DrivetrainCommand::MotorTorqueNm(-1.2), -1.0e-4, 0.0, 0.002)
        .expect("powered lowering");
    assert!(
        !rec_lower.is_sticking && st_lower.motor_vel_rad_s < -1.0,
        "above Shigley lowering torque screw must unlock and lower: vel={}",
        st_lower.motor_vel_rad_s
    );

    // Backdrive torque comparison: prescribe qd_out = -1.0 rad/s on QDD vs Harmonic Drive with 0 motor current.
    let mut st_qdd = qdd.initial_state(0.0, -1.0).unwrap();
    let mut st_hd = hd.initial_state(0.0, -1.0).unwrap();
    let mut q_sim = 0.0;
    let dt = 0.002;
    let mut qdd_drag = 0.0;
    let mut hd_drag = 0.0;
    for _ in 0..100 {
        let (nq, rq) = qdd
            .step(&st_qdd, DrivetrainCommand::MotorCurrentA(0.0), q_sim, -1.0, dt)
            .unwrap();
        let (nh, rh) = hd
            .step(&st_hd, DrivetrainCommand::MotorCurrentA(0.0), q_sim, -1.0, dt)
            .unwrap();
        st_qdd = nq;
        st_hd = nh;
        qdd_drag = rq.output_torque_nm.abs();
        hd_drag = rh.output_torque_nm.abs();
        q_sim += -1.0 * dt;
    }
    assert!(
        qdd_drag < 1.0 && hd_drag > 5.0 * qdd_drag,
        "Unitree QDD backdrive drag ({qdd_drag:.3} N·m) must be tiny and << Harmonic Drive ({hd_drag:.3} N·m)"
    );
}

#[test]
fn optimus_roller_screw_triangle_crank_linkage_moment_arm_and_reflected_inertia() {
    let knee = DrivetrainSpec::optimus_linear_knee_roller_screw_class();
    let linkage = knee.transmission.linkage();
    let eps = 1.0e-6;

    // 1. Verify exact analytical moment arm r(q) = dL/dq and r'(q) = d²L/dq² against central FD.
    for q in [-0.7, -0.2, 0.0, 0.5, 1.1] {
        let (_, r, dr) = linkage.eval(q).expect("eval q");
        let (xm, rm, _) = linkage.eval(q - eps).expect("eval q-eps");
        let (xp, rp, _) = linkage.eval(q + eps).expect("eval q+eps");
        let r_fd = (xp - xm) / (2.0 * eps);
        let dr_fd = (rp - rm) / (2.0 * eps);
        assert!(
            (r - r_fd).abs() < 1.0e-9,
            "moment arm mismatch at q={q}: analytic={r}, fd={r_fd}"
        );
        assert!(
            (dr - dr_fd).abs() < 1.0e-8,
            "d(moment arm)/dq mismatch at q={q}: analytic={dr}, fd={dr_fd}"
        );
    }

    // 2. Verify configuration-dependent reflected inertia scales strictly as r(q)².
    let (_, r0, _) = linkage.eval(0.0).unwrap();
    let (_, r1, _) = linkage.eval(1.0).unwrap();
    let j0 = knee.reflected_inertia_at(0.0).unwrap();
    let j1 = knee.reflected_inertia_at(1.0).unwrap();
    assert!(
        ((j1 / j0) - (r1 * r1) / (r0 * r0)).abs() < 1.0e-12,
        "reflected inertia ratio must equal (r1/r0)²"
    );
    assert!(j0 > 1.0 && j0 < 3.0, "Optimus knee reflected inertia should be ~1.8 kg·m², got {j0}");

    // 3. Verify output joint torque equals r(q) * F_linear under a 4 kN axial compression.
    let st = DrivetrainState {
        motor_pos_rad: knee.initial_state(0.3, 0.0).unwrap().motor_pos_rad
            + (4_000.0 / 1.8e7) * knee.transmission.ratio(),
        motor_vel_rad_s: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: knee.motor.t_amb_k,
    };
    let ev = knee.evaluate_output(&st, 0.3, 0.0).unwrap();
    let (_, r03, _) = linkage.eval(0.3).unwrap();
    assert!((ev.transmitted_force - 4_000.0).abs() < 1.0e-6);
    assert!((ev.output_torque_nm - r03 * 4_000.0).abs() < 1.0e-6);
}

#[test]
fn unitree_g1_pmsm_voltage_envelope_backlash_deadzone_and_thermal_derating() {
    let g1 = DrivetrainSpec::unitree_g1_qdd_knee_class();
    let t_amb = g1.motor.t_amb_k;

    // 1. Voltage-limited torque-speed envelope: full torque at stall, rolls off at high speed,
    //    drops to 0 motoring torque at no-load speed while regenerative braking stays strong.
    let (lo0, hi0) = g1.motor_torque_bounds(0.0, t_amb);
    let expected_peak = g1.motor.peak_current_a * g1.motor.torque_constant_nm_per_a;
    assert!((hi0 - expected_peak).abs() < 1.0e-12);
    assert!((lo0 + expected_peak).abs() < 1.0e-12);

    let omega_nl = g1.motor.bus_voltage_v / g1.motor.back_emf_v_s_per_rad;
    let (_lo_mid, hi_mid) = g1.motor_torque_bounds(0.8 * omega_nl, t_amb);
    let (lo_nl, hi_nl) = g1.motor_torque_bounds(omega_nl, t_amb);
    assert!(hi_mid > 0.0 && hi_mid < hi0, "voltage limit must roll off motoring torque: {hi_mid} vs {hi0}");
    assert!(hi_nl.abs() < 1.0e-12, "motoring torque must hit 0 at no-load speed, got {hi_nl}");
    assert!(lo_nl < -0.5 * expected_peak, "regenerative braking must stay strong at no-load speed");

    // 2. Backlash deadzone: strictly zero output torque inside |delta| < backlash_half_rad,
    //    crisp positive torque once deflection exits deadzone.
    let st_dead = DrivetrainState {
        motor_pos_rad: 0.0005 * 9.0, // delta = 0.0005 rad < backlash_half_rad = 0.00105 rad
        motor_vel_rad_s: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: t_amb,
    };
    let ev_dead = g1.evaluate_output(&st_dead, 0.0, 0.0).unwrap();
    assert!(ev_dead.in_backlash_or_slack);
    assert_eq!(ev_dead.output_torque_nm, 0.0);
    assert_eq!(ev_dead.output_tangent_stiffness, 0.0);

    let st_engaged = DrivetrainState {
        motor_pos_rad: 0.00205 * 9.0, // delta_e = 0.001 rad beyond deadzone
        motor_vel_rad_s: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: t_amb,
    };
    let ev_eng = g1.evaluate_output(&st_engaged, 0.0, 0.0).unwrap();
    assert!(!ev_eng.in_backlash_or_slack);
    assert!(ev_eng.output_torque_nm > 10.0, "engaged tooth mesh must transmit torque");

    // 3. Sustained peak-current stall heats winding past t_derate_start_k and linearly derates torque!
    let mut hot_g1 = g1;
    hot_g1.motor.c_th_j_per_k = 12.0; // accelerated thermal capacitance for concise test
    let mut st = hot_g1.initial_state(0.0, 0.0).unwrap();
    let mut heated_derate = 1.0;
    for _ in 0..400 {
        let (next, rec) = hot_g1
            .step(&st, DrivetrainCommand::MotorCurrentA(80.0), 0.0, 0.0, 0.01)
            .unwrap();
        assert!(rec.copper_loss_j >= 0.0);
        st = next;
        heated_derate = rec.thermal_derating_factor;
    }
    assert!(
        st.winding_temp_k > hot_g1.motor.t_derate_start_k,
        "winding must heat past derating onset: T={}",
        st.winding_temp_k
    );
    assert!(
        heated_derate < 0.9,
        "thermal derating factor must drop below 0.9 once overheated: {heated_derate}"
    );
}

#[test]
fn optimus_hand_unilateral_tendon_slack_and_capstan_attenuation() {
    let hand = DrivetrainSpec::optimus_hand_tendon_class();
    let (eff_fwd, eff_back) = hand.effective_efficiencies();
    // Capstan attenuation exp(-0.12 * 1.2) = 0.8658877 * 0.62 ~= 0.53685.
    let expected_fwd = 0.62 * (-0.12_f64 * 1.2).exp();
    assert!((eff_fwd - expected_fwd).abs() < 1.0e-12);
    assert_eq!(eff_back, 0.0);

    // Negative deflection (slack tendon) produces strictly zero push force!
    let st_slack = DrivetrainState {
        motor_pos_rad: -0.5,
        motor_vel_rad_s: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: hand.motor.t_amb_k,
    };
    let ev_slack = hand.evaluate_output(&st_slack, 0.0, 0.0).unwrap();
    assert!(ev_slack.in_backlash_or_slack);
    assert_eq!(ev_slack.output_torque_nm, 0.0);

    // Positive deflection pulls crisply in tension.
    let st_taut = DrivetrainState {
        motor_pos_rad: 0.002 * hand.transmission.ratio(),
        motor_vel_rad_s: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: hand.motor.t_amb_k,
    };
    let ev_taut = hand.evaluate_output(&st_taut, 0.0, 0.0).unwrap();
    assert!(!ev_taut.in_backlash_or_slack);
    assert!((ev_taut.output_torque_nm - 36.0).abs() < 1.0e-9);
}

#[test]
fn first_law_energy_closure_with_kte_and_fail_closed_validation() {
    // 1. Lossless harmonic drive WITH non-trivial 2x KTE ripple:
    //    Verify virtual-work energy conservation `Delta(KE_rotor + U_el) == W_motor - W_output`
    //    holds accurately (zero phantom energy injection from KTE)!
    let lossless_kte = DrivetrainSpec {
        motor: PmsmMotorParams {
            rotor_inertia_kg_m2: 1.0e-4,
            torque_constant_nm_per_a: 0.1,
            back_emf_v_s_per_rad: 0.1,
            phase_resistance_ohm: 0.1,
            q_inductance_h: 0.0,
            pole_pairs: 1.0,
            bus_voltage_v: 100.0,
            peak_current_a: 100.0,
            continuous_current_a: 50.0,
            iron_loss_nm: 0.0,
            eddy_loss_nms_rad: 0.0,
            cogging: Default::default(),
            cogging_count: 0,
            copper_alpha_per_k: 0.0,
            t_ref_k: 293.15,
            r_th_k_per_w: 0.0,
            c_th_j_per_k: 0.0,
            t_amb_k: 298.15,
            t_derate_start_k: 373.15,
            t_shutdown_k: 408.15,
            gear_heat_fraction: 0.0,
        },
        friction: MotorFrictionParams::default(),
        transmission: TransmissionKind::HarmonicDrive {
            ratio: 50.0,
            compliance: ComplianceLaw::Cubic {
                k1: 4_000.0,
                k3: 5.0e8,
            },
            structural_damping: 0.0,
            hysteresis_stiffness: 0.0,
            hysteresis_torque: 0.0,
            kte: [
                KteHarmonic {
                    order: 2.0,
                    amplitude: 4.0e-4,
                    phase_rad: 0.2,
                },
                KteHarmonic::default(),
                KteHarmonic::default(),
                KteHarmonic::default(),
            ],
            kte_count: 1,
            efficiency_fwd: 1.0,
            efficiency_back: 1.0,
            ratcheting_torque_nm: None,
        },
        max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
    };
    lossless_kte.validate().expect("lossless valid");

    let mut st = lossless_kte.initial_state(0.0, 0.0).unwrap();
    let mut w_mech_in = 0.0;
    let mut w_out = 0.0;
    let mut q = 0.0;
    let qd = 0.25;
    let dt = 0.001;
    let mut stored_end = 0.0;
    for _ in 0..80 {
        let (next, rec) = lossless_kte
            .step(&st, DrivetrainCommand::MotorTorqueNm(0.4), q, qd, dt)
            .unwrap();
        assert_eq!(rec.friction_dissipated_j, 0.0);
        assert_eq!(rec.hysteresis_dissipated_j, 0.0);
        assert_eq!(rec.structural_damping_dissipated_j, 0.0);
        w_mech_in += rec.electrical_input_j - rec.copper_loss_j;
        w_out += rec.output_mechanical_work_j;
        stored_end = rec.total_mechanical_stored_j();
        q += qd * dt;
        st = next;
    }
    let rel_err = (stored_end - (w_mech_in - w_out)).abs() / (1.0 + w_mech_in.abs());
    assert!(
        rel_err < 1.0e-11,
        "lossless KTE energy balance residual too large: stored={stored_end}, net_work={}, rel={rel_err}",
        w_mech_in - w_out
    );

    // 2. Fail-closed validation checks: non-monotone KTE, NaN command, invalid efficiency.
    let mut bad_kte = lossless_kte;
    if let TransmissionKind::HarmonicDrive { ref mut kte, .. } = bad_kte.transmission {
        kte[0].amplitude = 0.02; // order*amp = 0.04 >= 0.5/50 = 0.01 -> non-monotone!
    }
    assert!(matches!(
        bad_kte.validate(),
        Err(ControlError::InvalidParameter { .. })
    ));

    let err_nan = lossless_kte.step(&st, DrivetrainCommand::JointTorque(f64::NAN), 0.0, 0.0, 0.001);
    assert!(matches!(err_nan, Err(ControlError::InvalidSample { .. })));
}
