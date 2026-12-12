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
    SharedDcBusSpec, TransmissionKind, screw_thread_efficiencies,
};
use fs_control::history::{HistoryBuffer, HistoryChannelSpec, HistoryInterp};

#[test]
fn all_seven_humanoid_presets_validate_and_match_physical_scales() {
    let presets = [
        ("CSF-20-100", DrivetrainSpec::harmonic_drive_csf_20_100()),
        ("Optimus rotary shoulder", DrivetrainSpec::optimus_rotary_shoulder_class()),
        ("Optimus linear knee", DrivetrainSpec::optimus_linear_knee_roller_screw_class()),
        ("Unitree G1 QDD knee", DrivetrainSpec::unitree_g1_qdd_knee_class()),
        ("Unitree Go2 QDD hip", DrivetrainSpec::unitree_go2_qdd_hip_class()),
        ("Cycloidal hip", DrivetrainSpec::cycloidal_hip_class()),
        ("Optimus hand tendon flexor", DrivetrainSpec::optimus_hand_tendon_class()),
        ("Optimus hand tendon extensor", DrivetrainSpec::optimus_hand_tendon_extensor_class()),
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
            motor_current_a: 0.0,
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
                motor_current_a: 0.0,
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
                motor_current_a: 0.0,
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
                motor_current_a: 0.0,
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
                motor_current_a: 0.0,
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
        motor_current_a: 0.0,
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

    // 1. Voltage-limited torque-speed envelope + soft magnetic iron saturation:
    //    full saturated torque at stall, rolls off at high speed along exact dq voltage circle,
    //    drops to 0 motoring torque at no-load speed while regenerative braking stays strong.
    let (lo0, hi0) = g1.motor_torque_bounds(0.0, t_amb);
    let linear_peak = g1.motor.peak_current_a * g1.motor.torque_constant_at(t_amb);
    let sat_peak = g1.motor.em_torque_from_current_at(g1.motor.peak_current_a, t_amb);
    assert!(
        sat_peak < linear_peak && sat_peak > 0.75 * linear_peak,
        "Unitree G1 M107 peak torque should show ~15-20% soft magnetic saturation: {sat_peak} vs linear {linear_peak}"
    );
    assert!((hi0 - sat_peak).abs() < 1.0e-12);
    assert!((lo0 + sat_peak).abs() < 1.0e-12);

    let omega_nl = g1.motor.bus_voltage_v / g1.motor.back_emf_at(t_amb);
    let (_lo_mid, hi_mid) = g1.motor_torque_bounds(0.8 * omega_nl, t_amb);
    let (lo_nl, hi_nl) = g1.motor_torque_bounds(omega_nl, t_amb);
    let r_amb = g1.motor.resistance_at(t_amb);
    let xq_nl = g1.motor.pole_pairs * omega_nl * g1.motor.q_inductance_h;
    let expected_i_lo_nl =
        (-2.0 * r_amb * g1.motor.bus_voltage_v / (r_amb * r_amb + xq_nl * xq_nl))
            .clamp(-g1.motor.peak_current_a, g1.motor.peak_current_a);
    let expected_tau_lo_nl = g1.motor.em_torque_from_current_at(expected_i_lo_nl, t_amb);
    assert!(hi_mid > 0.0 && hi_mid < hi0, "voltage limit must roll off motoring torque: {hi_mid} vs {hi0}");
    assert!(hi_nl.abs() < 1.0e-12, "motoring torque must hit 0 at no-load speed, got {hi_nl}");
    assert!(
        lo_nl < -1.0 && (lo_nl - expected_tau_lo_nl).abs() < 1.0e-10,
        "exact i_d=0 dq voltage circle braking at no-load speed mismatch: got {lo_nl}, expected {expected_tau_lo_nl}"
    );

    // 2. Backlash deadzone: strictly zero output torque inside |delta| < backlash_half_rad,
    //    crisp positive torque once deflection exits deadzone.
    let st_dead = DrivetrainState {
        motor_pos_rad: 0.0005 * 9.0, // delta = 0.0005 rad < backlash_half_rad = 0.00105 rad
        motor_vel_rad_s: 0.0,
        motor_current_a: 0.0,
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
        motor_current_a: 0.0,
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
fn optimus_hand_unilateral_tendon_slack_capstan_and_antagonistic_pair() {
    let flexor = DrivetrainSpec::optimus_hand_tendon_class();
    let extensor = DrivetrainSpec::optimus_hand_tendon_extensor_class();
    let (eff_fwd, eff_back) = flexor.effective_efficiencies();
    // Capstan attenuation exp(-0.12 * 1.2) = 0.8658877 * 0.62 ~= 0.53685.
    let expected_fwd = 0.62 * (-0.12_f64 * 1.2).exp();
    assert!((eff_fwd - expected_fwd).abs() < 1.0e-12);
    assert_eq!(eff_back, 0.0);

    // Negative deflection (slack tendon) produces strictly zero push force!
    let st_slack = DrivetrainState {
        motor_pos_rad: -0.5,
        motor_vel_rad_s: 0.0,
        motor_current_a: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: flexor.motor.t_amb_k,
    };
    let ev_slack = flexor.evaluate_output(&st_slack, 0.0, 0.0).unwrap();
    assert!(ev_slack.in_backlash_or_slack);
    assert_eq!(ev_slack.output_torque_nm, 0.0);

    // Positive 2 mm cable stretch produces 36 N cable tension -> +0.36 N·m torque via 10 mm finger pulley!
    let st_taut = DrivetrainState {
        motor_pos_rad: 0.002 * flexor.transmission.ratio(),
        motor_vel_rad_s: 0.0,
        motor_current_a: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: flexor.motor.t_amb_k,
    };
    let ev_taut = flexor.evaluate_output(&st_taut, 0.0, 0.0).unwrap();
    assert!(!ev_taut.in_backlash_or_slack);
    assert!((ev_taut.transmitted_force - 36.0).abs() < 1.0e-9);
    assert!((ev_taut.output_torque_nm - 0.36).abs() < 1.0e-9);

    // Antagonistic extensor with identical 2 mm cable stretch pulls in the OPPOSITE joint direction (-0.36 N·m),
    // and co-contracting both sums their joint stiffnesses (2 * k_cable * r_pulley²)!
    let ev_ext = extensor.evaluate_output(&st_taut, 0.0, 0.0).unwrap();
    assert!(!ev_ext.in_backlash_or_slack);
    assert!((ev_ext.transmitted_force - 36.0).abs() < 1.0e-9);
    assert!((ev_ext.output_torque_nm + 0.36).abs() < 1.0e-9);
    assert!((ev_taut.output_torque_nm + ev_ext.output_torque_nm).abs() < 1.0e-12);
    assert!(
        (ev_taut.output_tangent_stiffness + ev_ext.output_tangent_stiffness - 2.0 * 18_000.0 * 0.01 * 0.01).abs()
            < 1.0e-9
    );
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
            d_inductance_h: 0.0,
            pole_pairs: 1.0,
            bus_voltage_v: 100.0,
            peak_current_a: 100.0,
            continuous_current_a: 50.0,
            magnetic_saturation_current_a: 0.0,
            current_loop_bandwidth_hz: 0.0,
            max_field_weakening_current_a: 0.0,
            iron_loss_nm: 0.0,
            eddy_loss_nms_rad: 0.0,
            cogging: Default::default(),
            cogging_count: 0,
            copper_alpha_per_k: 0.0,
            magnet_alpha_per_k: 0.0,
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
        holding_brake_torque_nm: 0.0,
        motor_encoder_bits: 0,
        output_encoder_bits: 0,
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

#[test]
fn qdd_steady_speed_mesh_ripple_has_zero_spike_and_exact_lagrangian_energy_closure() {
    // Regression for fresh-eyes Bug 1: when a PlanetaryQdd spins at steady speed under load
    // with nonzero mesh-stiffness ripple, naive `(u_1 - u_0) / ddelta` spikes violently as
    // `ddelta -> 0`. The exact discrete product rule `r_bar * dU0/ddelta` + `-U0_bar * dr/dtheta`
    // eliminates spikes completely AND preserves first-law energy to < 1e-11!
    let lossless_qdd = DrivetrainSpec {
        motor: PmsmMotorParams {
            rotor_inertia_kg_m2: 1.4e-4,
            torque_constant_nm_per_a: 0.145,
            back_emf_v_s_per_rad: 0.145,
            phase_resistance_ohm: 0.14,
            q_inductance_h: 0.0,
            d_inductance_h: 0.0,
            pole_pairs: 21.0,
            bus_voltage_v: 100.0,
            peak_current_a: 100.0,
            continuous_current_a: 50.0,
            magnetic_saturation_current_a: 0.0,
            current_loop_bandwidth_hz: 0.0,
            max_field_weakening_current_a: 0.0,
            iron_loss_nm: 0.0,
            eddy_loss_nms_rad: 0.0,
            cogging: Default::default(),
            cogging_count: 0,
            copper_alpha_per_k: 0.0,
            magnet_alpha_per_k: 0.0,
            t_ref_k: 293.15,
            r_th_k_per_w: 0.0,
            c_th_j_per_k: 0.0,
            t_amb_k: 298.15,
            t_derate_start_k: 373.15,
            t_shutdown_k: 408.15,
            gear_heat_fraction: 0.0,
        },
        friction: MotorFrictionParams::default(),
        transmission: TransmissionKind::PlanetaryQdd {
            ratio: 9.0,
            compliance: ComplianceLaw::Cubic {
                k1: 12_000.0,
                k3: 0.0,
            },
            structural_damping: 0.0,
            backlash_half_rad: 0.0,
            efficiency_fwd: 1.0,
            efficiency_back: 1.0,
            mesh_ripple_order: 21.0,
            mesh_ripple_fraction: 0.05, // strong 5% mesh stiffness ripple!
            peak_torque_nm: None,
        },
        holding_brake_torque_nm: 0.0,
        motor_encoder_bits: 0,
        output_encoder_bits: 0,
        max_substeps: DEFAULT_MAX_DRIVETRAIN_SUBSTEPS,
    };

    // Start pre-loaded at 0.005 rad deflection (~60 N·m) and spin at steady speed qd = 4.0 rad/s
    // (omega_m = 36 rad/s -> 756 rad/s mesh ripple!) with matching motor torque 60/9 = 6.667 N·m.
    let mut st = DrivetrainState {
        motor_pos_rad: 0.005 * 9.0,
        motor_vel_rad_s: 36.0,
        motor_current_a: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: 298.15,
    };
    let e0 = 0.5 * lossless_qdd.motor.rotor_inertia_kg_m2 * st.motor_vel_rad_s * st.motor_vel_rad_s
        + lossless_qdd.evaluate_output(&st, 0.0, 4.0).unwrap().elastic_stored_j;
    let mut w_in = 0.0;
    let mut w_out = 0.0;
    let mut q = 0.0;
    let qd = 4.0;
    let dt = 0.001;
    let mut max_tau = 0.0_f64;
    let mut stored_end = e0;
    for _ in 0..100 {
        let (next, rec) = lossless_qdd
            .step(&st, DrivetrainCommand::MotorTorqueNm(60.0 / 9.0), q, qd, dt)
            .unwrap();
        max_tau = max_tau.max(rec.output_torque_nm.abs());
        w_in += rec.electrical_input_j - rec.copper_loss_j;
        w_out += rec.output_mechanical_work_j;
        stored_end = rec.total_mechanical_stored_j();
        q += qd * dt;
        st = next;
    }
    assert!(
        max_tau < 85.0,
        "steady-speed QDD mesh ripple must never spike (expected ~60-66 N·m, got {max_tau})"
    );
    let rel_err = ((stored_end - e0) - (w_in - w_out)).abs() / (1.0 + w_in.abs());
    assert!(
        rel_err < 1.0e-11,
        "QDD mesh-ripple discrete product rule energy closure failed: rel_err={rel_err:.3e}"
    );
}

#[test]
fn dahl_hysteresis_exact_first_law_energy_closure_and_pmsm_dq_rl_regen_physics() {
    // 1. Exact first-law thermodynamic closure with ACTIVE Dahl hysteresis (no other friction):
    //    `Delta(KE + U_el + U_hyst) + D_hyst == W_em - W_out` to < 1e-11!
    let mut hd_dahl = DrivetrainSpec::harmonic_drive_csf_20_100();
    hd_dahl.friction = MotorFrictionParams::default();
    hd_dahl.motor.iron_loss_nm = 0.0;
    hd_dahl.motor.eddy_loss_nms_rad = 0.0;
    hd_dahl.motor.cogging_count = 0;
    hd_dahl.motor.r_th_k_per_w = 0.0;
    hd_dahl.motor.current_loop_bandwidth_hz = 0.0;
    hd_dahl.motor.magnetic_saturation_current_a = 0.0;
    if let TransmissionKind::HarmonicDrive {
        ref mut structural_damping,
        ref mut efficiency_fwd,
        ref mut efficiency_back,
        ref mut ratcheting_torque_nm,
        ..
    } = hd_dahl.transmission
    {
        *structural_damping = 0.0;
        *efficiency_fwd = 1.0;
        *efficiency_back = 1.0;
        *ratcheting_torque_nm = None;
    }

    let mut st = hd_dahl.initial_state(0.0, 0.0).unwrap();
    let mut w_em = 0.0;
    let mut w_out = 0.0;
    let mut diss_hyst = 0.0;
    let mut q = 0.0;
    let dt = 0.001;
    let mut stored_end = 0.0;
    for k in 0..120 {
        let phase = (k as f64) * 0.15;
        let qd = 0.2 * phase.cos();
        let tau_m = 0.5 * phase.sin();
        let (next, rec) = hd_dahl
            .step(&st, DrivetrainCommand::MotorTorqueNm(tau_m), q, qd, dt)
            .unwrap();
        assert!(rec.hysteresis_dissipated_j >= 0.0);
        w_em += rec.electrical_input_j - rec.copper_loss_j;
        w_out += rec.output_mechanical_work_j;
        diss_hyst += rec.hysteresis_dissipated_j;
        stored_end = rec.total_mechanical_stored_j();
        q += qd * dt;
        st = next;
    }
    assert!(diss_hyst > 1.0e-3, "Dahl hysteresis must dissipate nontrivial energy: {diss_hyst}");
    let residual = ((stored_end + diss_hyst) - (w_em - w_out)).abs() / (1.0 + w_em.abs());
    assert!(
        residual < 1.0e-11,
        "Dahl hysteresis first-law energy balance residual too large: {residual:.3e}"
    );

    // 2. Exact dq-axis PMSM voltage circle + RL FOC current rise + overspeed diode regen!
    let g1 = DrivetrainSpec::unitree_g1_qdd_knee_class();
    let t_amb = g1.motor.t_amb_k;
    let r = g1.motor.resistance_at(t_amb);
    let omega_80 = 0.8 * (g1.motor.bus_voltage_v / g1.motor.back_emf_at(t_amb));
    let x_q = g1.motor.pole_pairs * omega_80 * g1.motor.q_inductance_h;
    let e_80 = g1.motor.back_emf_at(t_amb) * omega_80;
    let (i_lo, i_hi) = g1.motor.current_bounds(omega_80, t_amb);
    // Verify i_hi satisfies the exact voltage circle (R i + E)^2 + (X_q i)^2 == V_bus^2!
    let v_mag_sq = (r * i_hi + e_80).powi(2) + (x_q * i_hi).powi(2);
    assert!(
        (v_mag_sq - g1.motor.bus_voltage_v.powi(2)).abs() < 1.0e-6 || i_hi >= g1.motor.peak_current_a - 1e-9,
        "exact dq voltage circle violated: |V|^2={v_mag_sq}, V_bus^2={}",
        g1.motor.bus_voltage_v.powi(2)
    );
    assert!(i_lo < 0.0 && i_hi > 0.0);

    // Overspeed backdriving (> 1.15 * omega_nl) with 0 current request -> diode regen brakes rotor
    // and pushes net electrical energy BACK into DC bus (electrical_input_j < 0)!
    let omega_over = 1.15 * (g1.motor.bus_voltage_v / g1.motor.back_emf_at(t_amb));
    let st_over = DrivetrainState {
        motor_pos_rad: 0.0,
        motor_vel_rad_s: omega_over,
        motor_current_a: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: t_amb,
    };
    let (st_regen, rec_regen) = g1
        .step(&st_over, DrivetrainCommand::MotorCurrentA(0.0), 0.0, omega_over / 9.0, 0.001)
        .unwrap();
    assert!(
        rec_regen.voltage_limited && st_regen.motor_current_a < -1.0,
        "overspeed must trigger regenerative braking current, got i={}",
        st_regen.motor_current_a
    );
    assert!(
        rec_regen.electrical_input_j < 0.0,
        "overspeed regenerative braking must return net energy to DC bus: E_elec={}",
        rec_regen.electrical_input_j
    );

    // Inductive RL FOC current rise: over a 0.1 ms step, current ramps smoothly (< 100% of step)
    // and stores exact magnetic energy 0.5 * L_q * i^2!
    let st0 = g1.initial_state(0.0, 0.0).unwrap();
    let (st_rise, rec_rise) = g1
        .step(&st0, DrivetrainCommand::MotorCurrentA(50.0), 0.0, 0.0, 1.0e-4)
        .unwrap();
    assert!(
        st_rise.motor_current_a > 5.0 && st_rise.motor_current_a < 45.0,
        "1.5 kHz RL current loop must ramp over 0.1 ms, got i={}",
        st_rise.motor_current_a
    );
    let expected_u_ind = 0.5 * g1.motor.q_inductance_h * st_rise.motor_current_a * st_rise.motor_current_a;
    assert!((rec_rise.inductor_magnetic_j - expected_u_ind).abs() < 1.0e-12);

    // 3. Sticking iron-loss accounting (Bug 3 regression): pure iron_loss_nm stopping a slow rotor
    //    never over-books core_loss_j beyond actual rotor kinetic energy!
    let mut iron_only = g1;
    iron_only.friction = MotorFrictionParams::default();
    iron_only.motor.iron_loss_nm = 1.0;
    iron_only.motor.eddy_loss_nms_rad = 0.0;
    iron_only.motor.cogging_count = 0;
    let st_slow = DrivetrainState {
        motor_pos_rad: 0.0,
        motor_vel_rad_s: 0.1,
        motor_current_a: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: t_amb,
    };
    let ke_init = 0.5 * iron_only.motor.rotor_inertia_kg_m2 * 0.01;
    let (st_stop, rec_stop) = iron_only
        .step(&st_slow, DrivetrainCommand::MotorCurrentA(0.0), 0.0, 0.0, 0.002)
        .unwrap();
    assert!(rec_stop.is_sticking && st_stop.motor_vel_rad_s == 0.0);
    assert!(
        rec_stop.core_loss_j <= ke_init * 1.01,
        "sticking iron loss ({}) must not exceed initial KE ({ke_init})",
        rec_stop.core_loss_j
    );
}

#[test]
fn encoder_quantization_and_history_buffer_can_bus_delay_integration() {
    // Combine realistic 14-bit magnetic motor encoder quantization with FrankenSim's existing
    // `fs_control::history::HistoryBuffer` modeling a 2 ms EtherCAT/CAN command delay!
    let hd_ideal = DrivetrainSpec::optimus_rotary_shoulder_class();
    let hd_14bit = hd_ideal.with_encoder_bits(14, 14);
    hd_14bit.validate().expect("14-bit encoder valid");

    // A tiny target shift below half a 14-bit motor tick (~1.9e-4 rad motor -> 1.9e-6 rad output)
    // is invisible to the quantized motor encoder while visible to the ideal encoder.
    let st0 = hd_14bit.initial_state(0.0, 0.0).unwrap();
    let tiny_q = 1.0e-6;
    let st_tiny = DrivetrainState {
        motor_pos_rad: tiny_q * 100.0, // 1.0e-4 rad < half of 2*pi/16384 = 1.917e-4 rad!
        ..st0
    };
    let cmd_hold = DrivetrainCommand::MotorEncoderPd {
        target_q: 0.0,
        target_qd: 0.0,
        kp_joint: 800.0,
        kd_joint: 0.0,
        ff_torque: 0.0,
    };
    let (_, rec_ideal) = hd_ideal.step(&st_tiny, cmd_hold, 0.0, 0.0, 0.001).unwrap();
    let (_, rec_quant) = hd_14bit.step(&st_tiny, cmd_hold, 0.0, 0.0, 0.001).unwrap();
    assert!(
        rec_ideal.motor_current_a.abs() > 1.0e-6 && rec_quant.motor_current_a.abs() < 1.0e-12,
        "14-bit encoder deadband should quantize sub-LSB error to zero: ideal={}, quant={}",
        rec_ideal.motor_current_a,
        rec_quant.motor_current_a
    );

    // 2 ms CAN-bus transport delay using `HistoryBuffer` feeding torque commands into Unitree G1 QDD:
    let spec = HistoryChannelSpec::new(1, 16, 0.002, 0.0, 0.0, HistoryInterp::ZeroOrderHold).unwrap();
    let mut bus = HistoryBuffer::new(spec, 0.0, &[0.0]).unwrap();
    let g1 = DrivetrainSpec::unitree_g1_qdd_knee_class();
    let mut st = g1.initial_state(0.0, 0.0).unwrap();
    let mut delayed_cmd = [0.0_f64; 1];
    let dt = 0.001;
    let mut tau_before_arrival = 0.0;
    let mut tau_after_arrival = 0.0;
    for step_idx in 1..=6 {
        let t = (step_idx as f64) * dt;
        // Command steps to 40 N·m at t = 1 ms; with 2 ms delay it arrives at t = 3 ms!
        bus.insert(t, &[40.0]).unwrap();
        bus.read_delayed(t, &mut delayed_cmd).unwrap();
        let (next, rec) = g1
            .step(&st, DrivetrainCommand::JointTorque(delayed_cmd[0]), 0.0, 0.0, dt)
            .unwrap();
        st = next;
        if step_idx == 2 {
            tau_before_arrival = rec.motor_em_torque_nm.abs();
        }
        if step_idx == 5 {
            tau_after_arrival = rec.motor_em_torque_nm.abs();
        }
    }
    assert!(
        tau_before_arrival < 1.0e-9 && tau_after_arrival > 3.0,
        "2 ms CAN delay must hold 0 torque before arrival ({tau_before_arrival}) and fire after ({tau_after_arrival})"
    );
}

#[test]
fn full_presets_first_law_energy_closure_cogging_conservation_and_rl_bus_sag() {
    // 1. Exact First-Law electromechanical energy balance (`< 1e-11`) on FULL realistic presets
    //    with ALL nonlinearities active simultaneously (cogging, KTE, cubic/3-stage compliance,
    //    Dahl hysteresis, Stribeck + grease + iron/eddy + asymmetric load friction, saturation,
    //    and dynamic RL FOC current) INCLUDING zero-crossing stick-slip reversals!
    let full_presets = [
        ("harmonic_csf_20_100", DrivetrainSpec::harmonic_drive_csf_20_100(), 18.0, 0.35),
        ("optimus_rotary_shoulder", DrivetrainSpec::optimus_rotary_shoulder_class(), 22.0, 0.30),
        ("optimus_linear_knee", DrivetrainSpec::optimus_linear_knee_roller_screw_class(), 45.0, 0.40),
        ("unitree_g1_qdd_knee", DrivetrainSpec::unitree_g1_qdd_knee_class(), 25.0, 0.50),
        ("cycloidal_hip", DrivetrainSpec::cycloidal_hip_class(), 30.0, 0.25),
    ];
    for (name, spec, tau_amp, qd_amp) in full_presets {
        let mut st = spec.initial_state(0.0, 0.0).expect("init");
        let e0 = spec.motor.cogging_potential_j(st.motor_pos_rad);
        let mut e_prev = e0;
        let mut e_elec_tot = 0.0;
        let mut w_out_tot = 0.0;
        let mut diss_tot = 0.0;
        let mut stored_end = e0;
        let mut q = 0.0;
        let dt = 0.002;
        let mut saw_positive_vel = false;
        let mut saw_negative_vel = false;
        for k in 0..80 {
            let phase = (k as f64) * 0.14;
            let qd = qd_amp * phase.sin();
            let tau_cmd = tau_amp * (phase + 0.4).cos();
            let (next, rec) = spec
                .step(&st, DrivetrainCommand::JointTorque(tau_cmd), q, qd, dt)
                .unwrap_or_else(|e| panic!("{name} step {k} failed: {e}"));
            assert!(!rec.ratcheting_or_overload_clipped, "{name} should stay below overload clip");
            assert!(rec.friction_dissipated_j >= 0.0);
            assert!(rec.core_loss_j >= 0.0);
            assert!(rec.hysteresis_dissipated_j >= 0.0);
            assert!(rec.structural_damping_dissipated_j >= 0.0);
            assert!(rec.copper_loss_j >= 0.0);
            let e_now = rec.total_stored_j();
            let step_lhs = (e_now - e_prev) + rec.output_mechanical_work_j + rec.total_dissipated_j();
            let step_err = (step_lhs - rec.electrical_input_j).abs();
            assert!(
                step_err < 1.0e-11 * (1.0 + rec.electrical_input_j.abs() + rec.total_dissipated_j().abs()),
                "{name} step {k} energy mismatch: err={step_err:.3e}, lhs={step_lhs}, e_elec={}, w0={}, w1={}, stick={}, slack={}, d0={:.6e}",
                rec.electrical_input_j,
                st.motor_vel_rad_s,
                next.motor_vel_rad_s,
                rec.is_sticking,
                rec.in_backlash_or_slack,
                rec.transmission_deflection
            );
            e_prev = e_now;
            if next.motor_vel_rad_s > 0.5 {
                saw_positive_vel = true;
            }
            if next.motor_vel_rad_s < -0.5 {
                saw_negative_vel = true;
            }
            e_elec_tot += rec.electrical_input_j;
            w_out_tot += rec.output_mechanical_work_j;
            diss_tot += rec.total_dissipated_j();
            stored_end = rec.total_stored_j();
            q += qd * dt;
            st = next;
        }
        assert!(
            saw_positive_vel && saw_negative_vel,
            "{name} must cross zero velocity in both directions"
        );
        assert!(diss_tot > 1.0e-3, "{name} must have nontrivial total dissipation: {diss_tot}");
        let lhs = (stored_end - e0) + w_out_tot + diss_tot;
        let rel = (lhs - e_elec_tot).abs() / (1.0 + e_elec_tot.abs() + diss_tot.abs());
        assert!(
            rel < 1.0e-11,
            "{name} full-physics First-Law energy residual too large: lhs={lhs}, e_elec={e_elec_tot}, rel={rel:.3e}"
        );
    }

    // 2. Pure conservative cogging detent potential energy `U_cog(theta_m)` closes lossless
    //    free-spinning rotor energy `KE + U_cog` to < 1e-12!
    let mut cog_only = DrivetrainSpec::unitree_g1_qdd_knee_class();
    cog_only.friction = MotorFrictionParams::default();
    cog_only.motor.iron_loss_nm = 0.0;
    cog_only.motor.eddy_loss_nms_rad = 0.0;
    cog_only.motor.r_th_k_per_w = 0.0;
    cog_only.motor.current_loop_bandwidth_hz = 0.0;
    cog_only.motor.cogging[0].amplitude_nm = 0.25; // strong cogging detent
    if let TransmissionKind::PlanetaryQdd {
        ref mut structural_damping,
        ref mut efficiency_fwd,
        ref mut efficiency_back,
        ref mut backlash_half_rad,
        ..
    } = cog_only.transmission
    {
        *structural_damping = 0.0;
        *efficiency_fwd = 1.0;
        *efficiency_back = 1.0;
        *backlash_half_rad = 10.0; // decoupled free rotor
    }
    let mut st_cog = DrivetrainState {
        motor_pos_rad: 0.03,
        motor_vel_rad_s: 35.0,
        motor_current_a: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: cog_only.motor.t_amb_k,
    };
    let e_cog_0 = 0.5 * cog_only.motor.rotor_inertia_kg_m2 * st_cog.motor_vel_rad_s.powi(2)
        + cog_only.motor.cogging_potential_j(st_cog.motor_pos_rad);
    for _ in 0..100 {
        let (next, rec) = cog_only
            .step(&st_cog, DrivetrainCommand::MotorCurrentA(0.0), 0.0, 0.0, 0.001)
            .unwrap();
        let rel = (rec.total_mechanical_stored_j() - e_cog_0).abs() / (1.0 + e_cog_0);
        assert!(
            rel < 1.0e-12,
            "lossless cogging rotor energy KE+U_cog drifted: rel={rel:.3e}"
        );
        st_cog = next;
    }

    // 3. Sudden DC bus-voltage sag (48 V -> 20 V while carrying 50 A at speed):
    //    physical RL inductance L_q decays current smoothly instead of teleporting to 20 V steady state!
    let g1 = DrivetrainSpec::unitree_g1_qdd_knee_class();
    let omega_spin = 150.0;
    let (_, i_hi_20v) = g1.motor.current_bounds_with_bus(omega_spin, g1.motor.t_amb_k, 20.0);
    assert!(i_hi_20v < 25.0, "20 V bus at 150 rad/s should limit steady current well below 50 A");
    let st_pre_sag = DrivetrainState {
        motor_pos_rad: 0.0,
        motor_vel_rad_s: omega_spin,
        motor_current_a: 50.0,
        hysteresis_z: 0.0,
        winding_temp_k: g1.motor.t_amb_k,
    };
    let (st_after_sag, rec_sag) = g1
        .step_with_bus_and_sink(
            &st_pre_sag,
            DrivetrainCommand::MotorCurrentA(50.0),
            0.0,
            omega_spin / 9.0,
            5.0e-5, // 50 microseconds << L_q / R (~1 ms)
            Some(20.0),
            None,
        )
        .unwrap();
    assert!(rec_sag.voltage_limited);
    assert!(
        st_after_sag.motor_current_a < 50.0 && st_after_sag.motor_current_a > i_hi_20v + 5.0,
        "RL inductance must decay 50 A smoothly during 50 us bus sag (no teleportation to {i_hi_20v}): got {}",
        st_after_sag.motor_current_a
    );
}

#[cfg(feature = "component")]
mod component_tests {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_control::ControlError;
    use fs_control::drivetrain::{
        DrivetrainComponent, DrivetrainComponentMode, DrivetrainComponentState, DrivetrainSpec,
    };
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::PortKind;
    use fs_ports::component::Component;
    use fs_ports::component::conformance::{Case, check_component, check_port_tangent};
    use fs_system::SystemBuilder;
    use fs_system::elements::{
        Force, HeatCapacity, Mass, Motion, SignalClock, SignalSource, SourceAccount, Waveform,
    };

    fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            f(&Cx::new(
                gate,
                arena,
                StreamKey {
                    seed: 77,
                    kernel_id: 3,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        })
    }

    #[test]
    fn drivetrain_component_passes_conformance_and_composes_on_fs_system() {
        assert!(DrivetrainComponent::STATE_CHARTER.is_some());
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| {
            // 1. Conformance check across Harmonic Drive, Unitree QDD, and Optimus Roller Screw!
            let specs = [
                ("CSF-20-100", DrivetrainSpec::harmonic_drive_csf_20_100()),
                ("Unitree G1 QDD", DrivetrainSpec::unitree_g1_qdd_knee_class()),
                ("Optimus Knee Screw", DrivetrainSpec::optimus_linear_knee_roller_screw_class()),
            ];
            for (label, spec) in specs {
                let comp = DrivetrainComponent::new(spec, DrivetrainComponentMode::JointTorque)
                    .unwrap_or_else(|e| panic!("{label} component init failed: {e}"));
                let init = comp.initial_state(0.15, 0.25).expect("init state");
                // Advance 1 step so the drivetrain is at a loaded interior operating point
                // away from the `ddelta == 0` Dahl / backlash nonsmooth corner.
                let mut loaded = init;
                let mut warmup_out = [0.0; 3];
                comp.propose(&init, 0.002, &[48.0, -0.25, 298.15, 20.0], &mut loaded, &mut warmup_out, cx)
                    .expect("warmup step");
                let mut stale = comp.initial_state(-0.2, -0.5).expect("stale state");
                stale.drivetrain.winding_temp_k = 320.0;
                let case = Case {
                    state: &loaded,
                    stale: &stale,
                    dt_s: 0.002,
                    inputs: &[48.0, -0.25, 298.15, 20.0],
                };
                check_component(&comp, &case, cx)
                    .unwrap_or_else(|e| panic!("check_component failed for {label}: {e}"));
                check_port_tangent(&comp, &case, 1.0e-6, 1.0e-5, cx)
                    .unwrap_or_else(|e| panic!("check_port_tangent failed for {label}: {e}"));

                let mut words = Vec::new();
                assert!(comp.encode_state(&loaded, &mut words));
                assert_eq!(comp.decode_state(&words), Some(loaded));
                assert_eq!(comp.decode_state(&words[..3]), None);
            }

            // 2. Live bond-graph composition on `fs-system`:
            //    48 V DC bus + Harmonic Drive CSF-20-100 + 0.5 kg·m² arm inertia + 400 J/K thermal housing!
            let hd_comp = DrivetrainComponent::new(
                DrivetrainSpec::harmonic_drive_csf_20_100(),
                DrivetrainComponentMode::JointTorque,
            )
            .expect("hd comp");
            let hd_init = hd_comp.initial_state(0.0, 0.0).expect("hd init");

            let mut builder = SystemBuilder::new();
            let bus = builder
                .add_with_tangent(
                    "bus48v",
                    Force::in_domain(
                        PortKind::ElectricalVoltageCurrent,
                        Waveform::constant(48.0).unwrap(),
                    ),
                    SourceAccount::default(),
                )
                .unwrap();
            let housing = builder
                .add_with_tangent("housing", HeatCapacity::new(400.0).unwrap(), 298.15_f64)
                .unwrap();
            let arm = builder
                .add_with_tangent(
                    "arm",
                    Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, 0.5).unwrap(),
                    Motion {
                        position_m: 0.0,
                        velocity_m_s: 0.0,
                    },
                )
                .unwrap();
            let cmd = builder
                .add_with_tangent(
                    "cmd",
                    SignalSource::new(vec![Waveform::constant(25.0).unwrap()]).unwrap(),
                    SignalClock::default(),
                )
                .unwrap();
            let drive = builder
                .add_with_tangent("harmonic_drive", hd_comp, hd_init)
                .unwrap();

            let drive_elec = builder.port(drive, "electrical").unwrap();
            let drive_heat = builder.port(drive, "heat").unwrap();
            builder
                .common_effort(builder.port(bus, "p").unwrap(), &[drive_elec])
                .unwrap();
            builder
                .common_flow(
                    builder.port(arm, "p").unwrap(),
                    &[builder.port(drive, "shaft").unwrap()],
                )
                .unwrap();
            builder
                .common_effort(builder.port(housing, "heat").unwrap(), &[drive_heat])
                .unwrap();
            builder
                .signal(
                    builder.port(cmd, "output").unwrap(),
                    builder.port(drive, "command").unwrap(),
                )
                .unwrap();

            let mut sys = builder.seal().expect("valid bond-graph system");
            assert!(sys.guess(drive_elec, &[48.0]));
            assert!(sys.guess(drive_heat, &[298.15]));
            for _ in 0..20 {
                sys.step(0.001, cx).expect("step 1");
            }
            let cp = sys.checkpoint().expect("cp");
            for _ in 0..30 {
                sys.step(0.001, cx).expect("step 2");
            }
            let arm_end = *sys.state::<Motion>(arm).unwrap();
            let housing_temp_end = *sys.state::<f64>(housing).unwrap();
            let drive_end = *sys.state::<DrivetrainComponentState>(drive).unwrap();

            assert!(
                arm_end.velocity_m_s > 0.4 && arm_end.position_m > 0.01,
                "harmonic drive must accelerate 0.5 kg·m² arm on fs-system: pos={}, vel={}",
                arm_end.position_m,
                arm_end.velocity_m_s
            );
            assert!(
                (arm_end.position_m - drive_end.output_pos).abs() < 1.0e-12,
                "drivetrain tracked output_pos ({}) must stay kinematically locked to arm Mass position ({})",
                drive_end.output_pos,
                arm_end.position_m
            );
            assert!(
                housing_temp_end > 298.15 && drive_end.drivetrain.winding_temp_k > 298.15,
                "rejected drivetrain losses must heat housing ({housing_temp_end}) and winding ({})",
                drive_end.drivetrain.winding_temp_k
            );

            // 0-ULP checkpoint/restore replay on `fs-system`:
            sys.restore(&cp).expect("restore");
            for _ in 0..30 {
                sys.step(0.001, cx).expect("replay step");
            }
            assert_eq!(*sys.state::<Motion>(arm).unwrap(), arm_end);
            assert_eq!(*sys.state::<f64>(housing).unwrap(), housing_temp_end);
            assert_eq!(*sys.state::<DrivetrainComponentState>(drive).unwrap(), drive_end);
        });

        // Verify cancellation leaves state & outputs untouched.
        let hd_comp = DrivetrainComponent::new(
            DrivetrainSpec::harmonic_drive_csf_20_100(),
            DrivetrainComponentMode::JointTorque,
        )
        .unwrap();
        let old = hd_comp.initial_state(0.0, 0.0).unwrap();
        let stale = hd_comp.initial_state(0.5, 1.0).unwrap();
        gate.request();
        with_cx(&gate, |cx| {
            let mut next = stale;
            let mut out = [99.0; 3];
            assert_eq!(
                hd_comp.propose(&old, 0.001, &[48.0, 0.0, 298.15, 10.0], &mut next, &mut out, cx),
                Err(ControlError::Cancelled)
            );
            assert_eq!(next, stale);
            assert_eq!(out, [99.0; 3]);
        });
    }
}

#[test]
fn shared_dc_bus_thevenin_sag_regen_chopper_and_first_law_energy_closure() {
    // 1. Validate both humanoid pack presets and lookup by preset name.
    let opt = SharedDcBusSpec::optimus_52v_pack();
    let g1 = SharedDcBusSpec::unitree_g1_48v_pack();
    assert_eq!(SharedDcBusSpec::from_preset_name("optimus_52v_pack"), Some(opt));
    assert_eq!(SharedDcBusSpec::from_preset_name("unitree_g1_48v_pack"), Some(g1));
    assert_eq!(SharedDcBusSpec::from_preset_name("unknown_pack"), None);
    opt.validate().unwrap();
    g1.validate().unwrap();

    // 2. Motoring discharge: exact Thevenin quadratic voltage sag, Joule loss, SoC depletion,
    //    and exact First-Law energy closure (`|residual| < 1e-12`).
    let dt = 0.002;
    let st0 = g1.initial_state(0.80).unwrap();
    let v_oc0 = g1.open_circuit_voltage_v(0.80);
    let e_draw = 1_500.0 * dt; // 1.5 kW heavy multi-joint sprint surge
    let (st1, rec1) = g1.step(&st0, e_draw, dt).unwrap();
    assert!(!rec1.brownout_limited && !rec1.regen_clamped);
    assert!(
        rec1.bus_voltage_v < v_oc0 - 1.0 && rec1.pack_current_a > 25.0,
        "1.5 kW load must visibly sag 48 V pack: v_oc={v_oc0}, v_bus={}, i={}",
        rec1.bus_voltage_v,
        rec1.pack_current_a
    );
    assert!(
        (rec1.load_energy_j - e_draw).abs() < 1.0e-12,
        "unclamped discharge must deliver full requested energy"
    );
    assert!(st1.soc_fraction < st0.soc_fraction && rec1.pack_joule_loss_j > 0.0);
    assert!(
        rec1.energy_balance_residual_j().abs() < 1.0e-12,
        "discharge first-law residual too large: {:.3e}",
        rec1.energy_balance_residual_j()
    );

    // 3. Micro-load Citardauq numerical precision (no catastrophic cancellation at 1e-6 W):
    let e_tiny = 1.0e-6 * dt;
    let (_, rec_tiny) = g1.step(&st0, e_tiny, dt).unwrap();
    assert!(
        (rec_tiny.load_energy_j - e_tiny).abs() < 1.0e-18
            && rec_tiny.energy_balance_residual_j().abs() < 1.0e-18,
        "micro-load Citardauq precision lost: delivered={:.3e}, target={:.3e}, res={:.3e}",
        rec_tiny.load_energy_j,
        e_tiny,
        rec_tiny.energy_balance_residual_j()
    );

    // 4. Moderate regeneration: charges pack, lifts bus voltage, zero chopper loss, exact First Law.
    let e_regen_mod = -400.0 * dt;
    let (st_chg, rec_chg) = g1.step(&st1, e_regen_mod, dt).unwrap();
    assert!(!rec_chg.regen_clamped && !rec_chg.brownout_limited);
    assert!(rec_chg.bus_voltage_v > rec_chg.open_circuit_voltage_v);
    assert!(rec_chg.pack_current_a < 0.0 && st_chg.soc_fraction > st1.soc_fraction);
    assert!(rec_chg.brake_chopper_dissipated_j.abs() < 1.0e-12);
    assert!(
        rec_chg.energy_balance_residual_j().abs() < 1.0e-12,
        "moderate regen first-law residual too large: {:.3e}",
        rec_chg.energy_balance_residual_j()
    );

    // 5. Heavy landing regeneration exceeding BMS charge ceiling & clamp voltage -> engages brake chopper!
    let e_regen_heavy = -4_000.0 * dt;
    let (st_chop, rec_chop) = g1.step(&st1, e_regen_heavy, dt).unwrap();
    assert!(rec_chop.regen_clamped && !rec_chop.brownout_limited);
    assert!(
        (rec_chop.bus_voltage_v - g1.v_regen_clamp_v).abs() < 1.0e-9,
        "brake chopper must clamp bus voltage at v_regen_clamp_v ({}), got {}",
        g1.v_regen_clamp_v,
        rec_chop.bus_voltage_v
    );
    assert!(
        rec_chop.brake_chopper_dissipated_j > 3.0 * dt * 100.0,
        "chopper must burn excess regen power: {}",
        rec_chop.brake_chopper_dissipated_j
    );
    assert!(st_chop.soc_fraction > st1.soc_fraction);
    assert!(
        rec_chop.energy_balance_residual_j().abs() < 1.0e-11,
        "clamped regen first-law residual too large: {:.3e}",
        rec_chop.energy_balance_residual_j()
    );

    // 6. Extreme overpower demand exceeding Thevenin collapse & BMS discharge current -> brownout!
    let e_huge = 20_000.0 * dt;
    let (_, rec_brown) = g1.step(&st0, e_huge, dt).unwrap();
    assert!(rec_brown.brownout_limited);
    assert!(rec_brown.pack_current_a <= g1.max_discharge_current_a + 1.0e-9);
    assert!(rec_brown.bus_voltage_v >= g1.v_min_cutoff_v - 1.0e-9);
    assert!(rec_brown.load_energy_j < e_huge);
    assert!(
        rec_brown.energy_balance_residual_j().abs() < 1.0e-11,
        "brownout first-law residual too large: {:.3e}",
        rec_brown.energy_balance_residual_j()
    );

    // 7. Invalid inputs rejected cleanly without panic.
    let mut bad = g1;
    bad.internal_resistance_ohm = 0.0;
    assert!(matches!(bad.validate(), Err(ControlError::InvalidParameter { .. })));
    assert!(matches!(
        g1.initial_state(1.2),
        Err(ControlError::InvalidSample { .. })
    ));
    assert!(matches!(
        g1.step(&st0, f64::NAN, dt),
        Err(ControlError::InvalidSample { .. })
    ));
}

#[test]
fn foc_field_weakening_extends_qdd_speed_with_exact_dq_circle_and_first_law_closure() {
    // Compare pure MTPA (`max_field_weakening_current_a = 0`) vs active SPM FOC field weakening
    // (`max_field_weakening_current_a = 20 A`) on a Unitree G1 QDD knee at 135% of base no-load
    // speed (`omega_m = 1.35 * V_bus / K_e`), verifying:
    //   1. Exact dq voltage circle `(R i_d - X i_q)^2 + (R i_q + E + X i_d)^2 == V_bus^2`,
    //   2. Positive motoring torque above base speed ONLY with field weakening (MTPA forcibly brakes),
    //   3. Exact First-Law electromechanical energy closure (`< 1e-11`) including `i_d^2 R(T)` heat,
    //   4. BMS `motoring_throttle = 0.0` cuts motoring torque to zero while preserving passive regen!
    let g1_mtpa = DrivetrainSpec::unitree_g1_qdd_knee_class();
    let g1_fw = g1_mtpa.with_field_weakening_current_a(20.0);
    g1_fw.validate().expect("valid fw preset");

    let t_amb = g1_fw.motor.t_amb_k;
    let v_bus = g1_fw.motor.bus_voltage_v;
    let omega_nl = v_bus / g1_fw.motor.back_emf_at(t_amb);
    let omega_high = 1.35 * omega_nl;

    let (lo_mtpa, hi_mtpa) = g1_mtpa.motor.current_bounds(omega_high, t_amb);
    let (lo_fw, hi_fw) = g1_fw.motor.current_bounds(omega_high, t_amb);
    assert!(
        hi_mtpa < 0.0 && lo_mtpa == hi_mtpa,
        "MTPA at 1.35x base speed must be stuck in uncontrolled diode regen: ({lo_mtpa}, {hi_mtpa})"
    );
    assert!(
        hi_fw > 15.0,
        "20 A FOC field weakening must unlock >15 A positive motoring current at 1.35x speed: ({lo_fw}, {hi_fw})"
    );

    // Verify exact dq voltage circle on (i_d(i_q), i_q) for i_q = 12 A:
    let iq_test = 12.0;
    let id_test = g1_fw
        .motor
        .field_weakening_current_with_bus(omega_high, t_amb, v_bus, iq_test);
    assert!(id_test < -5.0 && id_test >= -20.0);
    let r = g1_fw.motor.resistance_at(t_amb);
    let x = g1_fw.motor.pole_pairs * omega_high * g1_fw.motor.q_inductance_h;
    let e = g1_fw.motor.back_emf_at(t_amb) * omega_high;
    let v_d = r * id_test - x * iq_test;
    let v_q = r * iq_test + e + x * id_test;
    let v_mag = (v_d * v_d + v_q * v_q).sqrt();
    assert!(
        (v_mag - v_bus).abs() < 1.0e-9,
        "field-weakened (i_d={id_test}, i_q={iq_test}) must lie exactly on V_bus={v_bus} circle, got {v_mag}"
    );

    // Step at 1.35x speed and verify First-Law energy closure (`< 1e-11`) & extra d-axis copper heating:
    let ratio = g1_fw.transmission.ratio();
    let qd_high = omega_high / ratio;
    let mut st = DrivetrainState {
        motor_pos_rad: 0.0,
        motor_vel_rad_s: omega_high,
        motor_current_a: 10.0,
        hysteresis_z: 0.0,
        winding_temp_k: t_amb,
    };
    let mut q = 0.0;
    let dt = 0.001;
    let mut prev_stored = 0.5 * g1_fw.motor.rotor_inertia_kg_m2 * st.motor_vel_rad_s * st.motor_vel_rad_s
        + g1_fw.motor.cogging_potential_j(st.motor_pos_rad)
        + 0.5 * g1_fw.motor.q_inductance_h * st.motor_current_a * st.motor_current_a;
    for _ in 0..20 {
        let (next, rec) = g1_fw
            .step(&st, DrivetrainCommand::MotorCurrentA(12.0), q, qd_high, dt)
            .unwrap();
        assert!(
            rec.field_weakening_current_a < -5.0 && rec.motor_em_torque_nm > 1.0,
            "field weakening must inject i_d < -5 A ({}) and deliver positive motoring torque ({})",
            rec.field_weakening_current_a,
            rec.motor_em_torque_nm
        );
        let stored_now = rec.total_stored_j();
        let residual =
            ((stored_now - prev_stored) + rec.total_dissipated_j() + rec.output_mechanical_work_j
                - rec.electrical_input_j)
                .abs();
        assert!(
            residual < 1.0e-11,
            "FOC field-weakening First-Law residual too large: {residual:.3e}"
        );
        prev_stored = stored_now;
        st = next;
        q += qd_high * dt;
    }

    // BMS motoring_throttle == 0.0 cuts motoring current to zero while leaving overspeed regen intact:
    let st_rest = g1_fw.initial_state(0.0, 0.0).unwrap();
    let (st_dead, rec_dead) = g1_fw
        .step_with_bus_sink_and_throttle(
            &st_rest,
            DrivetrainCommand::MotorCurrentA(45.0),
            0.0,
            0.0,
            dt,
            None,
            None,
            0.0,
        )
        .unwrap();
    assert!(
        rec_dead.motor_current_a.abs() < 1.0e-12
            && rec_dead.electrical_input_j.abs() < 1.0e-12
            && st_dead.motor_current_a.abs() < 1.0e-12
            && rec_dead.voltage_limited,
        "motoring_throttle == 0 must zero motoring draw cleanly: i={}, e={}",
        rec_dead.motor_current_a,
        rec_dead.electrical_input_j
    );
    let st_over = DrivetrainState {
        motor_pos_rad: 0.0,
        motor_vel_rad_s: omega_high,
        motor_current_a: 0.0,
        hysteresis_z: 0.0,
        winding_temp_k: t_amb,
    };
    let (_, rec_over) = g1_fw
        .step_with_bus_sink_and_throttle(
            &st_over,
            DrivetrainCommand::MotorCurrentA(0.0),
            0.0,
            qd_high,
            dt,
            None,
            None,
            0.0,
        )
        .unwrap();
    assert!(
        rec_over.electrical_input_j < 0.0 && rec_over.field_weakening_current_a == 0.0,
        "motoring_throttle == 0 at overspeed must still allow passive diode regen (e={}) with i_d=0",
        rec_over.electrical_input_j
    );
}

#[test]
fn ipm_saliency_mtpa_reluctance_torque_and_first_law_closure() {
    let ipm = DrivetrainSpec::unitree_h1_m107_ipm_knee_class();
    ipm.validate().expect("H1 M107 IPM preset valid");
    assert_eq!(
        DrivetrainSpec::from_preset_name("unitree_h1_m107_ipm_knee"),
        Some(ipm)
    );
    assert_eq!(DrivetrainSpec::from_preset_name("m107_knee"), Some(ipm));
    let spm = ipm.with_d_inductance_h(0.0);
    let t_amb = ipm.motor.t_amb_k;

    // 1. At identical stator current magnitude `|I|`, salient IPM MTPA (`L_d < L_q`, `i_d < 0`)
    //    must produce strictly higher electromagnetic torque than isotropic SPM (`i_d = 0`).
    let iq_ipm = 82.0;
    let id_ipm = ipm
        .motor
        .mtpa_d_current_with_cap(iq_ipm, t_amb, ipm.motor.max_field_weakening_current_a);
    assert!(id_ipm < -1.0, "IPM MTPA must inject negative i_d, got {id_ipm}");
    let i_mag = (iq_ipm * iq_ipm + id_ipm * id_ipm).sqrt();
    let tau_ipm = ipm.motor.em_torque_from_dq_at(id_ipm, iq_ipm, t_amb);
    let tau_spm = spm.motor.em_torque_from_current_at(i_mag, t_amb);
    assert!(
        tau_ipm > tau_spm,
        "IPM reluctance torque at |I|={i_mag:.2} A ({tau_ipm:.4} N·m) must beat SPM ({tau_spm:.4} N·m)"
    );

    // 1b. Regression for Wave 115 fresh-eyes Bugs #1 and #2:
    //     - `torque_bounds(0, T)` on salient IPM must capture full MTPA reluctance stall peak
    //       (> 15% above isotropic SPM peak, not `i_d = 0`!).
    //     - Requesting 99% of stall peak torque via `current_from_em_torque_mtpa` must hit
    //       within 1e-6 without early coarse-grid clipping!
    let (ipm_lo_0, ipm_hi_0) = ipm.motor.torque_bounds(0.0, t_amb);
    let (spm_lo_0, spm_hi_0) = spm.motor.torque_bounds(0.0, t_amb);
    assert!(
        (ipm_lo_0 + ipm_hi_0).abs() < 1.0e-12
            && ipm_hi_0 > spm_hi_0 * 1.15,
        "IPM stall torque_bounds ({ipm_lo_0:.3}, {ipm_hi_0:.3}) must exceed SPM ({spm_lo_0:.3}, {spm_hi_0:.3}) by >15%"
    );
    let near_peak_req = 0.99 * ipm_hi_0;
    let iq_near = ipm.motor.current_from_em_torque_mtpa(
        near_peak_req,
        t_amb,
        ipm.motor.max_field_weakening_current_a,
    );
    let id_near = ipm.motor.mtpa_d_current_with_cap(
        iq_near,
        t_amb,
        ipm.motor.max_field_weakening_current_a,
    );
    let tau_near = ipm.motor.em_torque_from_dq_at(id_near, iq_near, t_amb);
    assert!(
        (tau_near - near_peak_req).abs() < 1.0e-6,
        "99% peak IPM MTPA solve must not clip early: got {tau_near:.6}, want {near_peak_req:.6}"
    );

    // 2. For identical requested torque (18 N·m motor-side), IPM MTPA uses strictly less
    //    copper power `R (i_d² + i_q²)` than isotropic SPM.
    let tau_req = 18.0;
    let iq_req_ipm = ipm.motor.current_from_em_torque_mtpa(
        tau_req,
        t_amb,
        ipm.motor.max_field_weakening_current_a,
    );
    let id_req_ipm = ipm.motor.mtpa_d_current_with_cap(
        iq_req_ipm,
        t_amb,
        ipm.motor.max_field_weakening_current_a,
    );
    let tau_check = ipm.motor.em_torque_from_dq_at(id_req_ipm, iq_req_ipm, t_amb);
    assert!(
        (tau_check - tau_req).abs() < 1.0e-9,
        "MTPA inverse torque solve must close: got {tau_check}, want {tau_req}"
    );
    let iq_req_spm = spm.motor.current_from_em_torque_at(tau_req, t_amb);
    assert!(
        iq_req_ipm * iq_req_ipm + id_req_ipm * id_req_ipm < iq_req_spm * iq_req_spm,
        "IPM MTPA i²={} must be strictly less than SPM i²={}",
        iq_req_ipm * iq_req_ipm + id_req_ipm * id_req_ipm,
        iq_req_spm * iq_req_spm
    );

    // 3. Exact tilted IPM voltage ellipse check at high speed + exact First-Law closure across
    //    motoring, field weakening, and regenerative braking.
    let omega_hi = 225.0; // bemf = K_e(T) * 225 > 52 V bus!
    let (i_lo, i_hi) = ipm.motor.current_bounds(omega_hi, t_amb);
    assert!(
        i_hi > 5.0,
        "IPM field weakening must deliver positive motoring current above base speed: ({i_lo}, {i_hi})"
    );
    let id_hi = ipm
        .motor
        .field_weakening_current_with_bus(omega_hi, t_amb, ipm.motor.bus_voltage_v, i_hi);
    let r_t = ipm.motor.resistance_at(t_amb);
    let x_q = ipm.motor.pole_pairs * omega_hi * ipm.motor.q_inductance_h;
    let x_d = ipm.motor.pole_pairs * omega_hi * ipm.motor.effective_d_inductance_h();
    let bemf = ipm.motor.back_emf_at(t_amb) * omega_hi;
    let v_d = r_t * id_hi - x_q * i_hi;
    let v_q = r_t * i_hi + bemf + x_d * id_hi;
    let v_norm = (v_d * v_d + v_q * v_q).sqrt();
    assert!(
        v_norm <= ipm.motor.bus_voltage_v + 1.0e-6,
        "tilted IPM voltage ellipse must hold: |v|={v_norm:.6} <= {}",
        ipm.motor.bus_voltage_v
    );

    let mut st = ipm.initial_state(0.0, 12.0).unwrap();
    let mut q = 0.0;
    let mut max_rel_err = 0.0_f64;
    let dt = 0.001;
    let mut saw_fw = false;
    let mut saw_regen = false;
    for k in 0..45 {
        let phase = (k as f64) * 0.12;
        let qd = 12.0 + 6.5 * phase.sin();
        let cmd = DrivetrainCommand::JointTorque(140.0 * (phase + 0.2).cos());
        let e0 = ipm.evaluate_output(&st, q, qd).unwrap().elastic_stored_j
            + 0.5 * ipm.motor.rotor_inertia_kg_m2 * st.motor_vel_rad_s * st.motor_vel_rad_s
            + ipm.motor.cogging_potential_j(st.motor_pos_rad)
            + 0.5 * ipm.motor.q_inductance_h * st.motor_current_a * st.motor_current_a;
        let (next, rec) = ipm.step(&st, cmd, q, qd, dt).unwrap();
        assert!(!rec.ratcheting_or_overload_clipped, "IPM test stays below 360 N·m clip");
        if rec.field_weakening_current_a < -0.5 {
            saw_fw = true;
        }
        if rec.electrical_input_j < -1.0e-3 {
            saw_regen = true;
        }
        let e1 = rec.total_stored_j();
        let lhs = rec.electrical_input_j - rec.output_mechanical_work_j;
        let rhs = (e1 - e0) + rec.total_dissipated_j();
        let rel = (lhs - rhs).abs() / (1.0 + lhs.abs() + rhs.abs());
        max_rel_err = max_rel_err.max(rel);
        q += qd * dt;
        st = next;
    }
    assert!(saw_fw && saw_regen, "IPM profile must exercise both d-axis MTPA/FW and regen");
    assert!(
        max_rel_err < 1.0e-11,
        "IPM motoring/FW/regen First-Law energy residual must close: max_rel={max_rel_err:.3e}"
    );
}

#[test]
fn dead_battery_freewheeling_holding_brake_and_dual_encoder_torque_sensor() {
    // 1. Regression for fresh-eyes Bug A1: spinning QDD knee carrying live 40 A inductor current
    //    at high back-EMF (`omega_m = 250 rad/s`) hits `motoring_throttle = 0.0` (dead battery).
    //    Passive zero-vector / body-diode freewheeling must draw ZERO positive pack energy
    //    while decaying current cleanly to 0 A and closing First-Law energy to < 1e-11!
    let qdd = DrivetrainSpec::unitree_g1_qdd_knee_class();
    let mut st_live = qdd.initial_state(0.0, 250.0 / 9.0).unwrap();
    st_live.motor_current_a = 40.0;
    let e0 = qdd.evaluate_output(&st_live, 0.0, 250.0 / 9.0).unwrap().elastic_stored_j
        + 0.5 * qdd.motor.rotor_inertia_kg_m2 * st_live.motor_vel_rad_s * st_live.motor_vel_rad_s
        + qdd.motor.cogging_potential_j(st_live.motor_pos_rad)
        + 0.5 * qdd.motor.q_inductance_h * st_live.motor_current_a * st_live.motor_current_a;
    let (next_fw, rec_fw) = qdd
        .step_with_bus_sink_and_throttle(
            &st_live,
            DrivetrainCommand::MotorCurrentA(50.0),
            0.0,
            250.0 / 9.0,
            0.002,
            Some(44.0),
            None,
            0.0,
        )
        .unwrap();
    assert!(
        rec_fw.electrical_input_j <= 1.0e-12,
        "dead-battery freewheeling with live 40 A inductor current must draw <= 0 J, got {:.6e}",
        rec_fw.electrical_input_j
    );
    assert!(
        next_fw.motor_current_a.abs() < 1.0e-9,
        "inductor freewheel current must extinguish to 0 A cleanly, got {}",
        next_fw.motor_current_a
    );
    let e1 = rec_fw.total_stored_j();
    let rel_fw = ((rec_fw.electrical_input_j - rec_fw.output_mechanical_work_j)
        - ((e1 - e0) + rec_fw.total_dissipated_j()))
    .abs()
        / (1.0 + e0.abs() + e1.abs());
    assert!(
        rel_fw < 1.0e-11,
        "dead-battery freewheeling First-Law closure failed: rel={rel_fw:.3e}"
    );

    // 2. Power-off spring-applied electromagnetic holding brake (`DrivetrainCommand::BrakeHold`):
    //    Optimus rotary shoulder has 0.85 N·m motor-side brake (~85 N·m joint-side).
    //    - Under a ~50 N·m elastic preload (`delta ~ -2.4e-3 rad`), BrakeHold locks the rotor
    //      (`is_sticking == true`) at ZERO electrical power (`0.0 J`).
    //    - Under an overload (`~130+ N·m > 85 N·m`), the brake slips deterministically with
    //      exact mechanical dissipation and First-Law closure!
    let shoulder = DrivetrainSpec::optimus_rotary_shoulder_class();
    let mut st_hold = shoulder.initial_state(0.0, 0.0).unwrap();
    let (next_hold, rec_hold) = shoulder
        .step(&st_hold, DrivetrainCommand::BrakeHold, -0.0024, 0.0, 0.002)
        .unwrap();
    assert!(
        rec_hold.is_sticking
            && next_hold.motor_vel_rad_s == 0.0
            && rec_hold.electrical_input_j == 0.0,
        "BrakeHold below rating must stick rigidly at 0 W: sticking={}, w={}, e={}",
        rec_hold.is_sticking,
        next_hold.motor_vel_rad_s,
        rec_hold.electrical_input_j
    );
    assert!(
        rec_hold.output_torque_nm > 40.0,
        "BrakeHold must resist static ~50 N·m joint load, got {}",
        rec_hold.output_torque_nm
    );

    st_hold = shoulder.initial_state(0.0, 0.0).unwrap();
    let (next_slip, rec_slip) = shoulder
        .step(&st_hold, DrivetrainCommand::BrakeHold, -0.0065, 0.0, 0.002)
        .unwrap();
    assert!(
        !rec_slip.is_sticking
            && next_slip.motor_vel_rad_s < 0.0
            && rec_slip.electrical_input_j == 0.0
            && rec_slip.friction_dissipated_j > 0.0,
        "BrakeHold overloaded above 85 N·m must slip and dissipate brake heat at 0 W: stick={}, w={}, e={}, q={}",
        rec_slip.is_sticking,
        next_slip.motor_vel_rad_s,
        rec_slip.electrical_input_j,
        rec_slip.friction_dissipated_j
    );

    // 3. Dual-encoder virtual joint torque estimation (`dual_encoder_estimated_torque_nm`):
    //    14-bit dual encoders on a stiff harmonic drive exhibit noticeable torque quantization
    //    error compared to 19-bit BiSS-C and continuous encoders.
    let hd_ideal = DrivetrainSpec::harmonic_drive_csf_20_100();
    let hd_14 = hd_ideal.with_encoder_bits(14, 14);
    let hd_19 = hd_ideal.with_encoder_bits(19, 19);
    let mut st0 = hd_ideal.initial_state(0.0, 0.0).unwrap();
    st0.motor_pos_rad = 0.00237 * 100.0;
    let (_, r_ideal) = hd_ideal
        .step(&st0, DrivetrainCommand::BrakeHold, -0.00083, 0.0, 0.001)
        .unwrap();
    let (_, r_14) = hd_14
        .step(&st0, DrivetrainCommand::BrakeHold, -0.00083, 0.0, 0.001)
        .unwrap();
    let (_, r_19) = hd_19
        .step(&st0, DrivetrainCommand::BrakeHold, -0.00083, 0.0, 0.001)
        .unwrap();
    let err_14 =
        (r_14.dual_encoder_estimated_torque_nm - r_ideal.dual_encoder_estimated_torque_nm).abs();
    let err_19 =
        (r_19.dual_encoder_estimated_torque_nm - r_ideal.dual_encoder_estimated_torque_nm).abs();
    assert!(
        err_14 > 0.1 && err_19 < err_14 * 0.15,
        "14-bit dual encoder torque error ({err_14:.4} N·m) must exceed 19-bit BiSS-C ({err_19:.4} N·m)"
    );

    // 4. Wave 117 fresh-eyes regressions:
    //    (a) Stationary zero-vector freewheeling (`omega_m = 0`, `BrakeHold` with live 40 A
    //        inductor current): exact RMS-squared `i_q_sq_avg` converts 100% of released
    //        inductor energy `0.5 * L_q * (i0^2 - i1^2)` into copper heat with ZERO phantom
    //        negative `electrical_input_j`!
    //    (b) Thermal shutdown (`T >= t_shutdown_k`) with live 30 A inductor current: current
    //        decays smoothly via physical `L/R` freewheeling (zero instant teleport to 0 A)
    //        and closes First-Law energy to `< 1e-11`!
    let mut locked_qdd = qdd;
    locked_qdd.holding_brake_torque_nm = 50.0; // holds rotor strictly stationary (`omega_m == 0`)
    locked_qdd.motor.r_th_k_per_w = 0.0; // isothermal `R(T)` for exact analytical `exp(-R t / L)`
    let mut st_zero = locked_qdd.initial_state(0.0, 0.0).unwrap();
    st_zero.motor_current_a = 40.0;
    let dt_short = 0.0004; // ~0.4 * tau_rl (tau_rl = L/R ~ 1 ms)
    let r_const = locked_qdd.motor.resistance_at(st_zero.winding_temp_k);
    let expected_i1 = 40.0 * (-(r_const / locked_qdd.motor.q_inductance_h) * dt_short).exp();
    let expected_du_ind = 0.5 * locked_qdd.motor.q_inductance_h * (40.0 * 40.0 - expected_i1 * expected_i1);
    let (next_z, rec_z) = locked_qdd
        .step(&st_zero, DrivetrainCommand::BrakeHold, 0.0, 0.0, dt_short)
        .unwrap();
    assert!(
        rec_z.is_sticking && next_z.motor_vel_rad_s == 0.0,
        "stationary brake hold must keep rotor at 0 rad/s"
    );
    assert!(
        (next_z.motor_current_a - expected_i1).abs() < 1.0e-11,
        "zero-vector RL decay must match exact exp(-R*dt/L): got {}, want {expected_i1}",
        next_z.motor_current_a
    );
    assert!(
        (rec_z.copper_loss_j - expected_du_ind).abs() < 1.0e-12
            && rec_z.electrical_input_j.abs() < 1.0e-12,
        "exact RMS-squared copper loss ({:.6e}) must equal released inductor energy ({:.6e}) with 0.0 J phantom bus draw (got {:.6e})",
        rec_z.copper_loss_j,
        expected_du_ind,
        rec_z.electrical_input_j
    );

    // Thermal shutdown with live 30 A inductor current at `dt = 0.2 ms` (~0.2 * tau_rl):
    let mut st_hot = qdd.initial_state(0.0, 0.0).unwrap();
    st_hot.winding_temp_k = qdd.motor.t_shutdown_k + 2.0;
    st_hot.motor_current_a = 30.0;
    let e0_hot = qdd.motor.cogging_potential_j(st_hot.motor_pos_rad)
        + 0.5 * qdd.motor.q_inductance_h * 30.0 * 30.0;
    let (next_hot, rec_hot) = qdd
        .step(&st_hot, DrivetrainCommand::MotorCurrentA(50.0), 0.0, 0.0, 0.0002)
        .unwrap();
    assert!(
        next_hot.motor_current_a > 15.0 && next_hot.motor_current_a < 28.0,
        "thermal shutdown must decay live 30 A inductor current smoothly via L/R (not teleport to 0 A), got {}",
        next_hot.motor_current_a
    );
    assert!(
        rec_hot.electrical_input_j <= 1.0e-12,
        "thermal shutdown freewheel must draw <= 0 J from bus, got {:.6e}",
        rec_hot.electrical_input_j
    );
    let e1_hot = rec_hot.total_stored_j();
    let rel_hot = ((rec_hot.electrical_input_j - rec_hot.output_mechanical_work_j)
        - ((e1_hot - e0_hot) + rec_hot.total_dissipated_j()))
    .abs()
        / (1.0 + e0_hot.abs() + e1_hot.abs());
    assert!(
        rel_hot < 1.0e-11,
        "thermal shutdown RL freewheel First-Law closure failed: rel={rel_hot:.3e}"
    );
}

#[test]
fn ndfeb_magnet_thermal_derating_feedback_and_first_law_closure() {
    // Compare cold (20 °C = 293.15 K) vs hot (95 °C = 368.15 K, +75 K) Optimus shoulder
    // actuator holding identical electromagnetic torque (0.80 N·m motor-side, ~80 N·m joint)
    // with sintered NdFeB magnet flux derating (`-0.11 %/K`) vs copper-only (`magnet_alpha = 0`):
    //   1. Hot NdFeB flux drops by `75 * 0.0011 = 8.25%` (`K_t(T)` and `K_e(T)` scale equally).
    //   2. Hot holding current rises by `~1 / 0.9175 = +9.0%` over cold/copper-only, amplifying
    //      `I² R(T)` copper loss by `~(1 + 0.00393*75) / 0.9175² ≈ +53.8%` vs cold (and `+18.8%`
    //      extra heat over copper-only heating at the same 95 °C!).
    //   3. Hot no-load speed `V_bus / K_e(T)` rises above cold no-load speed!
    //   4. First-Law energy balance still closes to `< 1e-11` during dynamic hot motoring!
    let mut spec_ndfeb = DrivetrainSpec::optimus_rotary_shoulder_class();
    spec_ndfeb.motor.current_loop_bandwidth_hz = 0.0; // algebraic steady current comparison
    let spec_cu_only = spec_ndfeb.with_magnet_temp_coeff(0.0);
    spec_ndfeb.validate().unwrap();
    spec_cu_only.validate().unwrap();

    let t_cold = spec_ndfeb.motor.t_ref_k; // 293.15 K (20 °C)
    let t_hot = t_cold + 75.0; // 368.15 K (95 °C, just below 100 °C current derating knee)
    assert!((spec_ndfeb.motor.magnet_flux_scale(t_cold) - 1.0).abs() < 1.0e-12);
    assert!((spec_ndfeb.motor.magnet_flux_scale(t_hot) - (1.0 - 75.0 * 0.0011)).abs() < 1.0e-12);
    assert!(
        spec_ndfeb.motor.bus_voltage_v / spec_ndfeb.motor.back_emf_at(t_hot)
            > spec_ndfeb.motor.bus_voltage_v / spec_ndfeb.motor.back_emf_at(t_cold) * 1.08,
        "hot NdFeB no-load speed must rise by >8% when magnet flux weakens"
    );

    let mut st_cold = spec_ndfeb.initial_state(0.0, 0.0).unwrap();
    st_cold.winding_temp_k = t_cold;
    let mut st_hot_ndfeb = st_cold;
    st_hot_ndfeb.winding_temp_k = t_hot;
    let st_hot_cu = st_hot_ndfeb;

    let cmd = DrivetrainCommand::MotorTorqueNm(0.80);
    let dt = 0.002;
    let (_, r_cold) = spec_ndfeb.step(&st_cold, cmd, 0.0, 0.0, dt).unwrap();
    let (_, r_hot_cu) = spec_cu_only.step(&st_hot_cu, cmd, 0.0, 0.0, dt).unwrap();
    let (_, r_hot_ndfeb) = spec_ndfeb.step(&st_hot_ndfeb, cmd, 0.0, 0.0, dt).unwrap();

    assert!(
        (r_hot_ndfeb.motor_em_torque_nm - 0.80).abs() < 1.0e-6
            && r_hot_ndfeb.motor_current_a > r_hot_cu.motor_current_a * 1.08,
        "hot NdFeB must draw >8% more current ({}) than copper-only ({}) to hold 0.80 N·m",
        r_hot_ndfeb.motor_current_a,
        r_hot_cu.motor_current_a
    );
    let cu_ratio_vs_cold = r_hot_ndfeb.copper_loss_j / r_cold.copper_loss_j;
    let cu_ratio_vs_cu_only = r_hot_ndfeb.copper_loss_j / r_hot_cu.copper_loss_j;
    assert!(
        cu_ratio_vs_cold > 1.50 && cu_ratio_vs_cu_only > 1.18,
        "coupled Cu+NdFeB thermal runaway must amplify copper loss >1.50x vs cold ({cu_ratio_vs_cold:.3}x) and >1.18x vs Cu-only ({cu_ratio_vs_cu_only:.3}x)"
    );

    // Dynamic First-Law closure on full RL + thermal NdFeB IPM knee starting hot (90 °C):
    let ipm = DrivetrainSpec::unitree_h1_m107_ipm_knee_class();
    let mut st = ipm.initial_state(0.0, 4.0).unwrap();
    st.winding_temp_k = 363.15;
    let mut q = 0.0;
    let mut max_rel = 0.0_f64;
    for k in 0..30 {
        let qd = 4.0 + 2.0 * ((k as f64) * 0.2).sin();
        let e0 = ipm.evaluate_output(&st, q, qd).unwrap().elastic_stored_j
            + 0.5 * ipm.motor.rotor_inertia_kg_m2 * st.motor_vel_rad_s * st.motor_vel_rad_s
            + ipm.motor.cogging_potential_j(st.motor_pos_rad)
            + 0.5 * ipm.motor.q_inductance_h * st.motor_current_a * st.motor_current_a;
        let (next, rec) = ipm
            .step(&st, DrivetrainCommand::JointTorque(110.0), q, qd, 0.001)
            .unwrap();
        let e1 = rec.total_stored_j();
        let lhs = rec.electrical_input_j - rec.output_mechanical_work_j;
        let rhs = (e1 - e0) + rec.total_dissipated_j();
        max_rel = max_rel.max((lhs - rhs).abs() / (1.0 + lhs.abs() + rhs.abs()));
        q += qd * 0.001;
        st = next;
    }
    assert!(
        max_rel < 1.0e-11,
        "hot NdFeB dynamic First-Law energy residual too large: {max_rel:.3e}"
    );
}

#[test]
fn torque_feedback_pd_rejects_harmonic_friction_and_optimus_ankle_preset() {
    // 1. Validate both new Wave 115 canonical presets & lookup names:
    let ankle = DrivetrainSpec::optimus_linear_ankle_roller_screw_class();
    let iiwa = DrivetrainSpec::kuka_iiwa_harmonic_j1_class();
    ankle.validate().expect("Optimus ankle roller screw valid");
    iiwa.validate().expect("KUKA iiwa J1 harmonic valid");
    assert_eq!(DrivetrainSpec::from_preset_name("optimus_linear_ankle"), Some(ankle));
    assert_eq!(DrivetrainSpec::from_preset_name("optimus_linear_forearm"), Some(ankle));
    assert_eq!(DrivetrainSpec::from_preset_name("kuka_iiwa_harmonic_j1"), Some(iiwa));
    assert_eq!(DrivetrainSpec::from_preset_name("iiwa_j1"), Some(iiwa));
    let (eta_f, eta_b) = ankle.effective_efficiencies();
    assert!(
        eta_f > 0.80 && eta_b > 0.78,
        "Optimus ankle inverted roller screw must be high-efficiency & backdrivable: ({eta_f:.3}, {eta_b:.3})"
    );

    // 2. TorqueFeedbackPd with torque_fb_gain == 0.0 is bit-identical to JointPd:
    let st0 = iiwa.initial_state(0.0, 0.0).unwrap();
    let (st_pd, rec_pd) = iiwa
        .step(
            &st0,
            DrivetrainCommand::JointPd {
                target_q: 0.05,
                target_qd: 0.0,
                kp: 400.0,
                kd: 20.0,
                ff_torque: 12.0,
            },
            0.0,
            0.0,
            0.002,
        )
        .unwrap();
    let (st_tf0, rec_tf0) = iiwa
        .step(
            &st0,
            DrivetrainCommand::TorqueFeedbackPd {
                target_q: 0.05,
                target_qd: 0.0,
                kp: 400.0,
                kd: 20.0,
                ff_torque: 12.0,
                torque_fb_gain: 0.0,
                torque_damp_s: 0.0,
            },
            0.0,
            0.0,
            0.002,
        )
        .unwrap();
    assert_eq!(st_pd, st_tf0);
    assert_eq!(rec_pd, rec_tf0);

    // 3. Active backdrivability / friction & KTE-resonance rejection on KUKA iiwa J1 (160:1):
    //    External motion drives the joint at `qd = 0.25 rad/s` (right across the 2x/4x KTE
    //    flexspline resonance band!) while commanding zero desired torque (`kp=0, kd=0, ff=0`,
    //    gravity-compensated free-float mode!).
    //    - Open-loop `JointPd` (`K_tau=0, K_s=0`): user feels full 160:1 Stribeck + grease drag +
    //      KTE resonance peak (> 14 N·m mean, > 30 N·m peak!).
    //    - Proportional-only `TorqueFeedbackPd` (`K_tau=2.0, K_s=0`): cuts mean drag, while
    //      Albu-Schäffer passivity damping (`K_tau=2.0, K_s=0.006 s`) ALSO damps the 4x KTE
    //      flexspline resonance, slashing BOTH mean drag (> 2.5x) and peak ripple (> 3x)!
    let run_free_float = |spec: DrivetrainSpec, k_tau: f64, k_s: f64| -> (f64, f64) {
        let mut st = spec.initial_state(0.0, 0.0).unwrap();
        let mut q = 0.0;
        let qd = 0.25;
        let dt = 0.002;
        let mut sum_abs_tau = 0.0;
        let mut n_samples = 0usize;
        let mut max_tau = 0.0_f64;
        for step in 0..80 {
            let cmd = DrivetrainCommand::TorqueFeedbackPd {
                target_q: 0.0,
                target_qd: 0.0,
                kp: 0.0,
                kd: 0.0,
                ff_torque: 0.0,
                torque_fb_gain: k_tau,
                torque_damp_s: k_s,
            };
            let (next, rec) = spec.step(&st, cmd, q, qd, dt).unwrap();
            if step >= 30 {
                sum_abs_tau += rec.output_torque_nm.abs();
                max_tau = max_tau.max(rec.output_torque_nm.abs());
                n_samples += 1;
            }
            q += qd * dt;
            st = next;
        }
        (sum_abs_tau / (n_samples as f64), max_tau)
    };
    let (mean_open, max_open) = run_free_float(iiwa, 0.0, 0.0);
    let (mean_p, max_p) = run_free_float(iiwa, 2.0, 0.0);
    let (mean_fb, max_fb) = run_free_float(iiwa, 2.0, 0.006);
    assert!(
        mean_open > 10.0
            && mean_p < mean_open * 0.65
            && mean_fb < mean_open / 2.5
            && max_fb < max_p * 0.6
            && max_fb < max_open / 3.0,
        "TorqueFeedbackPd (K_tau=2.0, K_s=6ms) must slash backdrive drag & 4x KTE resonance: open=({mean_open:.3}, max {max_open:.3}), p_only=({mean_p:.3}, max {max_p:.3}), damped=({mean_fb:.3}, max {max_fb:.3})"
    );

    // 4. Reject negative torque_fb_gain or torque_damp_s cleanly:
    assert!(matches!(
        DrivetrainCommand::TorqueFeedbackPd {
            target_q: 0.0,
            target_qd: 0.0,
            kp: 10.0,
            kd: 1.0,
            ff_torque: 0.0,
            torque_fb_gain: -0.5,
            torque_damp_s: 0.0,
        }
        .validate(),
        Err(ControlError::InvalidSample { .. })
    ));
    assert!(matches!(
        DrivetrainCommand::TorqueFeedbackPd {
            target_q: 0.0,
            target_qd: 0.0,
            kp: 10.0,
            kd: 1.0,
            ff_torque: 0.0,
            torque_fb_gain: 1.0,
            torque_damp_s: -0.001,
        }
        .validate(),
        Err(ControlError::InvalidSample { .. })
    ));
}

#[cfg(feature = "component")]
mod shared_dc_bus_component_tests {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_control::drivetrain::{
        DrivetrainComponent, DrivetrainComponentMode, DrivetrainComponentState, DrivetrainSpec,
        SharedDcBusComponent, SharedDcBusSpec, SharedDcBusState,
    };
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::PortKind;
    use fs_ports::component::Component;
    use fs_ports::component::conformance::{Case, check_component, check_port_tangent};
    use fs_system::SystemBuilder;
    use fs_system::elements::{HeatCapacity, Mass, Motion, SignalClock, SignalSource, Waveform};

    fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            f(&Cx::new(
                gate,
                arena,
                StreamKey {
                    seed: 79,
                    kernel_id: 4,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        })
    }

    #[test]
    fn shared_dc_bus_component_conformance_and_live_battery_drivetrain_system() {
        assert!(SharedDcBusComponent::STATE_CHARTER.is_some());
        let pack_spec = SharedDcBusSpec::unitree_g1_48v_pack();
        let bus_comp = SharedDcBusComponent::new(pack_spec).expect("valid SharedDcBusComponent");
        let bus_st0 = bus_comp.initial_state(0.80).expect("valid initial state");
        let bus_stale = bus_comp.initial_state(0.42).expect("valid stale state");
        let gate = CancelGate::new_clock_free();

        // 1. Frozen Component v1 + PortTangent conformance across discharge AND regen!
        for i_in in [-25.0_f64, 15.0_f64] {
            let inputs = [i_in, 298.15];
            let case = Case {
                state: &bus_st0,
                stale: &bus_stale,
                dt_s: 0.002,
                inputs: &inputs,
            };
            with_cx(&gate, |cx| {
                check_component(&bus_comp, &case, cx).unwrap_or_else(|e| {
                    panic!("SharedDcBusComponent check_component failed for i_in={i_in}: {e}")
                });
                check_port_tangent(&bus_comp, &case, 1.0e-6, 1.0e-5, cx).unwrap_or_else(|e| {
                    panic!("SharedDcBusComponent check_port_tangent failed for i_in={i_in}: {e}")
                });
            });
            let mut words = Vec::new();
            assert!(bus_comp.encode_state(&bus_st0, &mut words));
            assert_eq!(bus_comp.decode_state(&words), Some(bus_st0));
            assert_eq!(bus_comp.decode_state(&words[..1]), None);
        }

        // 2. Live 6-node `fs-system` bond graph:
        //    SharedDcBusComponent (48 V pack) <--electrical--> DrivetrainComponent (H1 M107 IPM)
        //    <--shaft--> ShaftInertia (0.6 kg·m²), with HeatCapacity on BOTH battery & motor!
        let ipm_spec = DrivetrainSpec::unitree_h1_m107_ipm_knee_class();
        let drive_comp =
            DrivetrainComponent::new(ipm_spec, DrivetrainComponentMode::JointTorque).unwrap();
        let drive_st0 = drive_comp.initial_state(0.0, 0.0).unwrap();

        with_cx(&gate, |cx| {
            let mut builder = SystemBuilder::new();
            let battery = builder
                .add_with_tangent("battery", bus_comp, bus_st0)
                .unwrap();
            let pack_sink = builder
                .add_with_tangent("pack_sink", HeatCapacity::new(500.0).unwrap(), 298.15_f64)
                .unwrap();
            let motor_sink = builder
                .add_with_tangent("motor_sink", HeatCapacity::new(400.0).unwrap(), 298.15_f64)
                .unwrap();
            let leg = builder
                .add_with_tangent(
                    "leg",
                    Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, 0.6).unwrap(),
                    Motion {
                        position_m: 0.0,
                        velocity_m_s: 0.0,
                    },
                )
                .unwrap();
            let cmd = builder
                .add_with_tangent(
                    "cmd",
                    SignalSource::new(vec![Waveform::constant(90.0).unwrap()]).unwrap(),
                    SignalClock::default(),
                )
                .unwrap();
            let drive = builder
                .add_with_tangent("m107_drive", drive_comp, drive_st0)
                .unwrap();

            let drive_elec = builder.port(drive, "electrical").unwrap();
            let drive_heat = builder.port(drive, "heat").unwrap();
            let bat_heat = builder.port(battery, "heat").unwrap();
            builder
                .common_effort(builder.port(battery, "electrical").unwrap(), &[drive_elec])
                .unwrap();
            builder
                .common_flow(
                    builder.port(leg, "p").unwrap(),
                    &[builder.port(drive, "shaft").unwrap()],
                )
                .unwrap();
            builder
                .common_effort(builder.port(motor_sink, "heat").unwrap(), &[drive_heat])
                .unwrap();
            builder
                .common_effort(builder.port(pack_sink, "heat").unwrap(), &[bat_heat])
                .unwrap();
            builder
                .signal(
                    builder.port(cmd, "output").unwrap(),
                    builder.port(drive, "command").unwrap(),
                )
                .unwrap();

            let mut sys = builder.seal().expect("valid battery+drivetrain bond graph");
            assert!(sys.guess(drive_elec, &[bus_st0.bus_voltage_v]));
            assert!(sys.guess(drive_heat, &[298.15]));
            assert!(sys.guess(bat_heat, &[298.15]));

            for _ in 0..10 {
                sys.step(0.001, cx).expect("step 1");
            }
            let cp = sys.checkpoint().expect("cp");
            for _ in 0..20 {
                sys.step(0.001, cx).expect("step 2");
            }
            let bat_end = *sys.state::<SharedDcBusState>(battery).unwrap();
            let leg_end = *sys.state::<Motion>(leg).unwrap();
            let pack_t_end = *sys.state::<f64>(pack_sink).unwrap();
            let motor_t_end = *sys.state::<f64>(motor_sink).unwrap();
            let drive_end = *sys.state::<DrivetrainComponentState>(drive).unwrap();

            assert!(
                bat_end.soc_fraction < 0.80 && bat_end.bus_voltage_v < bus_st0.bus_voltage_v,
                "battery SoC ({}) and bus voltage ({}) must sag under 90 N·m M107 load",
                bat_end.soc_fraction,
                bat_end.bus_voltage_v
            );
            assert!(
                leg_end.velocity_m_s > 2.0,
                "M107 IPM knee must accelerate 0.6 kg·m² leg on live battery bus, v={}",
                leg_end.velocity_m_s
            );
            assert!(
                pack_t_end > 298.15 && motor_t_end > 298.15,
                "battery Joule heat ({pack_t_end}) and motor losses ({motor_t_end}) must both heat sinks"
            );

            // 0-ULP checkpoint/restore parity across the full 6-node system:
            sys.restore(&cp).expect("restore");
            for _ in 0..20 {
                sys.step(0.001, cx).expect("replay");
            }
            assert_eq!(*sys.state::<SharedDcBusState>(battery).unwrap(), bat_end);
            assert_eq!(*sys.state::<Motion>(leg).unwrap(), leg_end);
            assert_eq!(*sys.state::<f64>(pack_sink).unwrap(), pack_t_end);
            assert_eq!(*sys.state::<f64>(motor_sink).unwrap(), motor_t_end);
            assert_eq!(*sys.state::<DrivetrainComponentState>(drive).unwrap(), drive_end);
        });
    }

    #[test]
    fn multi_joint_shared_dc_bus_regen_power_sharing_on_fs_system() {
        // Live 8-node `fs-system` bond graph proving cross-joint regenerative power sharing:
        //   ONE `SharedDcBusComponent` (Optimus 52 V pack) supplies TWO `DrivetrainComponent`s
        //   simultaneously on a single `common_effort` electrical bus:
        //     - Joint A: `optimus_rotary_shoulder_class()` motoring aggressively (`+110 N·m`)
        //     - Joint B: `unitree_h1_m107_ipm_knee_class()` regeneratively braking a fast-spinning
        //                leg (`omega_0 = +12 rad/s`, torque command `-140 N·m`)!
        //   Compare against an identical single-joint system (Joint A alone on the same pack):
        //     - Joint B's regenerative power flows directly across the `common_effort` DC bus into
        //       Joint A, strictly lifting bus voltage and reducing net battery SoC depletion!
        //     - Both systems execute cleanly with 0-ULP checkpoint/restore parity.
        let pack_spec = SharedDcBusSpec::optimus_52v_pack();
        let gate = CancelGate::new_clock_free();

        let run_case = |with_regen_joint: bool| -> (SharedDcBusState, f64, f64) {
            let bus_comp = SharedDcBusComponent::new(pack_spec).unwrap();
            let bus_st0 = bus_comp.initial_state(0.75).unwrap();
            let shoulder_comp = DrivetrainComponent::new(
                DrivetrainSpec::optimus_rotary_shoulder_class(),
                DrivetrainComponentMode::JointTorque,
            )
            .unwrap();
            let shoulder_st0 = shoulder_comp.initial_state(0.0, 2.0).unwrap();

            with_cx(&gate, |cx| {
                let mut builder = SystemBuilder::new();
                let battery = builder
                    .add_with_tangent("battery", bus_comp, bus_st0)
                    .unwrap();
                let pack_sink = builder
                    .add_with_tangent("pack_sink", HeatCapacity::new(600.0).unwrap(), 298.15_f64)
                    .unwrap();
                let motor_sink = builder
                    .add_with_tangent("motor_sink", HeatCapacity::new(600.0).unwrap(), 298.15_f64)
                    .unwrap();
                let arm = builder
                    .add_with_tangent(
                        "arm",
                        Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, 0.8).unwrap(),
                        Motion {
                            position_m: 0.0,
                            velocity_m_s: 2.0,
                        },
                    )
                    .unwrap();
                let cmd_a = builder
                    .add_with_tangent(
                        "cmd_a",
                        SignalSource::new(vec![Waveform::constant(110.0).unwrap()]).unwrap(),
                        SignalClock::default(),
                    )
                    .unwrap();
                let drive_a = builder
                    .add_with_tangent("shoulder", shoulder_comp, shoulder_st0)
                    .unwrap();

                let drive_a_elec = builder.port(drive_a, "electrical").unwrap();
                let drive_a_heat = builder.port(drive_a, "heat").unwrap();
                let bat_heat = builder.port(battery, "heat").unwrap();

                builder
                    .common_flow(
                        builder.port(arm, "p").unwrap(),
                        &[builder.port(drive_a, "shaft").unwrap()],
                    )
                    .unwrap();
                builder
                    .signal(
                        builder.port(cmd_a, "output").unwrap(),
                        builder.port(drive_a, "command").unwrap(),
                    )
                    .unwrap();
                builder
                    .common_effort(builder.port(pack_sink, "heat").unwrap(), &[bat_heat])
                    .unwrap();

                let mut elec_members = vec![drive_a_elec];
                let mut heat_members = vec![drive_a_heat];
                let mut leg_opt = None;
                let mut drive_b_elec_opt = None;
                let mut drive_b_heat_opt = None;

                if with_regen_joint {
                    let knee_comp = DrivetrainComponent::new(
                        DrivetrainSpec::unitree_h1_m107_ipm_knee_class(),
                        DrivetrainComponentMode::JointTorque,
                    )
                    .unwrap();
                    let knee_st0 = knee_comp.initial_state(0.0, 12.0).unwrap();
                    let leg = builder
                        .add_with_tangent(
                            "leg",
                            Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, 1.5).unwrap(),
                            Motion {
                                position_m: 0.0,
                                velocity_m_s: 12.0,
                            },
                        )
                        .unwrap();
                    let cmd_b = builder
                        .add_with_tangent(
                            "cmd_b",
                            SignalSource::new(vec![Waveform::constant(-140.0).unwrap()]).unwrap(),
                            SignalClock::default(),
                        )
                        .unwrap();
                    let drive_b = builder
                        .add_with_tangent("knee_regen", knee_comp, knee_st0)
                        .unwrap();
                    let db_elec = builder.port(drive_b, "electrical").unwrap();
                    let db_heat = builder.port(drive_b, "heat").unwrap();
                    elec_members.push(db_elec);
                    heat_members.push(db_heat);
                    builder
                        .common_flow(
                            builder.port(leg, "p").unwrap(),
                            &[builder.port(drive_b, "shaft").unwrap()],
                        )
                        .unwrap();
                    builder
                        .signal(
                            builder.port(cmd_b, "output").unwrap(),
                            builder.port(drive_b, "command").unwrap(),
                        )
                        .unwrap();
                    leg_opt = Some(leg);
                    drive_b_elec_opt = Some(db_elec);
                    drive_b_heat_opt = Some(db_heat);
                }

                builder
                    .common_effort(builder.port(battery, "electrical").unwrap(), &elec_members)
                    .unwrap();
                builder
                    .common_effort(builder.port(motor_sink, "heat").unwrap(), &heat_members)
                    .unwrap();

                let mut sys = builder.seal().expect("valid multi-joint DC bus system");
                assert!(sys.guess(drive_a_elec, &[bus_st0.bus_voltage_v]));
                assert!(sys.guess(drive_a_heat, &[298.15]));
                assert!(sys.guess(bat_heat, &[298.15]));
                if let Some(p) = drive_b_elec_opt {
                    assert!(sys.guess(p, &[bus_st0.bus_voltage_v]));
                }
                if let Some(p) = drive_b_heat_opt {
                    assert!(sys.guess(p, &[298.15]));
                }

                for _ in 0..10 {
                    sys.step(0.001, cx).expect("warmup");
                }
                let cp = sys.checkpoint().expect("cp");
                for _ in 0..20 {
                    sys.step(0.001, cx).expect("step");
                }
                let bat_end = *sys.state::<SharedDcBusState>(battery).unwrap();
                let arm_vel = sys.state::<Motion>(arm).unwrap().velocity_m_s;
                let leg_vel = leg_opt
                    .map(|l| sys.state::<Motion>(l).unwrap().velocity_m_s)
                    .unwrap_or(0.0);

                // 0-ULP checkpoint/restore replay verification:
                sys.restore(&cp).expect("restore");
                for _ in 0..20 {
                    sys.step(0.001, cx).expect("replay");
                }
                assert_eq!(*sys.state::<SharedDcBusState>(battery).unwrap(), bat_end);
                assert_eq!(sys.state::<Motion>(arm).unwrap().velocity_m_s, arm_vel);
                (bat_end, arm_vel, leg_vel)
            })
        };

        let (bat_solo, arm_vel_solo, _) = run_case(false);
        let (bat_shared, arm_vel_shared, leg_vel_shared) = run_case(true);
        assert!(
            arm_vel_solo > 3.0 && arm_vel_shared > 3.0 && leg_vel_shared < 10.5,
            "shoulder must accelerate ({arm_vel_solo:.2} / {arm_vel_shared:.2}) while knee brakes leg from 12.0 down to {leg_vel_shared:.2}"
        );
        assert!(
            bat_shared.soc_fraction > bat_solo.soc_fraction
                && bat_shared.bus_voltage_v > bat_solo.bus_voltage_v + 0.5,
            "regenerative knee on shared DC bus must lift SoC ({:.8} > {:.8}) and bus voltage ({:.3} V > {:.3} V)",
            bat_shared.soc_fraction,
            bat_solo.soc_fraction,
            bat_shared.bus_voltage_v,
            bat_solo.bus_voltage_v
        );
    }
}

#[test]
fn every_preset_holds_its_continuous_current_below_its_own_derating_temperature() {
    for name in DrivetrainSpec::PRESET_NAMES {
        let m = DrivetrainSpec::from_preset_name(name)
            .unwrap_or_else(|| panic!("unknown preset {name}"))
            .motor;
        // A salient-pole motor carries its torque-optimal d-axis current as well.
        let i_d = m.mtpa_d_current_with_cap(
            m.continuous_current_a,
            m.t_derate_start_k,
            m.max_field_weakening_current_a,
        );
        let total_a = m.continuous_current_a.hypot(i_d);
        let steady_k = m
            .steady_winding_temp_k(total_a)
            .unwrap_or_else(|| panic!("{name}: {total_a} A runs away thermally"));
        println!(
            "{name}: {:.1} A continuous, steady {:.1} °C, derates from {:.0} °C, margin {:.1} K",
            m.continuous_current_a,
            steady_k - 273.15,
            m.t_derate_start_k - 273.15,
            m.t_derate_start_k - steady_k
        );
        assert!(
            steady_k <= m.t_derate_start_k,
            "{name}: holding {total_a} A settles at {steady_k} K, past its derating start {} K",
            m.t_derate_start_k
        );
    }
}

#[test]
fn the_steady_winding_temperature_is_where_a_stalled_joint_settles() {
    let mut spec = DrivetrainSpec::unitree_g1_7520_22_class();
    // The steady state does not depend on the capacity, which only sets how long it takes.
    spec.motor.c_th_j_per_k = 0.5;
    let expected = spec
        .motor
        .steady_winding_temp_k(12.0)
        .expect("12 A settles");
    let mut st = spec.initial_state(0.0, 0.0).expect("initial state");
    for _ in 0..8_000 {
        let (next, _) = spec
            .step(
                &st,
                DrivetrainCommand::MotorCurrentA(12.0),
                0.0,
                0.0,
                1.0e-3,
            )
            .expect("stalled step");
        st = next;
    }
    assert!(
        (st.winding_temp_k - expected).abs() < 0.1,
        "simulated {} K, closed form {expected} K",
        st.winding_temp_k
    );

    // R_th I² R_0 alpha = 1 is the runaway current.
    let m = spec.motor;
    let runaway_a = (1.0 / (m.r_th_k_per_w * m.phase_resistance_ohm * m.copper_alpha_per_k)).sqrt();
    assert!(m.steady_winding_temp_k(runaway_a * 0.999).is_some());
    assert!(m.steady_winding_temp_k(runaway_a * 1.001).is_none());
}

#[test]
fn unitree_g1_classes_match_the_published_effort_speed_and_armature() {
    // Unitree's G1 motor table as published in mjlab's g1_constants.py: (rotor, carrier, output)
    // inertias, cumulative stage gears, effort [N·m] and speed [rad/s] limits.
    let published = [
        (
            "unitree_g1_7520_22",
            [0.489e-4, 0.109e-4, 0.738e-4],
            [4.5, 5.0],
            139.0,
            20.0,
        ),
        (
            "unitree_g1_7520_14",
            [0.489e-4, 0.098e-4, 0.533e-4],
            [4.5, 1.0 + 48.0 / 22.0],
            88.0,
            32.0,
        ),
    ];
    for (name, inertias, gears, effort_nm, speed_rad_s) in published {
        let spec = DrivetrainSpec::from_preset_name(name).expect("G1 preset");
        spec.validate().expect("valid G1 preset");
        let TransmissionKind::PlanetaryQdd {
            ratio,
            peak_torque_nm,
            efficiency_fwd,
            ..
        } = spec.transmission
        else {
            panic!("{name} is a planetary actuator");
        };
        let [stage1, stage2]: [f64; 2] = gears;
        let armature =
            inertias[0] * (stage1 * stage2).powi(2) + inertias[1] * stage2.powi(2) + inertias[2];
        let m = spec.motor;
        let reflected = m.rotor_inertia_kg_m2 * ratio * ratio;
        let reachable_nm = m.em_torque_from_current(m.peak_current_a) * ratio * efficiency_fwd;
        let no_load_rad_s = m.bus_voltage_v / m.back_emf_v_s_per_rad / ratio;
        println!(
            "{name}: armature {reflected:.6} (published {armature:.6}) kg·m², peak {reachable_nm:.1} \
             ({effort_nm}) N·m, no-load {no_load_rad_s:.1} ({speed_rad_s}) rad/s"
        );
        assert!((ratio - stage1 * stage2).abs() < 1.0e-12);
        assert!(
            (reflected / armature - 1.0).abs() < 0.02,
            "{name} armature {reflected}"
        );
        assert_eq!(peak_torque_nm, Some(effort_nm));
        assert!(
            (reachable_nm / effort_nm - 1.0).abs() < 0.02,
            "{name} effort {reachable_nm}"
        );
        assert!(
            (no_load_rad_s / speed_rad_s - 1.0).abs() < 0.02,
            "{name} speed {no_load_rad_s}"
        );
    }
}
