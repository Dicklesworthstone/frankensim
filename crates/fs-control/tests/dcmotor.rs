//! Gauntlet G0/G1/G5 conformance tests for the 5-state lumped thermal DC motor
//! model ([`fs_control::dcmotor`], bead `frankensim-mujoco-robotics-k6d9k.23`).
//!
//! Compiles and passes under **both** default features (pure physics core) and
//! `--all-features` (`component` feature enabled: `check_component`,
//! `check_port_tangent`, and thread-local counting-allocator
//! `check_zero_alloc_propose`).
//!
//! Note: `#![deny(unsafe_code)]` (not `forbid`) is used solely so the
//! `#[cfg(feature = "component")]` section can install a forwarding
//! `GlobalAlloc` counter with `#[allow(unsafe_code)]`.

#![deny(unsafe_code)]

use fs_control::ControlError;
use fs_control::dcmotor::{
    COPPER_ALPHA_PER_K, CoggingParams, ControllerParams, DcMotorCommand, DcMotorControlMode,
    DcMotorSpec, DcMotorState, KELVIN_AT_20C, KELVIN_AT_25C, LugreParams, SaturationParams,
    ThermalParams, motor_constant_geometric_mean, solve_datasheet_ke_from_resistance,
};
use fs_math::det;

fn sample_lugre() -> LugreParams {
    LugreParams {
        sigma0: 1.0e4,
        sigma1: 20.0,
        f_coulomb: 1.5,
        f_static: 2.4,
        v_stribeck: 0.05,
    }
}

fn sample_cogging() -> CoggingParams {
    CoggingParams {
        amplitude_nm: 0.45,
        pole_pairs: 12.0,
        phase_rad: 0.3,
    }
}

fn sample_five_state_spec(act_early: bool) -> DcMotorSpec {
    DcMotorSpec::new(0.85, 0.22)
        .expect("base")
        .with_electrical_time_constant(2.5e-3)
        .expect("tau_e")
        .with_thermal(ThermalParams::copper_lumped(4.0, 15.0, KELVIN_AT_25C))
        .expect("thermal")
        .with_lugre(sample_lugre())
        .expect("lugre")
        .with_cogging(sample_cogging())
        .expect("cogging")
        .with_controller(ControllerParams {
            mode: DcMotorControlMode::TorquePid,
            kp: 18.0,
            ki: 3.5,
            kd: 0.9,
            v_max: Some(36.0),
            slew_max: 25.0,
            integral_max: 2.0,
        })
        .expect("ctrl")
        .with_saturation(SaturationParams {
            tau_max: Some(12.0),
            di_dt_max: Some(4000.0),
        })
        .expect("sat")
        .with_act_early(act_early)
}

#[test]
fn g0_canonical_five_slot_order_and_codec_roundtrip() {
    let bare = DcMotorSpec::new(1.0, 0.2).expect("bare");
    let bs = bare.slots();
    assert_eq!(bs.num_slots, 0);
    assert_eq!(bs.slew, None);
    assert_eq!(bs.integral, None);
    assert_eq!(bs.temperature, None);
    assert_eq!(bs.bristle, None);
    assert_eq!(bs.current, None);

    // Full 5-state layout: fixed canonical order [slew=0, integral=1, temperature=2, bristle=3, current=4].
    let full = sample_five_state_spec(true);
    let fs = full.slots();
    assert_eq!(fs.num_slots, 5);
    assert_eq!(fs.slew, Some(0));
    assert_eq!(fs.integral, Some(1));
    assert_eq!(fs.temperature, Some(2));
    assert_eq!(fs.bristle, Some(3));
    assert_eq!(fs.current, Some(4));

    let init = full.initial_state().expect("init");
    assert_eq!(init.num_slots(), 5);
    assert_eq!(init.slew(&fs), Some(0.0));
    assert_eq!(init.integral(&fs), Some(0.0));
    assert_eq!(init.temperature_k(&fs), Some(KELVIN_AT_25C));
    assert_eq!(init.temperature_rise_k(&fs, KELVIN_AT_25C), Some(0.0));
    assert_eq!(init.bristle(&fs), Some(0.0));
    assert_eq!(init.current_a(&fs), Some(0.0));

    // Codec round-trip with -0.0 normalization.
    let st = DcMotorState::from_active_slice(&full, &[-0.0_f64, 0.4, 322.5, -1.2e-4, 3.75])
        .expect("state");
    assert_eq!(st.as_slice()[0].to_bits(), 0.0_f64.to_bits());
    let mut words = Vec::new();
    assert!(st.encode_words(&full, &mut words));
    assert_eq!(words.len(), 6);
    let decoded = DcMotorState::decode_words(&full, &words).expect("decode");
    assert_eq!(decoded, st);

    // Reject truncated / wrong-length / invalid-temp words.
    assert!(DcMotorState::decode_words(&full, &words[..4]).is_none());
    assert!(DcMotorState::decode_words(&bare, &words).is_none());
    let mut bad_temp = words.clone();
    bad_temp[3] = 0.0_f64.to_bits(); // temperature == 0 K
    assert!(DcMotorState::decode_words(&full, &bad_temp).is_none());

    // Sparse subset: temperature + current only -> [temperature=0, current=1].
    let sub = DcMotorSpec::new(1.0, 0.2)
        .expect("sub")
        .with_thermal(ThermalParams::copper_lumped(5.0, 10.0, KELVIN_AT_25C))
        .expect("th")
        .with_electrical_time_constant(1.0e-3)
        .expect("te");
    let ss = sub.slots();
    assert_eq!(ss.num_slots, 2);
    assert_eq!(ss.temperature, Some(0));
    assert_eq!(ss.current, Some(1));
}

#[test]
fn g1_four_quadrant_parallelogram_torque_speed_envelope() {
    let r0 = 0.5_f64;
    let k = 0.2_f64;
    let v_max = 24.0_f64;
    let tau_max = 6.0_f64;
    let omega_0 = v_max / k; // 120 rad/s

    let spec = DcMotorSpec::new(r0, k)
        .expect("spec")
        .with_saturation(SaturationParams {
            tau_max: Some(tau_max),
            di_dt_max: None,
        })
        .expect("sat");
    let state = spec.initial_state().expect("init");
    let mut next = state;

    let mut saw_q1_motoring = false;
    let mut saw_q2_regen = false;
    let mut saw_q3_motoring = false;
    let mut saw_q4_regen = false;
    let mut saw_clamped_pos = false;
    let mut saw_clamped_neg = false;

    for v in [-v_max, -0.5 * v_max, 0.0_f64, 0.5 * v_max, v_max] {
        for idx in 0..=80 {
            let omega = -2.0 * omega_0 + (4.0 * omega_0) * (idx as f64) / 80.0;
            let out = spec
                .step(
                    &state,
                    1.0e-3,
                    DcMotorCommand::voltage(v),
                    0.0,
                    omega,
                    KELVIN_AT_25C,
                    &mut next,
                )
                .expect("step");

            let raw = (k / r0) * (v - k * omega);
            let expected = raw.clamp(-tau_max, tau_max);
            assert!(
                (out.torque_em_nm - expected).abs() <= 1.0e-12,
                "v={v}, omega={omega}: got {}, expected {expected}",
                out.torque_em_nm
            );
            assert!((out.current_a - expected / k).abs() <= 1.0e-12);
            if raw > tau_max + 1.0e-9 {
                assert!(out.saturation.tau_clamped);
                saw_clamped_pos = true;
            } else if raw < -tau_max - 1.0e-9 {
                assert!(out.saturation.tau_clamped);
                saw_clamped_neg = true;
            }
            // Passivity across all 4 quadrants: electrical power in >= mechanical out + Joule loss.
            let p_e = v * out.current_a;
            let p_m = out.torque_em_nm * omega;
            assert!(
                p_e - p_m - out.joule_power_w >= -1.0e-11,
                "passivity violated at v={v}, omega={omega}"
            );
            // When unsaturated, numerical loss is exact zero (up to floating roundoff).
            if !out.saturation.tau_clamped {
                assert!(out.numerical_loss_j.abs() <= 1.0e-14);
            }
            if omega > 10.0 && out.torque_em_nm > 1.0 {
                saw_q1_motoring = true;
            }
            if omega < -10.0 && out.torque_em_nm > 1.0 {
                saw_q2_regen = true;
            }
            if omega < -10.0 && out.torque_em_nm < -1.0 {
                saw_q3_motoring = true;
            }
            if omega > 10.0 && out.torque_em_nm < -1.0 {
                saw_q4_regen = true;
            }
        }
    }
    assert!(saw_q1_motoring && saw_q2_regen && saw_q3_motoring && saw_q4_regen);
    assert!(saw_clamped_pos && saw_clamped_neg);
}

#[test]
fn g1_thermal_steady_state_locked_rotor_copper_alpha() {
    let r0 = 0.8_f64;
    let r_th = 4.5_f64;
    let c_th = 18.0_f64;
    let v = 12.0_f64;
    let spec = DcMotorSpec::new(r0, 0.15)
        .expect("spec")
        .with_thermal(ThermalParams::copper_lumped(r_th, c_th, KELVIN_AT_25C))
        .expect("thermal");
    let slots = spec.slots();
    let t_ss = spec
        .steady_state_stall_temperature_k(v, KELVIN_AT_25C)
        .expect("t_ss");
    let r_ss = spec.resistance_at(t_ss).expect("r_ss");
    assert!(((t_ss - KELVIN_AT_25C) / r_th - (v * v) / r_ss).abs() <= 1.0e-11);

    // Positive copper alpha must self-limit temperature well below constant-R rise.
    let r_amb = spec.resistance_at(KELVIN_AT_25C).expect("r_amb");
    let t_const_r = KELVIN_AT_25C + r_th * v * v / r_amb;
    assert!(t_ss < t_const_r - 100.0);

    // Integrate locked rotor (omega = 0) with exact exponential thermal step.
    let mut state = spec.initial_state().expect("init");
    let mut next = state;
    let dt = 0.05_f64;
    for _ in 0..35_000 {
        let out = spec
            .step(
                &state,
                dt,
                DcMotorCommand::voltage(v),
                0.0,
                0.0,
                KELVIN_AT_25C,
                &mut next,
            )
            .expect("step");
        assert!(out.dissipated_j >= 0.0);
        assert!(out.numerical_loss_j.abs() <= 1.0e-12);
        state = next;
    }
    let t_sim = state.temperature_k(&slots).expect("temp slot");
    assert!(
        (t_sim - t_ss).abs() <= 1.0e-8,
        "thermal steady state mismatch: sim={t_sim}, exact={t_ss}"
    );

    // Unconditional positivity under a huge time step (dt = 10_000 s).
    let mut giant = state;
    spec.step(
        &spec.initial_state().expect("init"),
        10_000.0,
        DcMotorCommand::voltage(0.0),
        0.0,
        0.0,
        50.0, // cold sink with copper resistance check: R(50 K) = 0.8*(1+0.00393*(50-293.15)) = 0.0355 > 0
        &mut giant,
    )
    .expect("giant step stays positive");
    let t_giant = giant.temperature_k(&slots).expect("t");
    assert!(t_giant > 0.0 && (t_giant - 50.0).abs() <= 1.0e-10);
}

#[test]
fn g1_lugre_breakaway_steady_slip_micro_reversal_and_post_clamp_cogging() {
    let lugre = sample_lugre();
    let cogging = sample_cogging();
    let spec = DcMotorSpec::new(1.0, 0.2)
        .expect("spec")
        .with_lugre(lugre)
        .expect("lugre")
        .with_cogging(cogging)
        .expect("cogging")
        .with_saturation(SaturationParams::from_current_limit(0.0, 0.2).expect("zero i_max"))
        .expect("sat");
    let slots = spec.slots();

    // 1. Static breakaway matches F_S under very slow creep (v << v_S) via exact ZOH.
    let mut state = spec.initial_state().expect("init");
    let mut next = state;
    let mut peak_friction = 0.0_f64;
    for _ in 0..4000 {
        let out = spec
            .step(
                &state,
                0.01,
                DcMotorCommand::voltage(0.0),
                0.0,
                1.0e-4,
                KELVIN_AT_25C,
                &mut next,
            )
            .expect("creep");
        assert_eq!(out.torque_em_nm, 0.0);
        assert_eq!(out.current_a, 0.0);
        peak_friction = peak_friction.max(-out.torque_lugre_nm);
        state = next;
    }
    assert!(
        (peak_friction - lugre.f_static).abs() < 5.0e-3,
        "LuGre breakaway {peak_friction} did not match F_S={}",
        lugre.f_static
    );

    // 2. Steady fast slip matches F_C (v >> v_S).
    let mut slip_torque = 0.0_f64;
    for _ in 0..2000 {
        let out = spec
            .step(
                &state,
                1.0e-4,
                DcMotorCommand::voltage(0.0),
                0.0,
                1.0,
                KELVIN_AT_25C,
                &mut next,
            )
            .expect("slip");
        slip_torque = -out.torque_lugre_nm;
        state = next;
    }
    assert!(
        (slip_torque - lugre.f_coulomb).abs() < 1.0e-6,
        "LuGre steady slip {slip_torque} did not match F_C={}",
        lugre.f_coulomb
    );

    // 3. Micro-reversal elastic unloading: mechanical power into motor < 0, stored bristle energy
    //    0.5 * sigma0 * z^2 drops, and physical dissipated_j stays strictly >= 0!
    let z_loaded = 0.8 * lugre.f_static / lugre.sigma0;
    let loaded = DcMotorState::from_active_slice(&spec, &[z_loaded]).expect("loaded");
    let e_before = spec.stored_energy_j(&loaded).expect("e_before");
    assert!((e_before - 0.5 * lugre.sigma0 * z_loaded * z_loaded).abs() <= 1.0e-18);
    let rev_spec = DcMotorSpec::new(1.0, 0.2)
        .expect("rev")
        .with_lugre(lugre)
        .expect("lugre");
    let rev_loaded = DcMotorState::from_active_slice(&rev_spec, &[z_loaded]).expect("rl");
    let mut rev_next = rev_loaded;
    let v_rev = -0.002_f64;
    let h_rev = 1.0e-4_f64;
    let out_rev = rev_spec
        .step(
            &rev_loaded,
            h_rev,
            DcMotorCommand::voltage(0.0),
            0.0,
            v_rev,
            KELVIN_AT_25C,
            &mut rev_next,
        )
        .expect("micro reversal");
    let e_after = rev_spec.stored_energy_j(&rev_next).expect("e_after");
    let w_lugre_in = -h_rev * out_rev.torque_lugre_nm * v_rev;
    assert!(w_lugre_in < 0.0, "expected elastic energy release to shaft");
    assert!(
        e_after < e_before,
        "bristle stored energy must drop on reversal"
    );
    assert!((out_rev.stored_change_j - (e_after - e_before)).abs() <= 1.0e-18);
    assert!(out_rev.dissipated_j > 0.0, "dissipated_j must remain >= 0");

    // 4. Nonzero cogging persists when V = 0 AND i_max = 0 (post-clamp!).
    let l_probe = 0.11_f64;
    let out_cog = spec
        .step(
            &spec.initial_state().expect("init"),
            1.0e-3,
            DcMotorCommand::voltage(0.0),
            l_probe,
            0.0,
            KELVIN_AT_25C,
            &mut next,
        )
        .expect("cog");
    let expected_cog =
        cogging.amplitude_nm * det::sin(cogging.pole_pairs * l_probe + cogging.phase_rad);
    assert!(expected_cog.abs() > 0.2);
    assert_eq!(out_cog.torque_em_nm, 0.0);
    assert_eq!(out_cog.current_a, 0.0);
    assert!((out_cog.torque_total_nm - expected_cog).abs() <= 1.0e-15);

    // 5. Extreme ZOH regimes (tiny |a*h| and huge |a*h|) remain finite and exact.
    let mut z_tiny = spec.initial_state().expect("init");
    let _ = spec
        .step(
            &z_tiny,
            1.0e-4,
            DcMotorCommand::voltage(0.0),
            0.0,
            1.0e-16,
            KELVIN_AT_25C,
            &mut next,
        )
        .expect("tiny v");
    assert!(next.bristle(&slots).expect("z").is_finite());
    z_tiny = next;
    let _ = spec
        .step(
            &z_tiny,
            1.0,
            DcMotorCommand::voltage(0.0),
            0.0,
            1.0e6,
            KELVIN_AT_25C,
            &mut next,
        )
        .expect("huge v");
    let z_fast = next.bristle(&slots).expect("z");
    assert!((z_fast - lugre.f_coulomb / lugre.sigma0).abs() <= 1.0e-12);
}

#[test]
fn g0_exact_exp_current_slew_and_pid_back_emf_compensation() {
    // 1. Exact exponential current integration independent of step size.
    let r0 = 1.2_f64;
    let k = 0.25_f64;
    let tau_e = 4.0e-3_f64;
    let spec = DcMotorSpec::new(r0, k)
        .expect("spec")
        .with_electrical_time_constant(tau_e)
        .expect("te")
        .with_act_early(true);
    let slots = spec.slots();
    let v = 18.0_f64;
    let omega = 12.0_f64;
    let t_tot = 0.01_f64;
    let i_ss = (v - k * omega) / r0;
    let i_exact = i_ss * (1.0 - det::exp(-t_tot / tau_e));

    let mut s1 = spec.initial_state().expect("init");
    let mut n1 = s1;
    let o1 = spec
        .step(
            &s1,
            t_tot,
            DcMotorCommand::voltage(v),
            0.0,
            omega,
            KELVIN_AT_25C,
            &mut n1,
        )
        .expect("1 big step");
    assert!((o1.current_a - i_exact).abs() <= 1.0e-13);

    for _ in 0..20 {
        spec.step(
            &s1,
            t_tot / 20.0,
            DcMotorCommand::voltage(v),
            0.0,
            omega,
            KELVIN_AT_25C,
            &mut n1,
        )
        .expect("substep");
        s1 = n1;
    }
    assert!((s1.current_a(&slots).expect("i") - i_exact).abs() <= 1.0e-13);

    // 2. di/dt rate limit.
    let rate_spec = spec
        .with_saturation(SaturationParams {
            tau_max: None,
            di_dt_max: Some(500.0),
        })
        .expect("sat");
    let mut sr = rate_spec.initial_state().expect("init");
    let or = rate_spec
        .step(
            &rate_spec.initial_state().expect("init"),
            1.0e-3,
            DcMotorCommand::voltage(24.0),
            0.0,
            0.0,
            KELVIN_AT_25C,
            &mut sr,
        )
        .expect("rate step");
    assert!(or.saturation.di_dt_clamped);
    assert!((or.current_a - 0.5).abs() <= 1.0e-15);

    // 3. TorquePid exact back-EMF compensation + slew limit + anti-windup clamp.
    let pid_spec = DcMotorSpec::new(r0, k)
        .expect("spec")
        .with_controller(ControllerParams {
            mode: DcMotorControlMode::TorquePid,
            kp: 10.0,
            ki: 5.0,
            kd: 1.0,
            v_max: Some(48.0),
            slew_max: 20.0,
            integral_max: 0.25,
        })
        .expect("ctrl");
    let pslots = pid_spec.slots();
    let mut sp = DcMotorState::from_active_slice(&pid_spec, &[0.5_f64, 0.0_f64]).expect("sp");
    let mut np = sp;
    let out_pid = pid_spec
        .step(
            &sp,
            1.0e-3,
            DcMotorCommand::pid(0.5, 15.0, 2.75), // zero pos/vel error, ff = 2.75 N*m
            0.5,
            15.0,
            KELVIN_AT_20C,
            &mut np,
        )
        .expect("pid");
    assert!((out_pid.torque_em_nm - 2.75).abs() <= 1.0e-13);

    // Drive huge positive step command -> slew clips and integral saturates at +0.25.
    for _ in 0..200 {
        let o = pid_spec
            .step(
                &sp,
                0.01,
                DcMotorCommand::pid(10.0, 0.0, 0.0),
                0.0,
                0.0,
                KELVIN_AT_20C,
                &mut np,
            )
            .expect("windup");
        let _ = o;
        sp = np;
    }
    assert!((sp.integral(&pslots).expect("xi") - 0.25).abs() <= 1.0e-15);
    assert!((sp.slew(&pslots).expect("slew") - 10.0).abs() <= 1.0e-15);
    // Reverse error relative to the slew-limited setpoint (10.0 - 20.0*0.01 = 9.8 rad):
    // position_rad = 12.0 produces err = -2.2 rad and immediately unwinds integral to 0.228.
    pid_spec
        .step(
            &sp,
            0.01,
            DcMotorCommand::pid(0.0, 0.0, 0.0),
            12.0,
            0.0,
            KELVIN_AT_20C,
            &mut np,
        )
        .expect("unwind");
    assert!((np.slew(&pslots).expect("slew") - 9.8).abs() <= 1.0e-14);
    assert!((np.integral(&pslots).expect("xi") - 0.228).abs() <= 1.0e-14);
    assert!(np.integral(&pslots).expect("xi") < 0.25);
}

#[test]
fn g0_datasheet_roundtrip_and_invalid_parameter_refusals() {
    let r_true = 1.35_f64;
    let k_true = 0.18_f64;
    let b_visc = 4.0e-4_f64;
    let v_nom = 24.0_f64;
    let tau_stall = k_true * v_nom / r_true;
    let omega_0 = k_true * v_nom / (k_true * k_true + r_true * b_visc);

    let spec =
        DcMotorSpec::from_nominal_datasheet(v_nom, tau_stall, omega_0, b_visc).expect("datasheet");
    assert!((spec.k_nm_per_a - k_true).abs() <= 1.0e-14);
    assert!((spec.r0_ohm - r_true).abs() <= 1.0e-14);
    let quad = spec.k_nm_per_a * spec.k_nm_per_a * omega_0 - spec.k_nm_per_a * v_nom
        + spec.r0_ohm * b_visc * omega_0;
    assert!(quad.abs() <= 1.0e-14);

    let ke_rec =
        solve_datasheet_ke_from_resistance(v_nom, r_true, omega_0, b_visc).expect("ke quadratic");
    assert!((ke_rec - k_true).abs() <= 1.0e-14);

    let k_gm = motor_constant_geometric_mean(0.16, 0.25).expect("gm");
    assert!((k_gm - 0.2).abs() <= 1.0e-15);
    let spec_ktke = DcMotorSpec::from_kt_ke(1.0, 0.16, 0.25).expect("ktke");
    assert!((spec_ktke.k_nm_per_a - 0.2).abs() <= 1.0e-15);

    // Invalid discriminant (4 * R * B * omega_0^2 > V_nom^2) refused.
    assert!(matches!(
        solve_datasheet_ke_from_resistance(12.0, 2.0, 100.0, 0.01),
        Err(ControlError::InvalidParameter { .. })
    ));
    // Viscous loss >= stall torque refused.
    assert!(matches!(
        DcMotorSpec::from_nominal_datasheet(24.0, 1.0, 100.0, 0.01),
        Err(ControlError::InvalidParameter { .. })
    ));

    // R(T) <= 0 refused (copper at 20 K: 1 + 0.00393 * (20 - 293.15) < 0).
    let copper = DcMotorSpec::new(1.0, 0.2)
        .expect("c")
        .with_thermal(ThermalParams::copper_external(KELVIN_AT_20C))
        .expect("th");
    assert!(1.0 + COPPER_ALPHA_PER_K * (20.0 - KELVIN_AT_20C) < 0.0);
    assert!(matches!(
        copper.resistance_at(20.0),
        Err(ControlError::InvalidSample { .. })
    ));
    assert!(matches!(
        copper.resistance_at(0.0),
        Err(ControlError::InvalidSample { .. })
    ));
    let st = copper.initial_state().expect("init");
    let mut next = st;
    assert!(matches!(
        copper.step(
            &st,
            1.0e-3,
            DcMotorCommand::voltage(5.0),
            0.0,
            0.0,
            20.0,
            &mut next
        ),
        Err(ControlError::InvalidSample { .. })
    ));

    // DirectVoltage + ki > 0 refused; r_th > 0 + c_th == 0 refused; f_static < f_coulomb refused.
    assert!(
        DcMotorSpec::new(1.0, 0.2)
            .expect("ok")
            .with_controller(ControllerParams {
                ki: 1.0,
                ..ControllerParams::DIRECT
            })
            .is_err()
    );
    assert!(
        DcMotorSpec::new(1.0, 0.2)
            .expect("ok")
            .with_thermal(ThermalParams {
                r_th_k_per_w: 3.0,
                c_th_j_per_k: 0.0,
                ..ThermalParams::NONE
            })
            .is_err()
    );
    assert!(
        DcMotorSpec::new(1.0, 0.2)
            .expect("ok")
            .with_lugre(LugreParams {
                sigma0: 100.0,
                sigma1: 1.0,
                f_coulomb: 2.0,
                f_static: 1.0,
                v_stribeck: 0.1,
            })
            .is_err()
    );
}

#[test]
fn g0_analytical_derivatives_match_central_fd_across_regimes() {
    let dt = 1.0e-3_f64;
    let eps = 1.0e-6_f64;

    let check_case =
        |label: &str, spec: &DcMotorSpec, state: &DcMotorState, x0: [f64; 8], use_bus: bool| {
            let to_args = |x: [f64; 8]| {
                (
                    DcMotorCommand {
                        voltage_v: x[0],
                        u_pos: x[1],
                        u_vel: x[2],
                        u_ff: x[3],
                    },
                    x[4],
                    x[5],
                    x[6],
                    use_bus.then(|| x[7]),
                )
            };
            let (cmd0, p0, v0, t0, b0) = to_args(x0);
            let d = spec
                .derivatives_with_bus_cap(state, dt, cmd0, p0, v0, t0, b0)
                .expect("derivs");
            let n_cols = if use_bus { 8 } else { 7 };
            for c in 0..n_cols {
                let mut xp = x0;
                let mut xm = x0;
                xp[c] += eps;
                xm[c] -= eps;
                let (cp, pp, vp, tp, bp) = to_args(xp);
                let (cm, pm, vm, tm, bm) = to_args(xm);
                let mut sp = *state;
                let mut sm = *state;
                let op = spec
                    .step_with_bus_cap(state, dt, cp, pp, vp, tp, bp, &mut sp)
                    .expect("op");
                let om = spec
                    .step_with_bus_cap(state, dt, cm, pm, vm, tm, bm, &mut sm)
                    .expect("om");
                for (name, ana, fp, fm) in [
                    (
                        "v_app",
                        d.d_voltage_applied[c],
                        op.voltage_applied_v,
                        om.voltage_applied_v,
                    ),
                    ("i", d.d_current[c], op.current_a, om.current_a),
                    (
                        "tau",
                        d.d_torque_total[c],
                        op.torque_total_nm,
                        om.torque_total_nm,
                    ),
                    (
                        "q_in",
                        d.d_heat_port_in[c],
                        op.heat_port_in_w,
                        om.heat_port_in_w,
                    ),
                ] {
                    let fd = (fp - fm) / (2.0 * eps);
                    let tol = 1.0e-6 * ana.abs().max(fd.abs()) + 1.0e-6;
                    assert!(
                        (ana - fd).abs() <= tol,
                        "{label} {name}[{c}]: ana={ana:.8e} fd={fd:.8e} diff={:.3e}",
                        (ana - fd).abs()
                    );
                }
            }
        };

    // (a) External copper Heat port, stateless current, cogging + LuGre (act_early = true)
    let ext_stateless = DcMotorSpec::new(1.1, 0.24)
        .expect("s")
        .with_thermal(ThermalParams::copper_external(KELVIN_AT_20C))
        .expect("th")
        .with_lugre(sample_lugre())
        .expect("lg")
        .with_cogging(sample_cogging())
        .expect("cg")
        .with_act_early(true);
    let st_a = DcMotorState::from_active_slice(&ext_stateless, &[8.0e-5_f64]).expect("st_a");
    check_case(
        "ext_stateless",
        &ext_stateless,
        &st_a,
        [11.0, 0.0, 0.0, 0.0, 0.42, 3.2, 315.0, 24.0],
        false,
    );

    // (b) External copper Heat port, stateful current (act_early = true) -> tests d(i_next)/d(R(T_port))
    let ext_stateful = ext_stateless
        .with_electrical_time_constant(2.0e-3)
        .expect("te");
    let st_b =
        DcMotorState::from_active_slice(&ext_stateful, &[-6.0e-5_f64, 2.4_f64]).expect("st_b");
    check_case(
        "ext_stateful_early",
        &ext_stateful,
        &st_b,
        [14.0, 0.0, 0.0, 0.0, 0.25, -1.7, 330.0, 24.0],
        false,
    );

    // (c) Full 5-state TorquePid unsaturated, act_early = false & true
    for early in [false, true] {
        let full = sample_five_state_spec(early);
        let st_f = DcMotorState::from_active_slice(
            &full,
            &[0.5_f64, 0.15_f64, 318.0_f64, 9.0e-5_f64, 1.8_f64],
        )
        .expect("st_f");
        check_case(
            if early { "full_early" } else { "full_late" },
            &full,
            &st_f,
            [0.0, 0.51, 1.2, 0.4, 0.38, 2.1, 298.15, 48.0],
            true,
        );
    }

    // (d) Bus-voltage clamped (v_bus = 10 < v_max = 36)
    let full_e = sample_five_state_spec(true);
    let st_sat = DcMotorState::from_active_slice(
        &full_e,
        &[2.0_f64, 0.5_f64, 310.0_f64, 5.0e-5_f64, 3.0_f64],
    )
    .expect("st_sat");
    check_case(
        "bus_clamped",
        &full_e,
        &st_sat,
        [0.0, 2.01, 0.0, 2.0, 0.1, 1.5, 298.15, 10.0],
        true,
    );

    // (e) Zero torque limit (i_max = 0) with cogging + LuGre
    let zero_i = ext_stateless
        .with_saturation(SaturationParams {
            tau_max: Some(0.0),
            di_dt_max: None,
        })
        .expect("sat");
    check_case(
        "zero_imax",
        &zero_i,
        &st_a,
        [0.0, 0.0, 0.0, 0.0, 0.35, 0.8, 305.0, 24.0],
        false,
    );
}

#[cfg(feature = "component")]
mod component_conformance {
    use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
    use std::cell::Cell;

    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_control::ControlError;
    use fs_control::dcmotor::{
        ControllerParams, DcMotorComponent, DcMotorControlMode, DcMotorSpec, DcMotorState,
        ElectricalPortMode, KELVIN_AT_20C, KELVIN_AT_25C, SaturationParams, ThermalParams,
    };
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::PortKind;
    use fs_ports::component::conformance::{
        Case, Observed, check_component, check_port_tangent, check_zero_alloc_propose,
    };
    use fs_ports::component::{Carrier, Component, PortRole};

    use super::{sample_cogging, sample_five_state_spec, sample_lugre};

    struct Counting;

    thread_local! {
        static TRACKING: Cell<bool> = const { Cell::new(false) };
        static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    }

    fn record_alloc() {
        if TRACKING.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        }
    }

    fn allocations_of(work: &mut dyn FnMut()) -> usize {
        ALLOCATIONS.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));
        work();
        TRACKING.with(|t| t.set(false));
        ALLOCATIONS.with(Cell::get)
    }

    // SAFETY: pure forwarding wrapper over `std::alloc::System` with thread-local
    // allocation counting; never inspects or retains delegated memory.
    #[allow(unsafe_code)]
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record_alloc();
            unsafe { SystemAllocator.alloc(layout) }
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record_alloc();
            unsafe { SystemAllocator.alloc_zeroed(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { SystemAllocator.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record_alloc();
            unsafe { SystemAllocator.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new_clock_free();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            f(&Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 23,
                    kernel_id: 23,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        })
    }

    #[test]
    fn g0_g5_component_v1_conformance_tangent_and_zero_alloc() {
        // Verify STATE_CHARTER metadata.
        let charter = DcMotorComponent::STATE_CHARTER.expect("STATE_CHARTER present");
        assert_eq!(charter.state_family, "dc-motor");
        assert_eq!(charter.codec_version, 1);

        // 1. Bare DirectTerminal motor (exact lossless balance when unsaturated, no cogging).
        let bare = DcMotorSpec::new(0.9, 0.2).expect("bare");
        let comp_bare = DcMotorComponent::new(bare).expect("comp_bare");
        assert_eq!(comp_bare.wiring(), ElectricalPortMode::DirectTerminal);
        let p = comp_bare.ports();
        assert_eq!(p.len(), 4);
        assert_eq!(
            p[0].carrier(),
            Carrier::Power(PortKind::ElectricalVoltageCurrent)
        );
        assert_eq!(p[0].role(), PortRole::EffortIn);
        assert_eq!(
            p[1].carrier(),
            Carrier::Power(PortKind::RotationalTorqueAngularVelocity)
        );
        assert_eq!(p[1].role(), PortRole::FlowIn);
        assert_eq!(p[2].carrier(), Carrier::Heat);
        assert_eq!(p[2].role(), PortRole::EffortIn);
        assert_eq!(p[3].carrier(), Carrier::Signal);

        // 2. External copper Heat port + stateful current (act_early) + LuGre micro-reversal + cogging.
        let ext_lugre = DcMotorSpec::new(1.1, 0.24)
            .expect("el")
            .with_electrical_time_constant(2.0e-3)
            .expect("te")
            .with_thermal(ThermalParams::copper_external(KELVIN_AT_20C))
            .expect("th")
            .with_lugre(sample_lugre())
            .expect("lg")
            .with_cogging(sample_cogging())
            .expect("cg")
            .with_act_early(true);
        let comp_ext = DcMotorComponent::new(ext_lugre).expect("comp_ext");
        let z_loaded = 0.8 * sample_lugre().f_static / sample_lugre().sigma0;
        let st_ext = DcMotorState::from_active_slice(&ext_lugre, &[z_loaded, 2.1_f64]).expect("s");
        let stale_ext =
            DcMotorState::from_active_slice(&ext_lugre, &[-3.0e-5_f64, -4.0_f64]).expect("stale");

        // 3. Self-hosted internal thermal temperature slot + stateful current (act_early = false).
        let self_th = DcMotorSpec::new(0.8, 0.18)
            .expect("st")
            .with_electrical_time_constant(3.0e-3)
            .expect("te")
            .with_thermal(ThermalParams::copper_lumped(4.5, 18.0, KELVIN_AT_25C))
            .expect("th")
            .with_lugre(sample_lugre())
            .expect("lg")
            .with_cogging(sample_cogging())
            .expect("cg")
            .with_act_early(false);
        let comp_th = DcMotorComponent::new(self_th).expect("comp_th");
        let st_th = DcMotorState::from_active_slice(&self_th, &[335.0_f64, 1.1e-4_f64, 3.2_f64])
            .expect("s");
        let stale_th =
            DcMotorState::from_active_slice(&self_th, &[295.0_f64, -5.0e-5_f64, -1.0_f64])
                .expect("stale");

        // 4. Disabled driver (V = 0, i_max = 0) with active cogging.
        let zero_i = DcMotorSpec::new(1.0, 0.2)
            .expect("zi")
            .with_cogging(sample_cogging())
            .expect("cg")
            .with_saturation(SaturationParams::from_current_limit(0.0, 0.2).expect("0"))
            .expect("sat");
        let comp_zi = DcMotorComponent::new(zero_i).expect("comp_zi");

        // 5. Full 5-state InverterBus TorquePid (act_early = true), unsaturated.
        let full = sample_five_state_spec(true);
        let comp_full = DcMotorComponent::new(full).expect("comp_full");
        assert_eq!(comp_full.wiring(), ElectricalPortMode::InverterBus);
        assert_eq!(comp_full.ports().len(), 5);
        let st_full = DcMotorState::from_active_slice(
            &full,
            &[0.5_f64, 0.12_f64, 315.0_f64, 8.0e-5_f64, 1.9_f64],
        )
        .expect("sf");
        let stale_full = DcMotorState::from_active_slice(
            &full,
            &[-1.0_f64, -0.5_f64, 400.0_f64, -1.0e-4_f64, -5.0_f64],
        )
        .expect("stale_f");

        // 6. Full 5-state InverterBus under bus-voltage saturation & slew saturation.
        let st_sat = DcMotorState::from_active_slice(
            &full,
            &[0.1_f64, 0.4_f64, 320.0_f64, 6.0e-5_f64, 2.5_f64],
        )
        .expect("ssat");

        // 7. Torque-clamped DirectTerminal motor.
        let tclamp = DcMotorSpec::new(0.4, 0.25)
            .expect("tc")
            .with_saturation(SaturationParams {
                tau_max: Some(3.0),
                di_dt_max: None,
            })
            .expect("sat");
        let comp_tc = DcMotorComponent::new(tclamp).expect("comp_tc");

        let dt = 1.0e-3_f64;
        let entries: Vec<(
            &str,
            &DcMotorComponent,
            DcMotorState,
            DcMotorState,
            Vec<f64>,
        )> = vec![
            (
                "bare_direct",
                &comp_bare,
                bare.initial_state().expect("i"),
                bare.initial_state().expect("i"),
                vec![14.0_f64, 12.0_f64, 300.0_f64, 0.3_f64],
            ),
            (
                "ext_copper_micro_reversal",
                &comp_ext,
                st_ext,
                stale_ext,
                vec![6.0_f64, -0.002_f64, 318.0_f64, 0.45_f64],
            ),
            (
                "self_hosted_thermal",
                &comp_th,
                st_th,
                stale_th,
                vec![15.0_f64, 8.5_f64, 298.15_f64, 0.22_f64],
            ),
            (
                "zero_voltage_zero_imax_cogging",
                &comp_zi,
                zero_i.initial_state().expect("i"),
                zero_i.initial_state().expect("i"),
                vec![0.0_f64, 1.5_f64, 298.15_f64, 0.11_f64],
            ),
            (
                "full_5state_inverter_unsat",
                &comp_full,
                st_full,
                stale_full,
                vec![
                    48.0_f64, 2.2_f64, 298.15_f64, 0.38_f64, 0.51_f64, 1.5_f64, 0.4_f64,
                ],
            ),
            (
                "full_5state_inverter_bus_and_slew_sat",
                &comp_full,
                st_sat,
                stale_full,
                vec![
                    10.0_f64, 1.4_f64, 298.15_f64, -0.8_f64, 5.0_f64, 0.0_f64, 2.0_f64,
                ],
            ),
            (
                "tau_clamped_direct",
                &comp_tc,
                tclamp.initial_state().expect("i"),
                tclamp.initial_state().expect("i"),
                vec![24.0_f64, 5.0_f64, 300.0_f64, 0.0_f64],
            ),
        ];

        with_cx(|cx| {
            for (label, comp, state, stale, inputs) in &entries {
                let case = Case {
                    state,
                    stale,
                    dt_s: dt,
                    inputs,
                };
                let obs = check_component(*comp, &case, cx)
                    .unwrap_or_else(|e| panic!("check_component failed for {label}: {e}"));
                if let Observed::Stepped {
                    receipt, outputs, ..
                } = obs
                {
                    assert!(receipt.dissipated_j >= 0.0, "{label}: negative dissipation");
                    if *label == "bare_direct" {
                        assert!(
                            receipt.numerical_loss_j.abs() <= 1.0e-14,
                            "bare_direct numerical loss {}",
                            receipt.numerical_loss_j
                        );
                    }
                    if *label == "zero_voltage_zero_imax_cogging" {
                        assert_eq!(outputs[0], 0.0);
                        assert!(outputs[1].abs() > 0.2, "cogging missing at V=0, i_max=0");
                    }
                } else {
                    panic!("{label}: unexpected Shortened proposal");
                }

                // Avoid check_port_tangent perturbing exactly across omega=0 kink (all cases have |omega| >= 0.002 >> cbrt(eps)*1 ~ 6e-6).
                check_port_tangent(*comp, &case, 1.0e-5, 1.0e-6, cx)
                    .unwrap_or_else(|e| panic!("check_port_tangent failed for {label}: {e}"));

                check_zero_alloc_propose(*comp, &case, 2, 32, allocations_of, cx)
                    .unwrap_or_else(|e| panic!("check_zero_alloc_propose failed for {label}: {e}"));

                // Verify Component encode_state / decode_state & identity_words round-trip.
                let mut words = Vec::new();
                assert!(comp.encode_state(state, &mut words));
                assert_eq!(comp.decode_state(&words), Some(*state));
                let mut id_w = Vec::new();
                comp.identity_words(&mut id_w);
                assert!(!id_w.is_empty());
            }

            // Domain refusals through Component interface.
            assert!(DcMotorComponent::direct_terminal(full).is_err());
            let mut tmp = st_full;
            let mut out = [0.0_f64; 3];
            assert!(matches!(
                comp_full.propose(
                    &st_full,
                    dt,
                    &[0.0_f64, 1.0, 298.15, 0.0, 0.0, 0.0, 0.0],
                    &mut tmp,
                    &mut out,
                    cx,
                ),
                Err(ControlError::InvalidSample { .. })
            ));
            let tmp_b = bare.initial_state().expect("i");
            let mut out_b = tmp_b;
            assert!(matches!(
                comp_bare.propose(
                    &tmp_b,
                    dt,
                    &[10.0_f64, 0.0, -5.0, 0.0],
                    &mut out_b,
                    &mut out,
                    cx
                ),
                Err(ControlError::InvalidSample { .. })
            ));

            // Also verify DirectVoltage with slew_max uses InverterBus width-1 ctrl port cleanly.
            let slew_v = DcMotorSpec::new(1.0, 0.2)
                .expect("sv")
                .with_controller(ControllerParams {
                    mode: DcMotorControlMode::DirectVoltage,
                    slew_max: 500.0,
                    v_max: Some(24.0),
                    ..ControllerParams::DIRECT
                })
                .expect("ctrl");
            let comp_sv = DcMotorComponent::new(slew_v).expect("comp_sv");
            assert_eq!(comp_sv.wiring(), ElectricalPortMode::InverterBus);
            let s0 = slew_v.initial_state().expect("s0");
            let s_stale = DcMotorState::from_active_slice(&slew_v, &[12.0_f64]).expect("ss");
            let sv_in = [30.0_f64, 5.0_f64, 300.0_f64, 0.1_f64, 0.2_f64];
            let case_sv = Case {
                state: &s0,
                stale: &s_stale,
                dt_s: dt,
                inputs: &sv_in,
            };
            check_component(&comp_sv, &case_sv, cx).expect("slew_v component");
            check_port_tangent(&comp_sv, &case_sv, 1.0e-5, 1.0e-6, cx).expect("slew_v tangent");
            check_zero_alloc_propose(&comp_sv, &case_sv, 2, 32, allocations_of, cx)
                .expect("slew_v zero alloc");
        });
    }
}

#[test]
fn p2_composable_dcmotor_ctrl_spec_and_frob_actuate_cards() {
    use fs_control::dcmotor::DcMotorCtrlSpec;
    use fs_control::drivetrain::{FourQuadEfficiencyCard, GearBacklashCard, ThermalDeratingCard};

    // 1. 0-input passive back-EMF braking (`DcMotorCtrlSpec::NONE`):
    //    exact analytic solution to L dI/dt + R I + K_e * omega = 0 with V = 0!
    let r = 2.0_f64;
    let k = 0.25_f64;
    let tau_e = 0.005_f64; // L = 0.01 H
    let omega = 12.0_f64;
    let dt = 0.001_f64;
    let spec_brake = DcMotorSpec::new(r, k)
        .expect("spec")
        .with_electrical_time_constant(tau_e)
        .expect("tau_e")
        .with_ctrl_spec(DcMotorCtrlSpec::NONE)
        .expect("none");
    assert!(spec_brake.effective_ctrl_spec().is_empty());

    let mut st = spec_brake.initial_state().expect("init");
    let mut st_next = st;
    let cmd_ignored = DcMotorCommand {
        voltage_v: 48.0,
        u_pos: 5.0,
        u_vel: 10.0,
        u_ff: 9.0,
    };
    for step in 1..=20 {
        let out = spec_brake
            .step(&st, dt, cmd_ignored, 0.0, omega, KELVIN_AT_25C, &mut st_next)
            .expect("step");
        st = st_next;
        assert_eq!(out.voltage_applied_v, 0.0, "NONE must ignore all command channels");
        let t = (step as f64) * dt;
        let i_analytic = -(k * omega / r) * (1.0 - (-t / tau_e).exp());
        let slots = spec_brake.slots();
        let i_sim = st.current_a(&slots).expect("current slot");
        assert!(
            (i_sim - i_analytic).abs() < 1.0e-12,
            "step {step}: i_sim={i_sim} vs analytic={i_analytic}"
        );
    }

    // 2. Slew-rate limiting on VEL and FF channels (previously impossible!).
    let spec_vel_slew = DcMotorSpec::new(1.5, 0.2)
        .expect("spec")
        .with_controller(ControllerParams {
            mode: DcMotorControlMode::TorquePid,
            kp: 0.0,
            ki: 0.0,
            kd: 3.0,
            v_max: None,
            slew_max: 50.0,
            integral_max: 0.0,
        })
        .expect("ctrl")
        .with_ctrl_spec(DcMotorCtrlSpec::VEL)
        .expect("vel");
    let s0 = spec_vel_slew.initial_state().expect("s0");
    let mut s1 = s0;
    let out_v = spec_vel_slew
        .step(
            &s0,
            0.01,
            DcMotorCommand {
                voltage_v: 99.0, // masked off!
                u_pos: 99.0,     // masked off!
                u_vel: 5.0,      // clamped by slew_max*dt = 0.5!
                u_ff: 99.0,      // masked off!
            },
            0.0,
            0.0,
            KELVIN_AT_25C,
            &mut s1,
        )
        .expect("vel step");
    assert!(out_v.saturation.slew_clamped);
    let expected_v = (1.5 / 0.2) * (3.0 * 0.5);
    assert!((out_v.voltage_applied_v - expected_v).abs() < 1.0e-12);

    let spec_ff_slew = DcMotorSpec::new(1.5, 0.2)
        .expect("spec")
        .with_controller(ControllerParams {
            mode: DcMotorControlMode::TorquePid,
            kp: 0.0,
            ki: 0.0,
            kd: 0.0,
            v_max: None,
            slew_max: 100.0,
            integral_max: 0.0,
        })
        .expect("ctrl")
        .with_ctrl_spec(DcMotorCtrlSpec::FF.union(DcMotorCtrlSpec::VOLTAGE))
        .expect("ff+v");
    let f0 = spec_ff_slew.initial_state().expect("f0");
    let mut f1 = f0;
    let out_f = spec_ff_slew
        .step(
            &f0,
            0.01,
            DcMotorCommand {
                voltage_v: 2.5,
                u_pos: 0.0,
                u_vel: 0.0,
                u_ff: 10.0, // slewed to 1.0 Nm
            },
            0.0,
            0.0,
            KELVIN_AT_25C,
            &mut f1,
        )
        .expect("ff step");
    assert!(out_f.saturation.slew_clamped);
    let expected_fv = (1.5 / 0.2) * 1.0 + 2.5;
    assert!((out_f.voltage_applied_v - expected_fv).abs() < 1.0e-12);

    // 3. GearBacklashCard deadband, stored energy & unilateral flank contact.
    let backlash = GearBacklashCard {
        half_backlash_rad: 0.01,
        mesh_stiffness_nm_per_rad: 500.0,
        mesh_damping_nm_s_per_rad: 2.0,
    };
    let inside = backlash.evaluate(0.008, 3.0).expect("inside");
    assert!(!inside.engaged);
    assert_eq!(inside.torque_nm, 0.0);
    assert_eq!(inside.stored_energy_j, 0.0);
    let engaged = backlash.evaluate(0.03, 0.5).expect("engaged");
    assert!(engaged.engaged);
    assert!((engaged.torque_nm - (500.0 * 0.02 + 2.0 * 0.5)).abs() < 1.0e-12);
    assert!((engaged.stored_energy_j - 0.5 * 500.0 * 0.02 * 0.02).abs() < 1.0e-12);
    assert!(engaged.power_dissipated_w >= 0.0);

    // 4. FourQuadEfficiencyCard First-Law passivity across all 4 quadrants.
    let eff = FourQuadEfficiencyCard {
        eta_forward: 0.90,
        eta_backdrive: 0.80,
        viscous_drag_nm_s_per_rad: 0.05,
        coulomb_drag_nm: 0.2,
        smooth_vel_eps: 1.0e-3,
    };
    for &(tau_in, omega_out) in &[(10.0, 2.0), (-10.0, -2.0), (10.0, -2.0), (-10.0, 2.0)] {
        let ev = eff.apply(tau_in, omega_out).expect("4q");
        assert!(ev.mechanical_loss_w >= 0.0, "First-Law violation at ({tau_in}, {omega_out})");
        assert_eq!(ev.is_motoring, tau_in * omega_out >= 0.0);
        // Net motoring output power <= motor input power; net backdrive braking >= motor power.
        if ev.is_motoring {
            assert!(ev.tau_output_nm * omega_out <= tau_in * omega_out + 1.0e-12);
        }
    }

    // 5. ThermalDeratingCard ramp & linear torque derating.
    let thermal = ThermalDeratingCard {
        temp_derate_start_k: 363.15, // 90 C
        temp_shutdown_k: 393.15,     // 120 C
        r_th_k_per_w: 2.0,
        c_th_j_per_k: 25.0,
        t_amb_k: KELVIN_AT_25C,
        r0_ohm: 0.5,
        t_ref_k: KELVIN_AT_25C,
        alpha_per_k: COPPER_ALPHA_PER_K,
    };
    assert_eq!(thermal.derating_factor(350.0), 1.0);
    assert!((thermal.derating_factor(378.15) - 0.5).abs() < 1.0e-12);
    assert_eq!(thermal.derating_factor(400.0), 0.0);
    assert!((thermal.derated_torque_limit(40.0, 378.15) - 20.0).abs() < 1.0e-12);
    let (t1, p_joule) = thermal.step_temperature(KELVIN_AT_25C, 10.0, 1.0).expect("t1");
    assert!((p_joule - 50.0).abs() < 1.0e-12);
    assert!(t1 > KELVIN_AT_25C);
}
