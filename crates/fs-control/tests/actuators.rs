#![deny(unsafe_code)]
//! Gauntlet G0/G1 verification for the composable general actuator family in
//! `fs_control::actuators`.
//!
//! Compiles and runs cleanly under both default features (no `fs-ports` /
//! `fs-exec`) and `--features component` / `--all-features`, adding full
//! `check_component`, `check_port_tangent`, and thread-local counting-allocator
//! `check_zero_alloc_propose` gates when `component` is enabled.
//!
//! Note: uses `#![deny(unsafe_code)]` (matching `delayed_signal.rs` and
//! `history.rs`) solely so the `#[cfg(feature = "component")]` test binary may
//! install a forwarding `GlobalAlloc` counter with `#[allow(unsafe_code)]`. All
//! production modules under `fs_control::actuators` carry `#![forbid(unsafe_code)]`.

use core::f64::consts::{FRAC_PI_4, PI, TAU};

use fs_control::ControlError;
use fs_control::actuators::muscle::{
    MuscleDynParams, MuscleForceParams, force_length, force_length_deriv, force_velocity,
    force_velocity_deriv, passive_force_length, passive_force_length_deriv, quintic_sigmoid,
    quintic_sigmoid_deriv,
};
use fs_control::actuators::presets;
use fs_control::actuators::{
    ActivationDyn, ActuatorSpec, BiasLaw, ForceLaw, GainLaw, PidInputSpec, So3InputChart,
    dampratio_to_kv, reanchor_so3_expmap, wrap_error, wrap_setpoint,
};
use fs_control::history::{HistoryBuffer, HistoryChannelSpec, HistoryInterp};
use fs_math::det;

const FD_EPS: f64 = 6.0e-6;

#[test]
fn g1_filter_exact_matches_analytical_exponential_at_100x_tau() {
    let tau = 1.0e-3;
    let spec_exact = ActuatorSpec::new(
        ActivationDyn::FilterExact {
            time_const_s: tau,
            act_range: None,
        },
        ForceLaw {
            gain: GainLaw::Fixed(1.0),
            bias: BiasLaw::None,
        },
    )
    .unwrap()
    .with_act_early(true);

    // Rising step and decaying step across 12 orders of magnitude of h / tau, including h = 100 * tau.
    for &(a0, u) in &[(0.2, 1.5), (1.0, 0.0), (-0.75, 2.25)] {
        let old = spec_exact.initial_state_with_act(&[a0]).unwrap();
        let mut next = old.clone();
        let mut force = [0.0];
        for &ratio in &[1.0e-9, 1.0e-6, 1.0e-3, 0.25, 1.0, 10.0, 100.0, 500.0] {
            let h = ratio * tau;
            spec_exact
                .eval_step(&old, h, &[u], &[0.0], &[0.0], &mut next, &mut force)
                .unwrap();
            let exact = u + (a0 - u) * det::exp(-ratio);
            let err = (next.act(1)[0] - exact).abs();
            assert!(
                err <= 1.0e-13,
                "a0={a0} u={u} ratio={ratio}: got={} exact={exact} err={err}",
                next.act(1)[0]
            );
            // act_early = true: output equals next activation directly.
            assert_eq!(force[0], next.act(1)[0]);
            // Always strictly bounded between endpoints (unconditional stability).
            let lo = a0.min(u);
            let hi = a0.max(u);
            assert!(next.act(1)[0] >= lo - 1.0e-15 && next.act(1)[0] <= hi + 1.0e-15);
        }
    }

    // Semigroup property: 10 steps of 0.1 * h match 1 step of h to <= 1e-13.
    let h = 5.0 * tau;
    let start = spec_exact.initial_state_with_act(&[0.3]).unwrap();
    let mut one_step = start.clone();
    let mut f = [0.0];
    spec_exact
        .eval_step(&start, h, &[1.7], &[0.0], &[0.0], &mut one_step, &mut f)
        .unwrap();
    let mut cur = start;
    let mut tmp = cur.clone();
    for _ in 0..10 {
        spec_exact
            .eval_step(&cur, 0.1 * h, &[1.7], &[0.0], &[0.0], &mut tmp, &mut f)
            .unwrap();
        core::mem::swap(&mut cur, &mut tmp);
    }
    assert!((cur.act(1)[0] - one_step.act(1)[0]).abs() <= 1.0e-13);

    // Contrast: forward-Euler Filter at h = 100 * tau overshoots wildly.
    let spec_euler = ActuatorSpec::new(
        ActivationDyn::Filter {
            time_const_s: tau,
            act_range: None,
        },
        ForceLaw {
            gain: GainLaw::Fixed(1.0),
            bias: BiasLaw::None,
        },
    )
    .unwrap();
    let old = spec_euler.initial_state_with_act(&[0.0]).unwrap();
    let mut next_euler = old.clone();
    spec_euler
        .eval_step(
            &old,
            100.0 * tau,
            &[1.0],
            &[0.0],
            &[0.0],
            &mut next_euler,
            &mut f,
        )
        .unwrap();
    assert!((next_euler.act(1)[0] - 100.0).abs() <= 1.0e-12);
}

#[test]
fn g0_millard_muscle_curves_asymmetry_auto_scale_and_derivatives() {
    let lmin = 0.5;
    let lmax = 1.6;
    let fpmax = 1.3;
    let fvmax = 1.2;

    // Endpoints & peaks.
    assert_eq!(force_length(1.0, lmin, lmax), 1.0);
    assert_eq!(force_length(lmin, lmin, lmax), 0.0);
    assert_eq!(force_length(lmax, lmin, lmax), 0.0);
    assert_eq!(force_length(lmin - 0.1, lmin, lmax), 0.0);
    assert_eq!(force_length(lmax + 0.1, lmin, lmax), 0.0);
    assert_eq!(force_velocity(0.0, fvmax), 1.0);
    assert_eq!(force_velocity(-1.0, fvmax), 0.0);
    assert_eq!(force_velocity(-2.0, fvmax), 0.0);
    assert_eq!(force_velocity(fvmax - 1.0, fvmax), fvmax);
    assert_eq!(force_velocity(1.0, fvmax), fvmax);
    assert_eq!(passive_force_length(1.0, lmax, fpmax), 0.0);
    assert_eq!(passive_force_length(0.7, lmax, fpmax), 0.0);

    // C^1 continuity across all FL, FV, FP knots (concentric <-> eccentric at V = 0).
    let tiny = 1.0e-11;
    for &lk in &[lmin, 0.5 * (lmin + 1.0), 1.0, 0.5 * (1.0 + lmax), lmax] {
        assert!(
            (force_length(lk + tiny, lmin, lmax) - force_length(lk - tiny, lmin, lmax)).abs()
                <= 1.0e-9
        );
        assert!(
            (force_length_deriv(lk + tiny, lmin, lmax) - force_length_deriv(lk - tiny, lmin, lmax))
                .abs()
                <= 1.0e-8
        );
    }
    for &vk in &[-1.0, 0.0, fvmax - 1.0] {
        assert!(
            (force_velocity(vk + tiny, fvmax) - force_velocity(vk - tiny, fvmax)).abs() <= 1.0e-9
        );
        assert!(
            (force_velocity_deriv(vk + tiny, fvmax) - force_velocity_deriv(vk - tiny, fvmax)).abs()
                <= 1.0e-8
        );
    }
    for &pk in &[1.0, 0.5 * (1.0 + lmax)] {
        assert!(
            (passive_force_length(pk + tiny, lmax, fpmax)
                - passive_force_length(pk - tiny, lmax, fpmax))
            .abs()
                <= 1.0e-9
        );
        assert!(
            (passive_force_length_deriv(pk + tiny, lmax, fpmax)
                - passive_force_length_deriv(pk - tiny, lmax, fpmax))
            .abs()
                <= 1.0e-8
        );
    }

    // Quintic sigmoid endpoints & symmetry.
    assert_eq!(quintic_sigmoid(0.0), 0.0);
    assert_eq!(quintic_sigmoid(0.5), 0.5);
    assert_eq!(quintic_sigmoid(1.0), 1.0);
    assert_eq!(quintic_sigmoid_deriv(0.0), 0.0);
    assert_eq!(quintic_sigmoid_deriv(1.0), 0.0);
    assert!((quintic_sigmoid_deriv(0.5) - 1.875).abs() <= 1.0e-15);

    // Asymmetric activation (tau_act < tau_deact): activation rises faster than deactivation falls.
    let dyn_hard = MuscleDynParams::new(0.01, 0.04, 0.0).unwrap();
    let (ta0, td0) = dyn_hard.timescales(0.2);
    assert!(ta0 < td0, "expected tau_act ({ta0}) < tau_deact ({td0})");
    let rise_rate = dyn_hard.activation_rate(0.8, 0.2); // dctrl = +0.6
    let fall_rate = dyn_hard.activation_rate(0.2, 0.8); // dctrl = -0.6
    assert!(rise_rate > 0.0 && fall_rate < 0.0);
    assert!(
        rise_rate > fall_rate.abs(),
        "rise {rise_rate} should beat |fall| {}",
        fall_rate.abs()
    );

    // Auto peak force: scale / acc0 vs explicit peak_force_n.
    let fp_auto = MuscleForceParams {
        length_range: [0.15, 0.21],
        scale: 300.0,
        acc0: 1.5,
        peak_force_n: None,
        ..MuscleForceParams::default()
    };
    assert!((fp_auto.effective_peak_force() - 200.0).abs() <= 1.0e-13);
    assert!((fp_auto.optimum_length() - 0.2).abs() <= 1.0e-13);
    // At L = 1 (len = 0.20), V = 0: active_gain = -200, passive_bias = 0.
    assert!((fp_auto.active_gain(0.20, 0.0) - (-200.0)).abs() <= 1.0e-12);
    assert!(fp_auto.passive_bias(0.20).abs() <= 1.0e-15);

    // Analytical derivatives vs central FD for smooth sigmoid (`tau_smooth = 0.2`) and `act_early`.
    let dyn_smooth = MuscleDynParams::new(0.01, 0.04, 0.2).unwrap();
    let spec = presets::muscle(dyn_smooth, fp_auto)
        .unwrap()
        .with_act_early(true);
    let old = spec.initial_state_with_act(&[0.35]).unwrap();
    let dt = 0.002;
    for &(u, len, vel) in &[
        (0.42, 0.18, -0.05), // inside sigmoid, ascending FL, concentric FV
        (0.30, 0.23, 0.03),  // inside sigmoid, descending FL + passive FP, eccentric FV
        (0.85, 0.29, 0.20),  // beyond sigmoid, linear passive FP, saturated eccentric FV
    ] {
        let d = spec
            .eval_derivatives(&old, dt, &[u], &[len], &[vel])
            .unwrap();
        let eval_f = |uu: f64, ll: f64, vv: f64| -> f64 {
            let mut nxt = old.clone();
            let mut f = [0.0];
            spec.eval_step(&old, dt, &[uu], &[ll], &[vv], &mut nxt, &mut f)
                .unwrap();
            f[0]
        };
        let fd_u = (eval_f(u + FD_EPS, len, vel) - eval_f(u - FD_EPS, len, vel)) / (2.0 * FD_EPS);
        let fd_l = (eval_f(u, len + FD_EPS, vel) - eval_f(u, len - FD_EPS, vel)) / (2.0 * FD_EPS);
        let fd_v = (eval_f(u, len, vel + FD_EPS) - eval_f(u, len, vel - FD_EPS)) / (2.0 * FD_EPS);
        assert!(
            (d.d_force_d_ctrl_scalar() - fd_u).abs() <= 1.0e-6 * fd_u.abs().max(1.0),
            "du mismatch at ({u},{len},{vel}): {} vs {fd_u}",
            d.d_force_d_ctrl_scalar()
        );
        assert!(
            (d.d_force_d_len_scalar() - fd_l).abs() <= 1.0e-6 * fd_l.abs().max(1.0),
            "dl mismatch at ({u},{len},{vel}): {} vs {fd_l}",
            d.d_force_d_len_scalar()
        );
        assert!(
            (d.d_force_d_vel_scalar() - fd_v).abs() <= 1.0e-6 * fd_v.abs().max(1.0),
            "dv mismatch at ({u},{len},{vel}): {} vs {fd_v}",
            d.d_force_d_vel_scalar()
        );
    }
}

#[test]
fn g0_saturation_boundary_derivatives_are_zero() {
    let dt = 0.001;

    // 1. Scalar force_range saturation zeroes d_force/d_{ctrl, len, vel}.
    let pos = presets::position(50.0, 5.0, None)
        .unwrap()
        .with_ctrl_range([-1.0, 1.0])
        .unwrap()
        .with_force_range([-10.0, 10.0])
        .unwrap();
    let st = pos.initial_state().unwrap();
    // Unsaturated interior.
    let d_in = pos
        .eval_derivatives(&st, dt, &[0.1], &[0.0], &[0.0])
        .unwrap();
    assert!(!d_in.force_saturated && !d_in.ctrl_saturated[0]);
    assert_eq!(d_in.d_force_d_ctrl_scalar(), 50.0);
    assert_eq!(d_in.d_force_d_len_scalar(), -50.0);
    assert_eq!(d_in.d_force_d_vel_scalar(), -5.0);

    // Control clamped at upper boundary (+1.0) while force stays inside (-10, 10) (len = 0.9 -> f = 5).
    let d_csat = pos
        .eval_derivatives(&st, dt, &[1.0], &[0.9], &[0.0])
        .unwrap();
    assert!(d_csat.ctrl_saturated[0] && !d_csat.force_saturated);
    assert_eq!(d_csat.d_force_d_ctrl_scalar(), 0.0);
    assert_eq!(d_csat.d_force_d_len_scalar(), -50.0);
    assert_eq!(d_csat.d_force_d_vel_scalar(), -5.0);

    // Force clamped at exact boundary (+10.0) and strictly beyond (+40.0).
    for &u in &[0.2, 0.8] {
        let d_fsat = pos.eval_derivatives(&st, dt, &[u], &[0.0], &[0.0]).unwrap();
        assert!(d_fsat.force_saturated);
        assert_eq!(d_fsat.d_force_d_ctrl_scalar(), 0.0);
        assert_eq!(d_fsat.d_force_d_len_scalar(), 0.0);
        assert_eq!(d_fsat.d_force_d_vel_scalar(), 0.0);
    }

    // 2. Activation act_range clamp zeroes d_force/d_ctrl with act_early = true.
    let iv = presets::int_velocity(40.0, 2.0, Some([-0.5, 0.5]))
        .unwrap()
        .with_act_early(true);
    let iv_st = iv.initial_state_with_act(&[0.49]).unwrap();
    let d_asat = iv
        .eval_derivatives(&iv_st, 0.01, &[5.0], &[0.0], &[0.0])
        .unwrap();
    assert!(d_asat.act_saturated[0]);
    assert_eq!(d_asat.d_force_d_ctrl_scalar(), 0.0);
    assert_eq!(d_asat.d_force_d_len_scalar(), -40.0);

    // 3. SO(3) norm-preserving clamp: radial derivative is 0, tangential matches FD.
    let so3 = presets::so3_orientation(20.0, 2.0, So3InputChart::ExpMap)
        .unwrap()
        .with_force_range([0.0, 5.0])
        .unwrap();
    let so3_st = so3.initial_state().unwrap();
    let ctrl = [0.4, -0.3, 0.5];
    let len = [0.05, 0.1, -0.08];
    let vel = [0.2, -0.1, 0.15];
    let mut nxt = so3_st.clone();
    let mut f = [0.0; 3];
    let info = so3
        .eval_step(&so3_st, dt, &ctrl, &len, &vel, &mut nxt, &mut f)
        .unwrap();
    assert!(info.force_saturated);
    let f_norm = det::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    assert!((f_norm - 5.0).abs() <= 1.0e-14);
    let r_norm = det::sqrt(
        info.force_raw[0] * info.force_raw[0]
            + info.force_raw[1] * info.force_raw[1]
            + info.force_raw[2] * info.force_raw[2],
    );
    let f_hat = [f[0] / f_norm, f[1] / f_norm, f[2] / f_norm];
    for k in 0..3 {
        assert!((f_hat[k] - info.force_raw[k] / r_norm).abs() <= 1.0e-14);
    }
    let ds = so3
        .eval_derivatives(&so3_st, dt, &ctrl, &len, &vel)
        .unwrap();
    assert!(ds.force_saturated);
    for c in 0..3 {
        let radial_c = f_hat[0] * ds.d_force_d_ctrl[0][c]
            + f_hat[1] * ds.d_force_d_ctrl[1][c]
            + f_hat[2] * ds.d_force_d_ctrl[2][c];
        let radial_l = f_hat[0] * ds.d_force_d_len[0][c]
            + f_hat[1] * ds.d_force_d_len[1][c]
            + f_hat[2] * ds.d_force_d_len[2][c];
        let radial_v = f_hat[0] * ds.d_force_d_vel[0][c]
            + f_hat[1] * ds.d_force_d_vel[1][c]
            + f_hat[2] * ds.d_force_d_vel[2][c];
        assert!(radial_c.abs() <= 1.0e-13);
        assert!(radial_l.abs() <= 1.0e-13);
        assert!(radial_v.abs() <= 1.0e-13);
    }

    // 4. SO(3) zero force_range [0.0, 0.0] zeroes all derivatives without division by zero.
    let so3_zero = presets::so3_orientation(10.0, 1.0, So3InputChart::ExpMap)
        .unwrap()
        .with_force_range([0.0, 0.0])
        .unwrap();
    let dz = so3_zero
        .eval_derivatives(&so3_st, dt, &[0.0; 3], &[0.0; 3], &[0.0; 3])
        .unwrap();
    assert!(dz.force_saturated);
    assert_eq!(dz.d_force_d_ctrl, [[0.0; 4]; 3]);
    assert_eq!(dz.d_force_d_len, [[0.0; 3]; 3]);
    assert_eq!(dz.d_force_d_vel, [[0.0; 3]; 3]);
}

#[test]
fn g0_rotational_wrapping_act_early_and_pid_slew_anti_windup() {
    let gear = 2.5;
    let period = TAU * gear;
    assert!((wrap_setpoint(period - 0.1, 0.1, period) - (-0.1)).abs() <= 1.0e-14);
    assert!((wrap_error(period - 0.2, period) - (-0.2)).abs() <= 1.0e-14);

    // Position servo wrapped across continuous joint seam.
    let pos_wrap = presets::position(10.0, 0.0, None)
        .unwrap()
        .with_wrap_period(period)
        .unwrap();
    let st = pos_wrap.initial_state().unwrap();
    let mut nxt = st.clone();
    let mut f = [0.0];
    // length = 0.05, setpoint = period - 0.15 => shortest error is -0.20 (torque = -2.0).
    pos_wrap
        .eval_step(
            &st,
            0.001,
            &[period - 0.15],
            &[0.05],
            &[0.0],
            &mut nxt,
            &mut f,
        )
        .unwrap();
    assert!((f[0] - (-2.0)).abs() <= 1.0e-12, "got {}", f[0]);

    // FilterExact with wrapping filters along shortest arc across the seam.
    let filt_wrap = presets::position(10.0, 0.0, Some(0.01))
        .unwrap()
        .with_wrap_period(period)
        .unwrap()
        .with_act_early(true);
    let fst = filt_wrap.initial_state_with_act(&[0.1]).unwrap();
    let mut fnxt = fst.clone();
    filt_wrap
        .eval_step(
            &fst,
            0.01,
            &[period - 0.1],
            &[0.1],
            &[0.0],
            &mut fnxt,
            &mut f,
        )
        .unwrap();
    // Moving from +0.1 toward -0.1 decreases activation below +0.1 (never jumps toward +period).
    assert!(fnxt.act(1)[0] < 0.1 && fnxt.act(1)[0] > -0.1);

    // act_early = false lags by 1 step vs act_early = true.
    let lag = presets::cylinder(0.01, 2.0, 0.0).unwrap();
    let early = lag.with_act_early(true);
    let s0 = lag.initial_state().unwrap();
    let (mut s_lag, mut s_early) = (s0.clone(), s0.clone());
    let (mut f_lag, mut f_early) = ([0.0], [0.0]);
    lag.eval_step(&s0, 0.005, &[10.0], &[0.0], &[0.0], &mut s_lag, &mut f_lag)
        .unwrap();
    early
        .eval_step(
            &s0,
            0.005,
            &[10.0],
            &[0.0],
            &[0.0],
            &mut s_early,
            &mut f_early,
        )
        .unwrap();
    assert_eq!(f_lag[0], 0.0);
    assert!((f_early[0] - 10.0).abs() <= 1.0e-13); // a1 = 0.005/0.01 * 10 = 5, area*a1 = 10
    assert_eq!(s_lag, s_early);

    // PID with slew-rate limit and anti-windup integral state.
    let pid = presets::pid(
        20.0,
        2.0,
        50.0,
        Some(0.1),
        Some(10.0),
        PidInputSpec::PosVelFf,
    )
    .unwrap()
    .with_act_early(true);
    assert_eq!(pid.ctrl_dim(), 3);
    assert_eq!(pid.act_dim(), 2);
    // Start with slew at 0.0 and integral at upper anti-windup cap +0.1.
    let pst = pid.initial_state_with_act(&[0.0, 0.1]).unwrap();
    let mut pnxt = pst.clone();
    // Request huge positive jump qref = 5.0 -> slew clips to +10.0 * 0.01 = 0.1; integral stays at +0.1!
    pid.eval_step(
        &pst,
        0.01,
        &[5.0, 0.0, 1.5],
        &[0.0],
        &[0.0],
        &mut pnxt,
        &mut f,
    )
    .unwrap();
    assert!((pnxt.act(2)[0] - 0.1).abs() <= 1.0e-15);
    assert!((pnxt.act(2)[1] - 0.1).abs() <= 1.0e-15);
    // force = 20 * 0.1 + 1.5 + 50 * 0.1 = 8.5.
    assert!((f[0] - 8.5).abs() <= 1.0e-13);
    let dp_sat = pid
        .eval_derivatives(&pst, 0.01, &[5.0, 0.0, 1.5], &[0.0], &[0.0])
        .unwrap();
    assert_eq!(dp_sat.d_force_d_ctrl[0][0], 0.0); // slew-saturated
    assert_eq!(dp_sat.d_force_d_ctrl[0][1], 2.0); // kv
    assert_eq!(dp_sat.d_force_d_ctrl[0][2], 1.0); // ff
    assert_eq!(dp_sat.d_force_d_len_scalar(), -20.0); // anti-windup held integral flat

    // Negative error immediately unwinds integral below +0.1.
    pid.eval_step(
        &pst,
        0.01,
        &[-0.05, 0.0, 0.0],
        &[0.2],
        &[0.0],
        &mut pnxt,
        &mut f,
    )
    .unwrap();
    assert!(pnxt.act(2)[1] < 0.1);
}

#[test]
fn g0_delay_ring_integration_and_codec_roundtrip() {
    let h = 1.0e-3;
    let ch =
        HistoryChannelSpec::new(1, 8, 2.0 * h, 0.0, 0.0, HistoryInterp::ZeroOrderHold).unwrap();
    let spec = presets::position(10.0, 1.0, None)
        .unwrap()
        .with_ctrl_range([-2.0, 2.0])
        .unwrap()
        .with_delay(ch)
        .unwrap();
    let hist = HistoryBuffer::new(ch, -h, &[0.0]).unwrap();
    let mut state = spec.initial_state_with_history(0.0, &[], hist).unwrap();
    let mut next = state.clone();
    let cmds = [5.0, 1.0, -3.0, 0.5, 0.0]; // clamped to [2.0, 1.0, -2.0, 0.5, 0.0]
    let expected_delayed = [0.0, 0.0, 2.0, 1.0, -2.0];
    let mut f = [0.0];
    for (k, (&u, &exp_u)) in cmds.iter().zip(&expected_delayed).enumerate() {
        let info = spec
            .eval_step(&state, h, &[u], &[0.0], &[0.0], &mut next, &mut f)
            .unwrap();
        assert!((info.ctrl_delayed[0] - exp_u).abs() <= 1.0e-14, "step {k}");
        assert!((f[0] - 10.0 * exp_u).abs() <= 1.0e-13, "step {k}");
        // Delayed by 2 steps -> zero instantaneous feedthrough derivative w.r.t. ctrl.
        let d = spec
            .eval_derivatives(&state, h, &[u], &[0.0], &[0.0])
            .unwrap();
        assert_eq!(d.d_force_d_ctrl_scalar(), 0.0);
        assert_eq!(d.d_force_d_len_scalar(), -10.0);
        assert_eq!(d.d_force_d_vel_scalar(), -1.0);
        core::mem::swap(&mut state, &mut next);
    }

    // Word codec round-trips bit-for-bit including in-flight delayed commands.
    let mut words = Vec::new();
    assert!(spec.encode_state_words(&state, &mut words));
    let decoded = spec.decode_state_words(&words).unwrap();
    assert_eq!(decoded, state);
    let mut again = Vec::new();
    assert!(spec.encode_state_words(&decoded, &mut again));
    assert_eq!(again, words);
    // Truncated image is refused.
    let mut bad = words;
    bad.pop();
    assert!(spec.decode_state_words(&bad).is_none());
}

#[test]
fn g0_presets_and_refusals() {
    assert!((dampratio_to_kv(25.0, 1.0, 4.0).unwrap() - 20.0).abs() <= 1.0e-14);
    let cyl = presets::cylinder_from_diameter(0.05, 0.2, -10.0).unwrap();
    match cyl.force_law().gain {
        GainLaw::Fixed(area) => assert!((area - FRAC_PI_4 * 0.04).abs() <= 1.0e-15),
        other => panic!("unexpected gain {other:?}"),
    }
    // Damper clamps negative ctrl to 0 (always passive!).
    let dmp = presets::damper(8.0, 2.0).unwrap();
    let dst = dmp.initial_state().unwrap();
    let mut dnxt = dst.clone();
    let mut f = [0.0];
    dmp.eval_step(&dst, 0.001, &[-5.0], &[0.0], &[3.0], &mut dnxt, &mut f)
        .unwrap();
    assert_eq!(f[0], 0.0);
    dmp.eval_step(&dst, 0.001, &[1.5], &[0.0], &[3.0], &mut dnxt, &mut f)
        .unwrap();
    assert!((f[0] - (-36.0)).abs() <= 1.0e-13);

    // Refusals.
    assert!(matches!(
        presets::position(-1.0, 0.0, None),
        Err(ControlError::InvalidParameter { .. })
    ));
    assert!(matches!(
        presets::position(1.0, 0.0, Some(-0.01)),
        Err(ControlError::InvalidParameter { .. })
    ));
    assert!(matches!(
        dampratio_to_kv(10.0, -0.1, 1.0),
        Err(ControlError::InvalidParameter { .. })
    ));
    assert!(matches!(
        presets::cylinder(0.0, 1.0, 0.0),
        Err(ControlError::InvalidParameter { .. })
    ));
    assert!(matches!(
        presets::adhesion(-1.0, 1.0),
        Err(ControlError::InvalidParameter { .. })
    ));
    assert!(matches!(
        presets::damper(1.0, -0.5),
        Err(ControlError::InvalidParameter { .. })
    ));
    assert!(matches!(
        presets::motor(1.0).unwrap().with_ctrl_range([2.0, 1.0]),
        Err(ControlError::InvalidParameter { .. })
    ));
    assert!(matches!(
        presets::so3_orientation(10.0, 1.0, So3InputChart::ExpMap)
            .unwrap()
            .with_force_range([-2.0, -1.0]),
        Err(ControlError::InvalidParameter { .. })
    ));
    assert!(matches!(
        presets::so3_orientation(10.0, 1.0, So3InputChart::ExpMap)
            .unwrap()
            .with_wrap_period(TAU),
        Err(ControlError::InvalidParameter { .. })
    ));
    // Auto peak force with acc0 == 0 refused.
    let bad_muscle = MuscleForceParams {
        acc0: 0.0,
        peak_force_n: None,
        ..MuscleForceParams::default()
    };
    assert!(bad_muscle.validate().is_err());
    // Delay dimension mismatch refused.
    let ch2 = HistoryChannelSpec::new(2, 4, 0.0, 0.0, 0.0, HistoryInterp::Linear).unwrap();
    assert!(presets::motor(1.0).unwrap().with_delay(ch2).is_err());
    // Zero quaternion refused on SO(3) Quaternion servo.
    let so3q = presets::so3_orientation(10.0, 1.0, So3InputChart::Quaternion).unwrap();
    let qst = so3q.initial_state().unwrap();
    let mut qnxt = qst.clone();
    let mut qf = [7.0; 3];
    assert!(matches!(
        so3q.eval_step(
            &qst, 0.001, &[0.0; 4], &[0.0; 3], &[0.0; 3], &mut qnxt, &mut qf
        ),
        Err(ControlError::InvalidSample { .. })
    ));
    assert_eq!(qf, [7.0; 3], "refused step must not modify force_out");
}

#[test]
fn j13_so3_expmap_integrator_reanchors_canonical_ball() {
    // Direct unit checks on `reanchor_so3_expmap`: inside/on ball unchanged,
    // exact 2*pi maps to zero without -0.0, arbitrary multi-turn maps into ||v|| <= pi.
    assert_eq!(reanchor_so3_expmap([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    assert_eq!(reanchor_so3_expmap([PI, 0.0, 0.0]), [PI, 0.0, 0.0]);
    let zero_2pi = reanchor_so3_expmap([-TAU, 0.0, 0.0]);
    for c in zero_2pi {
        assert_eq!(c.to_bits(), 0.0_f64.to_bits());
    }
    let axis = [1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0];
    let v_big = [
        axis[0] * (3.7 * PI),
        axis[1] * (3.7 * PI),
        axis[2] * (3.7 * PI),
    ];
    let v_re = reanchor_so3_expmap(v_big);
    let norm = det::sqrt(v_re[0] * v_re[0] + v_re[1] * v_re[1] + v_re[2] * v_re[2]);
    assert!(norm <= PI + 1.0e-15, "norm={norm}");
    // 3.7*pi - 4*pi = -0.3*pi along `axis`.
    for k in 0..3 {
        assert!((v_re[k] - axis[k] * (-0.3 * PI)).abs() <= 1.0e-13);
    }

    // Long continuous integration past multiple full revolutions stays bounded in ||act|| <= pi
    // and produces the exact same SO(3) geodesic torque as the analytic total angle.
    let kp = 20.0;
    let kv = 1.5;
    let spec = presets::so3_orientation(kp, kv, So3InputChart::ExpMap)
        .unwrap()
        .with_activation_dyn(ActivationDyn::Integrator { act_range: None })
        .unwrap()
        .with_act_early(true);
    let mut state = spec.initial_state().unwrap();
    let mut next = state.clone();
    let mut force = [0.0; 3];
    let rate = [axis[0] * 4.0, axis[1] * 4.0, axis[2] * 4.0];
    let dt = 0.05;
    for step in 1..=100 {
        spec.eval_step(&state, dt, &rate, &[0.0; 3], &[0.0; 3], &mut next, &mut force)
            .unwrap();
        let act = next.act(3);
        let act_norm = det::sqrt(act[0] * act[0] + act[1] * act[1] + act[2] * act[2]);
        assert!(
            act_norm <= PI + 1.0e-12,
            "step {step}: activation norm {act_norm} exceeded pi"
        );
        // Analytic total angle `theta = 4.0 * step * dt`, wrapped into (-pi, pi].
        let theta = 4.0 * (step as f64) * dt;
        let expected_err_angle = theta - TAU * (theta / TAU).round();
        // Skip exact +/-pi cut where double-cover sign flips.
        if (expected_err_angle.abs() - PI).abs() > 1.0e-6 {
            for k in 0..3 {
                let expected_f = kp * axis[k] * expected_err_angle;
                assert!(
                    (force[k] - expected_f).abs() <= 1.0e-11,
                    "step {step} k={k}: got {} expected {expected_f}",
                    force[k]
                );
            }
        }
        state = next.clone();
    }

    // Explicit `act_range` is never violated by re-anchoring (next step's `validate_state` passes).
    let bounded = presets::so3_orientation(kp, kv, So3InputChart::ExpMap)
        .unwrap()
        .with_activation_dyn(ActivationDyn::Integrator {
            act_range: Some([0.0, 4.0]),
        })
        .unwrap();
    let mut bst = bounded.initial_state_with_act(&[3.5, 0.0, 0.0]).unwrap();
    let mut bnxt = bst.clone();
    bounded
        .eval_step(&bst, 0.1, &[1.0, 0.0, 0.0], &[0.0; 3], &[0.0; 3], &mut bnxt, &mut force)
        .unwrap();
    bounded.validate_state(&bnxt).unwrap();
    bst = bnxt.clone();
    bounded
        .eval_step(&bst, 0.1, &[0.0; 3], &[0.0; 3], &[0.0; 3], &mut bnxt, &mut force)
        .unwrap();
}

#[test]
fn j13_scalar_wrap_period_keeps_committed_activation_bounded() {
    // 1. Filtered position servo with wrap_period = TAU driven through 50 revolutions
    // while reported joint length stays wrapped in [-pi, pi].
    let kp = 40.0;
    let kv = 2.0;
    let spec = presets::position(kp, kv, Some(0.05))
        .unwrap()
        .with_activation_dyn(ActivationDyn::FilterExact {
            time_const_s: 0.05,
            act_range: None,
        })
        .unwrap()
        .with_wrap_period(TAU)
        .unwrap()
        .with_act_early(true);

    let mut st = spec.initial_state().unwrap();
    let mut nxt = st.clone();
    let mut force = [0.0];
    let mut unwrapped_a = 0.0;
    let dt = 0.02;
    let alpha = -det::expm1(-dt / 0.05);
    for step in 1..=500 {
        let theta_true = 0.6 * (step as f64); // reaches 300 rad (~48 revolutions)
        let length_wrapped = wrap_error(theta_true - 0.15, TAU);
        let ctrl_wrapped = wrap_error(theta_true, TAU);
        spec.eval_step(
            &st,
            dt,
            &[ctrl_wrapped],
            &[length_wrapped],
            &[0.0],
            &mut nxt,
            &mut force,
        )
        .unwrap();
        let a_committed = nxt.act(1)[0];
        assert!(
            (a_committed - length_wrapped).abs() <= 0.5 * TAU + 1.0e-12,
            "step {step}: committed act {a_committed} drifted away from length {length_wrapped}"
        );
        // Compare against continuous unwrapped filter reference.
        let u_unwrapped = wrap_setpoint(ctrl_wrapped, unwrapped_a, TAU);
        unwrapped_a += (u_unwrapped - unwrapped_a) * alpha;
        let expected_f = kp * wrap_error(unwrapped_a - length_wrapped, TAU);
        assert!(
            (force[0] - expected_f).abs() <= 1.0e-10,
            "step {step}: force {} vs expected {expected_f}",
            force[0]
        );
        st = nxt.clone();
    }

    // 2. PID slew-rate slot with wrap_period stays bounded without corrupting integral slot.
    let pid = presets::pid(30.0, 2.0, 5.0, Some(10.0), Some(25.0), PidInputSpec::Pos)
        .unwrap()
        .with_wrap_period(TAU)
        .unwrap();
    let mut pst = pid.initial_state().unwrap();
    let mut pnxt = pst.clone();
    for step in 1..=200 {
        let theta = 0.15 * (step as f64); // 15 rad/s < 25 rad/s slew limit
        let len_w = wrap_error(theta - 0.05, TAU);
        let ctrl_w = wrap_error(theta, TAU);
        pid.eval_step(&pst, 0.01, &[ctrl_w], &[len_w], &[0.0], &mut pnxt, &mut force)
            .unwrap();
        let slew_act = pnxt.act(2)[0];
        assert!(
            (slew_act - len_w).abs() <= 0.5 * TAU + 1.0e-12,
            "PID slew act drifted: {slew_act} vs {len_w}"
        );
        let expected_int = (step as f64) * 0.01 * 0.05;
        assert!(
            (pnxt.act(2)[1] - expected_int).abs() <= 1.0e-12,
            "PID integral mismatch at step {step}: got {} expected {expected_int}",
            pnxt.act(2)[1]
        );
        pst = pnxt.clone();
    }

    // 3. Explicit `act_range` is respected if wrapping toward an out-of-range length would exit it.
    let bounded = presets::position(kp, kv, Some(0.05))
        .unwrap()
        .with_activation_dyn(ActivationDyn::FilterExact {
            time_const_s: 0.05,
            act_range: Some([-2.0, 2.0]),
        })
        .unwrap()
        .with_wrap_period(TAU)
        .unwrap();
    let bst = bounded.initial_state().unwrap();
    let mut bnxt = bst.clone();
    bounded
        .eval_step(&bst, 0.02, &[0.5], &[20.0 * TAU], &[0.0], &mut bnxt, &mut force)
        .unwrap();
    bounded.validate_state(&bnxt).unwrap();
}

#[test]
fn j13_cylinder_exact_stable_for_large_dt_and_matches_closed_form() {
    let tau = 0.01;
    let diam = 0.08;
    let bias = -12.5;
    let area = FRAC_PI_4 * diam * diam;

    let euler_cyl = presets::cylinder_from_diameter(tau, diam, bias)
        .unwrap()
        .with_act_early(true);
    let exact_cyl = presets::cylinder_exact_from_diameter(tau, diam, bias)
        .unwrap()
        .with_act_early(true);

    // At dt = 5 * tau (> 2 * tau), Euler Filter oscillates & blows up while FilterExact is exact.
    let dt = 5.0 * tau;
    let u = 100.0;
    let mut e_st = euler_cyl.initial_state().unwrap();
    let mut x_st = exact_cyl.initial_state().unwrap();
    let mut e_nxt = e_st.clone();
    let mut x_nxt = x_st.clone();
    let mut e_f = [0.0];
    let mut x_f = [0.0];

    for step in 1..=6 {
        euler_cyl
            .eval_step(&e_st, dt, &[u], &[0.0], &[0.0], &mut e_nxt, &mut e_f)
            .unwrap();
        exact_cyl
            .eval_step(&x_st, dt, &[u], &[0.0], &[0.0], &mut x_nxt, &mut x_f)
            .unwrap();
        let t = (step as f64) * dt;
        let expected_a = u * (1.0 - det::exp(-t / tau));
        let expected_f = area * expected_a + bias;
        assert!(
            (x_nxt.act(1)[0] - expected_a).abs() <= 1.0e-12,
            "step {step}: exact act {} vs {expected_a}",
            x_nxt.act(1)[0]
        );
        assert!(
            (x_f[0] - expected_f).abs() <= 1.0e-12,
            "step {step}: exact force {} vs {expected_f}",
            x_f[0]
        );
        assert!(
            x_nxt.act(1)[0] >= x_st.act(1)[0] && x_nxt.act(1)[0] <= u,
            "exact cylinder must approach setpoint monotonically without overshoot"
        );
        e_st = e_nxt.clone();
        x_st = x_nxt.clone();
    }
    // Confirm Euler Filter did diverge at dt = 5 * tau (`(1 - 5)^6 = 4096`).
    assert!(
        (e_st.act(1)[0] - u).abs() > 1.0e5,
        "expected Euler cylinder instability at dt = 5*tau, got {}",
        e_st.act(1)[0]
    );

    // Direct `cylinder_exact` refusal checks.
    assert!(matches!(
        presets::cylinder_exact(0.0, 1.0, 0.0),
        Err(ControlError::InvalidParameter { .. })
    ));
    assert!(matches!(
        presets::cylinder_exact_from_diameter(0.01, -0.1, 0.0),
        Err(ControlError::InvalidParameter { .. })
    ));
}

#[cfg(feature = "component")]
mod component_conformance {
    use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
    use std::cell::Cell;

    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_control::ControlError;
    use fs_control::actuators::muscle::{MuscleDynParams, MuscleForceParams};
    use fs_control::actuators::presets;
    use fs_control::actuators::{
        ActivationDyn, ActuatorSpec, ActuatorState, GeneralActuatorComponent, PidInputSpec,
        So3InputChart,
    };
    use fs_control::history::{HistoryBuffer, HistoryChannelSpec, HistoryInterp};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::component::conformance::{
        Case, check_component, check_port_tangent, check_zero_alloc_propose,
    };
    use fs_ports::component::{Component, PortTangent, Proposal};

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

    const H: f64 = 1.0e-3;

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new_clock_free();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            f(&Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 22,
                    kernel_id: 22,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        })
    }

    struct PresetCase {
        label: &'static str,
        spec: ActuatorSpec,
        state: ActuatorState,
        stale: ActuatorState,
        inputs: Vec<f64>,
    }

    fn build_all_preset_cases(cx: &Cx<'_>) -> Vec<PresetCase> {
        let mut cases = Vec::new();

        // 1. Motor
        let motor = presets::motor(3.5).unwrap();
        cases.push(PresetCase {
            label: "motor",
            state: motor.initial_state().unwrap(),
            stale: motor.initial_state().unwrap(),
            inputs: vec![1.25, 0.3, -0.4],
            spec: motor,
        });

        // 2. Position (direct PD)
        let pos = presets::position(40.0, 4.0, None).unwrap();
        cases.push(PresetCase {
            label: "position",
            state: pos.initial_state().unwrap(),
            stale: pos.initial_state().unwrap(),
            inputs: vec![0.6, 0.2, -0.5],
            spec: pos,
        });

        // 3. Position + dampratio + FilterExact + act_early
        let pos_dr = presets::position_dampratio(30.0, 1.0, 0.75, Some(0.005))
            .unwrap()
            .with_act_early(true);
        cases.push(PresetCase {
            label: "position_dampratio_filter_exact_early",
            state: pos_dr.initial_state_with_act(&[0.15]).unwrap(),
            stale: pos_dr.initial_state_with_act(&[-0.8]).unwrap(),
            inputs: vec![0.7, 0.25, -0.3],
            spec: pos_dr,
        });

        // 4. Velocity
        let vel = presets::velocity(12.0).unwrap();
        cases.push(PresetCase {
            label: "velocity",
            state: vel.initial_state().unwrap(),
            stale: vel.initial_state().unwrap(),
            inputs: vec![2.5, 0.1, 1.2],
            spec: vel,
        });

        // 5. IntVelocity (both lagged and act_early)
        let iv = presets::int_velocity_dampratio(25.0, 0.8, 0.5, Some([-2.0, 2.0])).unwrap();
        cases.push(PresetCase {
            label: "int_velocity_lag",
            state: iv.initial_state_with_act(&[0.3]).unwrap(),
            stale: iv.initial_state_with_act(&[-1.2]).unwrap(),
            inputs: vec![1.1, 0.2, 0.4],
            spec: iv,
        });
        let iv_early = iv.with_act_early(true);
        cases.push(PresetCase {
            label: "int_velocity_early",
            state: iv_early.initial_state_with_act(&[0.3]).unwrap(),
            stale: iv_early.initial_state_with_act(&[-1.2]).unwrap(),
            inputs: vec![1.1, 0.2, 0.4],
            spec: iv_early,
        });

        // 6. Damper
        let dmp = presets::damper(6.5, 2.0).unwrap();
        cases.push(PresetCase {
            label: "damper",
            state: dmp.initial_state().unwrap(),
            stale: dmp.initial_state().unwrap(),
            inputs: vec![0.65, 0.1, -1.8],
            spec: dmp,
        });

        // 7. Cylinder (Euler Filter + exact FilterExact, act_early)
        let cyl = presets::cylinder_from_diameter(0.02, 0.1, 5.0)
            .unwrap()
            .with_act_early(true);
        cases.push(PresetCase {
            label: "cylinder_early",
            state: cyl.initial_state_with_act(&[100.0]).unwrap(),
            stale: cyl.initial_state_with_act(&[20.0]).unwrap(),
            inputs: vec![250.0, 0.05, 0.12],
            spec: cyl,
        });
        let cyl_exact = presets::cylinder_exact_from_diameter(0.02, 0.1, 5.0)
            .unwrap()
            .with_act_early(true);
        cases.push(PresetCase {
            label: "cylinder_exact_early",
            state: cyl_exact.initial_state_with_act(&[100.0]).unwrap(),
            stale: cyl_exact.initial_state_with_act(&[20.0]).unwrap(),
            inputs: vec![250.0, 0.05, 0.12],
            spec: cyl_exact,
        });

        // 8. Muscle (hard switch + smooth quintic sigmoid, act_early)
        let m_hard = presets::muscle(
            MuscleDynParams::new(0.01, 0.04, 0.0).unwrap(),
            MuscleForceParams::default(),
        )
        .unwrap()
        .with_act_early(true);
        cases.push(PresetCase {
            label: "muscle_hard_early",
            state: m_hard.initial_state_with_act(&[0.35]).unwrap(),
            stale: m_hard.initial_state_with_act(&[0.85]).unwrap(),
            inputs: vec![0.65, 0.92, -0.3],
            spec: m_hard,
        });
        let m_smooth = presets::muscle(
            MuscleDynParams::new(0.01, 0.04, 0.2).unwrap(),
            MuscleForceParams::default(),
        )
        .unwrap()
        .with_act_early(true);
        cases.push(PresetCase {
            label: "muscle_smooth_early",
            state: m_smooth.initial_state_with_act(&[0.35]).unwrap(),
            stale: m_smooth.initial_state_with_act(&[0.10]).unwrap(),
            inputs: vec![0.42, 1.18, 0.08],
            spec: m_smooth,
        });

        // 9. Adhesion
        let adh = presets::adhesion(30.0, 1.0).unwrap();
        cases.push(PresetCase {
            label: "adhesion",
            state: adh.initial_state().unwrap(),
            stale: adh.initial_state().unwrap(),
            inputs: vec![0.6, 0.0, 0.0],
            spec: adh,
        });

        // 10. PID (slew + anti-windup, interior & slew-saturated)
        let pid = presets::pid(
            30.0,
            3.0,
            15.0,
            Some(1.0),
            Some(100.0),
            PidInputSpec::PosVelFf,
        )
        .unwrap()
        .with_act_early(true);
        cases.push(PresetCase {
            label: "pid_interior",
            state: pid.initial_state_with_act(&[0.2, 0.1]).unwrap(),
            stale: pid.initial_state_with_act(&[-0.5, -0.4]).unwrap(),
            inputs: vec![0.24, -0.3, 1.2, 0.15, 0.2],
            spec: pid,
        });
        cases.push(PresetCase {
            label: "pid_slew_saturated",
            state: pid.initial_state_with_act(&[0.2, 0.1]).unwrap(),
            stale: pid.initial_state_with_act(&[-0.5, -0.4]).unwrap(),
            inputs: vec![1.5, -0.3, 1.2, 0.15, 0.2],
            spec: pid,
        });

        // 11. SO(3) Orientation (ExpMap, saturated ExpMap, antipodal Quaternion, Integrator+ExpMap)
        let so3_exp = presets::so3_orientation(18.0, 2.0, So3InputChart::ExpMap).unwrap();
        cases.push(PresetCase {
            label: "so3_expmap",
            state: so3_exp.initial_state().unwrap(),
            stale: so3_exp.initial_state().unwrap(),
            inputs: vec![-0.2, 0.4, 0.35, 0.25, -0.3, 0.15, 0.4, -0.1, 0.2],
            spec: so3_exp,
        });
        let so3_sat = so3_exp.with_force_range([0.0, 4.0]).unwrap();
        cases.push(PresetCase {
            label: "so3_expmap_saturated",
            state: so3_sat.initial_state().unwrap(),
            stale: so3_sat.initial_state().unwrap(),
            inputs: vec![0.5, -0.4, 0.6, 0.05, 0.1, -0.05, 0.2, -0.1, 0.3],
            spec: so3_sat,
        });
        let so3_quat = presets::so3_orientation(18.0, 2.0, So3InputChart::Quaternion).unwrap();
        cases.push(PresetCase {
            label: "so3_quaternion_antipodal",
            state: so3_quat.initial_state().unwrap(),
            stale: so3_quat.initial_state().unwrap(),
            inputs: vec![-0.7, 0.4, -0.2, 0.5, 0.2, -0.3, 0.1, -0.2, 0.3, 0.1],
            spec: so3_quat,
        });
        let so3_int = so3_exp
            .with_activation_dyn(ActivationDyn::Integrator { act_range: None })
            .unwrap()
            .with_act_early(true);
        cases.push(PresetCase {
            label: "so3_expmap_integrator_early",
            state: so3_int.initial_state_with_act(&[0.1, -0.2, 0.15]).unwrap(),
            stale: so3_int.initial_state_with_act(&[-0.3, 0.1, -0.2]).unwrap(),
            inputs: vec![0.5, -0.4, 0.3, 0.2, -0.1, 0.05, 0.1, 0.2, -0.15],
            spec: so3_int,
        });

        // 12. Delayed Position with fractional CubicHermite delay (exercises non-trivial Catmull-Rom feedthrough!).
        let ch =
            HistoryChannelSpec::new(1, 12, 1.4 * H, 0.0, 0.0, HistoryInterp::CubicHermite).unwrap();
        let delayed = presets::position(20.0, 2.0, None)
            .unwrap()
            .with_delay(ch)
            .unwrap();
        let comp = GeneralActuatorComponent::new(delayed).unwrap();
        let mut d_state = comp
            .initial_state_with_history(0.0, &[], HistoryBuffer::new(ch, -H, &[0.1]).unwrap())
            .unwrap();
        let mut d_next = d_state.clone();
        let mut out = [0.0];
        for step in 0..20 {
            let u = 0.2 + 0.03 * step as f64;
            let p = comp
                .propose(&d_state, H, &[u, 0.1, -0.2], &mut d_next, &mut out, cx)
                .unwrap();
            assert!(matches!(p, Proposal::Step(_)));
            core::mem::swap(&mut d_state, &mut d_next);
        }
        let d_stale = d_next;
        cases.push(PresetCase {
            label: "position_delayed_cubic_hermite",
            spec: delayed,
            state: d_state,
            stale: d_stale,
            inputs: vec![0.9, 0.15, -0.25],
        });

        cases
    }

    #[test]
    fn g0_all_presets_pass_component_port_tangent_and_codec() {
        let charter = GeneralActuatorComponent::STATE_CHARTER.expect("STATE_CHARTER declared");
        assert_eq!(charter.codec_version, 1);
        assert_eq!(charter.state_family, "general-actuator");

        with_cx(|cx| {
            for item in build_all_preset_cases(cx) {
                let comp = GeneralActuatorComponent::new(item.spec).unwrap();
                let case = Case {
                    state: &item.state,
                    stale: &item.stale,
                    dt_s: H,
                    inputs: &item.inputs,
                };
                check_component(&comp, &case, cx)
                    .unwrap_or_else(|e| panic!("check_component failed for {}: {e}", item.label));
                check_port_tangent(&comp, &case, 1.0e-6, 1.0e-8, cx).unwrap_or_else(|e| {
                    panic!("check_port_tangent failed for {}: {e}", item.label)
                });

                // Durable state codec round-trip + corruption refusal.
                let mut words = Vec::new();
                assert!(comp.encode_state(&item.state, &mut words), "{}", item.label);
                let decoded = comp.decode_state(&words).expect(item.label);
                assert_eq!(decoded, item.state, "{}", item.label);
                let mut words2 = Vec::new();
                assert!(comp.encode_state(&decoded, &mut words2));
                assert_eq!(words, words2, "{}", item.label);
                let mut bad = words;
                bad[0] = f64::NAN.to_bits();
                assert!(comp.decode_state(&bad).is_none(), "{}", item.label);

                let mut id_words = Vec::new();
                comp.identity_words(&mut id_words);
                assert!(!id_words.is_empty(), "{}", item.label);
            }
        });

        // Explicit cancellation check on `jvp` and `vjp`.
        let gate = CancelGate::new_clock_free();
        gate.request();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 1,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let comp = GeneralActuatorComponent::new(presets::motor(1.0).unwrap()).unwrap();
            let st = comp.initial_state().unwrap();
            let mut out = [9.0];
            let mut bar = [9.0; 3];
            assert_eq!(
                comp.jvp(&st, H, &[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0], &mut out, &cx),
                Err(ControlError::Cancelled)
            );
            assert_eq!(
                comp.vjp(&st, H, &[1.0, 0.0, 0.0], &[1.0], &mut bar, &cx),
                Err(ControlError::Cancelled)
            );
            assert_eq!(out, [9.0]);
            assert_eq!(bar, [9.0; 3]);
        });
    }

    #[test]
    fn g0_all_presets_zero_alloc_propose_and_tangent() {
        with_cx(|cx| {
            for item in build_all_preset_cases(cx) {
                let comp = GeneralActuatorComponent::new(item.spec).unwrap();
                let case = Case {
                    state: &item.state,
                    stale: &item.stale,
                    dt_s: H,
                    inputs: &item.inputs,
                };
                check_zero_alloc_propose(&comp, &case, 2, 32, allocations_of, cx).unwrap_or_else(
                    |e| panic!("check_zero_alloc_propose failed for {}: {e}", item.label),
                );

                // Warm JVP and VJP also perform zero heap allocations.
                let od = item.spec.out_dim();
                let n_in = item.inputs.len();
                let dir = vec![0.5; n_in];
                let cot = vec![0.75; od];
                let mut d_out = vec![0.0; od];
                let mut bar_in = vec![0.0; n_in];
                let tangent_allocs = allocations_of(&mut || {
                    for _ in 0..32 {
                        comp.jvp(&item.state, H, &item.inputs, &dir, &mut d_out, cx)
                            .unwrap();
                        comp.vjp(&item.state, H, &item.inputs, &cot, &mut bar_in, cx)
                            .unwrap();
                    }
                });
                assert_eq!(
                    tangent_allocs, 0,
                    "tangent allocated {tangent_allocs} times for {}",
                    item.label
                );
            }
        });
    }
}
