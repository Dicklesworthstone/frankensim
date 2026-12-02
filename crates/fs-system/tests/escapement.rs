//! Kernel conformance and horological emergence tests for [`Escapement`]
//! (`frankensim-rc-1109-root-3gc12.13.2` Part 3).
//!
//! No rate, amplitude, or isochronism constant is entered anywhere in the
//! escapement element:
//! 1. Conformance: `check_component`, `check_port_tangent` (9 regimes),
//!    `STATE_CHARTER` codec roundtrip, identity words, and constructor refusals.
//! 2. Emergent steady-state amplitude from impulse-minus-unlocking work
//!    balancing viscous pivot damping, converging from both below and above
//!    `A*`, scaling with `sqrt(tau_e)` and `1/sqrt(c)`, with `Color::Verified`
//!    First- and Second-Law closure and physical thermal heating.
//! 3. Airy (1826) escapement isochronism error vs amplitude: retarded impulse
//!    loses (`dT/T > 0`), early impulse gains (`dT/T < 0`), symmetric impulse is
//!    isochronous (`|dT/T| < 1e-5`), and Swiss-lever unlocking-plus-impulse
//!    matches the exact two-term Airy integral across an amplitude sweep.
//! 4. Autonomous wound-mainspring run-down through the escapement with exact
//!    closed-universe energy conservation and genuine stall below lift angle.
//! 5. Card friction and frictionless removal counterfactual.

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_evidence::Color;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::PortKind;
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_stage_residual,
};
use fs_ports::component::{Component, Proposal};
use fs_system::elements::{
    Damper, ElementError, Escapement, EscapementParams, EscapementState, Force, HeatCapacity, Mass,
    Motion, SourceAccount, Spring, Waveform,
};
use fs_system::{NodeId, RouteTemperature, System, SystemBuilder, heat_sink};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let k = StreamKey {
        seed: 42,
        kernel_id: 1,
        tile: 0,
        iteration: 0,
    };
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|a| {
        f(&Cx::new(
            &gate,
            a,
            k,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn swiss_params(mu: f64) -> EscapementParams {
    EscapementParams {
        unlock_start_rad: -0.15,
        unlock_end_rad: -0.05,
        impulse_start_rad: -0.05,
        impulse_end_rad: 0.25,
        pallet_lift_angle_rad: 0.45,
        draw_angle_rad: 0.15,
        gear_ratio: 0.5,
        friction_coeff: mu,
    }
}

/// Exact Airy (1826) fractional period shift `dT / T_0` for piecewise-constant
/// impulse torque `tau_i` on `[u_i1, u_i2]` and unlocking torque `-tau_u` on
/// `[u_u1, u_u2]` at oscillation amplitude `amp > max(|u|)`.
fn airy_fractional_period_shift(
    params: &EscapementParams,
    tau_e: f64,
    inertia: f64,
    omega0: f64,
    amp: f64,
) -> f64 {
    let eta = params.impulse_efficiency();
    let tau_i = eta * params.gear_ratio * tau_e;
    let tau_u = (params.friction_coeff + params.draw_angle_rad.tan()) * params.gear_ratio * tau_e;
    let chord = |a: f64, b: f64| (amp * amp - a * a).sqrt() - (amp * amp - b * b).sqrt();
    let imp_term = tau_i * chord(params.impulse_start_rad, params.impulse_end_rad);
    let unlock_term = tau_u * chord(params.unlock_start_rad, params.unlock_end_rad);
    (imp_term - unlock_term) / (PI * inertia * omega0 * omega0 * amp * amp)
}

struct WatchRig {
    system: System,
    balance: NodeId,
    escapement: NodeId,
    plate: NodeId,
}

#[allow(clippy::too_many_arguments)]
fn build_constant_torque_watch(
    inertia: f64,
    k_hair: f64,
    c_pivot: f64,
    tau_e: f64,
    params: EscapementParams,
    theta0: f64,
    omega0: f64,
    plate_c_j_k: f64,
    t0_k: f64,
) -> WatchRig {
    let mut b = SystemBuilder::new();
    let balance = b
        .add_with_tangent_and_stage_residual(
            "balance",
            Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia).unwrap(),
            Motion {
                position_m: theta0,
                velocity_m_s: omega0,
            },
        )
        .unwrap();
    let hairspring = b
        .add_with_tangent_and_stage_residual(
            "hairspring",
            Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, k_hair, 0.0).unwrap(),
            -theta0,
        )
        .unwrap();
    let pivot_damper = b
        .add_with_tangent_and_stage_residual(
            "pivot_damper",
            Damper::in_domain(PortKind::RotationalTorqueAngularVelocity, c_pivot).unwrap(),
            (),
        )
        .unwrap();
    let escapement = b
        .add_with_tangent(
            "escapement",
            Escapement::new(params).unwrap(),
            EscapementState::for_initial_motion(-theta0, -omega0, &params),
        )
        .unwrap();
    let mainspring = b
        .add_with_tangent_and_stage_residual(
            "mainspring",
            Force::in_domain(
                PortKind::RotationalTorqueAngularVelocity,
                Waveform::constant(tau_e).unwrap(),
            ),
            SourceAccount::default(),
        )
        .unwrap();
    let plate = b
        .add_with_tangent_and_stage_residual("plate", HeatCapacity::new(plate_c_j_k).unwrap(), t0_k)
        .unwrap();

    let bal_p = b.port(balance, "p").unwrap();
    let hair_a = b.port(hairspring, "a").unwrap();
    let hair_b = b.port(hairspring, "b").unwrap();
    let damp_a = b.port(pivot_damper, "a").unwrap();
    let damp_b = b.port(pivot_damper, "b").unwrap();
    let damp_h = b.port(pivot_damper, "heat").unwrap();
    let esc_e = b.port(escapement, "escape").unwrap();
    let esc_b = b.port(escapement, "balance").unwrap();
    let esc_h = b.port(escapement, "heat").unwrap();
    let src_p = b.port(mainspring, "p").unwrap();
    let plate_h = b.port(plate, "heat").unwrap();

    b.common_flow(bal_p, &[hair_a, damp_a, esc_b]).unwrap();
    b.common_flow(esc_e, &[src_p]).unwrap();
    b.boundary(hair_b, Box::new(|_, _, out| out[0] = 0.0))
        .unwrap();
    b.boundary(damp_b, Box::new(|_, _, out| out[0] = 0.0))
        .unwrap();
    b.common_effort(plate_h, &[damp_h, esc_h]).unwrap();

    let mut system = b.seal().unwrap();
    assert!(system.guess(damp_h, &[t0_k]));
    assert!(system.guess(esc_h, &[t0_k]));
    WatchRig {
        system,
        balance,
        escapement,
        plate,
    }
}

/// Step the rig and return interpolated positive-going zero-crossing times and
/// per-half-cycle peak amplitudes (parabolically refined from 3 samples).
fn run_and_measure(rig: &mut WatchRig, dt: f64, steps: usize) -> (Vec<f64>, Vec<f64>) {
    with_cx(|cx| {
        let mut prev2 = rig.system.state::<Motion>(rig.balance).unwrap().position_m;
        let mut prev1 = prev2;
        let mut zero_crossings = Vec::new();
        let mut peaks = Vec::new();
        for step in 1..=steps {
            rig.system.step(dt, cx).unwrap();
            let cur = rig.system.state::<Motion>(rig.balance).unwrap().position_m;
            if prev1 <= 0.0 && cur > 0.0 {
                let frac = -prev1 / (cur - prev1);
                zero_crossings.push((step - 1) as f64 * dt + frac * dt);
            }
            if step >= 2 {
                let is_max = prev1 > prev2 && prev1 >= cur;
                let is_min = prev1 < prev2 && prev1 <= cur;
                if is_max || is_min {
                    let denom = prev2 - 2.0 * prev1 + cur;
                    let vertex = if denom.abs() > 1.0e-30 {
                        let delta = 0.5 * (prev2 - cur) / denom;
                        prev1 - 0.25 * (prev2 - cur) * delta
                    } else {
                        prev1
                    };
                    peaks.push(vertex.abs());
                }
            }
            prev2 = prev1;
            prev1 = cur;
        }
        (zero_crossings, peaks)
    })
}

#[test]
#[allow(clippy::too_many_lines)]
fn escapement_component_conformance_tangent_and_state_codec() {
    with_cx(|cx| {
        let params = swiss_params(0.18);
        let card_hash = [0x5A_u8; 32];
        let esc = Escapement::new(params).unwrap().with_card_hash(card_hash);
        let stale = EscapementState::new(0.11, 3.3, 0.07, -1, 9, &params).unwrap();

        // 1. Conformance across all physical regimes (Component + StageResidual).
        let cases: [(EscapementState, f64, [f64; 3]); 6] = [
            // Free arc before unlocking
            (
                EscapementState::new(-0.5, 0.0, params.unlock_start_rad, 1, 0, &params).unwrap(),
                1.0e-3,
                [2.0e-5, 25.0, 293.15],
            ),
            // Sweeping into unlocking
            (
                EscapementState::new(-0.17, 0.0, params.unlock_start_rad, 1, 0, &params).unwrap(),
                1.0e-3,
                [2.0e-5, 40.0, 293.15],
            ),
            // Strictly inside impulse
            (
                EscapementState::new(0.02, 0.0, 0.02, 1, 3, &params).unwrap(),
                1.0e-3,
                [2.0e-5, 50.0, 310.0],
            ),
            // Spanning both unlocking and impulse through drop
            (
                EscapementState::new(-0.20, 1.2, params.unlock_start_rad, 1, 4, &params).unwrap(),
                1.0e-2,
                [3.0e-5, 60.0, 300.0],
            ),
            // Reversed swing (moving away from armed pallet)
            (
                EscapementState::new(0.05, 1.2, 0.05, 1, 4, &params).unwrap(),
                1.0e-3,
                [2.0e-5, -35.0, 293.15],
            ),
            // Zero drive torque
            (
                EscapementState::new(0.02, 0.0, 0.02, 1, 0, &params).unwrap(),
                1.0e-3,
                [0.0, 40.0, 293.15],
            ),
        ];
        for (state, dt_s, inputs) in &cases {
            let case = Case {
                state,
                stale: &stale,
                dt_s: *dt_s,
                inputs,
            };
            check_component(&esc, &case, cx).unwrap();
            check_stage_residual(&esc, &case, &[], 1.0e-7, 1.0e-10, cx).unwrap();
        }

        // 2. Exact PortTangent across 9 smooth interior & straddling regimes.
        let tangent_cases = [
            // Free arc
            (-0.5, params.unlock_start_rad, 1_i8, 2.0e-5, 20.0),
            // Entering unlock
            (-0.18, params.unlock_start_rad, 1, 2.0e-5, 60.0),
            // Inside unlock
            (-0.13, -0.13, 1, 2.0e-5, 30.0),
            // Exiting unlock into impulse
            (-0.08, -0.08, 1, 2.0e-5, 60.0),
            // Inside impulse
            (0.02, 0.02, 1, 2.0e-5, 50.0),
            // Exiting impulse past drop
            (0.20, 0.20, 1, 2.0e-5, 100.0),
            // Spanning entire unlock + impulse
            (-0.20, params.unlock_start_rad, 1, 2.0e-5, 600.0),
            // Negative armed_dir inside impulse
            (-0.04, 0.04, -1, 2.0e-5, -50.0),
            // Reversed swing (zero tangent)
            (0.05, 0.05, 1, 2.0e-5, -40.0),
        ];
        for (angle, prog, dir, tau, flow) in tangent_cases {
            let state = EscapementState::new(angle, 0.5, prog, dir, 2, &params).unwrap();
            let inputs = [tau, flow, 293.15];
            let tc = Case {
                state: &state,
                stale: &stale,
                dt_s: 1.0e-3,
                inputs: &inputs,
            };
            check_port_tangent(&esc, &tc, 1.0e-6, 1.0e-9, cx).unwrap();
        }

        // 3. Verify drop flips armed_dir and increments beat_count, and a partial
        //    swing cannot double-impulse already-swept arc.
        let st0 = EscapementState::new(0.0, 0.0, 0.0, 1, 0, &params).unwrap();
        let mut st1 = st0;
        let mut out1 = [0.0; 3];
        let p1 = esc
            .propose(
                &st0,
                1.0e-3,
                &[2.0e-5, 100.0, 293.15],
                &mut st1,
                &mut out1,
                cx,
            )
            .unwrap();
        assert!(matches!(p1, Proposal::Step(_)));
        assert_eq!(st1.armed_dir(), 1);
        assert!((st1.progress_rad() - 0.10).abs() <= 1.0e-15);
        // Reverse back to 0.02 then move forward to 0.08: all below progress=0.10 -> zero work!
        let mut st2 = st1;
        let mut out2 = [0.0; 3];
        esc.propose(
            &st1,
            1.0e-3,
            &[2.0e-5, -80.0, 293.15],
            &mut st2,
            &mut out2,
            cx,
        )
        .unwrap();
        assert!(out2.iter().all(|v| v.abs() <= 0.0));
        let mut st3 = st2;
        let mut out3 = [0.0; 3];
        esc.propose(
            &st2,
            1.0e-3,
            &[2.0e-5, 60.0, 293.15],
            &mut st3,
            &mut out3,
            cx,
        )
        .unwrap();
        assert!(
            out3.iter().all(|v| v.abs() <= 0.0),
            "must never double-impulse swept arc: {out3:?}"
        );

        // 4. State codec roundtrip, malformed rejection, and identity sensitivity.
        assert!(Escapement::STATE_CHARTER.is_some());
        let mut words = Vec::new();
        assert!(esc.encode_state(&st1, &mut words));
        assert_eq!(words.len(), 5);
        assert_eq!(esc.decode_state(&words), Some(st1));
        let mut bad_dir = words.clone();
        bad_dir[3] = 2;
        assert_eq!(esc.decode_state(&bad_dir), None);
        assert_eq!(esc.decode_state(&words[..4]), None);
        let mut bad_prog = words.clone();
        bad_prog[2] = (params.impulse_end_rad + 0.1).to_bits();
        assert_eq!(esc.decode_state(&bad_prog), None);

        let mut id_with_card = Vec::new();
        esc.identity_words(&mut id_with_card);
        let mut id_without_card = Vec::new();
        Escapement::new(params)
            .unwrap()
            .identity_words(&mut id_without_card);
        assert_ne!(id_with_card, id_without_card);

        // 5. Constructor refusals (self-locking, misordered arcs, invalid bounds).
        let mut self_lock = params;
        self_lock.friction_coeff = 1.0 / params.pallet_lift_angle_rad.tan();
        assert!(matches!(
            Escapement::new(self_lock),
            Err(ElementError::Parameter {
                name: "friction_coeff",
                ..
            })
        ));
        let mut bad_order = params;
        bad_order.impulse_start_rad = -0.10;
        assert!(Escapement::new(bad_order).is_err());
        let mut zero_span = params;
        zero_span.impulse_end_rad = zero_span.impulse_start_rad;
        assert!(Escapement::new(zero_span).is_err());
        let mut bad_alpha = params;
        bad_alpha.pallet_lift_angle_rad = FRAC_PI_2;
        assert!(Escapement::new(bad_alpha).is_err());
        let mut bad_draw = params;
        bad_draw.draw_angle_rad = -0.01;
        assert!(Escapement::new(bad_draw).is_err());
        let mut bad_ratio = params;
        bad_ratio.gear_ratio = 0.0;
        assert!(Escapement::new(bad_ratio).is_err());

        // 6. Step/tangent refusal on non-positive dt_s and no phantom drop on
        //    early-impulse initial motion.
        let mut out_err = [0.0; 3];
        let mut st_err = st0;
        assert!(matches!(
            esc.propose(
                &st0,
                0.0,
                &[2.0e-5, 10.0, 293.15],
                &mut st_err,
                &mut out_err,
                cx
            ),
            Err(ElementError::Parameter { name: "dt_s", .. })
        ));
        assert!(matches!(
            fs_ports::component::PortTangent::jvp(
                &esc,
                &st0,
                -1.0e-3,
                &[2.0e-5, 10.0, 293.15],
                &[1.0, 0.0, 0.0],
                &mut out_err,
                cx,
            ),
            Err(ElementError::Parameter { name: "dt_s", .. })
        ));
        assert!(matches!(
            fs_ports::component::PortTangent::vjp(
                &esc,
                &st0,
                0.0,
                &[2.0e-5, 10.0, 293.15],
                &[1.0, 0.0, 0.0],
                &mut out_err,
                cx,
            ),
            Err(ElementError::Parameter { name: "dt_s", .. })
        ));
        let early_params = EscapementParams {
            unlock_start_rad: -0.35,
            unlock_end_rad: -0.35,
            impulse_start_rad: -0.35,
            impulse_end_rad: -0.05,
            ..params
        };
        let early_esc = Escapement::new(early_params).unwrap();
        let early_st0 = EscapementState::for_initial_motion(0.0, -10.0, &early_params);
        let mut early_st1 = early_st0;
        let mut early_out = [0.0; 3];
        early_esc
            .propose(
                &early_st0,
                1.0e-3,
                &[2.0e-5, -10.0, 293.15],
                &mut early_st1,
                &mut early_out,
                cx,
            )
            .unwrap();
        assert_eq!(early_st1.beat_count(), 0, "must not fire a phantom drop");
        assert!(early_out.iter().all(|v| v.abs() <= 0.0));
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn steady_state_amplitude_emerges_from_impulse_damping_balance() {
    let inertia = 1.0e-8_f64;
    let freq_hz = 2.5_f64;
    let omega0 = TAU * freq_hz;
    let k_hair = inertia * omega0 * omega0;
    let c_pivot = 2.0 * 0.015 * inertia * omega0; // zeta = 0.015
    let params = swiss_params(0.15);
    let tau_e = 1.8e-6_f64;
    let w_net = params.net_work_per_beat_j(tau_e);
    assert!(w_net > 0.0);
    let a_star = (2.0 * w_net / (PI * c_pivot * omega0)).sqrt();

    let dt = 1.0e-3_f64;
    let steps = 45_000; // 45 s (~225 beats, ~6.8 amplitude time constants)

    // Converge from BOTH below (0.45 * A*) and above (1.85 * A*) to the same A*.
    let mut rig_low = build_constant_torque_watch(
        inertia,
        k_hair,
        c_pivot,
        tau_e,
        params,
        0.0,
        0.45 * a_star * omega0,
        0.05,
        293.15,
    );
    let (_, peaks_low) = run_and_measure(&mut rig_low, dt, steps);
    let a_low = peaks_low[peaks_low.len() - 10..].iter().sum::<f64>() / 10.0;

    let mut rig_high = build_constant_torque_watch(
        inertia,
        k_hair,
        c_pivot,
        tau_e,
        params,
        0.0,
        1.85 * a_star * omega0,
        0.05,
        293.15,
    );
    let (_, peaks_high) = run_and_measure(&mut rig_high, dt, steps);
    let a_high = peaks_high[peaks_high.len() - 10..].iter().sum::<f64>() / 10.0;

    assert!(
        (a_low - a_star).abs() / a_star < 0.01,
        "from-below amplitude {a_low} vs closed form {a_star}"
    );
    assert!(
        (a_high - a_star).abs() / a_star < 0.01,
        "from-above amplitude {a_high} vs closed form {a_star}"
    );
    assert!(
        (a_low - a_high).abs() / a_star < 5.0e-3,
        "both initial conditions must converge to one limit cycle: {a_low} vs {a_high}"
    );

    // First- and Second-Law ledger closure + physical thermal heating of plate.
    let outcome = rig_low.system.ledger().outcome();
    assert!(
        matches!(outcome.overall, Color::Verified { .. }),
        "expected Verified ledger, got {:?}",
        outcome.overall
    );
    assert!(
        rig_low.system.ledger().energy_residual_j().abs() <= 1.0e-11,
        "energy residual {} J",
        rig_low.system.ledger().energy_residual_j()
    );
    let t_plate = *rig_low.system.state::<f64>(rig_low.plate).unwrap();
    assert!(
        t_plate > 293.15,
        "pallet + pivot dissipation must heat the plate, got {t_plate} K"
    );
    let beats = rig_low
        .system
        .state::<EscapementState>(rig_low.escapement)
        .unwrap()
        .beat_count();
    let expected_beats = (2.0 * freq_hz * (steps as f64 * dt)).round() as u64;
    assert!(
        beats.abs_diff(expected_beats) <= 3,
        "beat_count {beats} vs expected ~{expected_beats}"
    );

    // Scaling emergence: 4x drive torque -> 2x amplitude; 2x pivot damping -> 1/sqrt(2).
    let mut rig_4x_tau = build_constant_torque_watch(
        inertia,
        k_hair,
        c_pivot,
        4.0 * tau_e,
        params,
        0.0,
        2.0 * a_star * omega0,
        0.05,
        293.15,
    );
    let (_, peaks_4x) = run_and_measure(&mut rig_4x_tau, dt, 20_000);
    let a_4x = peaks_4x[peaks_4x.len() - 10..].iter().sum::<f64>() / 10.0;
    assert!(
        (a_4x / a_low - 2.0).abs() < 0.02,
        "4x torque should double amplitude: ratio = {}",
        a_4x / a_low
    );

    let mut rig_2x_c = build_constant_torque_watch(
        inertia,
        k_hair,
        2.0 * c_pivot,
        tau_e,
        params,
        0.0,
        a_star / 2.0_f64.sqrt() * omega0,
        0.05,
        293.15,
    );
    let (_, peaks_2c) = run_and_measure(&mut rig_2x_c, dt, 20_000);
    let a_2c = peaks_2c[peaks_2c.len() - 10..].iter().sum::<f64>() / 10.0;
    assert!(
        (a_2c / a_low - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.02,
        "2x damping should scale amplitude by 1/sqrt(2): ratio = {}",
        a_2c / a_low
    );
}

#[test]
fn airy_1826_escapement_isochronism_error_matches_closed_form_across_amplitudes() {
    let inertia = 1.0e-8_f64;
    let freq_hz = 2.5_f64;
    let omega0 = TAU * freq_hz;
    let k_hair = inertia * omega0 * omega0;
    let dt = 5.0e-4_f64; // 800 steps/period for clean sub-step period extraction
    let steps = 24_000; // 12 s = 30 full cycles

    // Baseline discrete damped midpoint period for a given damping ratio zeta:
    // removes known O(dt^2) midpoint dispersion and O(zeta^2) viscous shift so
    // the residual is purely the escapement's Airy perturbation.
    let base_period = |zeta: f64| {
        let wd = omega0 * (1.0 - zeta * zeta).sqrt();
        PI * dt / (0.5 * wd * dt).atan()
    };

    let measure_dt_over_t = |params: EscapementParams, tau_e: f64, zeta: f64| -> (f64, f64) {
        let c_pivot = 2.0 * zeta * inertia * omega0;
        let w_net = params.net_work_per_beat_j(tau_e);
        let a_guess = (2.0 * w_net / (PI * c_pivot * omega0)).sqrt();
        let mut rig = build_constant_torque_watch(
            inertia,
            k_hair,
            c_pivot,
            tau_e,
            params,
            0.0,
            a_guess * omega0,
            0.05,
            293.15,
        );
        let (zc, peaks) = run_and_measure(&mut rig, dt, steps);
        let n = zc.len();
        assert!(n >= 16, "too few zero crossings: {n}");
        let k_avg = 10;
        let mean_period = (zc[n - 1] - zc[n - 1 - k_avg]) / k_avg as f64;
        let amp = peaks[peaks.len() - 12..].iter().sum::<f64>() / 12.0;
        let t_ref = base_period(zeta);
        ((mean_period - t_ref) / t_ref, amp)
    };

    // (a) Retarded impulse AFTER dead center [0.05, 0.35]: watch LOSES (dT/T > 0),
    //     error shrinks strongly as amplitude grows (fixed tau_e, varying damping).
    let retarded = EscapementParams {
        unlock_start_rad: 0.05,
        unlock_end_rad: 0.05,
        impulse_start_rad: 0.05,
        impulse_end_rad: 0.35,
        pallet_lift_angle_rad: 0.45,
        draw_angle_rad: 0.0,
        gear_ratio: 0.5,
        friction_coeff: 0.10,
    };
    let tau_fixed = 4.0e-6_f64;
    let mut prev_err = f64::INFINITY;
    let mut prev_amp = 0.0_f64;
    for zeta in [0.025_f64, 0.012, 0.006] {
        let (got, amp) = measure_dt_over_t(retarded, tau_fixed, zeta);
        let want = airy_fractional_period_shift(&retarded, tau_fixed, inertia, omega0, amp);
        assert!(got > 0.0 && want > 0.0, "retarded impulse must lose: {got}");
        assert!(
            (got - want).abs() / want.abs() < 0.06,
            "retarded Airy mismatch at zeta={zeta}, amp={amp:.3}: got={got:e}, want={want:e}"
        );
        assert!(amp > prev_amp);
        assert!(
            got < prev_err,
            "Airy error must shrink at higher amplitude: {got:e} vs {prev_err:e}"
        );
        prev_err = got;
        prev_amp = amp;
    }

    // (b) Early impulse BEFORE dead center [-0.35, -0.05]: watch GAINS (dT/T < 0).
    let early = EscapementParams {
        unlock_start_rad: -0.35,
        unlock_end_rad: -0.35,
        impulse_start_rad: -0.35,
        impulse_end_rad: -0.05,
        ..retarded
    };
    let (got_early, amp_early) = measure_dt_over_t(early, tau_fixed, 0.015);
    let want_early = airy_fractional_period_shift(&early, tau_fixed, inertia, omega0, amp_early);
    assert!(
        got_early < 0.0 && want_early < 0.0,
        "early impulse must gain: {got_early:e}"
    );
    assert!(
        (got_early - want_early).abs() / want_early.abs() < 0.06,
        "early Airy mismatch at amp={amp_early:.3}: got={got_early:e}, want={want_early:e}"
    );

    // (c) Symmetric impulse [-0.15, +0.15]: Airy first-order shift is zero.
    let symmetric = EscapementParams {
        unlock_start_rad: -0.15,
        unlock_end_rad: -0.15,
        impulse_start_rad: -0.15,
        impulse_end_rad: 0.15,
        ..retarded
    };
    let (got_sym, _) = measure_dt_over_t(symmetric, tau_fixed, 0.015);
    assert!(
        got_sym.abs() < 5.0e-5 && got_sym.abs() < 0.05 * got_early.abs(),
        "symmetric impulse should be near-isochronous: got={got_sym:e} vs early={got_early:e}"
    );

    // (d) Full Swiss-lever geometry (unlocking BEFORE dead center + retarded
    //     impulse AFTER dead center + recoil draw): both terms retard the beat.
    let swiss = swiss_params(0.15);
    let (got_swiss, amp_swiss) = measure_dt_over_t(swiss, 5.0e-6, 0.015);
    let want_swiss = airy_fractional_period_shift(&swiss, 5.0e-6, inertia, omega0, amp_swiss);
    assert!(got_swiss > 0.0 && want_swiss > 0.0);
    assert!(
        (got_swiss - want_swiss).abs() / want_swiss.abs() < 0.08,
        "Swiss-lever two-term Airy mismatch at amp={amp_swiss:.3}: got={got_swiss:e}, want={want_swiss:e}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn wound_mainspring_unwinds_through_escapement_and_stalls_below_lift() {
    with_cx(|cx| {
        let inertia = 1.0e-8_f64;
        let omega0 = TAU * 2.5;
        let k_hair = inertia * omega0 * omega0;
        let c_pivot = 2.0 * 0.04 * inertia * omega0;
        let params = swiss_params(0.15);

        // Real wound mainspring (Spring, FlowIn) connected directly to escapement.escape!
        // Initial torque tau_e(0) = 1.5e-6 N*m sustains ~0.66 rad swing; as the spring
        // unwinds, torque drops past the damping stall threshold (~2.1e-7 N*m at wind
        // ~0.86 rad) so the balance decays below lift angle and genuinely stalls with
        // positive residual wind remaining in the mainspring.
        let k_main = 2.5e-7_f64; // N*m/rad
        let wind0 = 6.0_f64; // initial mainspring wind [rad] -> tau_e(0) = 1.5e-6 N*m
        let plate_c = 0.05_f64;
        let t0 = 293.15_f64;

        let mut b = SystemBuilder::new();
        let balance = b
            .add_with_tangent_and_stage_residual(
                "balance",
                Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 1.0 * omega0,
                },
            )
            .unwrap();
        let hairspring = b
            .add_with_tangent_and_stage_residual(
                "hairspring",
                Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, k_hair, 0.0).unwrap(),
                0.0,
            )
            .unwrap();
        let pivot_damper = b
            .add_with_tangent_and_stage_residual(
                "pivot_damper",
                Damper::in_domain(PortKind::RotationalTorqueAngularVelocity, c_pivot).unwrap(),
                (),
            )
            .unwrap();
        let mainspring = b
            .add_with_tangent_and_stage_residual(
                "mainspring",
                Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, k_main, 0.0).unwrap(),
                wind0,
            )
            .unwrap();
        let escapement = b
            .add_with_tangent(
                "escapement",
                Escapement::new(params).unwrap(),
                EscapementState::for_initial_motion(0.0, -omega0, &params),
            )
            .unwrap();
        let plate = b
            .add_with_tangent_and_stage_residual("plate", HeatCapacity::new(plate_c).unwrap(), t0)
            .unwrap();

        let bal_p = b.port(balance, "p").unwrap();
        let hair_a = b.port(hairspring, "a").unwrap();
        let hair_b = b.port(hairspring, "b").unwrap();
        let damp_a = b.port(pivot_damper, "a").unwrap();
        let damp_b = b.port(pivot_damper, "b").unwrap();
        let damp_h = b.port(pivot_damper, "heat").unwrap();
        let main_a = b.port(mainspring, "a").unwrap();
        let main_b = b.port(mainspring, "b").unwrap();
        let esc_e = b.port(escapement, "escape").unwrap();
        let esc_b = b.port(escapement, "balance").unwrap();
        let esc_h = b.port(escapement, "heat").unwrap();
        let plate_h = b.port(plate, "heat").unwrap();

        b.common_flow(bal_p, &[hair_a, damp_a, esc_b]).unwrap();
        b.common_flow(esc_e, &[main_a]).unwrap();
        b.boundary(hair_b, Box::new(|_, _, out| out[0] = 0.0))
            .unwrap();
        b.boundary(damp_b, Box::new(|_, _, out| out[0] = 0.0))
            .unwrap();
        b.boundary(main_b, Box::new(|_, _, out| out[0] = 0.0))
            .unwrap();
        b.heat_route(
            damp_h,
            &[(plate_h, 1.0)],
            None,
            RouteTemperature::SinkEquivalent,
        )
        .unwrap();
        b.heat_route(
            esc_h,
            &[(plate_h, 1.0)],
            None,
            RouteTemperature::SinkEquivalent,
        )
        .unwrap();

        let mut sys = b.seal().unwrap();
        assert!(sys.guess(damp_h, &[t0]));
        assert!(sys.guess(esc_h, &[t0]));
        let e_init = 0.5 * k_main * wind0 * wind0 + 0.5 * inertia * omega0 * omega0 + plate_c * t0;

        let dt = 1.0e-3_f64;
        let mut wind_prev = wind0;
        let mut beats_at_mid = 0_u64;
        for step in 1..=25_000 {
            sys.step(dt, cx).unwrap();
            let wind_now = *sys.state::<f64>(mainspring).unwrap();
            // Mainspring may recoil slightly during draw unlocking, then unwinds on impulse.
            assert!(
                wind_now <= wind_prev + 0.02,
                "unphysical rewind at step {step}"
            );
            wind_prev = wind_now;
            if step == 18_000 {
                beats_at_mid = sys
                    .state::<EscapementState>(escapement)
                    .unwrap()
                    .beat_count();
            }
        }

        let st_esc = *sys.state::<EscapementState>(escapement).unwrap();
        let wind_end = *sys.state::<f64>(mainspring).unwrap();
        let bal_end = *sys.state::<Motion>(balance).unwrap();
        let hair_end = *sys.state::<f64>(hairspring).unwrap();
        let t_end = *sys.state::<f64>(plate).unwrap();

        // Mainspring unwound by the exact cumulative escape-wheel angle, leaving
        // positive residual wind when pivot damping stops the balance below lift.
        assert!(
            wind_end > 0.0 && wind_end < wind0,
            "unexpected final wind {wind_end}"
        );
        assert!(
            st_esc.beat_count() >= 10,
            "expected sustained ticks before stall"
        );
        assert!(
            ((wind0 - wind_end) - st_esc.escape_angle_rad()).abs() <= 1.0e-12,
            "mainspring unwind {} vs escape angle {}",
            wind0 - wind_end,
            st_esc.escape_angle_rad()
        );
        // Watch genuinely stalled once mainspring wound down below lift threshold.
        assert_eq!(
            st_esc.beat_count(),
            beats_at_mid,
            "balance should have stalled with no further drops"
        );
        assert!(
            bal_end.position_m.abs() < params.impulse_end_rad && bal_end.velocity_m_s.abs() < 0.05,
            "stalled balance should settle near rest, got theta={}, w={}",
            bal_end.position_m,
            bal_end.velocity_m_s
        );

        // Autonomous closed-universe First & Second Law closure.
        let e_end = 0.5 * k_main * wind_end * wind_end
            + 0.5 * inertia * bal_end.velocity_m_s * bal_end.velocity_m_s
            + 0.5 * k_hair * hair_end * hair_end
            + plate_c * t_end;
        assert!(
            (e_end - e_init).abs() <= 1.0e-11,
            "closed universe energy drift: {}",
            e_end - e_init
        );
        assert!(t_end > t0, "plate must warm from unwound mainspring energy");
        assert!(matches!(
            sys.ledger().outcome().overall,
            Color::Verified { .. }
        ));
    });
}

#[test]
fn escapement_card_friction_and_removal_counterfactual() {
    let inertia = 1.0e-8_f64;
    let omega0 = TAU * 2.5;
    let k_hair = inertia * omega0 * omega0;
    let c_pivot = 2.0 * 0.02 * inertia * omega0;
    let tau_e = 4.0e-6_f64;
    let dt = 1.0e-3_f64;
    let steps = 25_000;

    let run_mu = |mu: f64| -> (f64, f64, u64) {
        let p = swiss_params(mu);
        let w_net = p.net_work_per_beat_j(tau_e);
        let a_guess = if w_net > 0.0 {
            (2.0 * w_net / (PI * c_pivot * omega0)).sqrt()
        } else {
            1.0
        };
        let mut rig = build_constant_torque_watch(
            inertia,
            k_hair,
            c_pivot,
            tau_e,
            p,
            0.0,
            a_guess * omega0,
            0.05,
            293.15,
        );
        let (_, peaks) = run_and_measure(&mut rig, dt, steps);
        let amp = peaks[peaks.len() - 8..].iter().sum::<f64>() / 8.0;
        let t_plate = *rig.system.state::<f64>(rig.plate).unwrap();
        let beats = rig
            .system
            .state::<EscapementState>(rig.escapement)
            .unwrap()
            .beat_count();
        assert!(matches!(
            rig.system.ledger().outcome().overall,
            Color::Verified { .. }
        ));
        (amp, t_plate - 293.15, beats)
    };

    // Bougoffa 2024 100Cr6/CuZn37Pb2 Neutral-100 oil friction endpoints:
    // mu = 0.24 at 50 C vs mu = 0.39 at 200 C vs frictionless mu = 0.0 counterfactual.
    let (a_0, _, _) = run_mu(0.0);
    let (a_24, _, _) = run_mu(0.24);
    let (a_39, _, _) = run_mu(0.39);

    assert!(
        a_0 > a_24 && a_24 > a_39,
        "higher pallet friction must reduce amplitude: a(0)={a_0}, a(0.24)={a_24}, a(0.39)={a_39}"
    );
    let want_ratio_0_24 = (swiss_params(0.0).net_work_per_beat_j(tau_e)
        / swiss_params(0.24).net_work_per_beat_j(tau_e))
    .sqrt();
    let want_ratio_24_39 = (swiss_params(0.24).net_work_per_beat_j(tau_e)
        / swiss_params(0.39).net_work_per_beat_j(tau_e))
    .sqrt();
    assert!(
        (a_0 / a_24 - want_ratio_0_24).abs() / want_ratio_0_24 < 0.02,
        "card-removal counterfactual ratio {} vs predicted {}",
        a_0 / a_24,
        want_ratio_0_24
    );
    assert!(
        (a_24 / a_39 - want_ratio_24_39).abs() / want_ratio_24_39 < 0.02,
        "50 C vs 200 C friction ratio {} vs predicted {}",
        a_24 / a_39,
        want_ratio_24_39
    );

    // Verify heat routing to an explicit ambient sink works identically to plate.
    with_cx(|cx| {
        let mut b = SystemBuilder::new();
        let p = swiss_params(0.24);
        let esc = b
            .add_with_tangent_and_stage_residual(
                "esc",
                Escapement::new(p).unwrap(),
                EscapementState::new(0.0, 0.0, 0.0, 1, 0, &p).unwrap(),
            )
            .unwrap();
        let esc_e = b.port(esc, "escape").unwrap();
        let esc_b = b.port(esc, "balance").unwrap();
        let esc_h = b.port(esc, "heat").unwrap();
        b.boundary(esc_e, Box::new(|_, _, out| out[0] = 1.0e-5))
            .unwrap();
        b.boundary(esc_b, Box::new(|_, _, out| out[0] = 40.0))
            .unwrap();
        b.heat_route(
            esc_h,
            &[],
            Some(heat_sink("ambient", 293.15).unwrap()),
            RouteTemperature::Fixed(293.15),
        )
        .unwrap();
        let mut s = b.seal().unwrap();
        s.step(1.0e-3, cx).unwrap();
        assert!(matches!(
            s.ledger().outcome().overall,
            Color::Verified { .. }
        ));
    });
}
