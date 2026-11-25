//! Verification battery for the unified `fs-time::stage` contract
//! (`frankensim-rc-1109-root-3gc12.7.1`):
//! 1. `fs-mms::OrderGate` manufactured-solution order ladders for Backward Euler,
//!    SDIRK2, generalized-α, discrete-gradient (AVF), and Lie-group SO(3).
//! 2. Exact energy conservation over 1,000,000 (`1e6`) steps on nonlinear
//!    Hamiltonian oscillators (quartic Duffing and transcendental pendulum).
//! 3. Exact First-Law discrete energy balance on a damped, driven nonlinear
//!    port-Hamiltonian system.
//! 4. L-stability on stiff decay (`λ h = 1e6`) for Backward Euler and SDIRK2,
//!    plus A-stability & stiff damping (`R̂(∞) = 1/3`) of SDIRK2's embedded pair.
//! 5. Embedded adaptive SDIRK2 integration, cooperative cancellation, and
//!    canonical single-definition coefficient checks.

use fs_ga::{So3, Vec3};
use fs_mms::{LadderSide, OrderGate, RefinementLadder};
use fs_time::{
    DiscreteGradientBlock, DiscreteGradientWorkspace, FirstOrderProblem, FirstOrderStageAdapter,
    FirstOrderState, ImplicitSolveConfig, IntegratorPlan, OperatorFirstOrderGeneralizedAlpha,
    SDIRK2_A21, SDIRK2_EMBEDDED_B1, SDIRK2_EMBEDDED_B2, SDIRK2_GAMMA, StageBlock, StageScheme,
    StepControlPlan, TimeSolveError, backward_euler_step_controlled,
    discrete_gradient_step_controlled, discrete_gradient_step_with_workspace,
    rigid_body_torque_step, sdirk2_adaptive_integrate, sdirk2_step_controlled,
    stage_step_controlled,
};

/// Nonlinear manufactured-solution problem `M y' = f(t, y)` with exact solution
/// `y_0(t) = cos(t) + 0.3 sin(2t)`, `y_1(t) = exp(-0.4 t) + 0.25 sin(t)` and
/// non-identity SPD mass matrix `M = [[2.0, 0.5], [0.5, 1.5]]` plus nonlinear
/// coupling `r(y) = [y_0 + 0.4 y_0^3 - 0.3 y_1, 0.2 y_0 + 0.7 y_1 + 0.2 y_1^2]`.
struct MmsNonlinearSystem;

impl MmsNonlinearSystem {
    fn exact(t: f64) -> [f64; 2] {
        [
            t.cos() + 0.3 * (2.0 * t).sin(),
            (-0.4 * t).exp() + 0.25 * t.sin(),
        ]
    }

    fn exact_rate(t: f64) -> [f64; 2] {
        [
            -t.sin() + 0.6 * (2.0 * t).cos(),
            -0.4 * (-0.4 * t).exp() + 0.25 * t.cos(),
        ]
    }

    fn forcing(t: f64, out: &mut [f64]) {
        let y = Self::exact(t);
        let yd = Self::exact_rate(t);
        let m_yd = [2.0 * yd[0] + 0.5 * yd[1], 0.5 * yd[0] + 1.5 * yd[1]];
        let r = [
            y[0] + 0.4 * y[0].powi(3) - 0.3 * y[1],
            0.2 * y[0] + 0.7 * y[1] + 0.2 * y[1] * y[1],
        ];
        out[0] = m_yd[0] + r[0];
        out[1] = m_yd[1] + r[1];
    }
}

impl FirstOrderProblem for MmsNonlinearSystem {
    fn dimension(&self) -> usize {
        2
    }

    fn mass_apply(&self, input: &[f64], output: &mut [f64]) {
        output[0] = 2.0 * input[0] + 0.5 * input[1];
        output[1] = 0.5 * input[0] + 1.5 * input[1];
    }

    fn internal_force(&self, _t: f64, u: &[f64], output: &mut [f64]) {
        output[0] = u[0] + 0.4 * u[0].powi(3) - 0.3 * u[1];
        output[1] = 0.2 * u[0] + 0.7 * u[1] + 0.2 * u[1] * u[1];
    }

    fn tangent_apply(&self, _t: f64, u: &[f64], direction: &[f64], output: &mut [f64]) {
        output[0] = (1.0 + 1.2 * u[0] * u[0]) * direction[0] - 0.3 * direction[1];
        output[1] = 0.2 * direction[0] + (0.7 + 0.4 * u[1]) * direction[1];
    }
}

/// Linear stiff scalar decay `y' = -lambda * y`.
struct StiffDecay {
    lambda: f64,
}

impl StageBlock for StiffDecay {
    fn dimension(&self) -> usize {
        1
    }

    fn rhs(&self, _t: f64, state: &[f64], output: &mut [f64]) -> Result<(), TimeSolveError> {
        output[0] = -self.lambda * state[0];
        Ok(())
    }

    fn rhs_jvp(
        &self,
        _t: f64,
        _state: &[f64],
        direction: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError> {
        output[0] = -self.lambda * direction[0];
        Ok(())
    }
}

/// Nonlinear quartic Duffing oscillator `H(q, p) = 0.5 p^2 + 0.5 q^2 + 0.25 beta q^4`
/// with optional linear port-Hamiltonian damping `r_damp >= 0` and sinusoidal
/// external drive `drive_amp * sin(omega * t)`.
struct DuffingPortHamiltonian {
    beta: f64,
    r_damp: f64,
    drive_amp: f64,
    drive_omega: f64,
}

impl DiscreteGradientBlock for DuffingPortHamiltonian {
    fn dimension(&self) -> usize {
        2
    }

    fn hamiltonian(&self, state: &[f64]) -> Result<f64, TimeSolveError> {
        let (q, p) = (state[0], state[1]);
        Ok(0.5 * p * p + 0.5 * q * q + 0.25 * self.beta * q * q * q * q)
    }

    fn grad_hamiltonian(&self, state: &[f64], output: &mut [f64]) -> Result<(), TimeSolveError> {
        let (q, p) = (state[0], state[1]);
        output[0] = q + self.beta * q * q * q;
        output[1] = p;
        Ok(())
    }

    fn grad_hamiltonian_jvp(
        &self,
        state: &[f64],
        direction: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError> {
        let q = state[0];
        output[0] = (1.0 + 3.0 * self.beta * q * q) * direction[0];
        output[1] = direction[1];
        Ok(())
    }

    fn structure_apply(
        &self,
        _t_mid: f64,
        _state_mid: &[f64],
        effort: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError> {
        // J = [[0, 1], [-1, 0]], R = [[0, 0], [0, r_damp]]
        output[0] = effort[1];
        output[1] = -effort[0] - self.r_damp * effort[1];
        Ok(())
    }

    fn dissipation_power(
        &self,
        _t_mid: f64,
        _state_mid: &[f64],
        effort: &[f64],
    ) -> Result<f64, TimeSolveError> {
        Ok(self.r_damp * effort[1] * effort[1])
    }

    fn external_input(
        &self,
        t_mid: f64,
        _state_mid: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError> {
        output[0] = 0.0;
        output[1] = self.drive_amp * (self.drive_omega * t_mid).sin();
        Ok(())
    }
}

/// Non-polynomial nonlinear pendulum `H(q, p) = 0.5 p^2 + g_l * (1 - cos(q))`,
/// proving the Gonzalez energy projection keeps energy exact even for
/// transcendental Hamiltonians.
struct NonlinearPendulum {
    g_l: f64,
}

impl DiscreteGradientBlock for NonlinearPendulum {
    fn dimension(&self) -> usize {
        2
    }

    fn hamiltonian(&self, state: &[f64]) -> Result<f64, TimeSolveError> {
        let (q, p) = (state[0], state[1]);
        Ok(0.5 * p * p + self.g_l * (1.0 - q.cos()))
    }

    fn grad_hamiltonian(&self, state: &[f64], output: &mut [f64]) -> Result<(), TimeSolveError> {
        let (q, p) = (state[0], state[1]);
        output[0] = self.g_l * q.sin();
        output[1] = p;
        Ok(())
    }

    fn grad_hamiltonian_jvp(
        &self,
        state: &[f64],
        direction: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError> {
        let q = state[0];
        output[0] = self.g_l * q.cos() * direction[0];
        output[1] = direction[1];
        Ok(())
    }

    fn structure_apply(
        &self,
        _t_mid: f64,
        _state_mid: &[f64],
        effort: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError> {
        output[0] = effort[1];
        output[1] = -effort[0];
        Ok(())
    }
}

fn l2_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn mms_order_gates_pass_for_all_stage_contract_integrators() {
    let t_end = 0.8;
    let steps_ladder = [16usize, 32, 64, 128];
    let hs: Vec<f64> = steps_ladder.iter().map(|&n| t_end / (n as f64)).collect();
    let solve = ImplicitSolveConfig::default();
    let problem = MmsNonlinearSystem;
    let block = FirstOrderStageAdapter::new(&problem, MmsNonlinearSystem::forcing);
    let exact_end = MmsNonlinearSystem::exact(t_end);

    // 1. Backward Euler -> Order 1
    let mut be_errs = Vec::new();
    for (&steps, &h) in steps_ladder.iter().zip(&hs) {
        let plan = IntegratorPlan {
            scheme: StageScheme::BackwardEuler,
            control: StepControlPlan::Fixed { h },
            solve,
        };
        let mut y = MmsNonlinearSystem::exact(0.0).to_vec();
        for k in 0..steps {
            stage_step_controlled(&plan, &block, (k as f64) * h, &mut y, h, &mut || false)
                .unwrap();
        }
        be_errs.push(l2_err(&y, &exact_end));
    }
    let be_ladder = RefinementLadder::new(hs.clone(), be_errs).unwrap();
    let be_verdict = OrderGate { theoretical: 1.0 }
        .check("stage-backward-euler", LadderSide::Primal, &be_ladder)
        .unwrap();
    assert!(be_verdict.deviation < 0.15, "BE verdict: {be_verdict:?}");

    // 2. SDIRK2 -> Order 2
    let mut sdirk_errs = Vec::new();
    for (&steps, &h) in steps_ladder.iter().zip(&hs) {
        let plan = IntegratorPlan {
            scheme: StageScheme::Sdirk2,
            control: StepControlPlan::Fixed { h },
            solve,
        };
        let mut y = MmsNonlinearSystem::exact(0.0).to_vec();
        for k in 0..steps {
            let r = stage_step_controlled(&plan, &block, (k as f64) * h, &mut y, h, &mut || false)
                .unwrap();
            assert_eq!(r.stages_solved, 2);
            assert!(r.embedded_error_norm.is_some());
        }
        sdirk_errs.push(l2_err(&y, &exact_end));
    }
    let sdirk_ladder = RefinementLadder::new(hs.clone(), sdirk_errs).unwrap();
    let sdirk_verdict = OrderGate { theoretical: 2.0 }
        .check("stage-sdirk2", LadderSide::Primal, &sdirk_ladder)
        .unwrap();
    assert!(sdirk_verdict.deviation < 0.15, "SDIRK2 verdict: {sdirk_verdict:?}");

    // 3. Generalized-alpha (existing operator stepper) -> Order 2
    let mut ga_errs = Vec::new();
    for (&steps, &h) in steps_ladder.iter().zip(&hs) {
        let stepper = OperatorFirstOrderGeneralizedAlpha::new(2, h, 0.5, solve);
        let mut state = FirstOrderState::new(
            0.0,
            &MmsNonlinearSystem::exact(0.0),
            &MmsNonlinearSystem::exact_rate(0.0),
        );
        let alpha_f = 1.0 / 1.5;
        let mut forcing = [0.0; 2];
        for _ in 0..steps {
            MmsNonlinearSystem::forcing(state.t + alpha_f * h, &mut forcing);
            stepper.step(&mut state, &problem, &forcing).unwrap();
        }
        ga_errs.push(l2_err(&state.u, &exact_end));
    }
    let ga_ladder = RefinementLadder::new(hs.clone(), ga_errs).unwrap();
    let ga_verdict = OrderGate { theoretical: 2.0 }
        .check("stage-generalized-alpha", LadderSide::Primal, &ga_ladder)
        .unwrap();
    assert!(ga_verdict.deviation < 0.15, "GA verdict: {ga_verdict:?}");

    // 4. Discrete-Gradient / AVF on nonlinear pendulum against fine reference -> Order 2
    let pend = NonlinearPendulum { g_l: 3.5 };
    let y0 = [1.3, 0.7];
    let fine_steps = 4096usize;
    let fine_h = t_end / (fine_steps as f64);
    let mut ref_y = y0.to_vec();
    let mut ws = DiscreteGradientWorkspace::new(2);
    for k in 0..fine_steps {
        discrete_gradient_step_with_workspace(
            &pend,
            (k as f64) * fine_h,
            &mut ref_y,
            fine_h,
            solve,
            &mut ws,
            &mut || false,
        )
        .unwrap();
    }
    let mut dg_errs = Vec::new();
    for (&steps, &h) in steps_ladder.iter().zip(&hs) {
        let mut y = y0.to_vec();
        for k in 0..steps {
            discrete_gradient_step_with_workspace(
                &pend,
                (k as f64) * h,
                &mut y,
                h,
                solve,
                &mut ws,
                &mut || false,
            )
            .unwrap();
        }
        dg_errs.push(l2_err(&y, &ref_y));
    }
    let dg_ladder = RefinementLadder::new(hs.clone(), dg_errs).unwrap();
    let dg_verdict = OrderGate { theoretical: 2.0 }
        .check("stage-discrete-gradient-avf", LadderSide::Primal, &dg_ladder)
        .unwrap();
    assert!(dg_verdict.deviation < 0.15, "DG verdict: {dg_verdict:?}");

    // 5. Lie-group SO(3) rigid-body torque step -> Order 2
    let inertia = Vec3::new(1.2, 2.0, 3.1);
    let omega0 = Vec3::new(0.8, -0.5, 1.1);
    let torque = Vec3::new(0.3, -0.2, 0.15);
    let mut r_ref = So3::identity();
    let mut w_ref = omega0;
    for _ in 0..fine_steps {
        (r_ref, w_ref) = rigid_body_torque_step(r_ref, w_ref, inertia, torque, fine_h).unwrap();
    }
    let mut lie_errs = Vec::new();
    for (&steps, &h) in steps_ladder.iter().zip(&hs) {
        let mut r = So3::identity();
        let mut w = omega0;
        for _ in 0..steps {
            (r, w) = rigid_body_torque_step(r, w, inertia, torque, h).unwrap();
        }
        let dw = w - w_ref;
        lie_errs.push((dw.x * dw.x + dw.y * dw.y + dw.z * dw.z).sqrt());
    }
    let lie_ladder = RefinementLadder::new(hs, lie_errs).unwrap();
    let lie_verdict = OrderGate { theoretical: 2.0 }
        .check("stage-lie-so3", LadderSide::Primal, &lie_ladder)
        .unwrap();
    assert!(lie_verdict.deviation < 0.15, "Lie SO(3) verdict: {lie_verdict:?}");
}

#[test]
fn discrete_gradient_preserves_nonlinear_oscillator_energy_over_one_million_steps() {
    let duffing = DuffingPortHamiltonian {
        beta: 1.75,
        r_damp: 0.0,
        drive_amp: 0.0,
        drive_omega: 0.0,
    };
    let solve = ImplicitSolveConfig::default();
    let mut ws = DiscreteGradientWorkspace::new(2);
    let mut y = vec![1.25, -0.65];
    let h0 = duffing.hamiltonian(&y).unwrap();
    let h = 0.05;
    let mut max_step_res = 0.0f64;

    for step in 0..1_000_000usize {
        let t = (step as f64) * h;
        let rec = discrete_gradient_step_with_workspace(
            &duffing,
            t,
            &mut y,
            h,
            solve,
            &mut ws,
            &mut || false,
        )
        .unwrap();
        max_step_res = max_step_res.max(rec.energy_balance_residual.abs());
    }

    let h_end = duffing.hamiltonian(&y).unwrap();
    let drift = (h_end - h0).abs();
    assert!(
        max_step_res < 1e-13,
        "per-step energy residual too large: {max_step_res:e}"
    );
    assert!(
        drift < 1e-10,
        "cumulative energy drift over 1e6 nonlinear Duffing steps too large: {drift:e} (h0={h0}, h_end={h_end})"
    );
}

#[test]
fn discrete_gradient_exact_energy_balance_on_damped_driven_port_hamiltonian_and_pendulum() {
    let solve = ImplicitSolveConfig::default();

    // 1. Damped, externally driven nonlinear port-Hamiltonian Duffing block
    let phs = DuffingPortHamiltonian {
        beta: 1.5,
        r_damp: 0.35,
        drive_amp: 0.8,
        drive_omega: 1.7,
    };
    let mut y = vec![0.9, 0.4];
    let h0 = phs.hamiltonian(&y).unwrap();
    let mut total_supplied = 0.0;
    let mut total_dissipated = 0.0;
    let h = 0.04;
    for k in 0..250 {
        let rec = discrete_gradient_step_controlled(
            &phs,
            (k as f64) * h,
            &mut y,
            h,
            solve,
            &mut || false,
        )
        .unwrap();
        assert!(rec.dissipated_work >= 0.0);
        assert!(
            rec.energy_balance_residual.abs() < 1e-13,
            "step {k} balance residual {:e}",
            rec.energy_balance_residual
        );
        total_supplied += rec.supplied_work;
        total_dissipated += rec.dissipated_work;
    }
    let h_end = phs.hamiltonian(&y).unwrap();
    let global_res = (h_end - h0) - (total_supplied - total_dissipated);
    assert!(
        global_res.abs() < 1e-12,
        "global port-Hamiltonian First-Law balance residual {:e}",
        global_res
    );

    // 2. Non-polynomial pendulum (tests Gonzalez exact projection over 10,000 steps)
    let pend = NonlinearPendulum { g_l: 9.81 };
    let mut yp = vec![2.4, 0.5];
    let hp0 = pend.hamiltonian(&yp).unwrap();
    let mut ws = DiscreteGradientWorkspace::new(2);
    for k in 0..10_000 {
        let rec = discrete_gradient_step_with_workspace(
            &pend,
            (k as f64) * 0.02,
            &mut yp,
            0.02,
            solve,
            &mut ws,
            &mut || false,
        )
        .unwrap();
        assert!(rec.energy_balance_residual.abs() < 1e-13);
    }
    let hp_end = pend.hamiltonian(&yp).unwrap();
    assert!(
        (hp_end - hp0).abs() < 1e-11,
        "pendulum drift over 10k steps: {:e}",
        (hp_end - hp0).abs()
    );
}

#[test]
fn l_stability_on_stiff_decay_and_embedded_sdirk2_adaptive_control() {
    let stiff = StiffDecay { lambda: 1.0e6 };
    let solve = ImplicitSolveConfig::default();

    // Backward Euler L-stability: R(-1e6) = 1 / (1 + 1e6) < 2e-6
    let mut y_be = vec![1.0];
    backward_euler_step_controlled(&stiff, 0.0, &mut y_be, 1.0, solve, &mut || false).unwrap();
    assert!(
        y_be[0].abs() < 2e-6,
        "Backward Euler must damp stiff mode: got {}",
        y_be[0]
    );

    // SDIRK2 L-stability: R(-1e6) = O(1e-6), zero ringing; embedded error stays bounded (~1/3)
    let mut y_sdirk = vec![1.0];
    let (rec, err_vec) =
        sdirk2_step_controlled(&stiff, 0.0, &mut y_sdirk, 1.0, solve, &mut || false).unwrap();
    assert!(
        y_sdirk[0].abs() < 1e-5,
        "SDIRK2 must be L-stable on lambda*h=1e6: got {}",
        y_sdirk[0]
    );
    // Exact asymptotic R_hat(-inf) = 1/3 -> |y_2 - y_hat| -> 1/3 on unit stiff step!
    let err_norm = rec.embedded_error_norm.unwrap();
    assert!(
        (err_vec[0].abs() - (1.0 / 3.0)).abs() < 1e-3 && (err_norm - (1.0 / 3.0)).abs() < 1e-3,
        "SDIRK2 embedded companion must satisfy |R_hat(-inf)| = 1/3, got {err_norm}"
    );

    // Embedded adaptive integration on smooth nonlinear MMS system
    let problem = MmsNonlinearSystem;
    let block = FirstOrderStageAdapter::new(&problem, MmsNonlinearSystem::forcing);
    let plan = IntegratorPlan {
        scheme: StageScheme::Sdirk2,
        control: StepControlPlan::EmbeddedAdaptive {
            h_initial: 0.25,
            h_min: 1e-5,
            h_max: 0.5,
            rtol: 1e-5,
            atol: 1e-7,
            safety: 0.85,
        },
        solve,
    };
    let mut y_ad = MmsNonlinearSystem::exact(0.0).to_vec();
    let report =
        sdirk2_adaptive_integrate(&plan, &block, 0.0, 1.0, &mut y_ad, 10_000, &mut || false)
            .unwrap();
    let exact = MmsNonlinearSystem::exact(1.0);
    let err = l2_err(&y_ad, &exact);
    assert!(
        err < 5e-5,
        "adaptive SDIRK2 error {err:e} too large (steps={})",
        report.accepted_steps
    );
    assert!(report.accepted_steps >= 4);
}

#[test]
fn cancellation_is_atomic_and_coefficients_satisfy_algebraic_identities() {
    // Verify canonical SDIRK2 identities: 2γ² - 4γ + 1 = 0, a21 + γ = 1, b̂1 + b̂2 = 1.
    assert!((2.0 * SDIRK2_GAMMA * SDIRK2_GAMMA - 4.0 * SDIRK2_GAMMA + 1.0).abs() < 1e-15);
    assert!((SDIRK2_A21 + SDIRK2_GAMMA - 1.0).abs() < 1e-15);
    assert!((SDIRK2_EMBEDDED_B1 + SDIRK2_EMBEDDED_B2 - 1.0).abs() < 1e-15);

    let stiff = StiffDecay { lambda: 10.0 };
    let solve = ImplicitSolveConfig::default();
    let mut y = vec![3.14_f64];
    let orig_bits = y[0].to_bits();
    assert_eq!(
        backward_euler_step_controlled(&stiff, 0.0, &mut y, 0.1, solve, &mut || true),
        Err(TimeSolveError::Cancelled)
    );
    assert_eq!(y[0].to_bits(), orig_bits);
    assert!(matches!(
        sdirk2_step_controlled(&stiff, 0.0, &mut y, 0.1, solve, &mut || true),
        Err(TimeSolveError::Cancelled)
    ));
    assert_eq!(y[0].to_bits(), orig_bits);

    let duffing = DuffingPortHamiltonian {
        beta: 1.0,
        r_damp: 0.0,
        drive_amp: 0.0,
        drive_omega: 0.0,
    };
    let mut yd = vec![1.0_f64, 2.0_f64];
    let yd_bits = [yd[0].to_bits(), yd[1].to_bits()];
    assert_eq!(
        discrete_gradient_step_controlled(&duffing, 0.0, &mut yd, 0.1, solve, &mut || true),
        Err(TimeSolveError::Cancelled)
    );
    assert_eq!([yd[0].to_bits(), yd[1].to_bits()], yd_bits);
}

#[test]
fn adaptive_sdirk2_refuses_when_step_floor_cannot_meet_tolerance() {
    let problem = MmsNonlinearSystem;
    let block = FirstOrderStageAdapter::new(&problem, MmsNonlinearSystem::forcing);
    let plan = IntegratorPlan {
        scheme: StageScheme::Sdirk2,
        control: StepControlPlan::EmbeddedAdaptive {
            h_initial: 0.5,
            h_min: 0.25,
            h_max: 0.5,
            rtol: 1e-12,
            atol: 1e-12,
            safety: 0.85,
        },
        solve: ImplicitSolveConfig::default(),
    };
    let orig = MmsNonlinearSystem::exact(0.0).to_vec();
    let mut y = orig.clone();
    let err = sdirk2_adaptive_integrate(&plan, &block, 0.0, 0.5, &mut y, 64, &mut || false)
        .expect_err("step floor unable to meet tight tolerance must refuse, never accept");
    assert!(
        matches!(
            err,
            TimeSolveError::ModelRefused {
                phase: "adaptive step floor",
                ..
            }
        ),
        "expected adaptive step floor refusal, got {err:?}"
    );
    assert_eq!(
        y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "refused adaptive integration must leave input state untouched"
    );
}

#[test]
fn adaptive_sdirk2_merges_unrepresentable_ulp_sliver_at_endpoint() {
    // 0.0 + 9 * 0.1 = 0.9 - eps leaves an unrepresentable sliver after the 10th
    // 0.1 step against t_end = 1.0 (0.9999999999999999 vs 1.0). The adaptive
    // driver must merge that sliver rather than failing with InvalidStageTime.
    let stiff = StiffDecay { lambda: 1.0 };
    let plan = IntegratorPlan {
        scheme: StageScheme::Sdirk2,
        control: StepControlPlan::EmbeddedAdaptive {
            h_initial: 0.1,
            h_min: 1e-6,
            h_max: 0.1 + 1e-12,
            rtol: 1e-2,
            atol: 1e-2,
            safety: 0.9,
        },
        solve: ImplicitSolveConfig::default(),
    };
    let mut y = vec![1.0_f64];
    let report =
        sdirk2_adaptive_integrate(&plan, &stiff, 0.0, 1.0, &mut y, 256, &mut || false).unwrap();
    assert_eq!(report.t_end, 1.0);
    assert!((y[0] - (-1.0_f64).exp()).abs() < 2e-3);
}
