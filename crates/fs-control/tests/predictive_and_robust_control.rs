//! End-to-end verification of operating-point linearization (including
//! `PortTangent::jvp`), constrained Model Predictive Control (MPC) with DARE
//! terminal cost and certified QP suboptimality bounds, and two-Riccati
//! $H_\infty$ robust control with independent loop margins and 1,032-plant
//! uncertainty verification.
//!
//! All closed-loop comparisons execute against **full nonlinear motor drives**
//! (5-state thermal + LuGre + cogging `DcMotorSpec` AND the 9-state
//! battery-fed averaged-inverter PMSM `PreparedBatterySynchronousInverter`),
//! never only the linearized surrogate.

#![allow(clippy::float_cmp)]

use fs_control::dcmotor::{
    CoggingParams, DcMotorCommand, DcMotorSpec, DcMotorState, KELVIN_AT_25C, LugreParams,
    ThermalParams,
};
use fs_control::hinf::{
    HinfConfig, MixedSensitivityWeights, closed_loop_max_real_eigenvalue,
    compute_siso_loop_margins, synthesize_hinf,
};
use fs_control::linearize::{
    DenseMat, LinearModel, linearize_continuous, solve_dare, spectral_radius,
};
use fs_control::mpc::{MpcConfig, MpcController, StateConstraint};
use fs_control::runtime::FixedPointPiQ16;
use fs_control::speed::{
    ShaftPowerLimits, SpeedCommand, SpeedController, SpeedControllerParameters,
    SpeedControllerState,
};
use fs_control::synchronous::{
    CurrentControllerParameters, CurrentControllerState, SynchronousCurrentController,
    SynchronousMeasurement,
};
use fs_phs::circuit::battery::{BatteryOcvCurve, BatteryParameters, BatterySource};
use fs_phs::circuit::synchronous::inverter::battery::{
    BatteryInverterControls, PreparedBatterySynchronousInverter,
};
use fs_phs::circuit::synchronous::inverter::{AveragedSynchronousInverter, InverterParameters};
use fs_phs::circuit::synchronous::{SynchronousMotor, SynchronousMotorParameters};
use fs_phs::SolveBudget;

/// Deterministic SplitMix64 PRNG for repeatable 1,000-plant robustness sweeps.
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in `[-1.0, 1.0]`.
    fn uniform_signed(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

/// Physical parameters for a brushed DC motor coupled to a rotating load shaft.
#[derive(Clone, Copy, Debug)]
struct MotorPlantParams {
    r_ohm: f64,
    l_h: f64,
    k_nm_per_a: f64,
    j_kg_m2: f64,
    b_nm_s_per_rad: f64,
    load_torque_nm: f64,
}

impl MotorPlantParams {
    const NOMINAL: Self = Self {
        r_ohm: 1.2,
        l_h: 0.012,
        k_nm_per_a: 0.18,
        j_kg_m2: 0.004,
        b_nm_s_per_rad: 0.005,
        load_torque_nm: 0.12,
    };

    /// Build exact analytical continuous-time `(i, omega)` linear model (`V -> omega`).
    fn linear_model(&self) -> LinearModel {
        let a = DenseMat::from_row_major(
            2,
            2,
            vec![
                -self.r_ohm / self.l_h,
                -self.k_nm_per_a / self.l_h,
                self.k_nm_per_a / self.j_kg_m2,
                -self.b_nm_s_per_rad / self.j_kg_m2,
            ],
        )
        .unwrap();
        let b = DenseMat::from_row_major(2, 1, vec![1.0 / self.l_h, 0.0]).unwrap();
        let c = DenseMat::from_row_major(1, 2, vec![0.0, 1.0]).unwrap();
        let d = DenseMat::zeros(1, 1);
        let omega_eq = 10.0;
        let i_eq = (self.b_nm_s_per_rad * omega_eq + self.load_torque_nm) / self.k_nm_per_a;
        let v_eq = self.r_ohm * i_eq + self.k_nm_per_a * omega_eq;
        LinearModel {
            a,
            b,
            c,
            d,
            x_eq: vec![i_eq, omega_eq],
            u_eq: vec![v_eq],
            y_eq: vec![omega_eq],
            dt_s: None,
            equilibrium_residual: 0.0,
        }
    }

    /// Build a full nonlinear `DcMotorSpec` with inductance, copper thermal heating,
    /// LuGre Stribeck friction, and permanent-magnet cogging torque.
    fn nonlinear_spec(&self) -> DcMotorSpec {
        DcMotorSpec::new(self.r_ohm, self.k_nm_per_a)
            .unwrap()
            .with_inductance(self.l_h)
            .unwrap()
            .with_thermal(ThermalParams::copper_lumped(2.5, 45.0, KELVIN_AT_25C))
            .unwrap()
            .with_lugre(LugreParams {
                sigma0: 12.0,
                sigma1: 0.02,
                f_coulomb: 0.015,
                f_static: 0.025,
                v_stribeck: 0.8,
            })
            .unwrap()
            .with_cogging(CoggingParams {
                amplitude_nm: 0.008,
                pole_pairs: 6.0,
                phase_rad: 0.25,
            })
            .unwrap()
            .with_act_early(true)
    }
}

/// Nonlinear simulation state combining `DcMotorState` with shaft angle/speed.
struct NonlinearDcDrive {
    params: MotorPlantParams,
    spec: DcMotorSpec,
    motor_state: DcMotorState,
    theta_rad: f64,
    omega_rad_s: f64,
    current_a: f64,
    temp_k: f64,
}

impl NonlinearDcDrive {
    fn new(params: MotorPlantParams, omega_init: f64) -> Self {
        let spec = params.nonlinear_spec();
        let slots = spec.slots();
        let i_init = (params.b_nm_s_per_rad * omega_init + params.load_torque_nm + 0.015)
            / params.k_nm_per_a;
        let mut active = spec.initial_state().unwrap().as_slice().to_vec();
        if let Some(c_idx) = slots.current {
            active[c_idx] = i_init;
        }
        let motor_state = DcMotorState::from_active_slice(&spec, &active).unwrap();
        Self {
            params,
            spec,
            motor_state,
            theta_rad: 0.0,
            omega_rad_s: omega_init,
            current_a: i_init,
            temp_k: KELVIN_AT_25C,
        }
    }

    /// Advance the coupled nonlinear motor + mechanical shaft over `dt_s` using
    /// 4 internal substeps per control sample.
    fn step(&mut self, voltage_v: f64, dt_s: f64, extra_load_nm: f64) {
        let substeps = 4usize;
        let h = dt_s / (substeps as f64);
        let slots = self.spec.slots();
        for _ in 0..substeps {
            let mut next = self.motor_state;
            let out = self
                .spec
                .step(
                    &self.motor_state,
                    h,
                    DcMotorCommand::voltage(voltage_v),
                    self.theta_rad,
                    self.omega_rad_s,
                    KELVIN_AT_25C,
                    &mut next,
                )
                .unwrap();
            self.motor_state = next;
            let net_torque = out.torque_total_nm
                - self.params.b_nm_s_per_rad * self.omega_rad_s
                - (self.params.load_torque_nm + extra_load_nm);
            let alpha = net_torque / self.params.j_kg_m2;
            self.omega_rad_s += h * alpha;
            self.theta_rad += h * self.omega_rad_s;
            self.current_a = out.current_a;
            if let Some(t_idx) = slots.temperature {
                self.temp_k = self.motor_state.as_slice()[t_idx];
            }
        }
    }
}

#[cfg(feature = "component")]
#[test]
fn component_port_tangent_jvp_linearization_matches_exact_derivatives() {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_control::dcmotor::DcMotorComponent;
    use fs_control::linearize::{linearize_component_with_jvp, port_jacobian_via_jvp};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::component::{Component, Proposal};

    let p = MotorPlantParams::NOMINAL;
    let spec = p.nonlinear_spec();
    let comp = DcMotorComponent::direct_terminal(spec).unwrap();
    let slots = spec.slots();
    let dt_s = 1.0e-3;
    let omega_eq = 10.0;
    let i_eq = 1.2;
    let v_eq = p.r_ohm * i_eq + p.k_nm_per_a * omega_eq;
    let mut active_eq = comp.initial_state().unwrap().as_slice().to_vec();
    active_eq[slots.current.unwrap()] = i_eq;
    let state_eq = DcMotorState::from_active_slice(&spec, &active_eq).unwrap();
    let inputs_eq = [v_eq, omega_eq, KELVIN_AT_25C, 0.3];

    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 47,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );

        let j_port = port_jacobian_via_jvp(&comp, &state_eq, dt_s, &inputs_eq, &cx).unwrap();
        assert_eq!(j_port.rows(), 3);
        assert_eq!(j_port.cols(), 4);

        // Analytical ZOH exact current sensitivity di/dV = (1 - exp(-dt * R / L)) / R
        let r_at_amb = spec.resistance_at(KELVIN_AT_25C).unwrap();
        let expected_di_dv = (1.0 - (-dt_s * r_at_amb / p.l_h).exp()) / r_at_amb;
        assert!(
            (j_port.get(0, 0) - expected_di_dv).abs() < 1e-10,
            "JVP di/dV = {}, expected {}",
            j_port.get(0, 0),
            expected_di_dv
        );

        // Verify every column of J_port against independent central finite differences of propose().
        let eps = 1e-6;
        for col in 0..4 {
            let mut in_p = inputs_eq;
            let mut in_m = inputs_eq;
            in_p[col] += eps;
            in_m[col] -= eps;
            let mut next_p = state_eq;
            let mut next_m = state_eq;
            let mut out_p = [0.0; 3];
            let mut out_m = [0.0; 3];
            assert!(matches!(
                comp.propose(&state_eq, dt_s, &in_p, &mut next_p, &mut out_p, &cx),
                Ok(Proposal::Step(_))
            ));
            assert!(matches!(
                comp.propose(&state_eq, dt_s, &in_m, &mut next_m, &mut out_m, &cx),
                Ok(Proposal::Step(_))
            ));
            for row in 0..3 {
                let fd = (out_p[row] - out_m[row]) / (2.0 * eps);
                let err = (j_port.get(row, col) - fd).abs();
                assert!(
                    err < 1e-5 * fd.abs().max(1.0),
                    "JVP mismatch at ({row}, {col}): jvp={}, fd={}, err={err}",
                    j_port.get(row, col),
                    fd
                );
            }
        }

        // Full component linearization using PortTangent::jvp for D and propose for (A, B, C).
        let n_slots = slots.num_slots;
        let lin = linearize_component_with_jvp(
            &comp,
            &state_eq,
            &inputs_eq,
            &[0], // terminal voltage is controlled input u
            dt_s,
            1e-6,
            &cx,
            |s| s.as_slice().to_vec(),
            |v| DcMotorState::from_active_slice(&spec, v),
        )
        .unwrap();
        assert_eq!(lin.dt_s, Some(dt_s));
        assert_eq!(lin.state_dim(), n_slots);
        assert_eq!(lin.input_dim(), 1);
        assert_eq!(lin.output_dim(), 3);
        assert!((lin.d.get(0, 0) - expected_di_dv).abs() < 1e-10);
        // Discrete electrical eigenvalue exp(-dt * R / L) in A(c_idx, c_idx).
        let c_idx = slots.current.unwrap();
        let expected_a_ii = (-dt_s * r_at_amb / p.l_h).exp();
        assert!(
            (lin.a.get(c_idx, c_idx) - expected_a_ii).abs() < 1e-7,
            "A_ii = {}, expected {}",
            lin.a.get(c_idx, c_idx),
            expected_a_ii
        );
    });
}

#[test]
fn operating_point_linearization_and_discretization_match_motor_physics() {
    let p = MotorPlantParams::NOMINAL;
    let omega_eq = 10.0;
    let i_eq = (p.b_nm_s_per_rad * omega_eq + p.load_torque_nm) / p.k_nm_per_a;
    let v_eq = p.r_ohm * i_eq + p.k_nm_per_a * omega_eq;

    let lin = linearize_continuous(
        |x, u| {
            let i = x[0];
            let w = x[1];
            let v = u[0];
            let di = (v - p.r_ohm * i - p.k_nm_per_a * w) / p.l_h;
            let dw = (p.k_nm_per_a * i - p.b_nm_s_per_rad * w - p.load_torque_nm) / p.j_kg_m2;
            Ok(vec![di, dw])
        },
        |x, _u| Ok(vec![x[1]]),
        &[i_eq, omega_eq],
        &[v_eq],
        1e-6,
    )
    .unwrap();

    assert!(lin.equilibrium_residual < 1e-12);
    let exact = p.linear_model();
    assert!(lin.a.sub(&exact.a).unwrap().inf_norm() < 1e-7);
    assert!(lin.b.sub(&exact.b).unwrap().inf_norm() < 1e-7);

    let dt = 0.002;
    let zoh = lin.discretize_zoh(dt).unwrap();
    let tustin = lin.discretize_tustin(dt).unwrap();
    assert_eq!(zoh.dt_s, Some(dt));
    assert_eq!(tustin.dt_s, Some(dt));
    let rho_zoh = spectral_radius(&zoh.a).unwrap();
    let rho_tustin = spectral_radius(&tustin.a).unwrap();
    assert!(rho_zoh < 1.0 && rho_zoh > 0.5, "rho_zoh = {rho_zoh}");
    assert!(
        rho_tustin < 1.0 && rho_tustin > 0.5,
        "rho_tustin = {rho_tustin}"
    );
}

#[test]
fn published_benchmark_unconstrained_mpc_equals_lqr_to_roundoff() {
    // Benchmark 1: Published Maciejowski / Rawlings-Mayne-Diehl discrete double integrator
    // x_{k+1} = [[1, 0.1], [0, 1]] x_k + [[0.005], [0.1]] u_k.
    let dt = 0.1;
    let di_model = LinearModel {
        a: DenseMat::from_row_major(2, 2, vec![1.0, dt, 0.0, 1.0]).unwrap(),
        b: DenseMat::from_row_major(2, 1, vec![0.5 * dt * dt, dt]).unwrap(),
        c: DenseMat::from_row_major(1, 2, vec![1.0, 0.0]).unwrap(),
        d: DenseMat::zeros(1, 1),
        x_eq: vec![0.0, 0.0],
        u_eq: vec![0.0],
        y_eq: vec![0.0],
        dt_s: Some(dt),
        equilibrium_residual: 0.0,
    };
    let q_di = DenseMat::diag(&[10.0, 1.0]).unwrap();
    let r_di = DenseMat::diag(&[0.1]).unwrap();
    let dare_di = solve_dare(&di_model.a, &di_model.b, &q_di, &r_di).unwrap();
    assert!(
        dare_di.residual_inf < 1e-12,
        "DARE residual {}",
        dare_di.residual_inf
    );
    assert!(dare_di.closed_loop_spectral_radius < 1.0);

    let mpc_di = MpcController::new(
        di_model,
        MpcConfig {
            horizon: 15,
            q: q_di,
            r: r_di,
            terminal_p: None, // automatic DARE terminal cost -> exact LQR equivalence
            input_bounds: vec![(-1.0e6, 1.0e6)],
            state_constraints: vec![],
            max_qp_iterations: 200,
            qp_tolerance: 1e-10,
        },
    )
    .unwrap();

    for (x, x_ref) in [
        ([1.5, -0.4], [0.0, 0.0]),
        ([-2.3, 1.1], [0.5, 0.0]),
        ([0.2, 3.0], [-1.0, 0.0]),
    ] {
        let rep = mpc_di.compute(&x, &x_ref, &[0.0]).unwrap();
        assert_eq!(rep.qp_iterations, 0);
        assert!(rep.converged && !rep.infeasible);
        assert_eq!(rep.optimizer_error_bound, 0.0);
        let dx = vec![x[0] - x_ref[0], x[1] - x_ref[1]];
        let u_lqr = -dare_di.k.mul_vec(&dx).unwrap()[0];
        assert!(
            (rep.control[0] - u_lqr).abs() < 1e-10,
            "MPC {} vs LQR {} (diff {})",
            rep.control[0],
            u_lqr,
            (rep.control[0] - u_lqr).abs()
        );
    }

    // Benchmark 2: ZOH-discretized DC motor drive.
    let motor_d = MotorPlantParams::NOMINAL
        .linear_model()
        .discretize_zoh(0.002)
        .unwrap();
    let q_m = DenseMat::diag(&[0.5, 20.0]).unwrap();
    let r_m = DenseMat::diag(&[0.05]).unwrap();
    let dare_m = solve_dare(&motor_d.a, &motor_d.b, &q_m, &r_m).unwrap();
    assert!(dare_m.residual_inf < 1e-11);
    let mpc_m = MpcController::new(
        motor_d.clone(),
        MpcConfig {
            horizon: 12,
            q: q_m,
            r: r_m,
            terminal_p: None,
            input_bounds: vec![(-1.0e5, 1.0e5)],
            state_constraints: vec![],
            max_qp_iterations: 200,
            qp_tolerance: 1e-10,
        },
    )
    .unwrap();

    // Evaluate at BOTH the nominal equilibrium AND a shifted steady-state equilibrium
    // (omega_ref = 15 rad/s, with matching i_ref and v_ref so A dx_ref + B du_ref = dx_ref).
    let nom_p = MotorPlantParams::NOMINAL;
    let omega_ref2 = 15.0;
    let i_ref2 = (nom_p.b_nm_s_per_rad * omega_ref2 + nom_p.load_torque_nm) / nom_p.k_nm_per_a;
    let v_ref2 = nom_p.r_ohm * i_ref2 + nom_p.k_nm_per_a * omega_ref2;
    for (x_now, x_ref, u_ref) in [
        (
            [motor_d.x_eq[0] + 0.8, motor_d.x_eq[1] - 4.0],
            [motor_d.x_eq[0], motor_d.x_eq[1]],
            [motor_d.u_eq[0]],
        ),
        (
            [motor_d.x_eq[0] + 0.5, motor_d.x_eq[1] - 2.0],
            [i_ref2, omega_ref2],
            [v_ref2],
        ),
    ] {
        let rep = mpc_m.compute(&x_now, &x_ref, &u_ref).unwrap();
        let dx = vec![x_now[0] - x_ref[0], x_now[1] - x_ref[1]];
        let u_lqr = u_ref[0] - dare_m.k.mul_vec(&dx).unwrap()[0];
        assert_eq!(rep.qp_iterations, 0);
        assert!(
            (rep.control[0] - u_lqr).abs() < 1e-10,
            "motor MPC {} vs LQR {} (diff {})",
            rep.control[0],
            u_lqr,
            (rep.control[0] - u_lqr).abs()
        );
    }
}

#[test]
fn constrained_mpc_enforces_limits_certifies_error_bound_and_reports_infeasibility() {
    let dt = 0.1;
    let di_model = LinearModel {
        a: DenseMat::from_row_major(2, 2, vec![1.0, dt, 0.0, 1.0]).unwrap(),
        b: DenseMat::from_row_major(2, 1, vec![0.5 * dt * dt, dt]).unwrap(),
        c: DenseMat::from_row_major(1, 2, vec![1.0, 0.0]).unwrap(),
        d: DenseMat::zeros(1, 1),
        x_eq: vec![0.0, 0.0],
        u_eq: vec![0.0],
        y_eq: vec![0.0],
        dt_s: Some(dt),
        equilibrium_residual: 0.0,
    };

    // 1. Tightly constrained horizon-10 MPC with both input & velocity bounds.
    let make_mpc = |max_iters: usize| {
        MpcController::new(
            di_model.clone(),
            MpcConfig {
                horizon: 10,
                q: DenseMat::diag(&[25.0, 2.0]).unwrap(),
                r: DenseMat::diag(&[0.05]).unwrap(),
                terminal_p: None,
                input_bounds: vec![(-1.5, 1.5)],
                state_constraints: vec![StateConstraint {
                    name: "velocity_rad_s",
                    weights: vec![0.0, 1.0],
                    lower: -0.6,
                    upper: 0.6,
                }],
                max_qp_iterations: max_iters,
                qp_tolerance: 1e-7,
            },
        )
        .unwrap()
    };

    let mpc_exact = make_mpc(800);
    let rep_exact = mpc_exact.compute(&[0.0, 0.0], &[2.0, 0.0], &[0.0]).unwrap();
    assert!(
        rep_exact.converged && !rep_exact.infeasible,
        "expected convergence: {rep_exact:?}"
    );
    assert!(rep_exact.qp_iterations > 0);
    assert!(rep_exact.active_constraints > 0);
    assert!(
        rep_exact.primal_violation < 1e-6,
        "primal_violation = {}",
        rep_exact.primal_violation
    );
    assert!(
        rep_exact.optimizer_error_bound < 1e-3,
        "optimizer_error_bound = {}",
        rep_exact.optimizer_error_bound
    );
    assert!(
        rep_exact.control[0] <= 1.5 + 1e-6 && rep_exact.control[0] >= -1.5 - 1e-6,
        "u0 = {}",
        rep_exact.control[0]
    );

    // 2. Deliberately small iteration budget: must terminate within budget and report
    //    a mathematically valid upper bound on the actual distance ||U_budget - U_exact||_2.
    let mpc_budgeted = make_mpc(3);
    let rep_budget = mpc_budgeted
        .compute(&[0.0, 0.0], &[2.0, 0.0], &[0.0])
        .unwrap();
    assert!(rep_budget.qp_iterations <= 3);
    assert!(!rep_budget.converged);
    assert!(rep_budget.optimizer_error_bound.is_finite());
    let actual_dist: f64 = rep_budget
        .horizon_controls
        .iter()
        .zip(&rep_exact.horizon_controls)
        .map(|(a, b)| (a[0] - b[0]) * (a[0] - b[0]))
        .sum::<f64>()
        .sqrt();
    assert!(
        actual_dist <= rep_budget.optimizer_error_bound + 1e-9,
        "certified error bound {} must upper-bound true optimizer error {actual_dist}",
        rep_budget.optimizer_error_bound
    );

    // 3. Provably infeasible state constraint from x0 = [0, 0] with |u| <= 1:
    //    x_1[1] = 0 + 0.1*u <= 0.1, so requiring velocity in [5.0, 6.0] is impossible.
    let mpc_infeas = MpcController::new(
        di_model,
        MpcConfig {
            horizon: 4,
            q: DenseMat::diag(&[10.0, 1.0]).unwrap(),
            r: DenseMat::diag(&[0.1]).unwrap(),
            terminal_p: None,
            input_bounds: vec![(-1.0, 1.0)],
            state_constraints: vec![StateConstraint {
                name: "impossible_velocity",
                weights: vec![0.0, 1.0],
                lower: 5.0,
                upper: 6.0,
            }],
            max_qp_iterations: 200,
            qp_tolerance: 1e-6,
        },
    )
    .unwrap();
    let rep_infeas = mpc_infeas.compute(&[0.0, 0.0], &[1.0, 0.0], &[0.0]).unwrap();
    assert!(
        rep_infeas.infeasible,
        "contradictory constraints must be flagged infeasible: {rep_infeas:?}"
    );
    assert!(rep_infeas.primal_violation > 1.0);
    let (name, viol) = rep_infeas.state_constraint_violations[0];
    assert_eq!(name, "impossible_velocity");
    assert!(viol > 1.0, "expected named violation > 1.0, got {viol}");
}

#[test]
fn published_hinf_mixed_sensitivity_benchmark_certifies_riccatis_norm_and_margins() {
    // Published SISO mixed-sensitivity design example (Skogestad & Postlethwaite,
    // second-order lag plant G(s) = 1 / ((0.1 s + 1)(0.02 s + 1))).
    let tau1 = 0.1;
    let tau2 = 0.02;
    let plant = LinearModel {
        a: DenseMat::from_row_major(
            2,
            2,
            vec![
                0.0,
                1.0,
                -1.0 / (tau1 * tau2),
                -(tau1 + tau2) / (tau1 * tau2),
            ],
        )
        .unwrap(),
        b: DenseMat::from_row_major(2, 1, vec![0.0, 1.0 / (tau1 * tau2)]).unwrap(),
        c: DenseMat::from_row_major(1, 2, vec![1.0, 0.0]).unwrap(),
        d: DenseMat::zeros(1, 1),
        x_eq: vec![0.0, 0.0],
        u_eq: vec![0.0],
        y_eq: vec![0.0],
        dt_s: None,
        equilibrium_residual: 0.0,
    };

    let weights = MixedSensitivityWeights {
        bandwidth_rad_s: 8.0,
        steady_state_error_floor: 0.02,
        control_weight: 0.05,
        low_freq_uncertainty: 0.15,
        high_freq_uncertainty: 1.5,
        uncertainty_crossover_rad_s: 40.0,
        sensor_noise_weight: 0.05,
    };
    let gp = weights.build_generalized_plant(&plant).unwrap();
    let rep = synthesize_hinf(&gp, HinfConfig::default()).unwrap();

    assert!(
        rep.x_riccati_residual < 1e-8,
        "X_inf residual {}",
        rep.x_riccati_residual
    );
    assert!(
        rep.y_riccati_residual < 1e-8,
        "Y_inf residual {}",
        rep.y_riccati_residual
    );
    assert!(
        rep.coupling_ratio < 1.0,
        "coupling ratio {}",
        rep.coupling_ratio
    );
    assert!(
        rep.max_closed_loop_real_eig < -1e-3,
        "max_cl_re = {}",
        rep.max_closed_loop_real_eig
    );
    assert!(
        rep.achieved_hinf_norm < rep.gamma_bound,
        "achieved {} >= gamma {}",
        rep.achieved_hinf_norm,
        rep.gamma_bound
    );
    assert!(rep.achieved_hinf_norm > 0.05);
    assert!((rep.guaranteed_model_error_bound - 1.0 / rep.gamma_bound).abs() < 1e-12);
    assert!(rep.model_error_summary.contains("Small Gain"));

    // Independently compute classical open-loop gain and phase margins.
    let margins = compute_siso_loop_margins(&plant, &rep.controller, 600).unwrap();
    assert!(
        margins.gain_margin_db > 6.0,
        "expected GM > 6 dB, got {:?}",
        margins
    );
    assert!(
        margins.phase_margin_deg > 35.0,
        "expected PM > 35 deg, got {:?}",
        margins
    );
    assert!(margins.gain_crossover_rad_s.is_some());
}

#[test]
fn hinf_controller_stabilizes_all_32_corners_and_1000_random_perturbed_motors() {
    let nom = MotorPlantParams::NOMINAL;
    let nom_plant = nom.linear_model();

    let weights = MixedSensitivityWeights {
        bandwidth_rad_s: 12.0,
        steady_state_error_floor: 0.01,
        control_weight: 0.04,
        low_freq_uncertainty: 0.25,
        high_freq_uncertainty: 1.8,
        uncertainty_crossover_rad_s: 60.0,
        sensor_noise_weight: 0.03,
    };
    let gp = weights.build_generalized_plant(&nom_plant).unwrap();
    let rep = synthesize_hinf(&gp, HinfConfig::default()).unwrap();
    assert!(rep.achieved_hinf_norm < rep.gamma_bound);
    let margins = compute_siso_loop_margins(&nom_plant, &rep.controller, 600).unwrap();
    assert!(
        margins.gain_margin_db > 6.0 && margins.phase_margin_deg > 35.0,
        "margins = {margins:?}"
    );

    // Declared 5-parameter physical uncertainty box:
    //   R in [0.80, 1.25] * R_nom (cold-to-hot copper resistance)
    //   L in [0.80, 1.20] * L_nom
    //   J in [0.80, 1.25] * J_nom
    //   K in [0.85, 1.15] * K_nom
    //   b in [0.75, 1.25] * b_nom
    let ranges = [
        (0.80, 1.25),
        (0.80, 1.20),
        (0.80, 1.25),
        (0.85, 1.15),
        (0.75, 1.25),
    ];

    let build_perturbed = |s: [f64; 5]| -> LinearModel {
        MotorPlantParams {
            r_ohm: nom.r_ohm * s[0],
            l_h: nom.l_h * s[1],
            j_kg_m2: nom.j_kg_m2 * s[2],
            k_nm_per_a: nom.k_nm_per_a * s[3],
            b_nm_s_per_rad: nom.b_nm_s_per_rad * s[4],
            load_torque_nm: nom.load_torque_nm,
        }
        .linear_model()
    };

    // 1. Check ALL 2^5 = 32 extreme corners.
    let mut worst_corner_re = f64::NEG_INFINITY;
    for mask in 0u32..32 {
        let mut s = [1.0; 5];
        for (bit, &(lo, hi)) in ranges.iter().enumerate() {
            s[bit] = if ((mask >> bit) & 1) == 0 { lo } else { hi };
        }
        let max_re = closed_loop_max_real_eigenvalue(&build_perturbed(s), &rep.controller).unwrap();
        assert!(
            max_re < -1e-2,
            "unstable corner mask={mask:#07b} scales={s:?}: max_re={max_re}"
        );
        worst_corner_re = worst_corner_re.max(max_re);
    }

    // 2. Check ALL 1,000 deterministic random plants inside the box.
    let mut rng = SplitMix64::new(0x2026_1223_0029_0047);
    let mut worst_random_re = f64::NEG_INFINITY;
    for idx in 0..1000usize {
        let mut s = [1.0; 5];
        for (k, &(lo, hi)) in ranges.iter().enumerate() {
            let u = 0.5 * (rng.uniform_signed() + 1.0); // [0, 1]
            s[k] = lo + u * (hi - lo);
        }
        let max_re = closed_loop_max_real_eigenvalue(&build_perturbed(s), &rep.controller).unwrap();
        assert!(
            max_re < -1e-2,
            "unstable random plant #{idx} scales={s:?}: max_re={max_re}"
        );
        worst_random_re = worst_random_re.max(max_re);
    }

    eprintln!(
        "[Hinf 1032-plant robustness] gamma={:.4}, ||T_zw||_inf={:.4}, GM={:.2} dB, PM={:.1} deg, \
         worst_32_corners_Re={:.4}, worst_1000_random_Re={:.4}",
        rep.gamma_bound,
        rep.achieved_hinf_norm,
        margins.gain_margin_db,
        margins.phase_margin_deg,
        worst_corner_re,
        worst_random_re
    );
}

#[test]
fn nonlinear_dc_motor_speed_step_pi_vs_mpc_vs_hinf_side_by_side() {
    let nom = MotorPlantParams::NOMINAL;
    let dt = 0.002;
    let steps = 450usize; // 0.9 s
    let omega_start = 10.0;
    let omega_target = 30.0;
    let current_limit_a = 4.0;
    let voltage_limit_v = 24.0;

    // 1. Baseline sampled fixed-point PI controller (no explicit current constraint).
    let mut pi_drive = NonlinearDcDrive::new(nom, omega_start);
    let mut pi = FixedPointPiQ16::new(0.8, 12.0, dt, 0.05, -voltage_limit_v, voltage_limit_v)
        .unwrap();
    let mut pi_peak_current = 0.0_f64;
    for _ in 0..steps {
        let err = omega_target - pi_drive.omega_rad_s;
        let (v_cmd, _) = pi.step(err).unwrap();
        pi_drive.step(v_cmd, dt, 0.0);
        pi_peak_current = pi_peak_current.max(pi_drive.current_a.abs());
    }
    assert!(
        pi_peak_current > current_limit_a + 1.0,
        "baseline PI should exceed {current_limit_a} A without current constraint (got {pi_peak_current:.3} A)"
    );

    // 2. Constrained MPC with hard winding-current limit (includes small 0.15 A
    //    nonlinear margin for LuGre + cogging + thermal resistance drift so the
    //    true nonlinear winding current stays strictly <= current_limit_a).
    let lin_c = nom.linear_model();
    let lin_d = lin_c.discretize_zoh(dt).unwrap();
    let mpc = MpcController::new(
        lin_d.clone(),
        MpcConfig {
            horizon: 15,
            q: DenseMat::diag(&[0.2, 40.0]).unwrap(),
            r: DenseMat::diag(&[0.02]).unwrap(),
            terminal_p: None,
            input_bounds: vec![(-voltage_limit_v, voltage_limit_v)],
            state_constraints: vec![StateConstraint {
                name: "winding_current_a",
                weights: vec![1.0, 0.0],
                lower: -(current_limit_a - 0.15),
                upper: current_limit_a - 0.15,
            }],
            max_qp_iterations: 400,
            qp_tolerance: 1e-6,
        },
    )
    .unwrap();

    let mut mpc_drive = NonlinearDcDrive::new(nom, omega_start);
    let mut mpc_peak_current = 0.0_f64;
    let mut mpc_max_qp_iters = 0usize;
    let mut mpc_max_err_bound = 0.0_f64;
    let mut mpc_active_steps = 0usize;
    // Steady-state equilibrium estimate for target speed (including Coulomb drag)
    let i_ref = (nom.b_nm_s_per_rad * omega_target + nom.load_torque_nm + 0.015) / nom.k_nm_per_a;
    let v_ref = nom.r_ohm * i_ref + nom.k_nm_per_a * omega_target;
    let mut int_dist = 0.0_f64; // slow integral trim for thermal R(T) & LuGre offset
    for _ in 0..steps {
        int_dist += 0.8 * dt * (omega_target - mpc_drive.omega_rad_s);
        let x_ref = [i_ref + int_dist, omega_target];
        let u_ref = [v_ref + nom.r_ohm * int_dist];
        let rep = mpc
            .compute(&[mpc_drive.current_a, mpc_drive.omega_rad_s], &x_ref, &u_ref)
            .unwrap();
        assert!(!rep.infeasible, "MPC became infeasible: {rep:?}");
        mpc_max_qp_iters = mpc_max_qp_iters.max(rep.qp_iterations);
        mpc_max_err_bound = mpc_max_err_bound.max(rep.optimizer_error_bound);
        if rep.active_constraints > 0 {
            mpc_active_steps += 1;
        }
        mpc_drive.step(rep.control[0], dt, 0.0);
        mpc_peak_current = mpc_peak_current.max(mpc_drive.current_a.abs());
    }
    assert!(
        mpc_active_steps > 5,
        "MPC current constraint should actively engage during step"
    );
    assert!(
        mpc_peak_current <= current_limit_a,
        "MPC violated current limit in nonlinear DC motor: peak {mpc_peak_current:.4} A > {current_limit_a} A"
    );
    assert!(
        (mpc_drive.omega_rad_s - omega_target).abs() < 0.8,
        "MPC final speed {} too far from {omega_target}",
        mpc_drive.omega_rad_s
    );

    // 3. Two-Riccati H-infinity robust controller discretized via Tustin,
    //    tested on BOTH nominal AND worst-case perturbed nonlinear motor (+25% R, +25% J, -15% K).
    let weights = MixedSensitivityWeights {
        bandwidth_rad_s: 12.0,
        steady_state_error_floor: 0.01,
        control_weight: 0.04,
        low_freq_uncertainty: 0.25,
        high_freq_uncertainty: 1.8,
        uncertainty_crossover_rad_s: 60.0,
        sensor_noise_weight: 0.03,
    };
    let gp = weights.build_generalized_plant(&lin_c).unwrap();
    let hinf_rep = synthesize_hinf(&gp, HinfConfig::default()).unwrap();
    let hinf_margins = compute_siso_loop_margins(&lin_c, &hinf_rep.controller, 600).unwrap();

    let worst_params = MotorPlantParams {
        r_ohm: nom.r_ohm * 1.25,
        l_h: nom.l_h * 1.20,
        j_kg_m2: nom.j_kg_m2 * 1.25,
        k_nm_per_a: nom.k_nm_per_a * 0.85,
        b_nm_s_per_rad: nom.b_nm_s_per_rad * 0.75,
        load_torque_nm: nom.load_torque_nm,
    };
    let mut hinf_nom_final = 0.0;
    let mut hinf_worst_final = 0.0;
    for (tag, plant_p) in [("nominal", nom), ("worst_corner", worst_params)] {
        let mut drive = NonlinearDcDrive::new(plant_p, omega_start);
        let mut k_disc = hinf_rep.controller.to_discrete_tustin(dt).unwrap();
        let v_eq_nom = lin_c.u_eq[0];
        for _ in 0..steps {
            let err = omega_target - drive.omega_rad_s;
            let du = k_disc.step(&[err]).unwrap()[0];
            let v_cmd = (v_eq_nom + du).clamp(-voltage_limit_v, voltage_limit_v);
            drive.step(v_cmd, dt, 0.0);
        }
        assert!(
            (drive.omega_rad_s - omega_target).abs() < 1.5,
            "Hinf ({tag}) final speed {} too far from {omega_target}",
            drive.omega_rad_s
        );
        if tag == "nominal" {
            hinf_nom_final = drive.omega_rad_s;
        } else {
            hinf_worst_final = drive.omega_rad_s;
        }
    }

    eprintln!(
        "\n=== Side-by-side Nonlinear 5-State DC Motor Report (target={omega_target} rad/s, i_limit={current_limit_a} A) ===\n\
         | Controller | Peak I (A) | Final w (rad/s) | Extra Certificate |\n\
         | PI (Q16)   | {:10.3} | {:15.3} | unconstrained fixed-point PI |\n\
         | MPC (QP)   | {:10.3} | {:15.3} | active_steps={}, max_qp_iters={}, max_err_bound={:.2e} |\n\
         | H-inf      |        n/a | {:7.3} / {:5.3} | gamma={:.3}, ||T||={:.3}, GM={:.1}dB, PM={:.1}deg (nom/worst) |",
        pi_peak_current,
        pi_drive.omega_rad_s,
        mpc_peak_current,
        mpc_drive.omega_rad_s,
        mpc_active_steps,
        mpc_max_qp_iters,
        mpc_max_err_bound,
        hinf_nom_final,
        hinf_worst_final,
        hinf_rep.gamma_bound,
        hinf_rep.achieved_hinf_norm,
        hinf_margins.gain_margin_db,
        hinf_margins.phase_margin_deg,
    );
}

/// Full 9-state nonlinear battery-fed averaged-inverter PMSM drive fixture
/// (identical physics to `tests/synchronous_battery_drive.rs` / bead `.29.44`).
struct BatterySynchronousFixture {
    plant: PreparedBatterySynchronousInverter,
    current_ctrl: SynchronousCurrentController,
    inner: CurrentControllerState,
    state: [f64; 9],
    current_limit_a: f64,
    dt_s: f64,
}

impl BatterySynchronousFixture {
    const TS: f64 = 2e-4;
    const CURRENT_LIMIT: f64 = 8.0;

    fn new() -> (Self, SynchronousMotorParameters, ShaftPowerLimits) {
        let motor_p = SynchronousMotorParameters {
            d_inductance_h: 0.01,
            q_inductance_h: 0.014,
            winding_resistance_ohm: 0.2,
            pm_flux_linkage_wb: 0.08,
            pole_pairs: 3,
            rotor_inertia_kg_m2: 0.025,
            stator_inertia_kg_m2: 0.07,
            bearing_drag_nm_s_per_rad: 0.002,
        };
        let motor = SynchronousMotor::new(motor_p).unwrap();
        let shafts = motor.state([0.0; 2], 0.1, [0.0; 2]).unwrap();
        let curve = BatteryOcvCurve::new(20.0, &[(0.0, 20.0), (0.5, 24.0), (1.0, 26.0)]).unwrap();
        let inv_p = InverterParameters {
            dc_capacitance_f: 0.15,
            high_on_resistance_ohm: [0.01, 0.012, 0.014],
            low_on_resistance_ohm: [0.014, 0.01, 0.012],
        };
        let bat_p = BatteryParameters {
            series_resistance_ohm: 0.05,
            polarization_resistance_ohm: 0.08,
            polarization_capacitance_f: 5.0,
            bus_capacitance_f: 0.1,
        };
        let drive = AveragedSynchronousInverter::new(motor, inv_p)
            .unwrap()
            .with_battery_source(BatterySource::new(curve, bat_p).unwrap(), 0.03)
            .unwrap();
        let state = drive.state(0.75, 0.0, 25.0, 25.0, &shafts).unwrap();
        let controls = BatteryInverterControls {
            solve: SolveBudget {
                relative: 2e-11,
                absolute: 2e-12,
                max_iterations: 40,
            },
            backtracking_halvings: 8,
            absolute_energy_tolerance_j: 2e-9,
            relative_energy_tolerance: 2e-10,
        };
        let current_ctrl = SynchronousCurrentController::new(CurrentControllerParameters {
            sample_period_s: Self::TS,
            pole_pairs: motor_p.pole_pairs,
            proportional_gain_ohm: [2.0; 2],
            integral_gain_ohm_per_s: [200.0; 2],
            anti_windup_time_s: [0.002; 2],
            winding_resistance_ohm: motor_p.winding_resistance_ohm,
            current_limit_a: Self::CURRENT_LIMIT,
        })
        .unwrap();
        let limits = ShaftPowerLimits {
            positive_torque_limit_nm: 3.0,
            negative_torque_limit_nm: 3.0,
            motoring_power_w: 40.0,
            regeneration_power_w: 15.0,
        };
        (
            Self {
                plant: drive.prepare_controlled(controls, || false).unwrap(),
                current_ctrl,
                inner: CurrentControllerState::default(),
                state,
                current_limit_a: Self::CURRENT_LIMIT,
                dt_s: Self::TS,
            },
            motor_p,
            limits,
        )
    }

    fn speed_and_current(&self) -> ([f64; 2], f64, f64) {
        let pt = self.plant.machine_operating_point(&self.state).unwrap();
        let i_mag = (pt.current_alpha_beta_a[0] * pt.current_alpha_beta_a[0]
            + pt.current_alpha_beta_a[1] * pt.current_alpha_beta_a[1])
            .sqrt();
        let rel = pt.shaft_speed_rad_s[0] - pt.shaft_speed_rad_s[1];
        (pt.shaft_speed_rad_s, rel, i_mag)
    }

    /// Execute one inner current-controlled step of the 9-state nonlinear drive
    /// given an outer torque demand `torque_nm`, returning `(rel_speed_rad_s, |i_dq|_a)`.
    fn step_with_torque_demand(&mut self, torque_nm: f64, torques: [f64; 2]) -> (f64, f64) {
        let pt = self.plant.machine_operating_point(&self.state).unwrap();
        let measured = SynchronousMeasurement {
            current_alpha_beta_a: pt.current_alpha_beta_a,
            flux_alpha_beta_wb: [self.state[4], self.state[5]],
            relative_mechanical_angle_rad: self.state[6],
            shaft_speed_rad_s: pt.shaft_speed_rad_s,
            dc_bus_voltage_v: self.state[3] / 0.15,
        };
        let alloc = self
            .plant
            .current_reference_for_torque_controlled(torque_nm, 0.0, self.current_limit_a, || false)
            .unwrap();
        let inner = self
            .current_ctrl
            .propose_controlled(&self.inner, &measured, alloc.current_dq_a, || false)
            .unwrap();
        let mut next = [0.0; 9];
        self.plant
            .step_controlled(
                &self.state,
                inner.duty_high_fraction,
                torques,
                self.dt_s,
                &mut next,
                || false,
            )
            .unwrap();
        self.inner = inner.next_state;
        self.state = next;
        let (_, rel, i_mag) = self.speed_and_current();
        (rel, i_mag)
    }
}

#[test]
fn end_to_end_battery_synchronous_drive_pi_vs_mpc_vs_hinf_side_by_side() {
    let (mut pi_fix, motor_p, limits) = BatterySynchronousFixture::new();
    let (mut mpc_fix, _, _) = BatterySynchronousFixture::new();
    let (mut hinf_fix, _, _) = BatterySynchronousFixture::new();

    let dt_outer = 0.002; // 500 Hz outer speed loop (10 inner 5 kHz steps per outer sample)
    let inner_per_outer = 10usize;
    let outer_steps = 300usize; // 0.6 s total (3,000 nonlinear 9-state drive steps per controller!)
    let target_speed = 15.0;
    let max_phase_current_limit = 5.0; // stricter current limit enforced by MPC torque bound
    // Power-invariant PMSM electromagnetic torque constant in fs-phs: tau = p * lambda_pm * i_q.
    // Leave 1.1 A dynamic headroom below the 5.0 A hard envelope for the inner 5 kHz current PI transient.
    let k_t_pmsm = (motor_p.pole_pairs as f64) * motor_p.pm_flux_linkage_wb;
    let tau_limit_for_current = k_t_pmsm * (max_phase_current_limit - 1.1);
    // Reduced relative inertia J_eff = (J_r * J_s) / (J_r + J_s)
    let j_eff = (motor_p.rotor_inertia_kg_m2 * motor_p.stator_inertia_kg_m2)
        / (motor_p.rotor_inertia_kg_m2 + motor_p.stator_inertia_kg_m2);
    let b_eff = motor_p.bearing_drag_nm_s_per_rad;
    let tau_inner = 0.003; // inner current-loop lag ~3 ms

    // Linearize the outer drive dynamics [tau_em, omega_rel] at operating speed 10 rad/s.
    let outer_lin_c = linearize_continuous(
        |x, u| {
            let tau_em = x[0];
            let omega = x[1];
            let tau_cmd = u[0];
            Ok(vec![
                (tau_cmd - tau_em) / tau_inner,
                (tau_em - b_eff * omega) / j_eff,
            ])
        },
        |x, _u| Ok(vec![x[1]]),
        &[b_eff * 10.0, 10.0],
        &[b_eff * 10.0],
        1e-6,
    )
    .unwrap();
    let outer_lin_d = outer_lin_c.discretize_zoh(dt_outer).unwrap();

    // 1. Baseline PI speed controller from fs-control::speed.
    let speed_pi = SpeedController::new(SpeedControllerParameters {
        sample_period_s: BatterySynchronousFixture::TS,
        proportional_gain_nm_s_per_rad: 0.4,
        integral_gain_nm_per_rad: 4.0,
        anti_windup_time_s: 0.05,
    })
    .unwrap();
    let mut pi_outer = SpeedControllerState::default();
    let mut pi_peak_i = 0.0_f64;
    let mut pi_final_w = 0.0_f64;
    for _ in 0..(outer_steps * inner_per_outer) {
        let (shafts, _, _) = pi_fix.speed_and_current();
        let demand = speed_pi
            .demand_controlled(
                &pi_outer,
                shafts,
                SpeedCommand {
                    relative_speed_rad_s: target_speed,
                    feedforward_torque_nm: 0.0,
                },
                limits,
                || false,
            )
            .unwrap();
        let alloc = pi_fix
            .plant
            .current_reference_for_torque_controlled(
                demand.requested_torque_nm,
                0.0,
                BatterySynchronousFixture::CURRENT_LIMIT,
                || false,
            )
            .unwrap();
        pi_outer = demand
            .finish_controlled(alloc.achievable_torque_nm, || false)
            .unwrap()
            .next_state;
        let (w_next, i_mag) = pi_fix.step_with_torque_demand(demand.requested_torque_nm, [0.0; 2]);
        pi_peak_i = pi_peak_i.max(i_mag);
        pi_final_w = w_next;
    }

    // 2. Constrained MPC speed controller enforcing current <= max_phase_current_limit.
    let mpc = MpcController::new(
        outer_lin_d,
        MpcConfig {
            horizon: 15,
            q: DenseMat::diag(&[0.05, 8.0]).unwrap(),
            r: DenseMat::diag(&[0.2]).unwrap(),
            terminal_p: None,
            input_bounds: vec![(-tau_limit_for_current, tau_limit_for_current)],
            state_constraints: vec![StateConstraint {
                name: "electromagnetic_torque_nm",
                weights: vec![1.0, 0.0],
                lower: -tau_limit_for_current,
                upper: tau_limit_for_current,
            }],
            max_qp_iterations: 300,
            qp_tolerance: 1e-6,
        },
    )
    .unwrap();
    let mut mpc_peak_i = 0.0_f64;
    let mut mpc_final_w = 0.0_f64;
    let mut mpc_tau_est = 0.0_f64;
    let mut mpc_max_iters = 0usize;
    let mut mpc_max_bound = 0.0_f64;
    for _ in 0..outer_steps {
        let (_, w, _) = mpc_fix.speed_and_current();
        let tau_ref = b_eff * target_speed;
        let rep = mpc
            .compute(&[mpc_tau_est, w], &[tau_ref, target_speed], &[tau_ref])
            .unwrap();
        assert!(!rep.infeasible);
        mpc_max_iters = mpc_max_iters.max(rep.qp_iterations);
        mpc_max_bound = mpc_max_bound.max(rep.optimizer_error_bound);
        let tau_cmd = rep.control[0];
        mpc_tau_est += (dt_outer / tau_inner).min(1.0) * (tau_cmd - mpc_tau_est);
        for _ in 0..inner_per_outer {
            let (w_next, i_mag) = mpc_fix.step_with_torque_demand(tau_cmd, [0.0; 2]);
            mpc_peak_i = mpc_peak_i.max(i_mag);
            mpc_final_w = w_next;
        }
    }

    // 3. Robust H-infinity outer speed controller discretized via Tustin.
    let gp = MixedSensitivityWeights {
        bandwidth_rad_s: 12.0,
        steady_state_error_floor: 0.015,
        control_weight: 0.25,
        low_freq_uncertainty: 0.20,
        high_freq_uncertainty: 1.5,
        uncertainty_crossover_rad_s: 80.0,
        sensor_noise_weight: 0.02,
    }
    .build_generalized_plant(&outer_lin_c)
    .unwrap();
    let hinf_rep = synthesize_hinf(&gp, HinfConfig::default()).unwrap();
    let hinf_margins = compute_siso_loop_margins(&outer_lin_c, &hinf_rep.controller, 600).unwrap();
    let mut hinf_disc = hinf_rep.controller.to_discrete_tustin(dt_outer).unwrap();
    let mut hinf_peak_i = 0.0_f64;
    let mut hinf_final_w = 0.0_f64;
    for _ in 0..outer_steps {
        let (_, w, _) = hinf_fix.speed_and_current();
        let tau_cmd = hinf_disc.step(&[target_speed - w]).unwrap()[0]
            .clamp(-limits.negative_torque_limit_nm, limits.positive_torque_limit_nm);
        for _ in 0..inner_per_outer {
            let (w_next, i_mag) = hinf_fix.step_with_torque_demand(tau_cmd, [0.0; 2]);
            hinf_peak_i = hinf_peak_i.max(i_mag);
            hinf_final_w = w_next;
        }
    }

    assert!(
        (pi_final_w - target_speed).abs() < 0.8,
        "PI final speed {pi_final_w}"
    );
    assert!(
        (mpc_final_w - target_speed).abs() < 0.8,
        "MPC final speed {mpc_final_w}"
    );
    assert!(
        (hinf_final_w - target_speed).abs() < 0.8,
        "H-inf final speed {hinf_final_w}"
    );
    assert!(
        mpc_peak_i <= max_phase_current_limit,
        "MPC exceeded battery-synchronous drive current limit: {mpc_peak_i:.3} A > {max_phase_current_limit} A"
    );
    assert!(
        pi_peak_i > mpc_peak_i,
        "baseline PI peak current ({pi_peak_i:.3} A) should exceed tightly constrained MPC ({mpc_peak_i:.3} A)"
    );
    assert!(hinf_rep.achieved_hinf_norm < hinf_rep.gamma_bound);
    assert!(hinf_margins.gain_margin_db > 6.0 && hinf_margins.phase_margin_deg > 35.0);

    eprintln!(
        "\n=== Side-by-side Nonlinear 9-State Battery-Synchronous PMSM Drive (target={target_speed} rad/s, MPC limit={max_phase_current_limit} A) ===\n\
         | Controller | Peak |i| (A) | Final w (rad/s) | Certificate |\n\
         | PI (drive) | {:12.3} | {:15.3} | baseline SpeedController |\n\
         | MPC (QP)   | {:12.3} | {:15.3} | max_qp_iters={}, max_err_bound={:.2e} |\n\
         | H-inf      | {:12.3} | {:15.3} | gamma={:.3}, ||T||={:.3}, GM={:.1}dB, PM={:.1}deg |",
        pi_peak_i,
        pi_final_w,
        mpc_peak_i,
        mpc_final_w,
        mpc_max_iters,
        mpc_max_bound,
        hinf_peak_i,
        hinf_final_w,
        hinf_rep.gamma_bound,
        hinf_rep.achieved_hinf_norm,
        hinf_margins.gain_margin_db,
        hinf_margins.phase_margin_deg,
    );
}
