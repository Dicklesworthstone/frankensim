//! Twin-experiment conformance, scale (>256 DOF), cross-method agreement,
//! gradient-gate refusal, checkpoint pause/resume, and cancellation tests for
//! EnSRF diagnostics + Weak-Constraint Nonlinear 4D-Var (`f85xj.12.5`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_assimilate::nonlinear::ensemble::diagnostics::{
    SpreadConsistencyVerdict, apply_receipted_inflation, evaluate_spread_skill,
    gaspari_cohn_localization_3d, gaspari_cohn_weight,
};
use fs_assimilate::nonlinear::ensemble::{Ensemble, EnsembleControl, EnsembleObservation};
use fs_assimilate::nonlinear::variational::{
    TransientDynamics, VariationalChunkOutcome, VariationalConfig, VariationalError,
    VariationalObsOperator, VariationalObservation, WeakConstraint4dVarSpec,
    compare_enkf_and_4dvar, run_weak_constraint_4dvar_chunk, solve_weak_constraint_4dvar,
};
use fs_evidence::ColorRank;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

fn with_cx<R>(cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    if cancelled {
        gate.request();
    }
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 125,
                kernel_id: 4,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Nonlinear 1-D transient thermal board model:
///   T_i^{k+1} = T_i^k + dt * [ alpha * (T_{i-1} - 2 T_i + T_{i+1}) / dx^2
///                              - h_conv * (T_i - T_amb)
///                              - k_rad * ((T_i / T_ref)^4 - 1)
///                              + q_src[i] ]
/// with exact analytical reverse-mode VJP `(dM/dT)^T adj_next`.
struct NonlinearThermalBoard {
    n: usize,
    dt: f64,
    alpha: f64,
    dx: f64,
    h_conv: f64,
    k_rad: f64,
    t_amb: f64,
    q_src: Vec<f64>,
    corrupt_vjp_scale: f64,
}

impl NonlinearThermalBoard {
    fn new(n: usize) -> Self {
        let mut q_src = vec![0.0; n];
        // Localized steady heater near board center.
        q_src[n / 2] = 12.0;
        if n > 4 {
            q_src[n / 4] = 6.0;
        }
        Self {
            n,
            dt: 0.05,
            alpha: 0.08,
            dx: 0.1,
            h_conv: 0.25,
            k_rad: 0.15,
            t_amb: 300.0,
            q_src,
            corrupt_vjp_scale: 1.0,
        }
    }

    fn step_explicit(&self, state: &[f64], next: &mut [f64]) {
        let c_diff = self.dt * self.alpha / (self.dx * self.dx);
        let inv_ref = 1.0 / self.t_amb;
        for i in 0..self.n {
            let left = if i == 0 { self.t_amb } else { state[i - 1] };
            let right = if i + 1 == self.n {
                self.t_amb
            } else {
                state[i + 1]
            };
            let t = state[i];
            let tr = t * inv_ref;
            let rad = self.k_rad * (tr * tr * tr * tr - 1.0);
            let conv = self.h_conv * (t - self.t_amb);
            next[i] = t + c_diff * (left - 2.0 * t + right) + self.dt * (self.q_src[i] - conv - rad);
        }
    }
}

impl TransientDynamics for NonlinearThermalBoard {
    fn step_forward(&self, _step: usize, state: &[f64], next: &mut [f64]) -> Result<(), String> {
        if state.len() != self.n || next.len() != self.n {
            return Err("state length mismatch".into());
        }
        self.step_explicit(state, next);
        Ok(())
    }

    fn step_adjoint_vjp(
        &self,
        _step: usize,
        state: &[f64],
        adj_next: &[f64],
        adj_prev: &mut [f64],
    ) -> Result<(), String> {
        if state.len() != self.n || adj_next.len() != self.n || adj_prev.len() != self.n {
            return Err("adjoint length mismatch".into());
        }
        let c_diff = self.dt * self.alpha / (self.dx * self.dx);
        let inv_ref = 1.0 / self.t_amb;
        adj_prev.fill(0.0);
        for i in 0..self.n {
            let t = state[i];
            let tr = t * inv_ref;
            let drad_dt = self.k_rad * 4.0 * (tr * tr * tr) * inv_ref;
            let diag = 1.0 - 2.0 * c_diff - self.dt * (self.h_conv + drad_dt);
            adj_prev[i] += diag * adj_next[i] * self.corrupt_vjp_scale;
            if i > 0 {
                adj_prev[i - 1] += c_diff * adj_next[i] * self.corrupt_vjp_scale;
            }
            if i + 1 < self.n {
                adj_prev[i + 1] += c_diff * adj_next[i] * self.corrupt_vjp_scale;
            }
        }
        Ok(())
    }
}

/// Mixed sensor operator: even obs IDs are direct thermocouples `T[node]`,
/// odd obs IDs are nonlinear IR radiometers `100 * (T[node] / 300)^4`.
struct MixedThermalSensors {
    node_for_obs: Vec<(u64, usize, bool)>, // (obs_id, node_idx, is_nonlinear_ir)
    corrupt_grad_scale: f64,
}

impl MixedThermalSensors {
    fn lookup(&self, obs_id: u64) -> Result<(usize, bool), String> {
        self.node_for_obs
            .iter()
            .find(|&&(id, _, _)| id == obs_id)
            .map(|&(_, node, ir)| (node, ir))
            .ok_or_else(|| format!("unknown obs id {obs_id}"))
    }
}

impl VariationalObsOperator for MixedThermalSensors {
    fn predict(&self, obs_id: u64, _step: usize, state: &[f64]) -> Result<f64, String> {
        let (node, is_ir) = self.lookup(obs_id)?;
        let t = state[node];
        if is_ir {
            let r = t / 300.0;
            Ok(100.0 * r * r * r * r)
        } else {
            Ok(t)
        }
    }

    fn adjoint_grad(
        &self,
        obs_id: u64,
        _step: usize,
        state: &[f64],
        out_grad: &mut [f64],
    ) -> Result<(), String> {
        let (node, is_ir) = self.lookup(obs_id)?;
        out_grad.fill(0.0);
        if is_ir {
            let r = state[node] / 300.0;
            out_grad[node] = (400.0 * r * r * r / 300.0) * self.corrupt_grad_scale;
        } else {
            out_grad[node] = 1.0 * self.corrupt_grad_scale;
        }
        Ok(())
    }
}

fn deterministic_normal(seed: &mut u64) -> f64 {
    // Simple deterministic Box-Muller using std math (tests only).
    let mut next_u = || {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    };
    let u1 = next_u();
    let u2 = next_u();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[test]
fn enkf_and_weak_constraint_4dvar_agree_on_nonlinear_transient_board_twin() {
    let n = 16;
    let k_steps = 4;
    let board = NonlinearThermalBoard::new(n);

    // Build synthetic truth with a smooth hot spot + an unmodeled transient model-error pulse at step 2!
    let mut truth_x0 = vec![300.0; n];
    for (i, val) in truth_x0.iter_mut().enumerate() {
        let u = (i as f64 + 1.0) / (n as f64 + 1.0);
        *val = 300.0 + 18.0 * (std::f64::consts::PI * u).sin() + 4.0 * (2.0 * std::f64::consts::PI * u).sin();
    }
    let mut truth_traj = vec![truth_x0.clone()];
    for step in 1..=k_steps {
        let mut next = vec![0.0; n];
        board.step_explicit(&truth_traj[step - 1], &mut next);
        if step == 2 {
            // Unmodeled localized heat pulse (weak-constraint model error!).
            next[n / 2] += 2.2;
            next[n / 2 - 1] += 1.1;
            next[n / 2 + 1] += 1.1;
        }
        truth_traj.push(next);
    }

    // Prior background is biased below truth by ~4 K.
    let background: Vec<f64> = truth_x0.iter().map(|&t| t - 4.0).collect();
    let bg_std = vec![5.0; n];
    let mod_std = vec![1.5; n];

    // Sparse sensor network (4 thermocouples + 2 nonlinear IR radiometers at steps 2 & 4).
    let sensor_nodes = [2usize, 5, 8, 11, 13];
    let mut obs_list = Vec::new();
    let mut node_map = Vec::new();
    let mut obs_id = 1u64;
    let mut noise_seed = 0x1234_5678_9ABC_DEF0_u64;

    for step in [1usize, 2, 3, 4] {
        for &node in &sensor_nodes {
            let is_ir = node == 8 && step % 2 == 0;
            let sigma = if is_ir { 0.45 } else { 0.35 };
            let true_reading = if is_ir {
                let r = truth_traj[step][node] / 300.0;
                100.0 * r * r * r * r
            } else {
                truth_traj[step][node]
            };
            let reading = true_reading + 0.15 * sigma * deterministic_normal(&mut noise_seed);
            node_map.push((obs_id, node, is_ir));
            obs_list.push(VariationalObservation {
                id: obs_id,
                step,
                value: reading,
                sigma,
            });
            obs_id += 1;
        }
    }
    let sensors = MixedThermalSensors {
        node_for_obs: node_map.clone(),
        corrupt_grad_scale: 1.0,
    };

    // --- 1. Weak-Constraint Nonlinear 4D-Var via fs-ascent::LbfgsState + FD gate ---
    let spec = WeakConstraint4dVarSpec {
        state_dim: n,
        num_steps: k_steps,
        background: background.clone(),
        background_std: bg_std.clone(),
        model_error_std: mod_std.clone(),
        observations: obs_list.clone(),
    };
    let cfg = VariationalConfig {
        grad_tol: 1e-6,
        max_iters: 150,
        max_evals: 600,
        ..VariationalConfig::default()
    };
    let var_receipt = with_cx(false, |cx| {
        solve_weak_constraint_4dvar(&spec, &board, &sensors, &cfg, cx)
    })
    .expect("weak-constraint 4D-Var must pass FD gate and converge");

    assert_eq!(var_receipt.authority_color.rank(), ColorRank::Estimated);
    assert!(var_receipt.grad_check.passed);
    assert!(var_receipt.grad_check.max_rel_err < 1e-6);
    assert!(
        var_receipt.final_cost.total_cost < 0.05 * var_receipt.initial_cost.total_cost,
        "4D-Var must strongly reduce total cost ({} -> {})",
        var_receipt.initial_cost.total_cost,
        var_receipt.final_cost.total_cost
    );
    // Weak-constraint model error eta_2 must absorb part of the unmodeled step-2 pulse!
    let eta2_norm: f64 = var_receipt.model_errors[1].iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        eta2_norm > 0.3,
        "weak-constraint 4D-Var must recover nonzero step-2 model error (got {eta2_norm})"
    );

    let var_final = var_receipt.trajectory.last().unwrap();
    let var_rmse = (var_final
        .iter()
        .zip(&truth_traj[k_steps])
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    assert!(
        var_rmse < 1.2,
        "4D-Var final RMSE must drop sharply from ~4K background bias (got {var_rmse:.4} K)"
    );

    // --- 2. Serial EnSRF with Gaspari-Cohn Localization + Receipted Inflation ---
    let members = 24usize;
    let mut ens_seed = 0xCAFE_BABE_1122_3344_u64;
    let mut init_values = Vec::with_capacity(n * members);
    // Build spatially smooth + node-wise perturbations matching prior sigma_b.
    let mut raw = vec![vec![0.0; n]; members];
    for m in 0..members {
        let mode1 = deterministic_normal(&mut ens_seed);
        let mode2 = deterministic_normal(&mut ens_seed);
        for i in 0..n {
            let u = (i as f64 + 1.0) / (n as f64 + 1.0);
            raw[m][i] = 3.5 * mode1 * (std::f64::consts::PI * u).sin()
                + 1.8 * mode2 * (2.0 * std::f64::consts::PI * u).sin()
                + 1.8 * deterministic_normal(&mut ens_seed);
        }
    }
    // Center ensemble cleanly on `background`.
    for i in 0..n {
        let mean_i: f64 = raw.iter().map(|r| r[i]).sum::<f64>() / (members as f64);
        for m in 0..members {
            raw[m][i] = background[i] + (raw[m][i] - mean_i);
        }
    }
    for m in 0..members {
        init_values.extend_from_slice(&raw[m]);
    }

    let mut control = EnsembleControl::new(100_000, 1_000_000);
    let mut ens = Ensemble::new(0.0, n, &init_values, n * members).expect("valid ensemble");
    let state_coords: Vec<[f64; 3]> = (0..n).map(|i| [i as f64 * board.dx, 0.0, 0.0]).collect();

    for step in 1..=k_steps {
        let mut fc = ens.forecast(step as f64, &control, &mut || false).expect("fc");
        let rep = fc
            .advance(
                members,
                &mut |_m, _t0, _t1, s, out, _| {
                    board.step_explicit(s, out);
                    Ok(())
                },
                &mut control,
                &mut || false,
            )
            .expect("advance");
        assert_eq!(rep.completed_members, members);
        ens = fc.finish().expect("finish");

        // Receipted multiplicative inflation representing weak-constraint model error spread.
        let inf_card = apply_receipted_inflation(&mut ens, 1.18, &control, &mut || false)
            .expect("inflation");
        assert_eq!(inf_card.authority_color.rank(), ColorRank::Estimated);
        assert!(inf_card.post_rms_spread >= inf_card.pre_rms_spread);

        for obs in obs_list.iter().filter(|o| o.step == step) {
            let (node, is_ir) = sensors.lookup(obs.id).unwrap();
            let (loc_w, loc_card) =
                gaspari_cohn_localization_3d(&state_coords, state_coords[node], 0.85)
                    .expect("localization");
            assert_eq!(loc_card.authority_color.rank(), ColorRank::Estimated);
            assert!(loc_card.active_support_count > 0 && loc_card.active_support_count <= n);
            ens.assimilate_scalar(
                EnsembleObservation {
                    id: obs.id,
                    time: step as f64,
                    value: obs.value,
                    sigma: obs.sigma,
                },
                Some(&loc_w),
                &mut |_m, _t, x| {
                    if is_ir {
                        let r = x[node] / 300.0;
                        Ok(100.0 * r * r * r * r)
                    } else {
                        Ok(x[node])
                    }
                },
                &mut control,
                &mut || false,
            )
            .expect("assimilate_scalar");
        }
    }

    let spread_skill =
        evaluate_spread_skill(&ens, &truth_traj[k_steps], &control, &mut || false).expect("ss");
    assert_eq!(spread_skill.authority_color.rank(), ColorRank::Estimated);
    assert!(
        spread_skill.rmse < 1.5,
        "EnSRF RMSE should drop well below 4K background bias (got {:.4} K)",
        spread_skill.rmse
    );
    assert!(
        spread_skill.coverage_2sigma >= 0.75,
        "EnSRF 2-sigma coverage must hold (got {:.2})",
        spread_skill.coverage_2sigma
    );

    // --- 3. Cross-Method EnSRF vs Weak-Constraint 4D-Var Agreement ---
    let agreement =
        compare_enkf_and_4dvar(&ens, &var_receipt, &control, &mut || false).expect("agree");
    assert_eq!(agreement.authority_color.rank(), ColorRank::Estimated);
    assert!(
        agreement.agreement_within_2sigma >= 0.80,
        "EnSRF and 4D-Var posteriors must agree within 2-sigma on >=80% of nodes (got {:.2}, rms_diff={:.4}K, spread={:.4}K)",
        agreement.agreement_within_2sigma,
        agreement.rms_discrepancy,
        agreement.enkf_rms_spread
    );

    println!(
        "ENKF_4DVAR_TWIN_OK n={} var_rmse={:.4}K enkf_rmse={:.4}K spread={:.4}K cross_rms={:.4}K agree_2s={:.2} grad_rel={:.2e} digest={}",
        n,
        var_rmse,
        spread_skill.rmse,
        spread_skill.rms_spread,
        agreement.rms_discrepancy,
        agreement.agreement_within_2sigma,
        var_receipt.grad_check.max_rel_err,
        &var_receipt.receipt_digest_hex[..12]
    );
}

#[test]
fn beyond_dense_256_scale_governed_by_budget_not_hardcoded_cap() {
    // 320 state DOFs (> 256 dense limit!) x 2 steps = 960 control DOFs.
    let n = 320;
    let board = NonlinearThermalBoard::new(n);
    let background = vec![300.0; n];
    let obs = vec![
        VariationalObservation {
            id: 1,
            step: 1,
            value: 304.0,
            sigma: 0.5,
        },
        VariationalObservation {
            id: 2,
            step: 2,
            value: 306.0,
            sigma: 0.5,
        },
    ];
    let sensors = MixedThermalSensors {
        node_for_obs: vec![(1, 160, false), (2, 160, false)],
        corrupt_grad_scale: 1.0,
    };
    let spec = WeakConstraint4dVarSpec {
        state_dim: n,
        num_steps: 2,
        background,
        background_std: vec![4.0; n],
        model_error_std: vec![1.0; n],
        observations: obs,
    };

    // Tight resource cap below 960 MUST refuse cleanly.
    let tight_cfg = VariationalConfig {
        max_control_dim: 512,
        ..VariationalConfig::default()
    };
    assert!(matches!(
        with_cx(false, |cx| solve_weak_constraint_4dvar(
            &spec, &board, &sensors, &tight_cfg, cx
        )),
        Err(VariationalError::InvalidInput(_))
    ));

    // Raised resource cap admits 320-DOF (> 256!) solve cleanly.
    let open_cfg = VariationalConfig {
        max_control_dim: 2048,
        max_grad_probes: 8,
        grad_tol: 1e-5,
        max_iters: 60,
        max_evals: 200,
        ..VariationalConfig::default()
    };
    let receipt = with_cx(false, |cx| {
        solve_weak_constraint_4dvar(&spec, &board, &sensors, &open_cfg, cx)
    })
    .expect("320-DOF 4D-Var admitted under resource cap");
    assert_eq!(receipt.trajectory[0].len(), 320);
    assert!(receipt.grad_check.passed);
    assert!(receipt.final_cost.total_cost < receipt.initial_cost.total_cost);

    // Gaspari-Cohn localization properties: w(0) == 1, w(>= cutoff) == 0 exactly.
    assert_eq!(gaspari_cohn_weight(0.0, 1.0).unwrap(), 1.0);
    assert_eq!(gaspari_cohn_weight(1.0, 1.0).unwrap(), 0.0);
    assert_eq!(gaspari_cohn_weight(5.0, 1.0).unwrap(), 0.0);
    let mid = gaspari_cohn_weight(0.5, 1.0).unwrap();
    assert!(mid > 0.1 && mid < 0.9);
}

#[test]
fn mandatory_grad_gate_mutants_and_spread_collapse_refusals() {
    let n = 8;
    let board = NonlinearThermalBoard::new(n);
    let sensors = MixedThermalSensors {
        node_for_obs: vec![(10, 4, true)],
        corrupt_grad_scale: 1.0,
    };
    let spec = WeakConstraint4dVarSpec {
        state_dim: n,
        num_steps: 2,
        background: vec![302.0; n],
        background_std: vec![3.0; n],
        model_error_std: vec![1.0; n],
        observations: vec![VariationalObservation {
            id: 10,
            step: 2,
            value: 108.0,
            sigma: 0.5,
        }],
    };
    let cfg = VariationalConfig::default();

    // 1. Mutant: corrupted dynamics adjoint VJP -> MUST be refused by pre-trust FD gate!
    let mut bad_board = NonlinearThermalBoard::new(n);
    bad_board.corrupt_vjp_scale = 0.85;
    assert!(matches!(
        with_cx(false, |cx| solve_weak_constraint_4dvar(
            &spec, &bad_board, &sensors, &cfg, cx
        )),
        Err(VariationalError::GradientCheckFailed { .. })
    ));

    // 2. Mutant: corrupted observation adjoint gradient -> MUST be refused by FD gate!
    let bad_sensors = MixedThermalSensors {
        node_for_obs: vec![(10, 4, true)],
        corrupt_grad_scale: 0.5,
    };
    assert!(matches!(
        with_cx(false, |cx| solve_weak_constraint_4dvar(
            &spec, &board, &bad_sensors, &cfg, cx
        )),
        Err(VariationalError::GradientCheckFailed { .. })
    ));

    // 3. Mutant: duplicate observation reuse -> MUST be refused!
    let mut dup_spec = spec.clone();
    dup_spec.observations.push(dup_spec.observations[0]);
    assert!(matches!(
        with_cx(false, |cx| solve_weak_constraint_4dvar(
            &dup_spec, &board, &sensors, &cfg, cx
        )),
        Err(VariationalError::InvalidInput(_))
    ));

    // 4. Mutant: zero model error std (dropping weak constraint) -> MUST be refused!
    let mut zero_q_spec = spec.clone();
    zero_q_spec.model_error_std[0] = 0.0;
    assert!(matches!(
        with_cx(false, |cx| solve_weak_constraint_4dvar(
            &zero_q_spec, &board, &sensors, &cfg, cx
        )),
        Err(VariationalError::InvalidInput(_))
    ));

    // 5. Mutant: non-convergence refusal when max_iters=1 with require_convergence=true!
    let tiny_iter_cfg = VariationalConfig {
        max_iters: 1,
        grad_tol: 1e-12,
        require_convergence: true,
        ..VariationalConfig::default()
    };
    assert!(matches!(
        with_cx(false, |cx| solve_weak_constraint_4dvar(
            &spec, &board, &sensors, &tiny_iter_cfg, cx
        )),
        Err(VariationalError::NotConverged { .. })
    ));

    // 6. All-missing observations -> clean zero-iteration background forecast.
    let mut empty_obs_spec = spec.clone();
    empty_obs_spec.observations.clear();
    let empty_rec = with_cx(false, |cx| {
        solve_weak_constraint_4dvar(&empty_obs_spec, &board, &sensors, &cfg, cx)
    })
    .expect("empty observations ok");
    assert_eq!(empty_rec.total_iters, 0);
    assert_eq!(empty_rec.final_cost.total_cost, 0.0);

    // 7. Mutant: collapsed/overconfident ensemble MUST trigger UnderdispersedOverconfident!
    let collapsed = Ensemble::new(0.0, 2, &[300.0, 300.0, 300.001, 300.001], 4).unwrap();
    let ctrl = EnsembleControl::new(100, 1000);
    let ss = evaluate_spread_skill(&collapsed, &[304.0, 304.0], &ctrl, &mut || false).unwrap();
    assert_eq!(ss.verdict, SpreadConsistencyVerdict::UnderdispersedOverconfident);
}

#[test]
fn pause_resume_checkpoint_corruption_cancellation_and_obs_permutation() {
    let n = 8;
    let board = NonlinearThermalBoard::new(n);
    let sensors = MixedThermalSensors {
        node_for_obs: vec![(1, 2, false), (2, 5, true)],
        corrupt_grad_scale: 1.0,
    };
    let spec = WeakConstraint4dVarSpec {
        state_dim: n,
        num_steps: 2,
        background: vec![300.0; n],
        background_std: vec![4.0; n],
        model_error_std: vec![1.5; n],
        observations: vec![
            VariationalObservation {
                id: 1,
                step: 1,
                value: 306.0,
                sigma: 0.4,
            },
            VariationalObservation {
                id: 2,
                step: 2,
                value: 112.0,
                sigma: 0.4,
            },
        ],
    };
    // Full reference solve.
    let full_cfg = VariationalConfig {
        grad_tol: 1e-7,
        max_iters: 100,
        max_evals: 400,
        ..VariationalConfig::default()
    };
    let r_full = with_cx(false, |cx| {
        solve_weak_constraint_4dvar(&spec, &board, &sensors, &full_cfg, cx)
    })
    .expect("full");

    // Observation permutation invariance -> BIT-FOR-BIT identical receipt digest!
    let mut perm_spec = spec.clone();
    perm_spec.observations.reverse();
    let r_perm = with_cx(false, |cx| {
        solve_weak_constraint_4dvar(&perm_spec, &board, &sensors, &full_cfg, cx)
    })
    .expect("perm");
    assert_eq!(r_full.receipt_digest_hex, r_perm.receipt_digest_hex);

    // Pause after 3 iterations, verify checkpoint tamper detection, then resume to convergence!
    let pause_cfg = VariationalConfig {
        max_iters: 3,
        grad_tol: 1e-7,
        require_convergence: false,
        ..VariationalConfig::default()
    };
    let cp = match with_cx(false, |cx| {
        run_weak_constraint_4dvar_chunk(&spec, &board, &sensors, &pause_cfg, None, cx)
    })
    .expect("chunk 1")
    {
        VariationalChunkOutcome::Paused(cp) => cp,
        VariationalChunkOutcome::Converged(_) => panic!("expected pause after 3 iters"),
    };

    // Corrupt 1 bit of checkpoint -> MUST fail closed with CorruptCheckpoint!
    let mut bad_cp = cp.clone();
    bad_cp.control_vector[0] += 1e-9;
    assert!(matches!(
        with_cx(false, |cx| run_weak_constraint_4dvar_chunk(
            &spec,
            &board,
            &sensors,
            &full_cfg,
            Some(&bad_cp),
            cx
        )),
        Err(VariationalError::CorruptCheckpoint { .. })
    ));

    // Resume from valid checkpoint -> converges to same solution within 1e-6!
    let r_resumed = match with_cx(false, |cx| {
        run_weak_constraint_4dvar_chunk(&spec, &board, &sensors, &full_cfg, Some(&cp), cx)
    })
    .expect("resume")
    {
        VariationalChunkOutcome::Converged(rec) => rec,
        VariationalChunkOutcome::Paused(_) => panic!("expected convergence on resume"),
    };
    let max_diff: f64 = r_full
        .trajectory
        .last()
        .unwrap()
        .iter()
        .zip(r_resumed.trajectory.last().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-5,
        "pause/resume final state must match uninterrupted solve (max_diff={max_diff:.3e})"
    );

    // Cooperative cancellation via CancelGate -> clean Cancelled error.
    assert_eq!(
        with_cx(true, |cx| solve_weak_constraint_4dvar(
            &spec, &board, &sensors, &full_cfg, cx
        )),
        Err(VariationalError::Cancelled)
    );
}
