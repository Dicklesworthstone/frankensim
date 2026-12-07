//! Additional coupled-block solve modes for the composition kernel:
//!
//! - Derivative-free fixed-point iteration with bounded Aitken dynamic
//!   relaxation or bounded vector IQN-ILS (`Component` mandatory tier only).
//! - Monolithic Newton--Krylov via `fs-solver`'s fallible adapter
//!   ([`fs_solver::solve_fallible_newton_krylov`]) when every component in the
//!   looped block offers [`fs_ports::component::StageResidual`], carrying
//!   `Result` end-to-end without ever encoding refusal as `NaN`.

use core::cell::RefCell;

use fs_exec::Cx;
use fs_solver::{
    FallibleNewtonError, FallibleNewtonWorkspace, FallibleNonlinearProblem, NewtonKrylovConfig,
    solve_fallible_newton_krylov_reuse,
};

use super::{BlockWork, ROUNDING_UNITS, System, SystemError};
use crate::accelerator::{AitkenConfig, IqnIlsConfig};
use crate::diagnostics::{
    BlockPrecision, BlockSolveMode, BlockSolverPolicy, BlockStepDiagnostic, FixedPointMethod,
    MonolithicConfig,
};

/// Minimum per-node `StageResidual` unknown count at which monolithic Newton--Krylov enables
/// the alternating-sign Jacobian scale probe, matrix-free block-Jacobi right preconditioning,
/// and field-scale roundoff tolerance (`frankensim-d0zx5`). Lumped / scalar stages (`<= 32`)
/// keep their exact identity path and zero extra evaluations.
const FIELD_PRECOND_MIN_UNKNOWNS: usize = 32;

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Overflow- and underflow-safe Euclidean norm for deterministic scale-invariant Krylov guards.
#[inline]
fn norm2_slice(a: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &x in a {
        let ax = x.abs();
        if !ax.is_finite() {
            return f64::NAN;
        }
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let inv = 1.0 / max_abs;
    let sum_sq: f64 = if inv.is_finite() {
        a.iter().map(|&x| (x * inv) * (x * inv)).sum()
    } else {
        a.iter().map(|&x| (x / max_abs) * (x / max_abs)).sum()
    };
    max_abs * sum_sq.sqrt()
}

/// Per-block buffers retained across accepted steps and refused trials.
#[derive(Default)]
pub(super) struct MonolithicWork {
    z_offsets: Vec<usize>,
    x0: Vec<f64>,
    row_scale: Vec<f64>,
    inv_diag: Vec<f64>,
    ref_x0: Vec<f64>,
    ref_scale: Vec<f64>,
    one_slope: Vec<Option<f64>>,
    one_outputs: Vec<f64>,
    ones: Vec<f64>,
    dr_probe: Vec<f64>,
    r_tmp: Vec<f64>,
    u_rounding: Vec<f64>,
    grad: Vec<(usize, f64)>,
    d_in: Vec<f64>,
    d_out: Vec<f64>,
    scratch: MonolithicScratch,
    solver: FallibleNewtonWorkspace,
}

#[derive(Default)]
struct MonolithicScratch {
    inputs: Vec<f64>,
    outputs: Vec<f64>,
    d_inputs: Vec<f64>,
    d_outputs: Vec<f64>,
    plus_r: Vec<f64>,
    minus_r: Vec<f64>,
    plus_o: Vec<f64>,
    minus_o: Vec<f64>,
    grad: Vec<(usize, f64)>,
    // Reusable buffers for matrix-free block-Jacobi PCG / BiCGSTAB right preconditioning.
    pc_rhs: Vec<f64>,
    pc_x: Vec<f64>,
    pc_r: Vec<f64>,
    pc_z: Vec<f64>,
    pc_p: Vec<f64>,
    pc_ap: Vec<f64>,
    pc_rh: Vec<f64>,
    pc_v: Vec<f64>,
    pc_s: Vec<f64>,
    pc_t: Vec<f64>,
    pc_best: Vec<f64>,
    evals: u64,
    work_units: u64,
    last_linf: f64,
}

impl System {
    /// Choose the solve mode for `block` from the component tiers present and
    /// the configured [`BlockSolverPolicy`].
    #[must_use]
    pub(super) fn select_block_mode(&self, block: usize) -> BlockSolveMode {
        if !self.blocks[block].looped() {
            return BlockSolveMode::OrderedSweep;
        }
        if !self.lines[block].is_empty() {
            return BlockSolveMode::LoadLineNewton;
        }
        let nodes = &self.blocks[block].nodes;
        let all_stage =
            !nodes.is_empty() && nodes.iter().all(|&n| self.nodes[n].has_stage_residual());
        let any_tangent = nodes.iter().any(|&n| self.nodes[n].has_tangent());
        match self.solver_policy {
            BlockSolverPolicy::Auto => {
                if all_stage {
                    BlockSolveMode::MonolithicNewtonKrylov
                } else {
                    BlockSolveMode::InterfaceNewton
                }
            }
            BlockSolverPolicy::ByTier { fixed_point, .. } => {
                if all_stage {
                    BlockSolveMode::MonolithicNewtonKrylov
                } else if any_tangent {
                    BlockSolveMode::InterfaceNewton
                } else {
                    match fixed_point {
                        FixedPointMethod::Aitken(_) => BlockSolveMode::FixedPointAitken,
                        FixedPointMethod::IqnIls(_) => BlockSolveMode::FixedPointIqnIls,
                    }
                }
            }
            BlockSolverPolicy::FixedPointAitken(_) => BlockSolveMode::FixedPointAitken,
            BlockSolverPolicy::FixedPointIqnIls(_) => BlockSolveMode::FixedPointIqnIls,
            BlockSolverPolicy::InterfaceNewton => BlockSolveMode::InterfaceNewton,
            BlockSolverPolicy::MonolithicNewtonKrylov(_) => BlockSolveMode::MonolithicNewtonKrylov,
        }
    }

    fn aitken_config(&self) -> AitkenConfig {
        match self.solver_policy {
            BlockSolverPolicy::FixedPointAitken(cfg)
            | BlockSolverPolicy::ByTier {
                fixed_point: FixedPointMethod::Aitken(cfg),
                ..
            } => cfg,
            BlockSolverPolicy::FixedPointIqnIls(cfg)
            | BlockSolverPolicy::ByTier {
                fixed_point: FixedPointMethod::IqnIls(cfg),
                ..
            } => cfg.fallback,
            _ => AitkenConfig::default(),
        }
    }

    fn iqn_config(&self) -> IqnIlsConfig {
        match self.solver_policy {
            BlockSolverPolicy::FixedPointIqnIls(cfg)
            | BlockSolverPolicy::ByTier {
                fixed_point: FixedPointMethod::IqnIls(cfg),
                ..
            } => cfg,
            _ => IqnIlsConfig::default(),
        }
    }

    fn monolithic_config(&self) -> MonolithicConfig {
        match self.solver_policy {
            BlockSolverPolicy::MonolithicNewtonKrylov(cfg)
            | BlockSolverPolicy::ByTier {
                monolithic: cfg, ..
            } => cfg,
            _ => MonolithicConfig::default(),
        }
    }

    /// Solve one looped block using derivative-free fixed-point iteration with
    /// bounded Aitken or vector IQN-ILS acceleration on the torn port variables.
    ///
    /// Mutates only `self.candidate_controller.blocks[block]` and pre-allocated
    /// scratch in `work`; accepted state and accelerator history remain bitwise
    /// untouched until step publication.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(super) fn solve_fixed_point_block(
        &mut self,
        block: usize,
        unknowns: &[usize],
        nodes: &[usize],
        work: &mut BlockWork,
        dt_s: f64,
        mode: BlockSolveMode,
        cx: &Cx<'_>,
    ) -> Result<Result<u32, f64>, SystemError> {
        let m = unknowns.len();
        for &index in unknowns {
            let start = self.accepted_inputs[index];
            if self.input_is_temperature[index] && !(start.is_finite() && start > 0.0) {
                return Err(SystemError::GuessRequired {
                    port: self.input_label[index].clone(),
                });
            }
            self.inputs[index] = start;
        }
        work.group_scale.resize(self.group_count, 0.0);
        work.allowance.fill(0.0);

        let aitken_cfg = self.aitken_config();
        let iqn_cfg = self.iqn_config();
        let keep_history = match mode {
            BlockSolveMode::FixedPointIqnIls => iqn_cfg.reuse_history_across_steps,
            _ => true,
        };
        let init_omega = match mode {
            BlockSolveMode::FixedPointAitken => aitken_cfg.initial_relaxation,
            _ => iqn_cfg.fallback.initial_relaxation,
        };
        self.controller_dirty = true;
        self.candidate_controller.blocks[block].begin_step(keep_history, init_omega);

        let eval_start = self.step_tracker.evaluations;
        let mut iterations = 0_u32;
        loop {
            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
            for &node in nodes {
                let worst_prev = work
                    .residual
                    .iter()
                    .fold(0.0_f64, |acc, &r| acc.max(r.abs()));
                self.charge_eval(
                    self.node_inputs(node).len().max(1) as u64,
                    block,
                    mode,
                    iterations,
                    if iterations == 0 {
                        f64::NAN
                    } else {
                        worst_prev
                    },
                )?;
                if let Some(shorter) = self.probe_in_block(node, dt_s, cx)? {
                    return Ok(Err(shorter));
                }
            }

            work.group_scale.fill(0.0);
            let mut l2_sq = 0.0_f64;
            let mut linf = 0.0_f64;
            for (row, &index) in unknowns.iter().enumerate() {
                let driver = &self.drivers[index];
                let target = driver.value(&self.outputs, &self.boundary_values);
                work.fp_current[row] = self.inputs[index];
                work.fp_image[row] = target;
                let res = self.inputs[index] - target;
                work.residual[row] = res;
                l2_sq += res * res;
                linf = linf.max(res.abs());
                let group = self.input_group[index];
                let terms = driver.magnitude(&self.outputs, &self.boundary_values);
                work.group_scale[group] = work.group_scale[group]
                    .max(self.inputs[index].abs())
                    .max(terms);
            }

            let prec = self.block_precisions[block];
            let eps = prec.epsilon();
            let rel_tol = self.config.relative_tolerance.max(ROUNDING_UNITS * eps);
            let power_scale = self.block_power_scale(nodes);
            let mut worst = (0_usize, 0.0_f64);
            let mut converged = true;
            for (row, &index) in unknowns.iter().enumerate() {
                let group = self.input_group[index];
                let scale = work.group_scale[group];
                let mut allow = self.config.absolute_tolerance + ROUNDING_UNITS * eps * scale;
                if self.input_is_energy_rate[index] {
                    allow += ROUNDING_UNITS * eps * power_scale;
                }
                work.allowance[row] = allow;
                let allowed = rel_tol * scale + allow;
                let excess = work.residual[row].abs() - allowed;
                if !(excess <= 0.0) {
                    converged = false;
                    if !(excess <= worst.1) {
                        worst = (row, excess);
                    }
                }
            }

            if converged {
                self.accept_condensed_zero_unknown(nodes, dt_s, cx)?;
                for (row, &index) in unknowns.iter().enumerate() {
                    self.input_allowance[index] = work.allowance[row];
                }
                self.record_block_diag(BlockStepDiagnostic {
                    block,
                    mode,
                    iterations,
                    evaluations: self.step_tracker.evaluations - eval_start,
                    residual_l2: l2_sq.sqrt(),
                    residual_linf: linf,
                });
                return Ok(Ok(iterations));
            }
            if iterations >= self.config.max_iterations {
                self.record_block_diag(BlockStepDiagnostic {
                    block,
                    mode,
                    iterations,
                    evaluations: self.step_tracker.evaluations - eval_start,
                    residual_l2: l2_sq.sqrt(),
                    residual_linf: linf,
                });
                return Err(self.not_converged(
                    nodes,
                    unknowns,
                    &work.residual,
                    iterations,
                    worst.0,
                ));
            }

            let step_ok = match mode {
                BlockSolveMode::FixedPointAitken => self.candidate_controller.blocks[block]
                    .aitken_step(
                        &work.fp_current[..m],
                        &work.fp_image[..m],
                        aitken_cfg,
                        &mut work.fp_next[..m],
                    )
                    .map(|_| ()),
                BlockSolveMode::FixedPointIqnIls => self.candidate_controller.blocks[block]
                    .iqn_ils_step(
                        &work.fp_current[..m],
                        &work.fp_image[..m],
                        iqn_cfg,
                        &mut work.iqn_scratch,
                        &mut work.fp_next[..m],
                    )
                    .map(|_| ()),
                _ => unreachable!("non-fixed-point mode dispatched to fixed-point solver"),
            };
            if step_ok.is_err() {
                return Err(SystemError::Singular {
                    nodes: self.names_of(nodes),
                });
            }

            // Safeguard temperature inputs against non-positive iterates by damping
            // back toward the admissible current iterate.
            let mut alpha = 1.0_f64;
            for _ in 0..12 {
                let ok = unknowns.iter().enumerate().all(|(row, &index)| {
                    let cand =
                        work.fp_current[row] + alpha * (work.fp_next[row] - work.fp_current[row]);
                    cand.is_finite() && (!self.input_is_temperature[index] || cand > 0.0)
                });
                if ok {
                    break;
                }
                alpha *= 0.5;
            }
            for (row, &index) in unknowns.iter().enumerate() {
                let cand =
                    work.fp_current[row] + alpha * (work.fp_next[row] - work.fp_current[row]);
                if !cand.is_finite() || (self.input_is_temperature[index] && !(cand > 0.0)) {
                    let shorter = 0.5 * dt_s;
                    if shorter > 0.0 && shorter < dt_s {
                        return Ok(Err(shorter));
                    }
                    return Err(SystemError::Singular {
                        nodes: self.names_of(nodes),
                    });
                }
                self.inputs[index] = self.quantize_block_input(prec, index, cand);
            }
            iterations += 1;
        }
    }

    /// Solve one looped block monolithically using `StageResidual` through
    /// `fs-solver`'s fallible Newton--Krylov adapter.
    ///
    /// Component refusals propagate as typed [`SystemError::Component`] values
    /// directly through `Result` and are never encoded as `NaN`.
    #[allow(clippy::too_many_lines, clippy::items_after_statements)]
    pub(super) fn solve_monolithic_block(
        &mut self,
        block: usize,
        unknowns: &[usize],
        nodes: &[usize],
        work: &mut BlockWork,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<Result<u32, f64>, SystemError> {
        let mut mono = core::mem::take(&mut work.monolithic);
        let result =
            self.solve_monolithic_block_reuse(block, unknowns, nodes, work, &mut mono, dt_s, cx);
        work.monolithic = mono;
        result
    }

    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::items_after_statements
    )]
    fn solve_monolithic_block_reuse(
        &mut self,
        block: usize,
        unknowns: &[usize],
        nodes: &[usize],
        work: &mut BlockWork,
        mono: &mut MonolithicWork,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<Result<u32, f64>, SystemError> {
        let MonolithicWork {
            z_offsets,
            x0,
            row_scale,
            inv_diag,
            ref_x0,
            ref_scale,
            one_slope: one_probe,
            one_outputs,
            ones,
            dr_probe,
            r_tmp,
            u_rounding,
            grad,
            d_in,
            d_out,
            scratch,
            solver,
        } = mono;
        let mode = BlockSolveMode::MonolithicNewtonKrylov;
        for &node in nodes {
            if !self.nodes[node].has_stage_residual() {
                return Err(SystemError::Unsupported {
                    node: self.names[node].clone(),
                    needs: "StageResidual for monolithic Newton-Krylov",
                });
            }
        }
        let m = unknowns.len();
        for &index in unknowns {
            let start = self.accepted_inputs[index];
            if self.input_is_temperature[index] && !(start.is_finite() && start > 0.0) {
                return Err(SystemError::GuessRequired {
                    port: self.input_label[index].clone(),
                });
            }
            self.inputs[index] = start;
        }

        // Partition monolithic state X = [z_0, ..., z_{k-1}, u_0, ..., u_{m-1}].
        // Algebraic owners have empty z/r slices, but their outputs still enter
        // the interface equations and their accepted receipts still enter the
        // ordinary audit. Even when n_z is zero, a loop has interface unknowns.
        z_offsets.clear();
        z_offsets.push(0_usize);
        for &node in nodes {
            let last = *z_offsets.last().unwrap();
            z_offsets.push(last + self.nodes[node].stage_unknowns());
        }
        let n_z = *z_offsets.last().unwrap();
        let total_dim = n_z + m;
        let max_in = nodes
            .iter()
            .map(|&n| self.node_inputs(n).len())
            .max()
            .unwrap_or(0);
        let max_out = nodes
            .iter()
            .map(|&n| self.node_outputs(n).len())
            .max()
            .unwrap_or(0);
        // Reserve even work not exercised by an initially converged stage, so
        // a later nonzero correction, scalar polish, or refinement pass needs
        // no new storage.
        let max_nz = nodes
            .iter()
            .map(|&n| self.nodes[n].stage_unknowns())
            .max()
            .unwrap_or(0);
        let has_field_node = max_nz > FIELD_PRECOND_MIN_UNKNOWNS;
        let pc_cap = if has_field_node { max_nz } else { 0 };
        for (buffer, capacity) in [
            (&mut *ref_x0, total_dim),
            (&mut *ref_scale, total_dim),
            (&mut *d_in, max_in),
            (&mut *d_out, max_out),
            (&mut scratch.d_inputs, max_in),
            (&mut scratch.plus_r, n_z),
            (&mut scratch.minus_r, n_z),
            (&mut scratch.plus_o, max_out),
            (&mut scratch.minus_o, max_out),
            (&mut scratch.pc_rhs, pc_cap),
            (&mut scratch.pc_x, pc_cap),
            (&mut scratch.pc_r, pc_cap),
            (&mut scratch.pc_z, pc_cap),
            (&mut scratch.pc_p, pc_cap),
            (&mut scratch.pc_ap, pc_cap),
            (&mut scratch.pc_rh, pc_cap),
            (&mut scratch.pc_v, pc_cap),
            (&mut scratch.pc_s, pc_cap),
            (&mut scratch.pc_t, pc_cap),
            (&mut scratch.pc_best, pc_cap),
        ] {
            buffer.clear();
            buffer.reserve(capacity);
        }
        grad.clear();
        grad.reserve(self.outputs.len());
        scratch.grad.clear();
        scratch.grad.reserve(self.outputs.len());

        x0.resize(total_dim, 0.0);
        x0.fill(0.0);
        for (row, &index) in unknowns.iter().enumerate() {
            x0[n_z + row] = self.inputs[index];
        }
        row_scale.resize(total_dim, 1.0);
        row_scale.fill(1.0);
        inv_diag.resize(n_z, 1.0);
        inv_diag.fill(1.0);
        one_probe.clear();
        one_outputs.resize(self.outputs.len(), 0.0);
        one_outputs.fill(0.0);
        r_tmp.clear();
        let mut base_ok = true;
        let mut has_micro_field = false;
        for (pos, &node) in nodes.iter().enumerate() {
            let zr = z_offsets[pos]..z_offsets[pos + 1];
            let nz_node = zr.len();
            let (inp_r, out_r) = (self.node_inputs(node), self.node_outputs(node));
            self.nodes[node]
                .stage_initial_guess(
                    self.accepted[node].as_ref(),
                    dt_s,
                    &self.inputs[inp_r.clone()],
                    &mut x0[zr.clone()],
                )
                .map_err(|error| self.refused(node, error, cx))?;
            // Estimate natural row scale per internal unknown using a unit `jvp_z` probe
            // so left-diagonal scaling `D^{-1} F(X) = 0` normalizes mixed physical units
            // (e.g. 300 K thermal capacity beside 1 m/s mechanics) cleanly to O(1).
            //
            // With several unknowns the probe answers a row's sum of slopes, which can
            // cancel, so a slope below one counts as one. With one unknown it is that
            // row's own slope, and it is taken as it is: floored at one, the row of a
            // 15 g pawl (I / dt 2e-4) passed the stop with a residual the polish below
            // then turned into a velocity thousands of times its tolerance. Its outputs'
            // slopes are kept for the interface bound below.
            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
            let mut one_slope = None;
            ones.resize(nz_node, 1.0);
            ones.fill(1.0);
            dr_probe.resize(nz_node, 0.0);
            dr_probe.fill(0.0);
            let do_probe = &mut one_outputs[out_r.clone()];
            match self.nodes[node].stage_jvp_z(
                self.accepted[node].as_ref(),
                dt_s,
                &self.inputs[inp_r.clone()],
                &x0[zr.clone()],
                ones,
                dr_probe,
                do_probe,
                cx,
            ) {
                Ok(()) => {
                    for k in 0..nz_node {
                        let raw_slope = dr_probe[k].abs();
                        let slope = if nz_node == 1 && raw_slope > 0.0 {
                            raw_slope
                        } else {
                            raw_slope.max(1.0)
                        };
                        inv_diag[zr.start + k] = if raw_slope.is_finite() && raw_slope > 0.0 {
                            let inv = 1.0 / raw_slope;
                            if inv.is_finite() { inv } else { 1.0 }
                        } else {
                            1.0
                        };
                        let s = slope * x0[zr.start + k].abs().max(1.0);
                        if s.is_finite() && s > 0.0 {
                            row_scale[zr.start + k] = s;
                            if nz_node == 1 {
                                one_slope = Some(slope);
                            }
                        }
                    }
                    // For field-sized nodes (e.g. conduction bodies where K * 1 = 0 hides dt * K
                    // inside `(C + dt K) * 1 = C * 1`), probe with dyadic Walsh-Hadamard bit-sign
                    // vectors `w_b[k] = (-1)^((k >> b) & 1)` for `b in 0..ceil(log2(nz))` (capped
                    // at 16 probes). For any stride `s >= 1` with `b = s.trailing_zeros() < 16`,
                    // `w_b[k ± s] == -w_b[k]` for EVERY vertex `k` deterministically, and for any
                    // unstructured graph up to 65536 DOFs every edge `(k, j)` flips on at least one
                    // bit `b` — zero missed vertices on even-stride anisotropic thin slabs (zero
                    // extra probes for nz <= 4096).
                    if nz_node > FIELD_PRECOND_MIN_UNKNOWNS {
                        let num_bits = (usize::BITS - (nz_node - 1).leading_zeros()).min(16);
                        for v in &mut *dr_probe {
                            *v = v.abs();
                        }
                        r_tmp.resize(nz_node, 0.0);
                        d_out.resize(out_r.len(), 0.0);
                        for bit in 0..num_bits {
                            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
                            let mask = 1_usize << bit;
                            for (k, v) in ones.iter_mut().enumerate() {
                                *v = if (k & mask) == 0 { 1.0 } else { -1.0 };
                            }
                            r_tmp.fill(0.0);
                            d_out.fill(0.0);
                            match self.nodes[node].stage_jvp_z(
                                self.accepted[node].as_ref(),
                                dt_s,
                                &self.inputs[inp_r.clone()],
                                &x0[zr.clone()],
                                ones,
                                r_tmp,
                                d_out,
                                cx,
                            ) {
                                Ok(()) => {
                                    for k in 0..nz_node {
                                        let probe_abs = r_tmp[k].abs();
                                        // On the axis-flipping bit `b`, `(C + dt K) * w_b ≈ C + 2 dt K_kk`,
                                        // so `0.5 * |J * w_b|` tracks the true diagonal entry closely.
                                        let diag_est = dr_probe[k].max(0.5 * probe_abs);
                                        if diag_est.is_finite() {
                                            dr_probe[k] = diag_est;
                                        }
                                    }
                                }
                                Err(_) if cx.checkpoint().is_err() => {
                                    return Err(SystemError::Cancelled);
                                }
                                Err(_) => break,
                            }
                        }
                        let max_diag = dr_probe
                            .iter()
                            .copied()
                            .filter(|v| v.is_finite())
                            .fold(0.0_f64, f64::max);
                        // Preserve the unit floor for O(1)+ operators, while allowing uniformly
                        // micro-scale operators (`max_diag < 1.0`, e.g. MEMS / 1e-36 scaling)
                        // to scale their residuals to O(1) instead of exiting at iteration 0.
                        let slope_floor = if max_diag > 0.0 && max_diag < 1.0 {
                            has_micro_field = true;
                            (max_diag * 1.0e-6).max(f64::MIN_POSITIVE)
                        } else {
                            1.0
                        };
                        for (k, &diag_est) in dr_probe.iter().enumerate() {
                            if diag_est.is_finite() && diag_est > 0.0 {
                                let inv = 1.0 / diag_est;
                                if inv.is_finite() {
                                    inv_diag[zr.start + k] = inv;
                                }
                            }
                            let row_slope = (2.0 * diag_est).max(slope_floor);
                            let s = row_slope * x0[zr.start + k].abs().max(1.0);
                            if s.is_finite() && s > 0.0 {
                                if max_diag > 0.0 && max_diag < 1.0 {
                                    row_scale[zr.start + k] = s;
                                } else if s > row_scale[zr.start + k] {
                                    row_scale[zr.start + k] = s;
                                }
                            }
                        }
                        ones.fill(1.0);
                    }
                }
                Err(_) if cx.checkpoint().is_err() => return Err(SystemError::Cancelled),
                Err(_) => {}
            }
            one_probe.push(one_slope);
            if base_ok {
                r_tmp.resize(nz_node, 0.0);
                let (old, inp) = (self.accepted[node].as_ref(), &self.inputs[inp_r]);
                let out = &mut self.outputs[out_r];
                match self.nodes[node].stage_residual(old, dt_s, inp, &x0[zr], r_tmp, out, cx) {
                    Ok(()) => {}
                    Err(_) if cx.checkpoint().is_err() => return Err(SystemError::Cancelled),
                    Err(_) => base_ok = false,
                }
            }
        }
        u_rounding.resize(m, 0.0);
        let power_scale = if base_ok {
            self.monolithic_interface_scales(
                nodes, unknowns, dt_s, work, u_rounding, grad, d_in, d_out, cx,
            )?
        } else {
            0.0
        };
        for (row, &index) in unknowns.iter().enumerate() {
            let mut s_raw = x0[n_z + row].abs();
            if base_ok {
                s_raw = s_raw
                    .max(work.group_scale[self.input_group[index]])
                    .max(u_rounding[row]);
                if self.input_is_energy_rate[index] {
                    s_raw = s_raw.max(power_scale);
                }
            }
            // Match uniformly micro-scale field blocks (`max_diag < 1`) so energy-rate / flux
            // interface wires are not masked beneath the default `1.0` floor.
            let s = if has_micro_field && s_raw > 0.0 && s_raw < 1.0 {
                s_raw.max(f64::MIN_POSITIVE)
            } else {
                s_raw.max(1.0)
            };
            if s.is_finite() && s > 0.0 {
                row_scale[n_z + row] = s;
            }
        }
        // A stage with one unknown stops where its residual r, which the audit's polish
        // turns into dz = r / slope, moves no interface row by more than that row's own
        // stop. With only its size floored at one, the 1.9 mrad twist of a 500 N m/rad
        // gear mesh passed the stop at r = 9.5e-15; the polish moved the mesh's torque by
        // k / 2 of that, 2.4e-12 N m, and the row of the wheel, which takes twice that
        // torque, by 4.8e-12 against an allowed 2.0e-12.
        if base_ok {
            for (row, &index) in unknowns.iter().enumerate() {
                self.drivers[index].gradient(&self.outputs, grad);
                for (pos, probe) in one_probe.iter().enumerate() {
                    let Some(slope) = probe else {
                        continue;
                    };
                    let out_r = self.node_outputs(nodes[pos]);
                    let d_out = &one_outputs[out_r.clone()];
                    let reach = grad
                        .iter()
                        .filter(|(src, _)| out_r.contains(src))
                        .map(|&(src, g)| g * d_out[src - out_r.start])
                        .sum::<f64>()
                        .abs();
                    let s = slope * row_scale[n_z + row] / reach;
                    let at = z_offsets[pos];
                    if s.is_finite() && s > 0.0 && s < row_scale[at] {
                        row_scale[at] = s;
                    }
                }
            }
        }

        struct MonolithicProblem<'a> {
            system: &'a System,
            block: usize,
            nodes: &'a [usize],
            unknowns: &'a [usize],
            z_offsets: &'a [usize],
            row_scale: &'a [f64],
            inv_diag: &'a [f64],
            n_z: usize,
            dt_s: f64,
            base_evals: u64,
            base_work: u64,
            scratch: RefCell<&'a mut MonolithicScratch>,
        }

        impl MonolithicProblem<'_> {
            fn charge(&self, weight: u64) -> Result<(), SystemError> {
                let mut sc = self.scratch.borrow_mut();
                sc.evals = sc.evals.saturating_add(1);
                sc.work_units = sc.work_units.saturating_add(weight.max(1));
                let total_evals = self.base_evals.saturating_add(sc.evals);
                let total_work = self.base_work.saturating_add(sc.work_units);
                self.system.check_budgets_at(
                    total_evals,
                    total_work,
                    self.block,
                    BlockSolveMode::MonolithicNewtonKrylov,
                    0,
                    sc.last_linf,
                )
            }
        }

        impl FallibleNonlinearProblem for MonolithicProblem<'_> {
            type Error = SystemError;

            fn dimension(&self) -> usize {
                self.n_z + self.unknowns.len()
            }

            fn residual(
                &self,
                x: &[f64],
                residual: &mut [f64],
                cx: &Cx<'_>,
            ) -> Result<(), SystemError> {
                let u = &x[self.n_z..];
                for (row, &index) in self.unknowns.iter().enumerate() {
                    if self.system.input_is_temperature[index] && !(u[row] > 0.0) {
                        return Err(SystemError::Singular {
                            nodes: self.system.names_of(self.nodes),
                        });
                    }
                }
                {
                    let mut sc = self.scratch.borrow_mut();
                    for (row, &index) in self.unknowns.iter().enumerate() {
                        sc.inputs[index] = u[row];
                    }
                }
                for (pos, &node) in self.nodes.iter().enumerate() {
                    let zr = self.z_offsets[pos]..self.z_offsets[pos + 1];
                    self.charge((zr.len() + self.system.node_inputs(node).len()) as u64)?;
                    let inp_r = self.system.node_inputs(node);
                    let out_r = self.system.node_outputs(node);
                    let mut sc = self.scratch.borrow_mut();
                    let MonolithicScratch {
                        inputs, outputs, ..
                    } = &mut **sc;
                    self.system.nodes[node]
                        .stage_residual(
                            self.system.accepted[node].as_ref(),
                            self.dt_s,
                            &inputs[inp_r],
                            &x[zr.clone()],
                            &mut residual[zr],
                            &mut outputs[out_r],
                            cx,
                        )
                        .map_err(|error| self.system.refused(node, error, cx))?;
                }
                let mut sc = self.scratch.borrow_mut();
                let mut linf = 0.0_f64;
                for (row, &index) in self.unknowns.iter().enumerate() {
                    let target =
                        self.system.drivers[index].value(&sc.outputs, &self.system.boundary_values);
                    let r = u[row] - target;
                    residual[self.n_z + row] = r;
                    linf = linf.max(r.abs());
                }
                for (r_val, &scale) in residual.iter_mut().zip(self.row_scale) {
                    *r_val /= scale;
                }
                sc.last_linf = linf;
                Ok(())
            }

            fn jacobian_apply(
                &self,
                x: &[f64],
                direction: &[f64],
                output: &mut [f64],
                cx: &Cx<'_>,
            ) -> Result<(), SystemError> {
                let u = &x[self.n_z..];
                let du = &direction[self.n_z..];
                {
                    let mut sc = self.scratch.borrow_mut();
                    for (row, &index) in self.unknowns.iter().enumerate() {
                        sc.inputs[index] = u[row];
                    }
                    sc.d_outputs.fill(0.0);
                }

                for (pos, &node) in self.nodes.iter().enumerate() {
                    let zr = self.z_offsets[pos]..self.z_offsets[pos + 1];
                    let nz_node = zr.len();
                    let inp_r = self.system.node_inputs(node);
                    let out_r = self.system.node_outputs(node);
                    let n_out = out_r.len();

                    // 1. Exact internal derivative (dr/dz * dz, d_outputs/dz * dz) via StageResidual::jvp_z.
                    self.charge((nz_node + inp_r.len()) as u64)?;
                    {
                        let mut sc = self.scratch.borrow_mut();
                        let MonolithicScratch {
                            inputs,
                            outputs,
                            d_outputs,
                            plus_r,
                            ..
                        } = &mut **sc;
                        // Base outputs needed for Driver::gradient on nonlinear drivers.
                        plus_r.resize(nz_node, 0.0);
                        self.system.nodes[node]
                            .stage_residual(
                                self.system.accepted[node].as_ref(),
                                self.dt_s,
                                &inputs[inp_r.clone()],
                                &x[zr.clone()],
                                &mut plus_r[..nz_node],
                                &mut outputs[out_r.clone()],
                                cx,
                            )
                            .map_err(|error| self.system.refused(node, error, cx))?;
                        self.system.nodes[node]
                            .stage_jvp_z(
                                self.system.accepted[node].as_ref(),
                                self.dt_s,
                                &inputs[inp_r.clone()],
                                &x[zr.clone()],
                                &direction[zr.clone()],
                                &mut output[zr.clone()],
                                &mut d_outputs[out_r.clone()],
                                cx,
                            )
                            .map_err(|error| self.system.refused(node, error, cx))?;
                    }

                    // 2. Exact central directional derivative along du_local (when nonzero).
                    // Use max-scaled Euclidean norm so |du| > 1e154 never overflows eps to 0
                    // and |du| < 1e-154 never underflows du_norm2 to 0.
                    let mut du_max = 0.0_f64;
                    let mut u_scale = 1.0_f64;
                    for (row, &index) in self.unknowns.iter().enumerate() {
                        if inp_r.contains(&index) {
                            let ad = du[row].abs();
                            if ad > du_max || !ad.is_finite() {
                                du_max = ad;
                            }
                            u_scale = u_scale.max(u[row].abs());
                        }
                    }
                    if du_max.is_finite() && du_max > 0.0 {
                        if nz_node == 0 && self.system.nodes[node].has_tangent() {
                            // Exact algebraic PortTangent::jvp (avoids FD cancellation).
                            self.charge(inp_r.len().max(1) as u64)?;
                            let mut sc = self.scratch.borrow_mut();
                            sc.d_inputs.clear();
                            sc.d_inputs.resize(inp_r.len(), 0.0);
                            sc.plus_o.resize(n_out, 0.0);
                            for (row, &index) in self.unknowns.iter().enumerate() {
                                if inp_r.contains(&index) {
                                    sc.d_inputs[index - inp_r.start] = du[row];
                                }
                            }
                            let MonolithicScratch {
                                inputs,
                                d_inputs,
                                plus_o,
                                d_outputs,
                                ..
                            } = &mut **sc;
                            let old = self.system.accepted[node].as_ref();
                            let out_s = &mut plus_o[..n_out];
                            self.system.nodes[node]
                                .jvp(old, self.dt_s, &inputs[inp_r], d_inputs, out_s, cx)
                                .map_err(|error| self.system.refused(node, error, cx))?;
                            for k in 0..n_out {
                                d_outputs[out_r.start + k] += plus_o[k];
                            }
                            continue;
                        }
                        let inv_du = 1.0 / du_max;
                        let mut du_scaled_sq = 0.0_f64;
                        for (row, &index) in self.unknowns.iter().enumerate() {
                            if inp_r.contains(&index) {
                                let s = if inv_du.is_finite() {
                                    du[row] * inv_du
                                } else {
                                    du[row] / du_max
                                };
                                du_scaled_sq += s * s;
                            }
                        }
                        let du_norm = du_max * du_scaled_sq.sqrt();
                        let mut eps = if du_norm.is_finite() && du_norm > 0.0 {
                            1.0e-6 * (u_scale / du_norm)
                        } else {
                            0.0
                        };
                        // Keep temperature perturbations strictly positive.
                        for (row, &index) in self.unknowns.iter().enumerate() {
                            if inp_r.contains(&index) && self.system.input_is_temperature[index] {
                                let step_t = (eps * du[row]).abs();
                                if step_t >= 0.25 * u[row] && du[row] != 0.0 {
                                    eps = eps.min(0.25 * u[row] / du[row].abs());
                                }
                            }
                        }
                        if eps > 0.0 {
                            self.charge((2 * nz_node) as u64)?;
                            let mut sc = self.scratch.borrow_mut();
                            sc.plus_r.resize(nz_node, 0.0);
                            sc.minus_r.resize(nz_node, 0.0);
                            sc.plus_o.resize(n_out, 0.0);
                            sc.minus_o.resize(n_out, 0.0);

                            // +eps
                            for (row, &index) in self.unknowns.iter().enumerate() {
                                if inp_r.contains(&index) {
                                    sc.inputs[index] = u[row] + eps * du[row];
                                }
                            }
                            {
                                let MonolithicScratch {
                                    inputs,
                                    plus_r,
                                    plus_o,
                                    ..
                                } = &mut **sc;
                                self.system.nodes[node]
                                    .stage_residual(
                                        self.system.accepted[node].as_ref(),
                                        self.dt_s,
                                        &inputs[inp_r.clone()],
                                        &x[zr.clone()],
                                        &mut plus_r[..nz_node],
                                        &mut plus_o[..n_out],
                                        cx,
                                    )
                                    .map_err(|error| self.system.refused(node, error, cx))?;
                            }

                            // -eps
                            for (row, &index) in self.unknowns.iter().enumerate() {
                                if inp_r.contains(&index) {
                                    sc.inputs[index] = u[row] - eps * du[row];
                                }
                            }
                            {
                                let MonolithicScratch {
                                    inputs,
                                    minus_r,
                                    minus_o,
                                    ..
                                } = &mut **sc;
                                self.system.nodes[node]
                                    .stage_residual(
                                        self.system.accepted[node].as_ref(),
                                        self.dt_s,
                                        &inputs[inp_r.clone()],
                                        &x[zr.clone()],
                                        &mut minus_r[..nz_node],
                                        &mut minus_o[..n_out],
                                        cx,
                                    )
                                    .map_err(|error| self.system.refused(node, error, cx))?;
                            }

                            // Restore base inputs and accumulate central directional derivative.
                            for (row, &index) in self.unknowns.iter().enumerate() {
                                if inp_r.contains(&index) {
                                    sc.inputs[index] = u[row];
                                }
                            }
                            let inv_2eps = 0.5 / eps;
                            for k in 0..nz_node {
                                output[zr.start + k] += (sc.plus_r[k] - sc.minus_r[k]) * inv_2eps;
                            }
                            for k in 0..n_out {
                                sc.d_outputs[out_r.start + k] +=
                                    (sc.plus_o[k] - sc.minus_o[k]) * inv_2eps;
                            }
                        }
                    }
                }

                // 3. Interface equations: d(u - driver(outputs)) = du - (d driver / d outputs) d_outputs.
                let mut sc = self.scratch.borrow_mut();
                let MonolithicScratch {
                    outputs,
                    d_outputs,
                    grad,
                    ..
                } = &mut **sc;
                for (row, &index) in self.unknowns.iter().enumerate() {
                    self.system.drivers[index].gradient(outputs, grad);
                    let mut d_target = 0.0_f64;
                    for &(src, slope) in grad.iter() {
                        d_target += slope * d_outputs[src];
                    }
                    output[self.n_z + row] = du[row] - d_target;
                }
                for (o_val, &scale) in output.iter_mut().zip(self.row_scale) {
                    *o_val /= scale;
                }
                Ok(())
            }

            fn preconditioner_apply(
                &self,
                x: &[f64],
                _outer_iteration: usize,
                _inner_iteration: usize,
                residual: &[f64],
                output: &mut [f64],
                cx: &Cx<'_>,
            ) -> Result<(), SystemError> {
                output.copy_from_slice(residual);
                let has_field = self
                    .z_offsets
                    .windows(2)
                    .any(|w| w[1] - w[0] > FIELD_PRECOND_MIN_UNKNOWNS);
                if !has_field {
                    return Ok(());
                }
                let u = &x[self.n_z..];
                {
                    let mut sc = self.scratch.borrow_mut();
                    for (row, &index) in self.unknowns.iter().enumerate() {
                        sc.inputs[index] = u[row];
                    }
                }
                for (pos, &node) in self.nodes.iter().enumerate() {
                    let zr = self.z_offsets[pos]..self.z_offsets[pos + 1];
                    let nz = zr.len();
                    if nz <= FIELD_PRECOND_MIN_UNKNOWNS {
                        continue;
                    }
                    let inp_r = self.system.node_inputs(node);
                    let out_len = self.system.node_outputs(node).len();
                    let inv_d = &self.inv_diag[zr.clone()];
                    let z_base = &x[zr.clone()];
                    let old = self.system.accepted[node].as_ref();

                    // Unscale right-hand side so the node block `A = dr/dz` retains its natural
                    // symmetry (e.g. SPD `C + dt K` even across sharp temperature jumps in `row_scale`),
                    // then normalize by `rhs_max` so inner dot products never overflow (> 1e154) or
                    // underflow (< 1e-154) across extreme physical scales.
                    let rhs_max = {
                        let mut sc = self.scratch.borrow_mut();
                        sc.pc_rhs.resize(nz, 0.0);
                        let mut max_v = 0.0_f64;
                        for k in 0..nz {
                            let v = self.row_scale[zr.start + k] * residual[zr.start + k];
                            if !v.is_finite() {
                                max_v = f64::NAN;
                                break;
                            }
                            sc.pc_rhs[k] = v;
                            max_v = max_v.max(v.abs());
                        }
                        if max_v.is_finite() && max_v > 0.0 {
                            let inv = 1.0 / max_v;
                            if inv.is_finite() {
                                for v in &mut sc.pc_rhs {
                                    *v *= inv;
                                }
                            } else {
                                for v in &mut sc.pc_rhs {
                                    *v /= max_v;
                                }
                            }
                        }
                        max_v
                    };
                    if !rhs_max.is_finite() {
                        continue;
                    }
                    if rhs_max == 0.0 {
                        output[zr].fill(0.0);
                        continue;
                    }
                    let rhs_norm2 = {
                        let sc = self.scratch.borrow();
                        dot_slice(&sc.pc_rhs, &sc.pc_rhs)
                    };
                    let rhs_norm = rhs_norm2.sqrt();
                    let target_tol = 1.0e-6 * rhs_norm;

                    // 1. Matrix-free diagonally preconditioned Conjugate Gradient (SPD path).
                    let max_cg = (2 * nz).min(512);
                    let mut cg_ok = true;
                    let mut best_norm = rhs_norm;
                    let mut have_best = false;
                    {
                        let mut sc = self.scratch.borrow_mut();
                        sc.pc_x.resize(nz, 0.0);
                        sc.pc_x.fill(0.0);
                        sc.pc_r.resize(nz, 0.0);
                        sc.pc_z.resize(nz, 0.0);
                        sc.pc_p.resize(nz, 0.0);
                        sc.pc_ap.resize(nz, 0.0);
                        sc.pc_rh.resize(nz, 0.0);
                        sc.pc_v.resize(nz, 0.0);
                        sc.pc_best.resize(nz, 0.0);
                        sc.plus_o.resize(out_len, 0.0);
                        let MonolithicScratch {
                            pc_rhs,
                            pc_r,
                            pc_z,
                            pc_p,
                            ..
                        } = &mut **sc;
                        pc_r.copy_from_slice(pc_rhs);
                        for k in 0..nz {
                            let zk = inv_d[k] * pc_r[k];
                            pc_z[k] = zk;
                            pc_p[k] = zk;
                        }
                    }
                    let mut rz = {
                        let sc = self.scratch.borrow();
                        dot_slice(&sc.pc_r, &sc.pc_z)
                    };
                    if !(rz.is_finite() && rz > 0.0) {
                        cg_ok = false;
                    }
                    for it in 0..max_cg {
                        if !cg_ok {
                            break;
                        }
                        cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
                        self.charge(nz as u64)?;
                        let apply_res = {
                            let mut sc = self.scratch.borrow_mut();
                            let MonolithicScratch {
                                inputs,
                                pc_p,
                                pc_ap,
                                plus_o,
                                ..
                            } = &mut **sc;
                            self.system.nodes[node].stage_jvp_z(
                                old,
                                self.dt_s,
                                &inputs[inp_r.clone()],
                                z_base,
                                pc_p,
                                pc_ap,
                                &mut plus_o[..out_len],
                                cx,
                            )
                        };
                        if apply_res.is_err() {
                            if cx.checkpoint().is_err() {
                                return Err(SystemError::Cancelled);
                            }
                            cg_ok = false;
                            break;
                        }
                        let mut sc = self.scratch.borrow_mut();
                        let p_norm = norm2_slice(&sc.pc_p);
                        let ap_norm = norm2_slice(&sc.pc_ap);
                        // Zero-extra-matvec scale-invariant symmetry check comparing iter 0 & iter 1.
                        if it == 0 {
                            let MonolithicScratch {
                                pc_p,
                                pc_ap,
                                pc_rh,
                                pc_v,
                                ..
                            } = &mut **sc;
                            pc_rh.copy_from_slice(pc_p);
                            pc_v.copy_from_slice(pc_ap);
                        } else if it == 1 {
                            let lhs = dot_slice(&sc.pc_p, &sc.pc_v);
                            let rhs_d = dot_slice(&sc.pc_rh, &sc.pc_ap);
                            let p0_norm = norm2_slice(&sc.pc_rh);
                            let ap0_norm = norm2_slice(&sc.pc_v);
                            let sym_scale = (p_norm * ap0_norm).max(p0_norm * ap_norm);
                            if !lhs.is_finite()
                                || !rhs_d.is_finite()
                                || (sym_scale.is_finite()
                                    && sym_scale > 0.0
                                    && (lhs - rhs_d).abs() > 1.0e-5 * sym_scale)
                            {
                                cg_ok = false;
                                break;
                            }
                        }
                        let pap = dot_slice(&sc.pc_p, &sc.pc_ap);
                        if !(pap.is_finite()
                            && p_norm.is_finite()
                            && ap_norm.is_finite()
                            && p_norm > 0.0
                            && ap_norm > 0.0
                            && pap > 1.0e-15 * p_norm * ap_norm)
                        {
                            cg_ok = false;
                            break;
                        }
                        let alpha = rz / pap;
                        if !alpha.is_finite() {
                            cg_ok = false;
                            break;
                        }
                        let MonolithicScratch {
                            pc_x,
                            pc_r,
                            pc_z,
                            pc_p,
                            pc_ap,
                            pc_best,
                            ..
                        } = &mut **sc;
                        let mut r_n2 = 0.0_f64;
                        let mut rz_new = 0.0_f64;
                        for k in 0..nz {
                            pc_x[k] += alpha * pc_p[k];
                            let rk = pc_r[k] - alpha * pc_ap[k];
                            pc_r[k] = rk;
                            r_n2 += rk * rk;
                            let zk = inv_d[k] * rk;
                            pc_z[k] = zk;
                            rz_new += rk * zk;
                        }
                        let r_norm = r_n2.sqrt();
                        if !r_norm.is_finite() || r_norm > 1.0e6 * rhs_norm {
                            cg_ok = false;
                            break;
                        }
                        if r_norm < best_norm {
                            best_norm = r_norm;
                            pc_best.copy_from_slice(pc_x);
                            have_best = true;
                        }
                        if r_norm <= target_tol {
                            break;
                        }
                        if !(rz_new.is_finite() && rz_new > 0.0) {
                            cg_ok = false;
                            break;
                        }
                        let beta = rz_new / rz;
                        if !beta.is_finite() {
                            cg_ok = false;
                            break;
                        }
                        for k in 0..nz {
                            pc_p[k] = pc_z[k] + beta * pc_p[k];
                        }
                        rz = rz_new;
                    }

                    // 2. Right-Jacobi BiCGSTAB fallback for nonsymmetric or indefinite field blocks.
                    if !cg_ok && best_norm > target_tol {
                        let max_bicg = (nz / 2).clamp(64, 256);
                        {
                            let mut sc = self.scratch.borrow_mut();
                            sc.pc_x.fill(0.0);
                            sc.pc_s.resize(nz, 0.0);
                            sc.pc_t.resize(nz, 0.0);
                            let MonolithicScratch {
                                pc_rhs,
                                pc_r,
                                pc_rh,
                                pc_p,
                                pc_v,
                                ..
                            } = &mut **sc;
                            pc_r.copy_from_slice(pc_rhs);
                            pc_rh.copy_from_slice(pc_rhs);
                            pc_p.fill(0.0);
                            pc_v.fill(0.0);
                        }
                        let mut rho_prev = 1.0_f64;
                        let mut alpha = 1.0_f64;
                        let mut omega = 1.0_f64;
                        for _it in 0..max_bicg {
                            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
                            let rho = {
                                let sc = self.scratch.borrow();
                                dot_slice(&sc.pc_rh, &sc.pc_r)
                            };
                            if !(rho.is_finite() && rho.abs() > 1.0e-30 * rhs_norm2) {
                                break;
                            }
                            let beta = (rho / rho_prev) * (alpha / omega);
                            if !beta.is_finite() {
                                break;
                            }
                            {
                                let mut sc = self.scratch.borrow_mut();
                                let MonolithicScratch {
                                    pc_r,
                                    pc_p,
                                    pc_v,
                                    pc_z,
                                    ..
                                } = &mut **sc;
                                for k in 0..nz {
                                    let pk = pc_r[k] + beta * (pc_p[k] - omega * pc_v[k]);
                                    pc_p[k] = pk;
                                    pc_z[k] = inv_d[k] * pk;
                                }
                            }
                            self.charge(nz as u64)?;
                            let ok1 = {
                                let mut sc = self.scratch.borrow_mut();
                                let MonolithicScratch {
                                    inputs,
                                    pc_z,
                                    pc_v,
                                    plus_o,
                                    ..
                                } = &mut **sc;
                                self.system.nodes[node]
                                    .stage_jvp_z(
                                        old,
                                        self.dt_s,
                                        &inputs[inp_r.clone()],
                                        z_base,
                                        pc_z,
                                        pc_v,
                                        &mut plus_o[..out_len],
                                        cx,
                                    )
                                    .is_ok()
                            };
                            if !ok1 {
                                if cx.checkpoint().is_err() {
                                    return Err(SystemError::Cancelled);
                                }
                                break;
                            }
                            let (rh_v, v_norm) = {
                                let sc = self.scratch.borrow();
                                (dot_slice(&sc.pc_rh, &sc.pc_v), norm2_slice(&sc.pc_v))
                            };
                            if !(rh_v.is_finite()
                                && v_norm.is_finite()
                                && v_norm > 0.0
                                && rh_v.abs() > 1.0e-15 * rhs_norm * v_norm)
                            {
                                break;
                            }
                            alpha = rho / rh_v;
                            if !alpha.is_finite() {
                                break;
                            }
                            let s_norm = {
                                let mut sc = self.scratch.borrow_mut();
                                let MonolithicScratch {
                                    pc_r,
                                    pc_v,
                                    pc_s,
                                    pc_z,
                                    pc_x,
                                    pc_best,
                                    ..
                                } = &mut **sc;
                                let mut sn2 = 0.0_f64;
                                for k in 0..nz {
                                    let sk = pc_r[k] - alpha * pc_v[k];
                                    pc_s[k] = sk;
                                    sn2 += sk * sk;
                                }
                                let sn = sn2.sqrt();
                                if sn.is_finite() && sn < best_norm {
                                    best_norm = sn;
                                    for k in 0..nz {
                                        pc_best[k] = pc_x[k] + alpha * pc_z[k];
                                    }
                                    have_best = true;
                                }
                                sn
                            };
                            if !s_norm.is_finite() || s_norm <= target_tol {
                                break;
                            }
                            {
                                let mut sc = self.scratch.borrow_mut();
                                let MonolithicScratch { pc_s, pc_ap, .. } = &mut **sc;
                                for k in 0..nz {
                                    pc_ap[k] = inv_d[k] * pc_s[k];
                                }
                            }
                            self.charge(nz as u64)?;
                            let ok2 = {
                                let mut sc = self.scratch.borrow_mut();
                                let MonolithicScratch {
                                    inputs,
                                    pc_ap,
                                    pc_t,
                                    plus_o,
                                    ..
                                } = &mut **sc;
                                self.system.nodes[node]
                                    .stage_jvp_z(
                                        old,
                                        self.dt_s,
                                        &inputs[inp_r.clone()],
                                        z_base,
                                        pc_ap,
                                        pc_t,
                                        &mut plus_o[..out_len],
                                        cx,
                                    )
                                    .is_ok()
                            };
                            if !ok2 {
                                if cx.checkpoint().is_err() {
                                    return Err(SystemError::Cancelled);
                                }
                                break;
                            }
                            let (ts, tt, t_norm) = {
                                let sc = self.scratch.borrow();
                                (
                                    dot_slice(&sc.pc_t, &sc.pc_s),
                                    dot_slice(&sc.pc_t, &sc.pc_t),
                                    norm2_slice(&sc.pc_t),
                                )
                            };
                            if !(t_norm.is_finite() && t_norm > 0.0) {
                                break;
                            }
                            omega = if tt.is_finite() && tt > 0.0 && ts.is_finite() {
                                ts / tt
                            } else {
                                // Overflow- and subnormal-safe fallback when `dot(t, t)` or
                                // `dot(t, s)` overflows (> 1e154) or underflows to 0 (< 1e-154).
                                let sc = self.scratch.borrow();
                                let inv_t = 1.0 / t_norm;
                                let scaled_ts: f64 = if inv_t.is_finite() {
                                    sc.pc_t
                                        .iter()
                                        .zip(&sc.pc_s)
                                        .map(|(&ti, &si)| (ti * inv_t) * si)
                                        .sum()
                                } else {
                                    sc.pc_t
                                        .iter()
                                        .zip(&sc.pc_s)
                                        .map(|(&ti, &si)| (ti / t_norm) * si)
                                        .sum()
                                };
                                scaled_ts / t_norm
                            };
                            if !(omega.is_finite()
                                && omega != 0.0
                                && (omega * t_norm).abs() > 1.0e-15 * s_norm)
                            {
                                break;
                            }
                            let r_norm = {
                                let mut sc = self.scratch.borrow_mut();
                                let MonolithicScratch {
                                    pc_x,
                                    pc_z,
                                    pc_ap,
                                    pc_s,
                                    pc_t,
                                    pc_r,
                                    pc_best,
                                    ..
                                } = &mut **sc;
                                let mut rn2 = 0.0_f64;
                                for k in 0..nz {
                                    pc_x[k] += alpha * pc_z[k] + omega * pc_ap[k];
                                    let rk = pc_s[k] - omega * pc_t[k];
                                    pc_r[k] = rk;
                                    rn2 += rk * rk;
                                }
                                let rn = rn2.sqrt();
                                if rn.is_finite() && rn < best_norm {
                                    best_norm = rn;
                                    pc_best.copy_from_slice(pc_x);
                                    have_best = true;
                                }
                                rn
                            };
                            if !r_norm.is_finite() || r_norm <= target_tol {
                                break;
                            }
                            rho_prev = rho;
                        }
                    }

                    if have_best && best_norm < rhs_norm {
                        let sc = self.scratch.borrow();
                        if sc.pc_best.iter().all(|&v| (v * rhs_max).is_finite()) {
                            for k in 0..nz {
                                output[zr.start + k] = sc.pc_best[k] * rhs_max;
                            }
                        }
                    }
                }
                // Match the field block's `A^{-1} D_r` right-preconditioning on interface rows:
                // each row is `(u - target) / row_scale = 0`, whose diagonal is `1 / row_scale`.
                // Scaling `output[n_z + row]` by `row_scale` restores unit diagonal and keeps
                // FGMRES well-conditioned on high-power (MW/GW/1e80) coupled thermal blocks.
                for row in 0..self.unknowns.len() {
                    let idx = self.n_z + row;
                    let scaled = residual[idx] * self.row_scale[idx];
                    if scaled.is_finite() {
                        output[idx] = scaled;
                    }
                }
                Ok(())
            }
        }

        let prec = self.block_precisions[block];
        let eps = prec.epsilon();
        let rel_tol = self.config.relative_tolerance.max(ROUNDING_UNITS * eps);
        let mono_cfg = self.monolithic_config();
        let field_floor = if has_field_node {
            ROUNDING_UNITS * eps * (total_dim as f64).sqrt()
        } else {
            0.0
        };
        let mono_abs_tol = if prec == BlockPrecision::F64 {
            mono_cfg
                .absolute_tolerance
                .max(self.config.absolute_tolerance)
                .max(field_floor)
        } else {
            mono_cfg
                .absolute_tolerance
                .max(self.config.absolute_tolerance)
                .max(ROUNDING_UNITS * eps)
                .max(field_floor)
        };
        let mono_rel_tol = if has_field_node && mono_cfg.relative_tolerance == 0.0 {
            1.0e-13
        } else {
            mono_cfg.relative_tolerance
        };
        let nk_cfg = NewtonKrylovConfig {
            absolute_tolerance: mono_abs_tol,
            relative_tolerance: mono_rel_tol,
            linear_restart: mono_cfg.linear_restart.max(total_dim).min(64),
            max_linear_cycles: mono_cfg.max_linear_cycles,
            forcing_minimum: 1.0e-13,
            forcing_maximum: 1.0e-6,
            ..NewtonKrylovConfig::default()
        };

        let eval_start = self.step_tracker.evaluations;
        let base_evals = self.step_tracker.evaluations;
        let base_work = self.step_tracker.work_units;
        scratch.inputs.clone_from(&self.inputs);
        scratch.outputs.clone_from(&self.outputs);
        scratch.d_outputs.resize(self.outputs.len(), 0.0);
        scratch.d_outputs.fill(0.0);
        scratch.evals = 0;
        scratch.work_units = 0;
        scratch.last_linf = f64::NAN;
        let problem = MonolithicProblem {
            system: self,
            block,
            nodes,
            unknowns,
            z_offsets,
            row_scale,
            inv_diag,
            n_z,
            dt_s,
            base_evals,
            base_work,
            scratch: RefCell::new(&mut *scratch),
        };

        let max_iters = mono_cfg
            .max_iterations
            .min(self.config.max_iterations as usize);
        let solved = solve_fallible_newton_krylov_reuse(
            &problem, x0, nk_cfg, max_iters, solver, cx,
        );
        let (spent_evals, spent_work) = {
            let sc = problem.scratch.borrow();
            (sc.evals, sc.work_units)
        };
        drop(problem);
        self.step_tracker.evaluations = self.step_tracker.evaluations.saturating_add(spent_evals);
        self.step_tracker.work_units = self.step_tracker.work_units.saturating_add(spent_work);

        let mut iters_u32 = {
            let sol = match solved {
                Ok(sol) => sol,
                Err(FallibleNewtonError::Cancelled) => return Err(SystemError::Cancelled),
                Err(FallibleNewtonError::Problem(err)) => return Err(err),
                Err(_) => {
                    return Err(SystemError::Singular {
                        nodes: self.names_of(nodes),
                    });
                }
            };
            let iters = u32::try_from(sol.report.iterations).unwrap_or(u32::MAX);
            if !sol.report.converged {
                let mut worst_row = 0usize;
                let mut worst_abs = -1.0_f64;
                for row in 0..m {
                    let r = sol.residual[n_z + row] * row_scale[n_z + row];
                    work.residual[row] = r;
                    if r.abs() > worst_abs {
                        worst_abs = r.abs();
                        worst_row = row;
                    }
                }
                let l2 = sol
                    .residual
                    .iter()
                    .zip(row_scale.iter())
                    .map(|(&v, &s)| {
                        let u = v * s;
                        u * u
                    })
                    .sum::<f64>()
                    .sqrt();
                let linf = sol
                    .residual
                    .iter()
                    .zip(row_scale.iter())
                    .fold(0.0_f64, |a, (&v, &s)| a.max((v * s).abs()));
                self.record_block_diag(BlockStepDiagnostic {
                    block,
                    mode,
                    iterations: iters,
                    evaluations: self.step_tracker.evaluations - eval_start,
                    residual_l2: l2,
                    residual_linf: linf,
                });
                return Err(self.not_converged(nodes, unknowns, &work.residual, iters, worst_row));
            }
            x0.copy_from_slice(&sol.x);
            iters
        };

        // Publish converged u, polish scalar stage residuals, and re-verify
        // every interface residual before calling `stage_accept`. If the
        // initial `row_scale` (unit floor or prior-step magnitude) let any
        // small-scale or zero-target interface wire stop above its own wire
        // tolerance (`relative_tolerance * group_scale + allow`), run one
        // warm-started refinement pass scaled to those wire tolerances,
        // seeding exact-zero targets from zero.
        let (mut l2_sq, mut linf, mut worst, mut post_ok) = (0.0, 0.0_f64, (0_usize, 0.0), true);
        for refine_pass in 0..2 {
            for (row, &index) in unknowns.iter().enumerate() {
                self.inputs[index] = self.quantize_block_input(prec, index, x0[n_z + row]);
            }
            for (pos, &node) in nodes.iter().enumerate() {
                let (zr, inp_r, out_r) = (
                    z_offsets[pos]..z_offsets[pos + 1],
                    self.node_inputs(node),
                    self.node_outputs(node),
                );
                let old = self.accepted[node].as_ref();
                r_tmp.resize(zr.len(), 0.0);
                let (inp, out) = (&self.inputs[inp_r], &mut self.outputs[out_r.clone()]);
                self.nodes[node]
                    .stage_residual(old, dt_s, inp, &x0[zr.clone()], r_tmp, out, cx)
                    .map_err(|error| self.refused(node, error, cx))?;
                if zr.len() == 1 && r_tmp[0] != 0.0 {
                    let mut z_val = x0[zr.start];
                    let out_buf = &mut scratch.outputs[out_r.clone()];
                    out_buf.copy_from_slice(&self.outputs[out_r.clone()]);
                    scratch.plus_o.resize(out_buf.len(), 0.0);
                    scratch.minus_o.resize(out_buf.len(), 0.0);
                    self.polish_scalar_stage(
                        node,
                        dt_s,
                        &mut z_val,
                        &mut r_tmp[0],
                        out_buf,
                        &mut scratch.plus_o,
                        &mut scratch.minus_o,
                        cx,
                    )?;
                    x0[zr.start] = z_val;
                    self.outputs[out_r].copy_from_slice(out_buf);
                }
            }

            let power_scale = self.monolithic_interface_scales(
                nodes, unknowns, dt_s, work, u_rounding, grad, d_in, d_out, cx,
            )?;
            (l2_sq, linf, worst, post_ok) = (0.0, 0.0_f64, (0_usize, 0.0), true);
            let mut needs_refine = false;
            for (row, &index) in unknowns.iter().enumerate() {
                let target = self.drivers[index].value(&self.outputs, &self.boundary_values);
                let res = self.inputs[index] - target;
                work.residual[row] = res;
                l2_sq += res * res;
                linf = linf.max(res.abs());
                let group_scale = work.group_scale[self.input_group[index]];
                let mut allow = self.config.absolute_tolerance
                    + ROUNDING_UNITS * eps * u_rounding[row].max(group_scale);
                if self.input_is_energy_rate[index] {
                    allow += ROUNDING_UNITS * eps * power_scale;
                }
                self.input_allowance[index] = allow;
                let wire_tol = rel_tol * group_scale + allow;
                if refine_pass == 0
                    && res.abs() > wire_tol
                    && ((target == 0.0 && !self.input_is_temperature[index])
                        || (mono_abs_tol > 0.0
                            && wire_tol < mono_abs_tol * row_scale[n_z + row]))
                {
                    needs_refine = true;
                }
                let allowed = wire_tol.max(mono_abs_tol * row_scale[n_z + row]);
                let excess = res.abs() - allowed;
                if !(excess <= 0.0) {
                    post_ok = false;
                    if !(excess <= worst.1) {
                        worst = (row, excess);
                    }
                }
            }

            if refine_pass != 0 || !needs_refine {
                break;
            }
            let max_iface_scale = row_scale[n_z..]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
                .max(1.0);
            // Keep mixed-scale conditioning bounded at 1e-9 of the largest active wire,
            // while allowing blocks whose wires are ALL uniformly near zero (e.g. stationary
            // equilibrium at ~1e-27) to tighten proportionally without overflowing FGMRES norms.
            let max_wire_scale = unknowns
                .iter()
                .map(|&index| work.group_scale[self.input_group[index]])
                .fold(0.0_f64, f64::max);
            let ref_ceiling = if max_wire_scale > 0.0 && max_wire_scale < max_iface_scale {
                max_wire_scale
            } else {
                max_iface_scale
            };
            let min_ref_scale = (ref_ceiling * 1.0e-9).max(1.0e-120);
            ref_x0.clone_from(x0);
            ref_scale.clone_from(row_scale);
            let mut snapped_zero = false;
            let mut tightened = false;
            for (row, &index) in unknowns.iter().enumerate() {
                let target = self.drivers[index].value(&self.outputs, &self.boundary_values);
                let wire_tol = self.config.relative_tolerance
                    * work.group_scale[self.input_group[index]]
                    + self.input_allowance[index];
                if target == 0.0
                    && work.residual[row].abs() > wire_tol
                    && !self.input_is_temperature[index]
                {
                    ref_x0[n_z + row] = 0.0;
                    snapped_zero = true;
                }
                if mono_cfg.absolute_tolerance > 0.0 {
                    let target_scale =
                        (wire_tol / mono_cfg.absolute_tolerance).max(min_ref_scale);
                    if target_scale.is_finite()
                        && target_scale > 0.0
                        && target_scale < ref_scale[n_z + row]
                    {
                        ref_scale[n_z + row] = target_scale;
                        tightened = true;
                    }
                }
            }
            if !tightened && !snapped_zero {
                break;
            }
            if base_ok {
                for (row, &index) in unknowns.iter().enumerate() {
                    self.drivers[index].gradient(&self.outputs, grad);
                    for (pos, probe) in one_probe.iter().enumerate() {
                        let Some(slope) = probe else {
                            continue;
                        };
                        let out_r = self.node_outputs(nodes[pos]);
                        let d_out = &one_outputs[out_r.clone()];
                        let reach = grad
                            .iter()
                            .filter(|(src, _)| out_r.contains(src))
                            .map(|&(src, g)| g * d_out[src - out_r.start])
                            .sum::<f64>()
                            .abs();
                        let s = slope * ref_scale[n_z + row] / reach;
                        let at = z_offsets[pos];
                        if s.is_finite() && s > 0.0 && s < ref_scale[at] {
                            ref_scale[at] = s;
                        }
                    }
                }
            }
            let ref_nk_cfg = NewtonKrylovConfig {
                forcing_maximum: if self.config.relative_tolerance < 1.0e-12 {
                    1.0e-8
                } else {
                    nk_cfg.forcing_maximum
                },
                ..nk_cfg
            };
            scratch.inputs.clone_from(&self.inputs);
            scratch.outputs.clone_from(&self.outputs);
            scratch.d_outputs.resize(self.outputs.len(), 0.0);
            scratch.d_outputs.fill(0.0);
            scratch.evals = 0;
            scratch.work_units = 0;
            scratch.last_linf = f64::NAN;
            let ref_problem = MonolithicProblem {
                system: self,
                block,
                nodes,
                unknowns,
                z_offsets,
                row_scale: ref_scale,
                inv_diag,
                n_z,
                dt_s,
                base_evals: self.step_tracker.evaluations,
                base_work: self.step_tracker.work_units,
                scratch: RefCell::new(&mut *scratch),
            };
            let rem_iters = max_iters.saturating_sub(iters_u32 as usize).max(1);
            let refined = solve_fallible_newton_krylov_reuse(
                &ref_problem,
                ref_x0,
                ref_nk_cfg,
                rem_iters,
                solver,
                cx,
            );
            let (ref_evals, ref_work) = {
                let sc = ref_problem.scratch.borrow();
                (sc.evals, sc.work_units)
            };
            drop(ref_problem);
            self.step_tracker.evaluations = self.step_tracker.evaluations.saturating_add(ref_evals);
            self.step_tracker.work_units = self.step_tracker.work_units.saturating_add(ref_work);
            match refined {
                Ok(ref_sol) if ref_sol.report.converged => {
                    let ref_iters = u32::try_from(ref_sol.report.iterations).unwrap_or(u32::MAX);
                    iters_u32 = iters_u32.saturating_add(ref_iters);
                    x0.copy_from_slice(&ref_sol.x);
                    row_scale.copy_from_slice(ref_scale);
                }
                Err(FallibleNewtonError::Cancelled) => return Err(SystemError::Cancelled),
                Err(FallibleNewtonError::Problem(err)) => return Err(err),
                Ok(_) | Err(_) => break,
            }
        }
        self.record_block_diag(BlockStepDiagnostic {
            block,
            mode,
            iterations: iters_u32,
            evaluations: self.step_tracker.evaluations - eval_start,
            residual_l2: l2_sq.sqrt(),
            residual_linf: linf,
        });
        if !post_ok {
            return Err(self.not_converged(nodes, unknowns, &work.residual, iters_u32, worst.0));
        }

        for (pos, &node) in nodes.iter().enumerate() {
            let (zr, inp_r) = (z_offsets[pos]..z_offsets[pos + 1], self.node_inputs(node));
            let (old, cand) = (self.accepted[node].as_ref(), self.candidate[node].as_mut());
            self.receipts[node] = self.nodes[node]
                .stage_accept(old, dt_s, &self.inputs[inp_r], &x0[zr], cand, cx)
                .map_err(|error| self.refused(node, error, cx))?;
        }
        Ok(Ok(iters_u32))
    }

    #[allow(clippy::too_many_arguments)]
    fn monolithic_interface_scales(
        &self,
        nodes: &[usize],
        unknowns: &[usize],
        dt_s: f64,
        work: &mut BlockWork,
        u_rounding: &mut [f64],
        grad: &mut Vec<(usize, f64)>,
        d_in: &mut Vec<f64>,
        d_out: &mut Vec<f64>,
        cx: &Cx<'_>,
    ) -> Result<f64, SystemError> {
        u_rounding.fill(0.0);
        for &col_index in unknowns {
            let (u_val, node) = (self.inputs[col_index], self.input_owner[col_index]);
            if u_val == 0.0 || !u_val.is_finite() || !self.nodes[node].has_tangent() {
                continue;
            }
            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
            let (inp_r, out_r) = (self.node_inputs(node), self.node_outputs(node));
            let mut any_consumer = false;
            for &row_index in unknowns {
                self.drivers[row_index].gradient(&self.outputs, grad);
                if grad.iter().any(|&(src, slope)| out_r.contains(&src) && slope != 0.0) {
                    any_consumer = true;
                    break;
                }
            }
            if !any_consumer {
                continue;
            }
            d_in.clear();
            d_in.resize(inp_r.len(), 0.0);
            d_in[col_index - inp_r.start] = 1.0;
            d_out.clear();
            d_out.resize(out_r.len(), 0.0);
            let old = self.accepted[node].as_ref();
            match self.nodes[node].jvp(old, dt_s, &self.inputs[inp_r], d_in, d_out, cx) {
                Ok(()) => {}
                Err(_) if cx.checkpoint().is_err() => return Err(SystemError::Cancelled),
                Err(_) => continue,
            }
            for (row, &row_index) in unknowns.iter().enumerate() {
                self.drivers[row_index].gradient(&self.outputs, grad);
                for &(src, slope) in grad.iter() {
                    if out_r.contains(&src) {
                        let c = (slope * d_out[src - out_r.start] * u_val).abs();
                        u_rounding[row] += if c.is_finite() { c } else { 0.0 };
                    }
                }
            }
        }
        work.group_scale.resize(self.group_count, 0.0);
        work.group_scale.fill(0.0);
        for &index in unknowns {
            let g = self.input_group[index];
            let t = self.drivers[index].magnitude(&self.outputs, &self.boundary_values);
            work.group_scale[g] = work.group_scale[g].max(self.inputs[index].abs()).max(t);
        }
        Ok(self.block_power_scale(nodes))
    }

    #[allow(clippy::too_many_arguments)]
    fn polish_scalar_stage(
        &self,
        node: usize,
        dt_s: f64,
        z_val: &mut f64,
        r_val: &mut f64,
        out_buf: &mut [f64],
        dout: &mut [f64],
        cout: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SystemError> {
        let (inp, old) = (
            &self.inputs[self.node_inputs(node)],
            self.accepted[node].as_ref(),
        );
        let (mut dr, mut cr) = ([0.0_f64; 1], [0.0_f64; 1]);
        dout.fill(0.0);
        cout.fill(0.0);
        for _ in 0..3 {
            let best_r = r_val.abs();
            if best_r == 0.0 {
                break;
            }
            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
            let z = [*z_val];
            match self.nodes[node].stage_jvp_z(old, dt_s, inp, &z, &[1.0], &mut dr, dout, cx) {
                Ok(()) => {}
                Err(_) if cx.checkpoint().is_err() => return Err(SystemError::Cancelled),
                Err(_) => break,
            }
            let (slope, dz) = (dr[0], -*r_val / dr[0]);
            let cand_z = *z_val + dz;
            let ok = slope.is_finite() && slope != 0.0 && dz.is_finite() && dz != 0.0;
            if !(ok && cand_z.is_finite()) {
                break;
            }
            let res = self.nodes[node].stage_residual(old, dt_s, inp, &[cand_z], &mut cr, cout, cx);
            match res {
                Ok(()) if cr[0].is_finite() && cr[0].abs() < best_r => {
                    (*z_val, *r_val) = (cand_z, cr[0]);
                    out_buf.copy_from_slice(cout);
                }
                Err(_) if cx.checkpoint().is_err() => return Err(SystemError::Cancelled),
                _ => break,
            }
        }
        Ok(())
    }
}
