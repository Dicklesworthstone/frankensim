//! Sparse port-Hamiltonian Component adapter (`Component`, `PortTangent`, `StageResidual`).
//!
//! Wraps [`fs_phs::sparse::SparsePortHamiltonian`] on the composition kernel
//! without constructing any dense `n × n` matrix. The midpoint step
//! `M(dt) (x_1 - x_0) = dt ((J - R) Q x_0 + G u)` with `M(dt) = I - (dt/2)(J - R)Q`
//! and its exact transpose `M(dt)^T` are solved matrix-free through `fs-solver`'s
//! cancellable FGMRES. Every port energy, physical dissipation, and entropy term
//! closes the First and Second Laws identically to solver tolerance.

use core::cell::{Cell, RefCell};

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_phs::arithmetic_rounding_floor;
use fs_phs::sparse::{SparsePhsError, SparsePhsSolveConfig, SparsePortHamiltonian};
use fs_ports::StableId;
use fs_ports::component::{
    Carrier, Class, Component, EndOfStep, PortLayout, PortRole, PortSpec, PortTangent, Proposal,
    Receipt, StageResidual,
};
use fs_solver::{FgmresState, LinearOp, OperatorApplyError, SolverRunProgress, norm2};
use fs_sparse::precond::IdentityPrecond;

/// Component adapter over a [`SparsePortHamiltonian`] with `m` scalar power
/// ports followed by a mandatory thermal `heat` outlet (`PortRole::EffortIn`).
///
/// The port map is [`Class::Smooth`] because resistance heat `-e_mid^T R e_mid`
/// is quadratic in inputs. [`PortTangent`] computes exact matrix-free JVPs and
/// VJPs via primal and transposed sparse Krylov solves; [`StageResidual`]
/// exposes the midpoint residual `r(x_1) = 0`, its exact `jvp_z`, and its exact
/// reverse-mode `vjp_z` without any inner linear solve.
pub struct SparsePortHamiltonianComponent {
    system: SparsePortHamiltonian,
    ports: Vec<PortSpec>,
    config: SparsePhsSolveConfig,
}

impl SparsePortHamiltonianComponent {
    /// Admit a [`SparsePortHamiltonian`] and its scalar power-port declarations.
    ///
    /// # Errors
    /// Refuses invalid solve configuration, wrong port count, non-power or
    /// non-scalar ports, field metrics, duplicate port identifiers, or a power
    /// port named `heat` (reserved for the mandatory thermal outlet).
    pub fn new(
        system: SparsePortHamiltonian,
        mut power_ports: Vec<PortSpec>,
        config: SparsePhsSolveConfig,
    ) -> Result<Self, SparsePhsError> {
        config.validate()?;
        if power_ports.len() != system.port_dim()
            || power_ports.iter().any(|port| {
                !matches!(port.carrier(), Carrier::Power(_))
                    || !matches!(port.role(), PortRole::EffortIn | PortRole::FlowIn)
                    || port.width() != 1
                    || port.field_metric().is_some()
                    || port.id().as_str() == "heat"
            })
        {
            return Err(SparsePhsError::Invalid {
                what: "one ordinary scalar power port per native input; heat is reserved",
            });
        }
        let heat_id = StableId::new("heat").map_err(|error| SparsePhsError::PortContract {
            detail: format!("{error:?}"),
        })?;
        let heat = PortSpec::heat(heat_id, PortRole::EffortIn).map_err(|error| {
            SparsePhsError::PortContract {
                detail: error.to_string(),
            }
        })?;
        power_ports.push(heat);
        PortLayout::new(&power_ports).map_err(|error| SparsePhsError::PortContract {
            detail: error.to_string(),
        })?;
        Ok(Self {
            system,
            ports: power_ports,
            config,
        })
    }

    /// Borrow the admitted [`SparsePortHamiltonian`].
    #[must_use]
    pub fn system(&self) -> &SparsePortHamiltonian {
        &self.system
    }

    /// Active Krylov solve controls.
    #[must_use]
    pub const fn config(&self) -> SparsePhsSolveConfig {
        self.config
    }

    /// Solve the midpoint stage equations `r(x_1) = 0` for the converged end
    /// state `x_1` using the exact same sparse Krylov path as
    /// [`Component::propose`].
    ///
    /// # Errors
    /// Returns any validation, cancellation, or Krylov convergence refusal.
    pub fn solve_stage(
        &self,
        old: &[f64],
        dt_s: f64,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, SparsePhsError> {
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        self.validate_inputs(old, dt_s, inputs)?;
        let m = self.system.port_dim();
        let n = self.system.state_dim();
        let mut rhs = vec![0.0; n];
        self.system.midpoint_rhs(old, dt_s, &inputs[..m], &mut rhs)?;
        let dx = self.solve_midpoint_linear(dt_s, &rhs, false, cx)?;
        let mut next = vec![0.0; n];
        for i in 0..n {
            next[i] = old[i] + dx[i];
            if !next[i].is_finite() {
                return Err(SparsePhsError::NonFinite {
                    what: "candidate state",
                });
            }
        }
        Ok(next)
    }

    fn validate_state(&self, state: &[f64]) -> Result<(), SparsePhsError> {
        if state.len() != self.system.state_dim() {
            return Err(SparsePhsError::Dimension {
                what: "state length does not match sparse PHS dimension",
            });
        }
        if state.iter().any(|value| !value.is_finite()) {
            return Err(SparsePhsError::NonFinite { what: "state" });
        }
        Ok(())
    }

    fn validate_inputs(
        &self,
        old: &[f64],
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(), SparsePhsError> {
        let m = self.system.port_dim();
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != m + 1
            || inputs.iter().any(|value| !value.is_finite())
            || inputs[m] <= 0.0
        {
            return Err(SparsePhsError::Invalid {
                what: "positive duration, complete finite ports, and positive temperature required",
            });
        }
        self.validate_state(old)
    }

    fn solve_midpoint_linear(
        &self,
        dt_s: f64,
        rhs: &[f64],
        transpose: bool,
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, SparsePhsError> {
        let n = self.system.state_dim();
        if rhs.len() != n {
            return Err(SparsePhsError::Dimension {
                what: "linear system RHS length",
            });
        }
        if rhs.iter().any(|value| !value.is_finite()) {
            return Err(SparsePhsError::NonFinite {
                what: "linear system RHS",
            });
        }
        if rhs.iter().all(|&value| value == 0.0) {
            return Ok(vec![0.0; n]);
        }
        let op = MidpointLinearOp {
            system: &self.system,
            dt_s,
            transpose,
            failed: Cell::new(false),
            failure: RefCell::new(None),
        };
        let restart = self.config.restart.min(n).max(1);
        let target_tol = self.config.tolerance.min(4.0 * f64::EPSILON);
        let mut solver = FgmresState::new(rhs, restart);
        let run = solver.run_cancellable(
            &op,
            &IdentityPrecond,
            rhs,
            target_tol,
            self.config.max_cycles,
            cx,
        );
        if let Some(error) = op.failure.borrow_mut().take() {
            return Err(error);
        }
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        match run.progress {
            SolverRunProgress::Complete => {}
            SolverRunProgress::Paused => return Err(SparsePhsError::Cancelled),
            SolverRunProgress::CallbackPanicked(_) => {
                return Err(SparsePhsError::Invalid {
                    what: "Krylov callback panicked",
                });
            }
            SolverRunProgress::OperatorFailed(_) => {
                return Err(SparsePhsError::Invalid {
                    what: "Krylov sparse operator apply failed",
                });
            }
            SolverRunProgress::DimensionMismatch { .. } => {
                return Err(SparsePhsError::Dimension {
                    what: "Krylov dimension mismatch",
                });
            }
        }
        if !run.report.rel_residual.is_finite() || run.report.rel_residual > self.config.tolerance {
            return Err(SparsePhsError::SolveDidNotConverge {
                residual: run.report.rel_residual,
                tolerance: self.config.tolerance,
            });
        }
        if solver.x.iter().any(|value| !value.is_finite()) {
            return Err(SparsePhsError::NonFinite {
                what: "Krylov solution",
            });
        }
        Ok(solver.x)
    }

    fn evaluate_stage_outputs(
        &self,
        old: &[f64],
        next: &[f64],
        outputs: &mut [f64],
    ) -> Result<Vec<f64>, SparsePhsError> {
        let n = self.system.state_dim();
        let m = self.system.port_dim();
        if outputs.len() != m + 1 {
            return Err(SparsePhsError::Dimension {
                what: "component output buffer length",
            });
        }
        let mid: Vec<f64> = old.iter().zip(next).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let mut e_mid = vec![0.0; n];
        self.system.effort_into(&mid, &mut e_mid)?;
        let mut y_mid = vec![0.0; m];
        self.system.output_from_effort_into(&e_mid, &mut y_mid)?;
        let diss_rate = self.system.dissipation_rate(&e_mid)?;
        let heat_rate = -diss_rate;
        if !heat_rate.is_finite() {
            return Err(SparsePhsError::NonFinite {
                what: "heat port output",
            });
        }
        outputs[..m].copy_from_slice(&y_mid);
        outputs[m] = heat_rate;
        Ok(e_mid)
    }

    fn build_receipt(
        &self,
        old: &[f64],
        next: &[f64],
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(Receipt, Vec<f64>), SparsePhsError> {
        let n = self.system.state_dim();
        let m = self.system.port_dim();
        let energy_old = self.system.hamiltonian(old)?;
        let energy_new = self.system.hamiltonian(next)?;
        let delta_h = self.system.delta_hamiltonian_polarized(old, next)?;

        let mut outputs = vec![0.0; m + 1];
        let e_mid = self.evaluate_stage_outputs(old, next, &mut outputs)?;
        let dissipated = dt_s * (-outputs[m]);
        let supplied: f64 = inputs[..m]
            .iter()
            .zip(&outputs[..m])
            .map(|(&u, &y)| dt_s * (u * y))
            .sum();

        let mut residual_vec = vec![0.0; n];
        self.system
            .midpoint_residual(old, next, dt_s, &inputs[..m], &mut residual_vec)?;
        let residual_norm = norm2(&residual_vec);
        let mut rhs = vec![0.0; n];
        self.system.midpoint_rhs(old, dt_s, &inputs[..m], &mut rhs)?;
        let rhs_norm = norm2(&rhs).max(1.0);
        let state_scale = norm2(old).max(norm2(next)).max(rhs_norm);
        let residual_tol = self.config.tolerance * rhs_norm + 64.0 * f64::EPSILON * state_scale;

        let work_mag = self.system.port_work_magnitude(&e_mid, &inputs[..m], dt_s)?;
        let quad_mag_old = abs_quad_magnitude(self.system.q(), old);
        let quad_mag_new = abs_quad_magnitude(self.system.q(), next);
        let magnitude = energy_old.abs()
            + energy_new.abs()
            + quad_mag_old
            + quad_mag_new
            + delta_h.abs()
            + supplied.abs()
            + dissipated.abs()
            + work_mag;
        let rounding = arithmetic_rounding_floor(
            32_usize
                .saturating_add(n.saturating_mul(8))
                .saturating_add(m.saturating_mul(8)),
            magnitude,
        );
        let residual_work = norm2(&e_mid) * residual_norm;
        let balance_tol = rounding + residual_work;
        let numerical_loss = supplied - dissipated - delta_h;
        let entropy = dissipated / inputs[m];

        if ![
            dissipated,
            supplied,
            residual_norm,
            residual_tol,
            rounding,
            balance_tol,
            numerical_loss,
            entropy,
        ]
        .iter()
        .all(|value| value.is_finite())
            || dissipated < 0.0
        {
            return Err(SparsePhsError::NonFinite {
                what: "energy/entropy receipt",
            });
        }
        if numerical_loss.abs() > balance_tol {
            return Err(SparsePhsError::Balance {
                defect_j: numerical_loss,
                tolerance_j: balance_tol,
            });
        }
        Ok((
            Receipt {
                stored_change_j: delta_h,
                dissipated_j: dissipated,
                numerical_loss_j: numerical_loss,
                entropy_generated_j_per_k: entropy,
                energy_tolerance_j: rounding,
                residual: residual_norm,
                tolerance: residual_tol,
            },
            outputs,
        ))
    }
}

struct MidpointLinearOp<'a> {
    system: &'a SparsePortHamiltonian,
    dt_s: f64,
    transpose: bool,
    failed: Cell<bool>,
    failure: RefCell<Option<SparsePhsError>>,
}

impl MidpointLinearOp<'_> {
    fn invoke(
        &self,
        x: &[f64],
        y: &mut [f64],
        transposed: bool,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        let result = if transposed {
            self.system
                .apply_midpoint_operator_transpose(self.dt_s, x, y, &mut cancelled)
        } else {
            self.system
                .apply_midpoint_operator(self.dt_s, x, y, &mut cancelled)
        };
        match result {
            Ok(()) => Ok(()),
            Err(SparsePhsError::Cancelled) => Err(OperatorApplyError::Interrupted),
            Err(error) => {
                y.fill(f64::NAN);
                if !self.failed.replace(true) {
                    *self.failure.borrow_mut() = Some(error);
                }
                Ok(())
            }
        }
    }
}

impl LinearOp for MidpointLinearOp<'_> {
    fn n(&self) -> usize {
        self.system.state_dim()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let _ = self.invoke(x, y, self.transpose, || false);
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        let _ = self.invoke(x, y, !self.transpose, || false);
    }

    fn apply_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        self.invoke(x, y, self.transpose, cancelled)
    }

    fn apply_transpose_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        self.invoke(x, y, !self.transpose, cancelled)
    }
}

impl Component for SparsePortHamiltonianComponent {
    type State = Vec<f64>;
    type Error = SparsePhsError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Vec<f64>) -> Result<f64, SparsePhsError> {
        self.validate_state(state)?;
        self.system.hamiltonian(state)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Midpoint
    }

    fn propose(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Vec<f64>,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, SparsePhsError> {
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        let m = self.system.port_dim();
        if outputs.len() != m + 1 {
            return Err(SparsePhsError::Dimension {
                what: "component output buffer length",
            });
        }
        let next = self.solve_stage(old, dt_s, inputs, cx)?;
        let (receipt, out_values) = self.build_receipt(old, &next, dt_s, inputs)?;
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        new.clone_from(&next);
        outputs.copy_from_slice(&out_values);
        Ok(Proposal::Step(receipt))
    }

    fn admit(
        &self,
        old: &Vec<f64>,
        new: &Vec<f64>,
        _receipt: &Receipt,
    ) -> Result<(), SparsePhsError> {
        self.validate_state(old)?;
        self.validate_state(new)
    }

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-couple::sparse_phs::SparsePortHamiltonianComponent",
        state_family: "sparse-port-hamiltonian-state",
        schema_grammar: "the sparse system's state coordinates, f64, in its own order",
        codec_grammar: "coordinate count u64, then each coordinate's IEEE-754 bits",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Vec<f64>, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() || self.system.hamiltonian(state).is_err() {
            return false;
        }
        words.push(state.len() as u64);
        words.extend(state.iter().map(|coordinate| coordinate.to_bits()));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Vec<f64>> {
        let (&count, coordinates) = words.split_first()?;
        if count != coordinates.len() as u64 {
            return None;
        }
        let state: Vec<f64> = coordinates
            .iter()
            .map(|&bits| f64::from_bits(bits))
            .collect();
        self.system.hamiltonian(&state).ok()?;
        Some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.system.identity_words(words);
        words.extend([
            self.config.restart as u64,
            self.config.max_cycles as u64,
            self.config.tolerance.to_bits(),
        ]);
    }
}

impl PortTangent for SparsePortHamiltonianComponent {
    fn jvp(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SparsePhsError> {
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        self.validate_inputs(old, dt_s, inputs)?;
        let n = self.system.state_dim();
        let m = self.system.port_dim();
        if d_inputs.len() != m + 1
            || d_outputs.len() != m + 1
            || d_inputs.iter().any(|value| !value.is_finite())
        {
            return Err(SparsePhsError::Invalid {
                what: "complete finite JVP input/output buffers required",
            });
        }
        let next = self.solve_stage(old, dt_s, inputs, cx)?;
        let mid: Vec<f64> = old.iter().zip(&next).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let mut e_mid = vec![0.0; n];
        self.system.effort_into(&mid, &mut e_mid)?;

        let mut rhs = vec![0.0; n];
        self.system.input_map_into(&d_inputs[..m], &mut rhs)?;
        for value in &mut rhs {
            *value *= dt_s;
        }
        let dx1 = self.solve_midpoint_linear(dt_s, &rhs, false, cx)?;

        let mut de_mid = vec![0.0; n];
        self.system.effort_into(&dx1, &mut de_mid)?;
        for value in &mut de_mid {
            *value *= 0.5;
        }
        let mut dy = vec![0.0; m];
        self.system.output_from_effort_into(&de_mid, &mut dy)?;

        let mut r_sym_e = vec![0.0; n];
        self.system.apply_r_plus_rt(&e_mid, &mut r_sym_e)?;
        let d_heat: f64 = -r_sym_e
            .iter()
            .zip(&de_mid)
            .map(|(&a, &b)| a * b)
            .sum::<f64>();
        if !d_heat.is_finite() {
            return Err(SparsePhsError::NonFinite {
                what: "heat port JVP",
            });
        }
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        d_outputs[..m].copy_from_slice(&dy);
        d_outputs[m] = d_heat;
        Ok(())
    }

    fn vjp(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SparsePhsError> {
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        self.validate_inputs(old, dt_s, inputs)?;
        let n = self.system.state_dim();
        let m = self.system.port_dim();
        if bar_outputs.len() != m + 1
            || bar_inputs.len() != m + 1
            || bar_outputs.iter().any(|value| !value.is_finite())
        {
            return Err(SparsePhsError::Invalid {
                what: "complete finite VJP input/output buffers required",
            });
        }
        let next = self.solve_stage(old, dt_s, inputs, cx)?;
        let mid: Vec<f64> = old.iter().zip(&next).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let mut e_mid = vec![0.0; n];
        self.system.effort_into(&mid, &mut e_mid)?;

        let mut bar_e = vec![0.0; n];
        self.system.input_map_into(&bar_outputs[..m], &mut bar_e)?;
        if bar_outputs[m] != 0.0 {
            let mut r_sym_e = vec![0.0; n];
            self.system.apply_r_plus_rt(&e_mid, &mut r_sym_e)?;
            let bar_heat = bar_outputs[m];
            for (be, &re) in bar_e.iter_mut().zip(&r_sym_e) {
                *be -= bar_heat * re;
            }
        }
        let mut bar_x1 = vec![0.0; n];
        self.system.effort_transpose_into(&bar_e, &mut bar_x1)?;
        for value in &mut bar_x1 {
            *value *= 0.5;
        }
        let lambda = self.solve_midpoint_linear(dt_s, &bar_x1, true, cx)?;
        let mut bar_u = vec![0.0; m];
        self.system.output_from_effort_into(&lambda, &mut bar_u)?;
        for value in &mut bar_u {
            *value *= dt_s;
            if !value.is_finite() {
                return Err(SparsePhsError::NonFinite {
                    what: "port VJP entry",
                });
            }
        }
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        bar_inputs[..m].copy_from_slice(&bar_u);
        bar_inputs[m] = 0.0;
        Ok(())
    }
}

impl StageResidual for SparsePortHamiltonianComponent {
    fn unknowns(&self) -> usize {
        self.system.state_dim()
    }

    fn initial_guess(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), SparsePhsError> {
        self.validate_inputs(old, dt_s, inputs)?;
        if z.len() != self.system.state_dim() {
            return Err(SparsePhsError::Dimension {
                what: "initial_guess buffer length",
            });
        }
        z.copy_from_slice(old);
        Ok(())
    }

    fn residual(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SparsePhsError> {
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        self.validate_inputs(old, dt_s, inputs)?;
        self.validate_state(z)?;
        let n = self.system.state_dim();
        let m = self.system.port_dim();
        if r.len() != n || outputs.len() != m + 1 {
            return Err(SparsePhsError::Dimension {
                what: "stage residual output buffer length",
            });
        }
        let mut staged_r = vec![0.0; n];
        let mut staged_out = vec![0.0; m + 1];
        self.system
            .midpoint_residual(old, z, dt_s, &inputs[..m], &mut staged_r)?;
        self.evaluate_stage_outputs(old, z, &mut staged_out)?;
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        r.copy_from_slice(&staged_r);
        outputs.copy_from_slice(&staged_out);
        Ok(())
    }

    fn jvp_z(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SparsePhsError> {
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        self.validate_inputs(old, dt_s, inputs)?;
        self.validate_state(z)?;
        self.validate_state(dz)?;
        let n = self.system.state_dim();
        let m = self.system.port_dim();
        if dr.len() != n || d_outputs.len() != m + 1 {
            return Err(SparsePhsError::Dimension {
                what: "stage jvp_z output buffer length",
            });
        }
        let mut staged_dr = vec![0.0; n];
        self.system
            .apply_midpoint_operator(dt_s, dz, &mut staged_dr, || cx.checkpoint().is_err())?;

        let mid: Vec<f64> = old.iter().zip(z).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let mut e_mid = vec![0.0; n];
        self.system.effort_into(&mid, &mut e_mid)?;

        let mut de_mid = vec![0.0; n];
        self.system.effort_into(dz, &mut de_mid)?;
        for value in &mut de_mid {
            *value *= 0.5;
        }
        let mut dy = vec![0.0; m];
        self.system.output_from_effort_into(&de_mid, &mut dy)?;
        let mut r_sym_e = vec![0.0; n];
        self.system.apply_r_plus_rt(&e_mid, &mut r_sym_e)?;
        let d_heat: f64 = -r_sym_e
            .iter()
            .zip(&de_mid)
            .map(|(&a, &b)| a * b)
            .sum::<f64>();
        if !d_heat.is_finite() {
            return Err(SparsePhsError::NonFinite {
                what: "stage jvp_z heat derivative",
            });
        }
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        dr.copy_from_slice(&staged_dr);
        d_outputs[..m].copy_from_slice(&dy);
        d_outputs[m] = d_heat;
        Ok(())
    }

    fn vjp_z(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SparsePhsError> {
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        self.validate_inputs(old, dt_s, inputs)?;
        self.validate_state(z)?;
        self.validate_state(bar_r)?;
        let n = self.system.state_dim();
        let m = self.system.port_dim();
        if bar_outputs.len() != m + 1
            || bar_z.len() != n
            || bar_outputs.iter().any(|value| !value.is_finite())
        {
            return Err(SparsePhsError::Invalid {
                what: "complete finite stage vjp_z buffers required",
            });
        }
        let mut staged_bar_z = vec![0.0; n];
        self.system.apply_midpoint_operator_transpose(
            dt_s,
            bar_r,
            &mut staged_bar_z,
            || cx.checkpoint().is_err(),
        )?;

        let mut bar_e = vec![0.0; n];
        self.system.input_map_into(&bar_outputs[..m], &mut bar_e)?;
        if bar_outputs[m] != 0.0 {
            let mid: Vec<f64> = old.iter().zip(z).map(|(&a, &b)| 0.5 * (a + b)).collect();
            let mut e_mid = vec![0.0; n];
            self.system.effort_into(&mid, &mut e_mid)?;
            let mut r_sym_e = vec![0.0; n];
            self.system.apply_r_plus_rt(&e_mid, &mut r_sym_e)?;
            let bar_heat = bar_outputs[m];
            for (be, &re) in bar_e.iter_mut().zip(&r_sym_e) {
                *be -= bar_heat * re;
            }
        }
        let mut qt_bar_e = vec![0.0; n];
        self.system.effort_transpose_into(&bar_e, &mut qt_bar_e)?;
        for (bz, &qte) in staged_bar_z.iter_mut().zip(&qt_bar_e) {
            *bz += 0.5 * qte;
            if !bz.is_finite() {
                return Err(SparsePhsError::NonFinite {
                    what: "stage vjp_z entry",
                });
            }
        }
        cx.checkpoint().map_err(|_| SparsePhsError::Cancelled)?;
        bar_z.copy_from_slice(&staged_bar_z);
        Ok(())
    }

    fn accept(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut Vec<f64>,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, SparsePhsError> {
        self.validate_inputs(old, dt_s, inputs)?;
        self.validate_state(z)?;
        let (receipt, _) = self.build_receipt(old, z, dt_s, inputs)?;
        if receipt.residual > receipt.tolerance {
            return Err(SparsePhsError::SolveDidNotConverge {
                residual: receipt.residual,
                tolerance: receipt.tolerance,
            });
        }
        new.clear();
        new.extend_from_slice(z);
        Ok(receipt)
    }
}

fn abs_quad_magnitude(q: &fs_sparse::Csr, x: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    for row in 0..q.nrows() {
        let xi = x[row].abs();
        if xi == 0.0 {
            continue;
        }
        let (cols, vals) = q.row(row);
        let mut row_abs = 0.0_f64;
        for (&col, &val) in cols.iter().zip(vals) {
            row_abs = val.abs().mul_add(x[col].abs(), row_abs);
        }
        total = xi.mul_add(row_abs, total);
    }
    0.5 * total
}
