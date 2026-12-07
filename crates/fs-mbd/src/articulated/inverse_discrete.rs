//! Contact-consistent discrete inverse dynamics and built-in `fwdinv` algebraic
//! discrepancy oracle matching MuJoCo 4.1.1's `mj_inverseSkip` / `mj_discreteAcc`
//! (`engine_inverse.c:88-320`, bead `frankensim-mujoco-robotics-k6d9k.18`).
//!
//! # Formulation
//!
//! Given `(q, v, qacc_discrete)` under [`ArticulatedIntegrator::DiscreteMetric`]
//! or [`ArticulatedIntegrator::ImplicitFast`], computes the exact discrete
//! inverse generalized force without factoring `Mtilde`:
//!
//! ```text
//! qfrc_inverse = Mtilde * qacc_discrete - efm_c - efm_ca
//!                + qfrc_bias - qfrc_passive - qfrc_act - Jᵀ f(qacc_discrete)
//! ```
//!
//! where:
//! - every decoupled standalone `Free` rigid subtree has its 6 rows of
//!   `Mtilde * qacc_discrete` overwritten by the exact local unsymmetric product
//!   `Mhat_6x6 * qacc_6` (mirroring `mj_discreteGyro`), and
//! - `f_i(qacc_discrete) = clamp(-(J_i · qacc_discrete - aref_i) / R_eff_i, lo_i, hi_i)`
//!   uses the exact same `refsafe` scaling as the forward compliant solver.
//!
//! Comparing `qfrc_inverse` against the applied force `qfrc_applied` passed to
//! forward dynamics yields the algebraic `fwdinv` self-check oracle
//! (`||qfrc_inverse - qfrc_applied||_inf <= 1e-11`).
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]`.
//! - Zero `.mul_add` / FMA.
//! - Zero `HashMap` / `HashSet` / `RefCell`; allocation-free via caller-owned
//!   [`InverseDiscreteWorkspace`] and [`DiscreteMetricWorkspace`].

#![forbid(unsafe_code)]

use core::mem::size_of;

use fs_math::det;

use super::discrete_metric::{
    ArticulatedIntegrator, CompliantConstraintRow, DiscreteMetricError, DiscreteMetricInputs,
    DiscreteMetricWorkspace, DiscreteStepReceipt, FactorBackend, SpdClampCounts,
    WorkspaceAllocationSnapshot, eval_compliant_constraint_forces_into,
    step_discrete_metric_from_mass_into,
};
use super::tree_sparse::crba_into;
use super::workspace::ArticulatedWorkspace;
use super::{ArticulatedError, ArticulatedModel};

/// Reusable zero-warm-allocation scratch for discrete inverse dynamics.
pub struct InverseDiscreteWorkspace {
    nv: usize,
    max_constraints: usize,
    ma: Vec<f64>,
    forces: Vec<f64>,
    qfrc_constraint: Vec<f64>,
}

impl InverseDiscreteWorkspace {
    /// Allocate scratch sized for `nv` velocity DoFs and up to `max_constraints` rows.
    #[must_use]
    pub fn new(nv: usize, max_constraints: usize) -> Self {
        Self {
            nv,
            max_constraints,
            ma: vec![0.0; nv],
            forces: vec![0.0; max_constraints],
            qfrc_constraint: vec![0.0; nv],
        }
    }

    /// Allocate scratch matching `model.dof_count()` and `max_constraints`.
    #[must_use]
    pub fn for_model(model: &ArticulatedModel, max_constraints: usize) -> Self {
        Self::new(model.dof_count(), max_constraints)
    }

    /// Generalized velocity dimension `nv`.
    #[must_use]
    pub const fn dof_count(&self) -> usize {
        self.nv
    }

    /// Maximum supported compliant constraint rows without reallocation.
    #[must_use]
    pub const fn max_constraints(&self) -> usize {
        self.max_constraints
    }

    /// Borrow the last effective-metric product `Mtilde * qacc_discrete`
    /// (with standalone 6×6 unsymmetric `Mhat` rows applied).
    #[must_use]
    pub fn metric_accel_product(&self) -> &[f64] {
        &self.ma
    }

    /// Borrow the first `count` evaluated constraint dual forces `f(qacc_discrete)`.
    #[must_use]
    pub fn constraint_forces(&self, count: usize) -> &[f64] {
        &self.forces[..count.min(self.max_constraints)]
    }

    /// Borrow the last evaluated constraint generalized force `Jᵀ f(qacc_discrete)`.
    #[must_use]
    pub fn qfrc_constraint(&self) -> &[f64] {
        &self.qfrc_constraint
    }

    /// Safe pointer-and-capacity fingerprint proving zero warm heap allocations.
    #[must_use]
    pub fn allocation_snapshot(&self) -> WorkspaceAllocationSnapshot {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut bytes: usize = 0;
        for vec in [&self.ma, &self.forces, &self.qfrc_constraint] {
            let cap = vec.capacity();
            let ptr = vec.as_ptr() as usize;
            bytes = bytes.saturating_add(cap.saturating_mul(size_of::<f64>()));
            for word in [ptr as u64, cap as u64] {
                for byte in word.to_le_bytes() {
                    h ^= u64::from(byte);
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        WorkspaceAllocationSnapshot {
            total_capacity_bytes: bytes,
            fingerprint: h,
        }
    }
}

/// Summary receipt returned by a contact-consistent discrete inverse dynamics call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InverseDiscreteReceipt {
    /// Active integrator lane (`DiscreteMetric` or `ImplicitFast`).
    pub integrator: ArticulatedIntegrator,
    /// Metric storage representation used for multiplication (no factorization performed).
    pub backend: FactorBackend,
    /// Counts of negative stiffness/damping/gain entries clamped inside `Mtilde`.
    pub spd_clamps: SpdClampCounts,
    /// Number of decoupled standalone `Free` subtrees multiplied by local 6×6 `Mhat`.
    pub gyro_patches_applied: usize,
    /// Number of compliant constraint rows with nonzero evaluated force `f_i(qacc)`.
    pub active_constraints: usize,
}

/// Algebraic `fwdinv` discrepancy receipt comparing `qfrc_inverse` against `qfrc_applied`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FwdInvReceipt {
    /// Maximum absolute per-DoF discrepancy `||qfrc_inverse - qfrc_applied||_inf`.
    pub linf_abs_err: f64,
    /// Euclidean discrepancy norm `||qfrc_inverse - qfrc_applied||_2`.
    pub l2_abs_err: f64,
    /// Relative discrepancy `linf_abs_err / max(1.0, ||qfrc_applied||_inf)`.
    pub rel_err: f64,
    /// Zero-based DoF index attaining `linf_abs_err` (`0` when `nv == 0`).
    pub max_dof_index: usize,
    /// Tolerance tested against `linf_abs_err`.
    pub tolerance: f64,
    /// `true` iff `linf_abs_err.is_finite() && linf_abs_err <= tolerance`.
    pub passed: bool,
}

/// Compare discrete inverse generalized forces against the applied forward forces.
///
/// # Errors
/// Refuses mismatched lengths, non-finite elements, or non-finite / negative `tolerance`.
pub fn check_fwdinv(
    qfrc_inverse: &[f64],
    qfrc_applied: &[f64],
    tolerance: f64,
) -> Result<FwdInvReceipt, DiscreteMetricError> {
    if qfrc_inverse.len() != qfrc_applied.len() {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "fwdinv.qfrc_inverse",
            expected: qfrc_applied.len(),
            actual: qfrc_inverse.len(),
        });
    }
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(DiscreteMetricError::NonFinite {
            field: "fwdinv.tolerance",
            index: 0,
        });
    }
    let mut linf_abs_err = 0.0_f64;
    let mut l2_sq = 0.0_f64;
    let mut ref_inf = 0.0_f64;
    let mut max_dof_index = 0usize;
    for (idx, (&inv, &app)) in qfrc_inverse.iter().zip(qfrc_applied).enumerate() {
        if !inv.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "fwdinv.qfrc_inverse",
                index: idx,
            });
        }
        if !app.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "fwdinv.qfrc_applied",
                index: idx,
            });
        }
        let err = (inv - app).abs();
        if err > linf_abs_err {
            linf_abs_err = err;
            max_dof_index = idx;
        }
        l2_sq += err * err;
        ref_inf = ref_inf.max(app.abs());
    }
    let l2_abs_err = det::sqrt(l2_sq);
    let rel_err = linf_abs_err / ref_inf.max(1.0);
    let passed = linf_abs_err.is_finite() && linf_abs_err <= tolerance;
    Ok(FwdInvReceipt {
        linf_abs_err,
        l2_abs_err,
        rel_err,
        max_dof_index,
        tolerance,
        passed,
    })
}

/// Recover the discrete acceleration `qacc = (qvel_next - qvel_prev) / timestep`
/// from consecutive semi-implicit velocities (mirroring MuJoCo `mj_discreteAcc`).
///
/// # Errors
/// Refuses non-positive / non-finite `timestep`, mismatched lengths, or non-finite inputs.
pub fn discrete_qacc_from_velocities(
    qvel_prev: &[f64],
    qvel_next: &[f64],
    timestep: f64,
    qacc_out: &mut [f64],
) -> Result<(), DiscreteMetricError> {
    if !timestep.is_finite() || timestep <= 0.0 {
        return Err(DiscreteMetricError::InvalidTimeStep { dt: timestep });
    }
    let nv = qvel_prev.len();
    if qvel_next.len() != nv {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "discrete_qacc.qvel_next",
            expected: nv,
            actual: qvel_next.len(),
        });
    }
    if qacc_out.len() != nv {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "discrete_qacc.qacc_out",
            expected: nv,
            actual: qacc_out.len(),
        });
    }
    let inv_h = 1.0 / timestep;
    for i in 0..nv {
        let v0 = qvel_prev[i];
        let v1 = qvel_next[i];
        if !v0.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "discrete_qacc.qvel_prev",
                index: i,
            });
        }
        if !v1.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "discrete_qacc.qvel_next",
                index: i,
            });
        }
        let a = (v1 - v0) * inv_h;
        if !a.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "discrete_qacc.qacc_out",
                index: i,
            });
        }
        qacc_out[i] = a;
    }
    Ok(())
}

/// Allocation-free contact-consistent discrete inverse dynamics assuming
/// `metric_ws.raw_mass()` already holds `M(qpos)` from `crba_into`.
///
/// Re-assembles the three-stage effective metric **without** factoring (`factor = false`),
/// multiplies `Mtilde * qacc_discrete` with the exact local 6×6 unsymmetric `Mhat`
/// overwrite on decoupled standalone `Free` subtrees, evaluates compliant constraint
/// forces `f(qacc_discrete)`, and writes `qfrc_inverse` into `qfrc_inverse_out`.
///
/// `inputs.qfrc_applied` is intentionally NOT read by this function.
///
/// # Errors
/// Refuses unsupported integrator lanes (`ExplicitLieMidpoint`, `Rkmk4`), mismatched
/// model/workspace dimensions, invalid inputs, or non-positive constraint resistance.
#[allow(clippy::too_many_arguments)]
pub fn inverse_discrete_step_from_mass_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    qacc_discrete: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    metric_ws: &mut DiscreteMetricWorkspace,
    inv_ws: &mut InverseDiscreteWorkspace,
    qfrc_inverse_out: &mut [f64],
) -> Result<InverseDiscreteReceipt, DiscreteMetricError> {
    if !inputs.integrator.supports_discrete_inverse() {
        return Err(DiscreteMetricError::UnsupportedIntegrator {
            integrator: inputs.integrator,
        });
    }
    let nv = model.dof_count();
    let nq = model.qpos_count();
    if metric_ws.dof_count() != nv || metric_ws.qpos_count() != nq || inv_ws.nv != nv {
        return Err(DiscreteMetricError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    if inputs.constraints.len() > inv_ws.max_constraints {
        return Err(DiscreteMetricError::CapacityExceeded {
            field: "inv_ws.constraints",
            required: inputs.constraints.len(),
            capacity: inv_ws.max_constraints,
        });
    }
    check_len_finite("inverse_discrete.qacc_discrete", qacc_discrete, nv)?;
    check_len_finite("inverse_discrete.qfrc_bias", inputs.qfrc_bias, nv)?;
    if qfrc_inverse_out.len() != nv {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "inverse_discrete.qfrc_inverse_out",
            expected: nv,
            actual: qfrc_inverse_out.len(),
        });
    }

    // Three-stage unfactored assembly (no LDL^T / Cholesky needed for inverse multiplication).
    metric_ws.stage_position(inputs.timestep, inputs.integrator, inputs.passive_stiffness)?;
    metric_ws.stage_velocity(
        qvel,
        inputs.passive_stiffness,
        inputs.passive_displacement,
        inputs.passive_damping,
        inputs.qfrc_passive_other,
        inputs.cross_couplings,
    )?;
    let backend = metric_ws.stage_actuation(
        qpos,
        qvel,
        inputs.act_stiffness,
        inputs.act_displacement,
        inputs.act_damping,
        inputs.qfrc_act_other,
        inputs.cross_couplings,
        inputs.constraints,
        inputs.tree_awake,
        model.tree_count(),
        false,
    )?;

    let gyro_patches_applied = metric_ws
        .free_decoupled_flags()
        .iter()
        .filter(|&&flag| flag)
        .count();

    let active_constraints = inverse_discrete_from_assembled_into(
        qacc_discrete,
        inputs.qfrc_bias,
        metric_ws.qfrc_passive(),
        metric_ws.qfrc_act(),
        inputs.timestep,
        inputs.refsafe_enabled,
        inputs.constraints,
        metric_ws,
        inv_ws,
        qfrc_inverse_out,
    )?;

    Ok(InverseDiscreteReceipt {
        integrator: inputs.integrator,
        backend,
        spd_clamps: metric_ws.clamp_counts(),
        gyro_patches_applied,
        active_constraints,
    })
}

/// Low-level inverse evaluation reusing an already assembled `metric_ws`
/// (factored or unfactored) with caller-provided `qfrc_bias`, `qfrc_passive`,
/// and `qfrc_act` vectors (mirroring MuJoCo `mj_inverseSkip`). Zero heap allocations.
///
/// Computes:
/// `qfrc_inverse = Mtilde * qacc_discrete - efm_c - efm_ca + qfrc_bias - qfrc_passive - qfrc_act - Jᵀ f(qacc_discrete)`
/// with the local 6×6 unsymmetric `Mhat` product overwriting decoupled standalone `Free` rows.
///
/// Returns the count of active compliant constraint rows (`|f_i| > 0`).
///
/// # Errors
/// Refuses uninitialized `metric_ws`, unsupported integrator lanes, capacity or length
/// mismatches, or non-finite values.
#[allow(clippy::too_many_arguments)]
pub fn inverse_discrete_from_assembled_into(
    qacc_discrete: &[f64],
    qfrc_bias: &[f64],
    qfrc_passive: &[f64],
    qfrc_act: &[f64],
    timestep: f64,
    refsafe_enabled: bool,
    constraints: &[CompliantConstraintRow<'_>],
    metric_ws: &DiscreteMetricWorkspace,
    inv_ws: &mut InverseDiscreteWorkspace,
    qfrc_inverse_out: &mut [f64],
) -> Result<usize, DiscreteMetricError> {
    if !metric_ws.active_integrator().supports_discrete_inverse() {
        return Err(DiscreteMetricError::UnsupportedIntegrator {
            integrator: metric_ws.active_integrator(),
        });
    }
    let nv = metric_ws.dof_count();
    if inv_ws.nv != nv {
        return Err(DiscreteMetricError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    let nc = constraints.len();
    if nc > inv_ws.max_constraints {
        return Err(DiscreteMetricError::CapacityExceeded {
            field: "inv_ws.constraints",
            required: nc,
            capacity: inv_ws.max_constraints,
        });
    }
    check_len_finite("inverse_assembled.qacc_discrete", qacc_discrete, nv)?;
    check_len_finite("inverse_assembled.qfrc_bias", qfrc_bias, nv)?;
    check_len_finite("inverse_assembled.qfrc_passive", qfrc_passive, nv)?;
    check_len_finite("inverse_assembled.qfrc_act", qfrc_act, nv)?;
    if qfrc_inverse_out.len() != nv {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "inverse_assembled.qfrc_inverse_out",
            expected: nv,
            actual: qfrc_inverse_out.len(),
        });
    }

    metric_ws.mul_effective_metric_into(qacc_discrete, &mut inv_ws.ma)?;
    let active_constraints = eval_compliant_constraint_forces_into(
        timestep,
        refsafe_enabled,
        constraints,
        qacc_discrete,
        &mut inv_ws.forces[..nc],
        &mut inv_ws.qfrc_constraint,
    )?;

    let efm_c = metric_ws.efm_c();
    let efm_ca = metric_ws.efm_ca();
    for i in 0..nv {
        let val = inv_ws.ma[i] - efm_c[i] - efm_ca[i] + qfrc_bias[i]
            - qfrc_passive[i]
            - qfrc_act[i]
            - inv_ws.qfrc_constraint[i];
        if !val.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "inverse_assembled.qfrc_inverse_out",
                index: i,
            });
        }
        qfrc_inverse_out[i] = val;
    }

    Ok(active_constraints)
}

/// Allocation-free contact-consistent discrete inverse dynamics including CRBA
/// mass assembly `M(qpos)`.
///
/// # Errors
/// Propagates CRBA or discrete inverse dynamics errors.
#[allow(clippy::too_many_arguments)]
pub fn inverse_discrete_step_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    qacc_discrete: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    articulated_ws: &mut ArticulatedWorkspace,
    metric_ws: &mut DiscreteMetricWorkspace,
    inv_ws: &mut InverseDiscreteWorkspace,
    qfrc_inverse_out: &mut [f64],
) -> Result<InverseDiscreteReceipt, DiscreteMetricError> {
    crba_into(model, qpos, articulated_ws, metric_ws.raw_mass_mut())?;
    inverse_discrete_step_from_mass_into(
        model,
        qpos,
        qvel,
        qacc_discrete,
        inputs,
        metric_ws,
        inv_ws,
        qfrc_inverse_out,
    )
}

/// Convenience owning wrapper returning `(qfrc_inverse, InverseDiscreteReceipt)`.
///
/// For allocation-free hot loops, prefer [`inverse_discrete_step_into`] or
/// [`inverse_discrete_step_from_mass_into`].
///
/// # Errors
/// Propagates workspace construction, CRBA, or discrete inverse dynamics errors.
pub fn inverse_discrete_step(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    qacc_discrete: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
) -> Result<(Vec<f64>, InverseDiscreteReceipt), DiscreteMetricError> {
    let mut articulated_ws = ArticulatedWorkspace::new(model);
    let mut metric_ws = DiscreteMetricWorkspace::new(model, inputs.constraints.len())?;
    let mut inv_ws = InverseDiscreteWorkspace::for_model(model, inputs.constraints.len());
    let mut qfrc_inverse = vec![0.0; model.dof_count()];
    let receipt = inverse_discrete_step_into(
        model,
        qpos,
        qvel,
        qacc_discrete,
        inputs,
        &mut articulated_ws,
        &mut metric_ws,
        &mut inv_ws,
        &mut qfrc_inverse,
    )?;
    Ok((qfrc_inverse, receipt))
}

/// Built-in zero-warm-allocation `fwdinv` algebraic self-check oracle: runs the
/// forward discrete effective-metric step, copies the solved `qacc`, re-runs an
/// independent unfactored inverse assembly via [`inverse_discrete_step_from_mass_into`],
/// and compares `qfrc_inverse` against `inputs.qfrc_applied`.
///
/// Caller supplies `qacc_buf` and `qfrc_inverse_out` of length `nv`.
///
/// # Errors
/// Propagates CRBA, forward step, inverse step, or `check_fwdinv` validation errors.
#[allow(clippy::too_many_arguments)]
pub fn forward_inverse_check_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    fwdinv_tolerance: f64,
    articulated_ws: &mut ArticulatedWorkspace,
    metric_ws: &mut DiscreteMetricWorkspace,
    inv_ws: &mut InverseDiscreteWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
    qacc_buf: &mut [f64],
    qfrc_inverse_out: &mut [f64],
) -> Result<(DiscreteStepReceipt, InverseDiscreteReceipt, FwdInvReceipt), DiscreteMetricError> {
    let nv = model.dof_count();
    if qacc_buf.len() != nv {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "fwdinv.qacc_buf",
            expected: nv,
            actual: qacc_buf.len(),
        });
    }
    crba_into(model, qpos, articulated_ws, metric_ws.raw_mass_mut())?;
    let fwd_receipt = step_discrete_metric_from_mass_into(
        model, qpos, qvel, inputs, metric_ws, qpos_next, qvel_next,
    )?;
    qacc_buf.copy_from_slice(metric_ws.qacc());
    let inv_receipt = inverse_discrete_step_from_mass_into(
        model,
        qpos,
        qvel,
        qacc_buf,
        inputs,
        metric_ws,
        inv_ws,
        qfrc_inverse_out,
    )?;
    let fwdinv = check_fwdinv(qfrc_inverse_out, inputs.qfrc_applied, fwdinv_tolerance)?;
    Ok((fwd_receipt, inv_receipt, fwdinv))
}

fn check_len_finite(
    field: &'static str,
    slice: &[f64],
    expected: usize,
) -> Result<(), DiscreteMetricError> {
    if slice.len() != expected {
        return Err(DiscreteMetricError::LengthMismatch {
            field,
            expected,
            actual: slice.len(),
        });
    }
    for (index, &val) in slice.iter().enumerate() {
        if !val.is_finite() {
            return Err(DiscreteMetricError::NonFinite { field, index });
        }
    }
    Ok(())
}
