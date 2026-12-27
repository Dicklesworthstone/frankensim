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
    prepare_coupled_cone_metric_unfactored, step_discrete_metric_from_mass_into,
};
use fs_contact::primal_proximal::{
    ConeEncoding, ConstraintState, ContactDim, EqualityRow, FrictionLossRow, PrimalContact,
    evaluate_elliptic_contact, evaluate_elliptic_contact_non_associated,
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
    let dof_awake = metric_ws.dof_awake_flags();
    for i in 0..nv {
        if !dof_awake[i] {
            qfrc_inverse_out[i] = 0.0;
            continue;
        }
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

/// Evaluate coupled-cone regularized constraint generalized forces `Jᵀ f(qacc_discrete)`
/// across bilateral `equalities`, Huber `friction_loss`, and `condim in {1, 3, 4, 6}`
/// `contacts` (`Elliptic` or `Pyramidal`, including translated-cone normal `adhesion`),
/// writing into `qfrc_constraint_out` and returning the active constraint count.
///
/// When `non_associated_normal` is `true`, elliptic contacts are evaluated under the
/// non-associated soft-normal Signorini–Coulomb law matching
/// [`fs_contact::primal_proximal::PrimalSolverConfig::enable_non_associated_normal`].
#[allow(clippy::too_many_lines)]
pub fn eval_primal_constraint_forces_into(
    equalities: &[EqualityRow],
    friction_loss: &[FrictionLossRow],
    contacts: &[PrimalContact],
    qacc_discrete: &[f64],
    non_associated_normal: bool,
    qfrc_constraint_out: &mut [f64],
) -> Result<usize, DiscreteMetricError> {
    let nv = qacc_discrete.len();
    if qfrc_constraint_out.len() != nv {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "primal_inv.qfrc_constraint_out",
            expected: nv,
            actual: qfrc_constraint_out.len(),
        });
    }
    check_len_finite("primal_inv.qacc_discrete", qacc_discrete, nv)?;
    qfrc_constraint_out.fill(0.0);
    let mut active = 0usize;

    for eq in equalities {
        if eq.jacobian.len() != nv {
            return Err(DiscreteMetricError::LengthMismatch {
                field: "primal_inv.equality.jacobian",
                expected: nv,
                actual: eq.jacobian.len(),
            });
        }
        if !(eq.compliance.is_finite() && eq.compliance > 0.0 && eq.aref.is_finite()) {
            return Err(DiscreteMetricError::NonFinite {
                field: "primal_inv.equality",
                index: 0,
            });
        }
        let mut ja = 0.0_f64;
        for col in 0..nv {
            ja += eq.jacobian[col] * qacc_discrete[col];
        }
        let f = -(ja - eq.aref) / eq.compliance;
        if f != 0.0 {
            active += 1;
            for col in 0..nv {
                qfrc_constraint_out[col] += eq.jacobian[col] * f;
            }
        }
    }

    for fl in friction_loss {
        if fl.jacobian.len() != nv {
            return Err(DiscreteMetricError::LengthMismatch {
                field: "primal_inv.friction_loss.jacobian",
                expected: nv,
                actual: fl.jacobian.len(),
            });
        }
        if !(fl.compliance.is_finite()
            && fl.compliance > 0.0
            && fl.aref.is_finite()
            && fl.limit.is_finite()
            && fl.limit >= 0.0)
        {
            return Err(DiscreteMetricError::NonFinite {
                field: "primal_inv.friction_loss",
                index: 0,
            });
        }
        let mut ja = 0.0_f64;
        for col in 0..nv {
            ja += fl.jacobian[col] * qacc_discrete[col];
        }
        let f = (-(ja - fl.aref) / fl.compliance).clamp(-fl.limit, fl.limit);
        if f != 0.0 {
            active += 1;
            for col in 0..nv {
                qfrc_constraint_out[col] += fl.jacobian[col] * f;
            }
        }
    }

    for c in contacts {
        let d = c.dim.dim();
        if c.jacobian.len() != d * nv {
            return Err(DiscreteMetricError::LengthMismatch {
                field: "primal_inv.contact.jacobian",
                expected: d * nv,
                actual: c.jacobian.len(),
            });
        }
        if c.dim == ContactDim::Normal1 {
            let (ra, da, _) = c
                .elliptic_weights()
                .map_err(DiscreteMetricError::PrimalSolver)?;
            let j_n = &c.jacobian[..nv];
            let mut jn_a = 0.0_f64;
            for col in 0..nv {
                jn_a += j_n[col] * qacc_discrete[col];
            }
            let jar0 = jn_a - (c.aref[0] + ra[0] * c.adhesion);
            let f_shifted = if jar0 < 0.0 { -da[0] * jar0 } else { 0.0 };
            let f_phys = f_shifted - c.adhesion;
            if f_shifted != 0.0 || c.adhesion > 0.0 {
                active += 1;
                for col in 0..nv {
                    qfrc_constraint_out[col] += j_n[col] * f_phys;
                }
            }
            continue;
        }
        match c.encoding {
            ConeEncoding::Elliptic => {
                let (ra, da, mu_reg) = c
                    .elliptic_weights()
                    .map_err(DiscreteMetricError::PrimalSolver)?;
                let mut jar = [0.0_f64; 6];
                for k in 0..d {
                    let row = &c.jacobian[(k * nv)..((k + 1) * nv)];
                    let mut ja = 0.0_f64;
                    for col in 0..nv {
                        ja += row[col] * qacc_discrete[col];
                    }
                    let aref_k = if k == 0 && c.adhesion > 0.0 {
                        c.aref[0] + ra[0] * c.adhesion
                    } else {
                        c.aref[k]
                    };
                    jar[k] = ja - aref_k;
                }
                let (st, mut f_phys, _) = if non_associated_normal {
                    evaluate_elliptic_contact_non_associated(c.dim, c.friction, &da, &jar)
                } else {
                    evaluate_elliptic_contact(c.dim, mu_reg, c.friction, &da, &jar)
                };
                f_phys[0] -= c.adhesion;
                if st != ConstraintState::Satisfied || c.adhesion > 0.0 {
                    active += 1;
                    for k in 0..d {
                        let fk = f_phys[k];
                        if fk != 0.0 {
                            let row = &c.jacobian[(k * nv)..((k + 1) * nv)];
                            for col in 0..nv {
                                qfrc_constraint_out[col] += row[col] * fk;
                            }
                        }
                    }
                }
            }
            ConeEncoding::Pyramidal => {
                let (r_py, d_py, _) = c
                    .pyramidal_weight()
                    .map_err(DiscreteMetricError::PrimalSolver)?;
                let m = c.dim.friction_dim();
                let edge_shift = if c.adhesion > 0.0 {
                    r_py * (c.adhesion / (2.0 * m as f64))
                } else {
                    0.0
                };
                let j_n = &c.jacobian[..nv];
                let mut jn_a = 0.0_f64;
                for col in 0..nv {
                    jn_a += j_n[col] * qacc_discrete[col];
                }
                let mut any_active = c.adhesion > 0.0;
                for k in 0..m {
                    let fk = c.friction[k];
                    let j_t = &c.jacobian[((k + 1) * nv)..((k + 2) * nv)];
                    let mut jt_a = 0.0_f64;
                    for col in 0..nv {
                        jt_a += j_t[col] * qacc_discrete[col];
                    }
                    let jar_pos =
                        (jn_a + fk * jt_a) - (c.aref[0] + fk * c.aref[k + 1] + edge_shift);
                    if jar_pos < 0.0 {
                        any_active = true;
                        let fp = -d_py * jar_pos;
                        for col in 0..nv {
                            qfrc_constraint_out[col] += (j_n[col] + fk * j_t[col]) * fp;
                        }
                    }
                    let jar_neg =
                        (jn_a - fk * jt_a) - (c.aref[0] - fk * c.aref[k + 1] + edge_shift);
                    if jar_neg < 0.0 {
                        any_active = true;
                        let fn_ = -d_py * jar_neg;
                        for col in 0..nv {
                            qfrc_constraint_out[col] += (j_n[col] - fk * j_t[col]) * fn_;
                        }
                    }
                }
                if c.adhesion > 0.0 {
                    for col in 0..nv {
                        qfrc_constraint_out[col] -= c.adhesion * j_n[col];
                    }
                }
                if any_active {
                    active += 1;
                }
            }
        }
    }

    for (index, &v) in qfrc_constraint_out.iter().enumerate() {
        if !v.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "primal_inv.qfrc_constraint_out",
                index,
            });
        }
    }
    Ok(active)
}

/// Unfactored contact-consistent discrete inverse dynamics for coupled-cone
/// constraints (`EqualityRow`, `FrictionLossRow`, `PrimalContact` in `Elliptic`
/// or `Pyramidal` encoding, with translated-cone `adhesion`), matching
/// [`super::discrete_metric::step_discrete_metric_primal_into`].
///
/// When `non_associated_normal` is `true`, elliptic contacts use the non-associated
/// soft-normal Signorini–Coulomb law matching
/// [`fs_contact::primal_proximal::PrimalSolverConfig::enable_non_associated_normal`].
///
/// `inputs.qfrc_applied` is intentionally NOT read by this function.
///
/// # Errors
/// Refuses unsupported integrator lanes, dimension mismatches, invalid contacts,
/// or non-finite values.
#[allow(clippy::too_many_arguments)]
pub fn inverse_discrete_primal_step_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    qacc_discrete: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    equalities: &[EqualityRow],
    friction_loss: &[FrictionLossRow],
    contacts: &[PrimalContact],
    non_associated_normal: bool,
    articulated_ws: &mut ArticulatedWorkspace,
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
    check_len_finite("inverse_discrete_primal.qacc_discrete", qacc_discrete, nv)?;
    if qfrc_inverse_out.len() != nv {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "inverse_discrete_primal.qfrc_inverse_out",
            expected: nv,
            actual: qfrc_inverse_out.len(),
        });
    }
    if nv == 0 {
        return Ok(InverseDiscreteReceipt {
            integrator: inputs.integrator,
            backend: FactorBackend::None,
            spd_clamps: SpdClampCounts::default(),
            gyro_patches_applied: 0,
            active_constraints: 0,
        });
    }

    let backend = prepare_coupled_cone_metric_unfactored(
        model,
        qpos,
        qvel,
        inputs,
        equalities,
        friction_loss,
        contacts,
        articulated_ws,
        metric_ws,
    )?;
    let gyro_patches_applied = metric_ws
        .free_decoupled_flags()
        .iter()
        .filter(|&&flag| flag)
        .count();

    metric_ws.mul_effective_metric_into(qacc_discrete, &mut inv_ws.ma)?;
    let active_constraints = eval_primal_constraint_forces_into(
        equalities,
        friction_loss,
        contacts,
        qacc_discrete,
        non_associated_normal,
        &mut inv_ws.qfrc_constraint,
    )?;

    let efm_c = metric_ws.efm_c();
    let efm_ca = metric_ws.efm_ca();
    let qfrc_passive = metric_ws.qfrc_passive();
    let qfrc_act = metric_ws.qfrc_act();
    let dof_awake = metric_ws.dof_awake_flags();
    for i in 0..nv {
        if !dof_awake[i] {
            qfrc_inverse_out[i] = 0.0;
            continue;
        }
        let val = inv_ws.ma[i] - efm_c[i] - efm_ca[i] + inputs.qfrc_bias[i]
            - qfrc_passive[i]
            - qfrc_act[i]
            - inv_ws.qfrc_constraint[i];
        if !val.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "inverse_discrete_primal.qfrc_inverse_out",
                index: i,
            });
        }
        qfrc_inverse_out[i] = val;
    }

    Ok(InverseDiscreteReceipt {
        integrator: inputs.integrator,
        backend,
        spd_clamps: metric_ws.clamp_counts(),
        gyro_patches_applied,
        active_constraints,
    })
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
