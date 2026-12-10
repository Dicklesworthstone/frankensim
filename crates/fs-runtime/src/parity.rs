//! Three-level GPU (`f32`) ↔ CPU (`f64`) physics referee parity harness
//! (MuJoCo `doc/skills/parity/SKILL.md`, Round-2 item **M1**).
//!
//! Designed directly for cross-engine parity verification between accelerated
//! `f32` robotics backends (e.g. Spark / MJWarp / MJX) and FrankenSim's `f64`
//! CPU referee:
//!
//! 1. **Level 1 — Stage-by-stage forward isolation** ([`compare_forward_stages`]):
//!    evaluates normalized error `|ref - act| / (atol + rtol * |ref| + extra_atol)`
//!    in strict topological pipeline order (`Kinematics → TendonsAndLengths →
//!    MassMatrix → VelocityAndForces → SmoothDynamics → ConstraintDynamics`),
//!    handling antipodal quaternion equivalence (`q ~ -q`) and pinpointing the
//!    earliest failing stage.
//! 2. **Conditioning bounds for `f32` precision gotchas:**
//!    - [`actuator_rounding_atol`]: accounts for high-gain affine servos
//!      (`kp ~ 1e4..1e6`) amplifying `f32` length/velocity rounding.
//!    - [`mass_matrix_scale`] & [`mass_rounding_atol`]: propagates `|cinert|`
//!      upward along the kinematic tree to bound CRB parallel-axis cancellation
//!      amplified by `|M⁻¹|` on light distal bodies (hands/fingers).
//! 3. **Order-insensitive contact matching** ([`contact_mismatches`]):
//!    canonicalizes `(min(g1, g2), max(g1, g2))` pairs and excludes
//!    threshold-grazing contacts within `dist_tolerance` (`1e-5 m`) of
//!    `include_margin`.
//! 4. **Level 2 / Level 3 `f32` shadow-rollout baseline**
//!    ([`round_slice_f32`], [`float32_shadow_perturbation`],
//!    [`classify_rollout_parity`]): separates genuine parity bugs on
//!    unambiguous steps from expected chaotic divergence after `f32`-ambiguous
//!    grazing contacts.
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]`.
//! - Zero `.mul_add` / FMA, zero `HashMap` / `HashSet` (uses `BTreeMap`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use fs_mbd::articulated::ArticulatedModel;
use fs_mbd::articulated::com_frame::ComFrameWorkspace;

/// Safety multiplier applied to `f32::EPSILON` in componentwise rounding bounds
/// (matches MuJoCo `FLOAT32_ROUNDING_FACTOR = 8.0`).
pub const FLOAT32_ROUNDING_FACTOR: f64 = 8.0;

/// Default grazing-contact exclusion band around `include_margin` (`1e-5 m`).
pub const DEFAULT_CONTACT_DIST_TOLERANCE_M: f64 = 1.0e-5;

/// Topological stages of forward rigid-body dynamics in causal order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ParityStage {
    /// Stage 1: `xpos`, `xquat`, `site_xpos`, `subtree_com`.
    Kinematics,
    /// Stage 2: `ten_length`, `actuator_length`.
    TendonsAndLengths,
    /// Stage 3: generalized mass matrix `M`.
    MassMatrix,
    /// Stage 4: `actuator_force`, `qfrc_actuator`, `qfrc_bias`, `qfrc_passive`.
    VelocityAndForces,
    /// Stage 5: `qfrc_smooth`, `qacc_smooth`.
    SmoothDynamics,
    /// Stage 6: `qfrc_constraint`, `qacc`.
    ConstraintDynamics,
}

/// Absolute and relative tolerance pair `(atol, rtol)` for normalized parity error:
/// `err = |ref - act| / (atol + rtol * |ref| + extra_atol)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldTolerance {
    /// Absolute baseline tolerance.
    pub atol: f64,
    /// Relative tolerance scaled by `|ref|`.
    pub rtol: f64,
}

impl FieldTolerance {
    /// Construct a tolerance pair.
    #[must_use]
    pub const fn new(atol: f64, rtol: f64) -> Self {
        Self { atol, rtol }
    }
}

/// Baseline per-field tolerances matching MuJoCo `DEFAULT_FORWARD_TOLERANCES`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardTolerances {
    /// Link world positions (`xpos`).
    pub xpos: FieldTolerance,
    /// Link world unit quaternions (`xquat`, antipodal sign aligned).
    pub xquat: FieldTolerance,
    /// Site world positions (`site_xpos`).
    pub site_xpos: FieldTolerance,
    /// Subtree centers of mass (`subtree_com`).
    pub subtree_com: FieldTolerance,
    /// Tendon lengths (`ten_length`).
    pub ten_length: FieldTolerance,
    /// Actuator transmission lengths (`actuator_length`).
    pub actuator_length: FieldTolerance,
    /// Generalized mass matrix (`M`).
    pub mass: FieldTolerance,
    /// Scalar actuator forces (`actuator_force`).
    pub actuator_force: FieldTolerance,
    /// Projected generalized actuator forces (`qfrc_actuator`).
    pub qfrc_actuator: FieldTolerance,
    /// RNEA Coriolis + gravity bias forces (`qfrc_bias`).
    pub qfrc_bias: FieldTolerance,
    /// Passive spring + damper forces (`qfrc_passive`).
    pub qfrc_passive: FieldTolerance,
    /// Net unconstrained generalized forces (`qfrc_smooth`).
    pub qfrc_smooth: FieldTolerance,
    /// Unconstrained generalized accelerations (`qacc_smooth`).
    pub qacc_smooth: FieldTolerance,
    /// Constraint generalized forces (`qfrc_constraint`).
    pub qfrc_constraint: FieldTolerance,
    /// Final constrained generalized accelerations (`qacc`).
    pub qacc: FieldTolerance,
}

impl Default for ForwardTolerances {
    fn default() -> Self {
        Self {
            xpos: FieldTolerance::new(1.0e-5, 1.0e-4),
            xquat: FieldTolerance::new(1.0e-5, 1.0e-4),
            site_xpos: FieldTolerance::new(1.0e-5, 1.0e-4),
            subtree_com: FieldTolerance::new(1.0e-5, 1.0e-4),
            ten_length: FieldTolerance::new(1.0e-5, 1.0e-4),
            actuator_length: FieldTolerance::new(1.0e-5, 1.0e-4),
            mass: FieldTolerance::new(1.0e-8, 1.0e-5),
            actuator_force: FieldTolerance::new(1.0e-3, 1.0e-3),
            qfrc_actuator: FieldTolerance::new(1.0e-3, 1.0e-3),
            qfrc_bias: FieldTolerance::new(1.0e-3, 1.0e-3),
            qfrc_passive: FieldTolerance::new(1.0e-3, 1.0e-3),
            qfrc_smooth: FieldTolerance::new(1.0e-3, 1.0e-3),
            qacc_smooth: FieldTolerance::new(1.0e-2, 1.0e-3),
            qfrc_constraint: FieldTolerance::new(1.0e-1, 1.0e-2),
            qacc: FieldTolerance::new(1.0e-1, 1.0e-2),
        }
    }
}

/// Flattened single-state forward-pipeline snapshot emitted by either the CPU `f64`
/// referee or an accelerated `f32` candidate backend.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForwardSnapshot {
    /// Body world positions (`3 * nbody`).
    pub xpos: Vec<f64>,
    /// Body world unit quaternions `[w, x, y, z]` (`4 * nbody`).
    pub xquat: Vec<f64>,
    /// Site world positions (`3 * nsite`).
    pub site_xpos: Vec<f64>,
    /// Subtree centers of mass (`3 * nbody`).
    pub subtree_com: Vec<f64>,
    /// Tendon lengths (`ntendon`).
    pub ten_length: Vec<f64>,
    /// Actuator transmission lengths (`nu`).
    pub actuator_length: Vec<f64>,
    /// Flattened mass-matrix entries (dense `nv * nv` or matching CSR layout).
    pub mass: Vec<f64>,
    /// Scalar actuator forces (`nu`).
    pub actuator_force: Vec<f64>,
    /// Projected actuator generalized forces (`nv`).
    pub qfrc_actuator: Vec<f64>,
    /// Coriolis + gravity bias forces (`nv`).
    pub qfrc_bias: Vec<f64>,
    /// Passive spring + damper forces (`nv`).
    pub qfrc_passive: Vec<f64>,
    /// Unconstrained net generalized forces (`nv`).
    pub qfrc_smooth: Vec<f64>,
    /// Unconstrained generalized accelerations (`nv`).
    pub qacc_smooth: Vec<f64>,
    /// Constraint generalized forces (`nv`).
    pub qfrc_constraint: Vec<f64>,
    /// Final constrained generalized accelerations (`nv`).
    pub qacc: Vec<f64>,
}

/// Optional per-element extra `f32` conditioning bounds added to the denominator
/// of normalized parity error (`atol + rtol * |ref| + extra_atol[i]`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtraRoundingBounds {
    /// Extra bound for `mass`.
    pub mass: Vec<f64>,
    /// Extra bound for `actuator_force`.
    pub actuator_force: Vec<f64>,
    /// Extra bound for `qfrc_actuator`.
    pub qfrc_actuator: Vec<f64>,
    /// Extra bound for `qacc_smooth`.
    pub qacc_smooth: Vec<f64>,
    /// Extra bound for `qacc`.
    pub qacc: Vec<f64>,
}

/// Worst normalized discrepancy observed for one pipeline field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldParityMetric {
    /// Owning causal stage.
    pub stage: ParityStage,
    /// Field identifier.
    pub field: &'static str,
    /// Worst normalized error (`<= 1.0` passes; `+inf` on length mismatch or NaN).
    pub max_normalized_error: f64,
    /// Element index achieving `max_normalized_error`.
    pub worst_index: usize,
    /// Referee value at `worst_index`.
    pub ref_value: f64,
    /// Candidate value at `worst_index`.
    pub candidate_value: f64,
}

impl FieldParityMetric {
    /// Returns `true` when `max_normalized_error <= 1.0`.
    #[must_use]
    pub fn passed(self) -> bool {
        self.max_normalized_error.is_finite() && self.max_normalized_error <= 1.0
    }
}

/// Complete Level-1 topological parity report across all 6 stages (15 fields).
#[derive(Clone, Debug, PartialEq)]
pub struct ForwardParityReport {
    /// Per-field metrics in topological stage order.
    pub metrics: Vec<FieldParityMetric>,
    /// Earliest causal stage with any normalized error `> 1.0` (`None` if all pass).
    pub first_failing_stage: Option<ParityStage>,
}

impl ForwardParityReport {
    /// Returns `true` when every compared field has normalized error `<= 1.0`.
    #[must_use]
    pub fn all_passed(&self) -> bool {
        self.first_failing_stage.is_none()
    }

    /// Look up one field metric by name.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&FieldParityMetric> {
        self.metrics.iter().find(|m| m.field == name)
    }
}

/// Compare two [`ForwardSnapshot`]s (referee `f64` vs candidate `f32` / accelerated)
/// across all 6 pipeline stages in strict topological order.
///
/// Aligns antipodal unit quaternion signs (`xquat`) per 4-element chunk so `q` and `-q`
/// report zero error.
#[must_use]
pub fn compare_forward_stages(
    reference: &ForwardSnapshot,
    candidate: &ForwardSnapshot,
    tolerances: &ForwardTolerances,
    extra: &ExtraRoundingBounds,
) -> ForwardParityReport {
    let metrics = vec![
        compare_vec(
            ParityStage::Kinematics,
            "xpos",
            &reference.xpos,
            &candidate.xpos,
            tolerances.xpos,
            &[],
        ),
        compare_quats(
            ParityStage::Kinematics,
            "xquat",
            &reference.xquat,
            &candidate.xquat,
            tolerances.xquat,
        ),
        compare_vec(
            ParityStage::Kinematics,
            "site_xpos",
            &reference.site_xpos,
            &candidate.site_xpos,
            tolerances.site_xpos,
            &[],
        ),
        compare_vec(
            ParityStage::Kinematics,
            "subtree_com",
            &reference.subtree_com,
            &candidate.subtree_com,
            tolerances.subtree_com,
            &[],
        ),
        compare_vec(
            ParityStage::TendonsAndLengths,
            "ten_length",
            &reference.ten_length,
            &candidate.ten_length,
            tolerances.ten_length,
            &[],
        ),
        compare_vec(
            ParityStage::TendonsAndLengths,
            "actuator_length",
            &reference.actuator_length,
            &candidate.actuator_length,
            tolerances.actuator_length,
            &[],
        ),
        compare_vec(
            ParityStage::MassMatrix,
            "M",
            &reference.mass,
            &candidate.mass,
            tolerances.mass,
            &extra.mass,
        ),
        compare_vec(
            ParityStage::VelocityAndForces,
            "actuator_force",
            &reference.actuator_force,
            &candidate.actuator_force,
            tolerances.actuator_force,
            &extra.actuator_force,
        ),
        compare_vec(
            ParityStage::VelocityAndForces,
            "qfrc_actuator",
            &reference.qfrc_actuator,
            &candidate.qfrc_actuator,
            tolerances.qfrc_actuator,
            &extra.qfrc_actuator,
        ),
        compare_vec(
            ParityStage::VelocityAndForces,
            "qfrc_bias",
            &reference.qfrc_bias,
            &candidate.qfrc_bias,
            tolerances.qfrc_bias,
            &[],
        ),
        compare_vec(
            ParityStage::VelocityAndForces,
            "qfrc_passive",
            &reference.qfrc_passive,
            &candidate.qfrc_passive,
            tolerances.qfrc_passive,
            &[],
        ),
        compare_vec(
            ParityStage::SmoothDynamics,
            "qfrc_smooth",
            &reference.qfrc_smooth,
            &candidate.qfrc_smooth,
            tolerances.qfrc_smooth,
            &[],
        ),
        compare_vec(
            ParityStage::SmoothDynamics,
            "qacc_smooth",
            &reference.qacc_smooth,
            &candidate.qacc_smooth,
            tolerances.qacc_smooth,
            &extra.qacc_smooth,
        ),
        compare_vec(
            ParityStage::ConstraintDynamics,
            "qfrc_constraint",
            &reference.qfrc_constraint,
            &candidate.qfrc_constraint,
            tolerances.qfrc_constraint,
            &[],
        ),
        compare_vec(
            ParityStage::ConstraintDynamics,
            "qacc",
            &reference.qacc,
            &candidate.qacc,
            tolerances.qacc,
            &extra.qacc,
        ),
    ];

    let first_failing_stage = metrics
        .iter()
        .filter(|m| !m.passed())
        .map(|m| m.stage)
        .min();
    ForwardParityReport {
        metrics,
        first_failing_stage,
    }
}

fn compare_vec(
    stage: ParityStage,
    field: &'static str,
    r: &[f64],
    c: &[f64],
    tol: FieldTolerance,
    extra: &[f64],
) -> FieldParityMetric {
    if r.len() != c.len() {
        return FieldParityMetric {
            stage,
            field,
            max_normalized_error: f64::INFINITY,
            worst_index: 0,
            ref_value: r.len() as f64,
            candidate_value: c.len() as f64,
        };
    }
    let mut best = FieldParityMetric {
        stage,
        field,
        max_normalized_error: 0.0,
        worst_index: 0,
        ref_value: 0.0,
        candidate_value: 0.0,
    };
    for (i, (&rv, &cv)) in r.iter().zip(c.iter()).enumerate() {
        let ex = extra.get(i).copied().unwrap_or(0.0).max(0.0);
        let denom = tol.atol + tol.rtol * rv.abs() + ex;
        let err = if !rv.is_finite() || !cv.is_finite() || denom <= 0.0 {
            f64::INFINITY
        } else {
            (rv - cv).abs() / denom
        };
        if err > best.max_normalized_error || (!err.is_finite() && best.max_normalized_error.is_finite())
        {
            best.max_normalized_error = err;
            best.worst_index = i;
            best.ref_value = rv;
            best.candidate_value = cv;
        }
    }
    best
}

fn compare_quats(
    stage: ParityStage,
    field: &'static str,
    r: &[f64],
    c: &[f64],
    tol: FieldTolerance,
) -> FieldParityMetric {
    if r.len() != c.len() || r.len() % 4 != 0 {
        return FieldParityMetric {
            stage,
            field,
            max_normalized_error: f64::INFINITY,
            worst_index: 0,
            ref_value: r.len() as f64,
            candidate_value: c.len() as f64,
        };
    }
    let mut best = FieldParityMetric {
        stage,
        field,
        max_normalized_error: 0.0,
        worst_index: 0,
        ref_value: 0.0,
        candidate_value: 0.0,
    };
    for (q_idx, (rq, cq)) in r.chunks_exact(4).zip(c.chunks_exact(4)).enumerate() {
        let dot = rq[0] * cq[0] + rq[1] * cq[1] + rq[2] * cq[2] + rq[3] * cq[3];
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        for comp in 0..4 {
            let rv = rq[comp];
            let cv = sign * cq[comp];
            let denom = tol.atol + tol.rtol * rv.abs();
            let err = if !rv.is_finite() || !cv.is_finite() || denom <= 0.0 {
                f64::INFINITY
            } else {
                (rv - cv).abs() / denom
            };
            if err > best.max_normalized_error
                || (!err.is_finite() && best.max_normalized_error.is_finite())
            {
                best.max_normalized_error = err;
                best.worst_index = 4 * q_idx + comp;
                best.ref_value = rv;
                best.candidate_value = cv;
            }
        }
    }
    best
}

/// Affine actuator descriptor for [`actuator_rounding_atol`]:
/// `f = (gain[0] + gain[1] * len + gain[2] * vel) * input + (bias[0] + bias[1] * len + bias[2] * vel)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineActuatorBoundSpec {
    /// Affine gain parameters `[g0, g_len, g_vel]`.
    pub gain_prm: [f64; 3],
    /// Affine bias parameters `[b0, b_len, b_vel]`.
    pub bias_prm: [f64; 3],
    /// Clamped control or activation input driving the actuator.
    pub clamped_input: f64,
    /// Transmission length `L`.
    pub length: f64,
    /// Transmission velocity `L_dot`.
    pub velocity: f64,
}

/// Compute componentwise `f32` rounding bounds for `actuator_force` (`nu`) and
/// `qfrc_actuator` (`nv`), matching MuJoCo `actuator_rounding_atol` (`parity/SKILL.md`).
///
/// `moment_row_major` is the `nu × nv` transmission moment matrix (`qfrc_actuator = momentᵀ f`).
#[must_use]
pub fn actuator_rounding_atol(
    actuators: &[AffineActuatorBoundSpec],
    nv: usize,
    moment_row_major: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nu = actuators.len();
    let eps = f64::from(f32::EPSILON);
    let mut force_atol = vec![0.0_f64; nu];
    for (i, a) in actuators.iter().enumerate() {
        let gain_terms = a.gain_prm[0].abs()
            + (a.gain_prm[1] * a.length).abs()
            + (a.gain_prm[2] * a.velocity).abs();
        let bias_terms = a.bias_prm[0].abs()
            + (a.bias_prm[1] * a.length).abs()
            + (a.bias_prm[2] * a.velocity).abs();
        force_atol[i] = FLOAT32_ROUNDING_FACTOR * eps * (gain_terms * a.clamped_input.abs() + bias_terms);
    }
    let mut qfrc_atol = vec![0.0_f64; nv];
    if moment_row_major.len() == nu * nv {
        for i in 0..nu {
            let fi = force_atol[i];
            let row = &moment_row_major[i * nv..(i + 1) * nv];
            for d in 0..nv {
                qfrc_atol[d] += row[d].abs() * fi;
            }
        }
    }
    (force_atol, qfrc_atol)
}

/// Compute the dense `nv × nv` CRB magnitude scale matrix summing `|cinert|` upward
/// along the kinematic tree (bounding parallel-axis cancellation in `M`, matching
/// MuJoCo `mass_matrix_scale` in `parity/SKILL.md:327-354`).
///
/// Requires `com_pos_into` to have been evaluated into `com_ws`.
#[must_use]
pub fn mass_matrix_scale(model: &ArticulatedModel, com_ws: &ComFrameWorkspace) -> Vec<f64> {
    let nlink = model.link_count();
    let nv = model.dof_count();
    let cinert = com_ws.cinert();
    let cdof = com_ws.cdof();

    // Build |I_b| (6×6 nonnegative spatial inertia magnitude) per link.
    // ComInertia layout: [Ixx, Iyy, Izz, Ixy, Ixz, Iyz, m*dx, m*dy, m*dz, m].
    let mut abs_inert = vec![[[0.0_f64; 6]; 6]; nlink];
    for (b, ci) in cinert.iter().enumerate() {
        let mut mat = [[0.0_f64; 6]; 6];
        let a_rot = [
            [ci[0].abs(), ci[3].abs(), ci[4].abs()],
            [ci[3].abs(), ci[1].abs(), ci[5].abs()],
            [ci[4].abs(), ci[5].abs(), ci[2].abs()],
        ];
        for r in 0..3 {
            for c in 0..3 {
                mat[r][c] = a_rot[r][c];
            }
        }
        let mc = [ci[6].abs(), ci[7].abs(), ci[8].abs()];
        // |skew(mc)| symmetric nonnegative upper/lower off-diagonal blocks.
        let skew = [[0.0, mc[2], mc[1]], [mc[2], 0.0, mc[0]], [mc[1], mc[0], 0.0]];
        for r in 0..3 {
            for c in 0..3 {
                mat[r][3 + c] = skew[r][c];
                mat[3 + r][c] = skew[r][c];
            }
        }
        let am = ci[9].abs();
        mat[3][3] = am;
        mat[4][4] = am;
        mat[5][5] = am;
        abs_inert[b] = mat;
    }

    // Backward pass: accumulate subtree |cinert| upward to parents.
    for b in (0..nlink).rev() {
        if let Some(p) = model.links()[b].parent() {
            let child = abs_inert[b];
            for r in 0..6 {
                for c in 0..6 {
                    abs_inert[p][r][c] += child[r][c];
                }
            }
        }
    }

    // Map each DoF -> owning link and parent DoF.
    let mut dof_link = vec![0usize; nv];
    let mut dof_parent: Vec<Option<usize>> = vec![None; nv];
    for (link_idx, link) in model.links().iter().enumerate() {
        if let Some(va) = model.dof_index(link_idx) {
            let ndof = link.joint().dof_count();
            let mut ancestor_dof = None;
            let mut cur_parent = link.parent();
            while let Some(p) = cur_parent {
                if let Some(pva) = model.dof_index(p) {
                    let pnd = model.links()[p].joint().dof_count();
                    if pnd > 0 {
                        ancestor_dof = Some(pva + pnd - 1);
                        break;
                    }
                }
                cur_parent = model.links()[p].parent();
            }
            for col in 0..ndof {
                let d = va + col;
                dof_link[d] = link_idx;
                dof_parent[d] = if col == 0 { ancestor_dof } else { Some(d - 1) };
            }
        }
    }

    let mut scale = vec![0.0_f64; nv * nv];
    for i in 0..nv {
        let abs_si: [f64; 6] = core::array::from_fn(|k| cdof[i][k].abs());
        let inert = &abs_inert[dof_link[i]];
        let mut crb_s = [0.0_f64; 6];
        for r in 0..6 {
            let mut sum = 0.0_f64;
            for c in 0..6 {
                sum += inert[r][c] * abs_si[c];
            }
            crb_s[r] = sum;
        }
        let mut cur = Some(i);
        while let Some(j) = cur {
            let mut dot = 0.0_f64;
            for k in 0..6 {
                dot += cdof[j][k].abs() * crb_s[k];
            }
            scale[i * nv + j] = dot;
            scale[j * nv + i] = dot;
            cur = dof_parent[j];
        }
    }

    // Add reflected rotor armature on diagonal.
    for (link_idx, link) in model.links().iter().enumerate() {
        if let Some(va) = model.dof_index(link_idx) {
            let arm = link.joint().effective_armature().abs();
            for col in 0..link.joint().dof_count() {
                let d = va + col;
                scale[d * nv + d] += arm;
            }
        }
    }
    scale
}

/// Componentwise `f32` forward-error bounds for `M`, `qacc_smooth`, and `qacc`
/// (matching MuJoCo `mass_rounding_atol`, `parity/SKILL.md:357-379`).
///
/// Returns `None` if `mass_dense` is singular or dimensions mismatch.
#[must_use]
pub fn mass_rounding_atol(
    nv: usize,
    mass_dense: &[f64],
    scale_dense: &[f64],
    qacc_smooth: &[f64],
    qfrc_smooth: &[f64],
    qacc: &[f64],
    qfrc_constraint: &[f64],
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    if nv == 0 {
        return Some((Vec::new(), Vec::new(), Vec::new()));
    }
    if mass_dense.len() != nv * nv
        || scale_dense.len() != nv * nv
        || qacc_smooth.len() != nv
        || qfrc_smooth.len() != nv
        || qacc.len() != nv
        || qfrc_constraint.len() != nv
    {
        return None;
    }
    let inv_m = invert_dense(nv, mass_dense)?;
    let eps = f64::from(f32::EPSILON);
    let c_eps = FLOAT32_ROUNDING_FACTOR * eps;

    let m_atol: Vec<f64> = scale_dense.iter().map(|&s| c_eps * s.abs()).collect();

    let compute_bound = |x: &[f64], f_abs: &[f64]| -> Vec<f64> {
        let mut rhs = vec![0.0_f64; nv];
        for i in 0..nv {
            let mut sum = f_abs[i];
            let row = &scale_dense[i * nv..(i + 1) * nv];
            for j in 0..nv {
                sum += row[j].abs() * x[j].abs();
            }
            rhs[i] = sum;
        }
        let mut out = vec![0.0_f64; nv];
        for i in 0..nv {
            let mut sum = 0.0_f64;
            let row = &inv_m[i * nv..(i + 1) * nv];
            for j in 0..nv {
                sum += row[j].abs() * rhs[j];
            }
            out[i] = c_eps * sum;
        }
        out
    };

    let abs_smooth: Vec<f64> = qfrc_smooth.iter().map(|v| v.abs()).collect();
    let abs_total: Vec<f64> = qfrc_smooth
        .iter()
        .zip(qfrc_constraint.iter())
        .map(|(s, c)| s.abs() + c.abs())
        .collect();
    let qacc_smooth_atol = compute_bound(qacc_smooth, &abs_smooth);
    let qacc_atol = compute_bound(qacc, &abs_total);
    Some((m_atol, qacc_smooth_atol, qacc_atol))
}

/// One contact summary for order-insensitive parity matching ([`contact_mismatches`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParityContact {
    /// First geom index.
    pub geom_a: usize,
    /// Second geom index.
    pub geom_b: usize,
    /// Signed separation distance `[m]` (`< include_margin` is active).
    pub dist_m: f64,
    /// Contact inclusion threshold `margin - gap` `[m]`.
    pub include_margin_m: f64,
}

/// Order-insensitive per-geom-pair contact count comparison excluding threshold-grazing
/// contacts within `dist_tolerance_m` of `include_margin_m` (MuJoCo `contact_mismatches`).
///
/// Returns a deterministic `BTreeMap<(min_geom, max_geom), (ref_count, cand_count)>`
/// containing only pairs whose non-grazing counts differ.
#[must_use]
pub fn contact_mismatches(
    reference: &[ParityContact],
    candidate: &[ParityContact],
    dist_tolerance_m: f64,
) -> BTreeMap<(usize, usize), (usize, usize)> {
    let count_map = |contacts: &[ParityContact]| -> BTreeMap<(usize, usize), usize> {
        let mut counts = BTreeMap::new();
        for c in contacts {
            if (c.dist_m - c.include_margin_m).abs() <= dist_tolerance_m {
                continue;
            }
            let pair = if c.geom_a <= c.geom_b {
                (c.geom_a, c.geom_b)
            } else {
                (c.geom_b, c.geom_a)
            };
            *counts.entry(pair).or_insert(0) += 1;
        }
        counts
    };
    let ref_counts = count_map(reference);
    let cand_counts = count_map(candidate);
    let mut keys = BTreeSet::new();
    keys.extend(ref_counts.keys().copied());
    keys.extend(cand_counts.keys().copied());

    let mut diff = BTreeMap::new();
    for pair in keys {
        let rc = ref_counts.get(&pair).copied().unwrap_or(0);
        let cc = cand_counts.get(&pair).copied().unwrap_or(0);
        if rc != cc {
            diff.insert(pair, (rc, cc));
        }
    }
    diff
}

/// Returns `true` if any contact lies within `dist_tolerance_m` of its `include_margin_m`
/// threshold (a primary indicator of `f32`-ambiguous contact activation).
#[must_use]
pub fn has_grazing_contact(contacts: &[ParityContact], dist_tolerance_m: f64) -> bool {
    contacts
        .iter()
        .any(|c| (c.dist_m - c.include_margin_m).abs() <= dist_tolerance_m)
}

/// Round every element of `slice` through IEEE-754 `f32` and back to `f64`
/// (emulating `f32` state quantization for Level-2 / Level-3 shadow rollouts).
pub fn round_slice_f32(slice: &mut [f64]) {
    for v in slice.iter_mut() {
        *v = f64::from(*v as f32);
    }
}

/// Deterministic zero-dependency splitmix/LCG stream for repeatable `f32` shadow perturbations.
#[derive(Clone, Copy, Debug)]
pub struct ParityRng {
    state: u64,
}

impl ParityRng {
    /// Create a deterministic stream from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    /// Sample a uniform `f64` in `[-1.0, 1.0]`.
    pub fn uniform_signed(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((self.state >> 11) as f64) / ((1_u64 << 53) as f64);
        2.0 * u - 1.0
    }
}

/// Synthesize a 1-ULP `f32`-equivalent generalized force perturbation `dqfrc`
/// for Level-3 CPU shadow rollouts (matching MuJoCo `float32_perturbation`).
#[must_use]
pub fn float32_shadow_perturbation(
    nv: usize,
    mass_dense: &[f64],
    qacc_atol: &[f64],
    qfrc_actuator_atol: &[f64],
    rng: &mut ParityRng,
) -> Vec<f64> {
    if nv == 0 || mass_dense.len() != nv * nv || qacc_atol.len() != nv {
        return vec![0.0_f64; nv];
    }
    let mut da = vec![0.0_f64; nv];
    for i in 0..nv {
        da[i] = qacc_atol[i] * rng.uniform_signed();
    }
    let mut dqfrc = vec![0.0_f64; nv];
    let inv_factor = 1.0 / FLOAT32_ROUNDING_FACTOR;
    for i in 0..nv {
        let mut sum = 0.0_f64;
        let row = &mass_dense[i * nv..(i + 1) * nv];
        for j in 0..nv {
            sum += row[j] * da[j];
        }
        if let Some(&fa) = qfrc_actuator_atol.get(i) {
            sum += fa * rng.uniform_signed();
        }
        dqfrc[i] = sum * inv_factor;
    }
    dqfrc
}

/// Level-3 open-loop rollout parity classification comparing candidate vs referee error
/// against the `f32`-perturbed CPU shadow baseline and per-step contact ambiguity flags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RolloutParityVerdict {
    /// Candidate error stayed within `ratio_threshold * baseline + floor_atol` on all steps.
    WithinF32Noise {
        /// Maximum candidate velocity error observed across the rollout.
        max_err: f64,
    },
    /// Divergence occurred only at or after a `f32`-ambiguous contact state.
    ChaoticAfterAmbiguousStep {
        /// First step flagged as `f32`-ambiguous.
        first_ambiguous_step: usize,
        /// Maximum candidate velocity error observed across the rollout.
        max_err: f64,
    },
    /// Candidate exceeded the `f32` shadow baseline on an unambiguous step (genuine bug!).
    GenuineParityBug {
        /// Earliest unambiguous step exceeding the baseline bound.
        first_bug_step: usize,
        /// Candidate error at `first_bug_step`.
        err: f64,
        /// Shadow `f32` CPU baseline at `first_bug_step`.
        baseline: f64,
    },
}

/// Classify a rollout trajectory of length `T` into [`RolloutParityVerdict`].
#[must_use]
pub fn classify_rollout_parity(
    qvel_err: &[f64],
    qvel_f32_baseline: &[f64],
    ambiguous: &[bool],
    ratio_threshold: f64,
    floor_atol: f64,
) -> RolloutParityVerdict {
    let n = qvel_err.len().min(qvel_f32_baseline.len()).min(ambiguous.len());
    let mut first_ambiguous: Option<usize> = None;
    let mut max_err = 0.0_f64;
    let mut exceeded_after_ambiguous = false;

    for t in 0..n {
        let err = qvel_err[t];
        let base = qvel_f32_baseline[t];
        if err > max_err {
            max_err = err;
        }
        if ambiguous[t] && first_ambiguous.is_none() {
            first_ambiguous = Some(t);
        }
        let bound = floor_atol + ratio_threshold * base.abs();
        if !err.is_finite() || err > bound {
            if first_ambiguous.is_none() {
                return RolloutParityVerdict::GenuineParityBug {
                    first_bug_step: t,
                    err,
                    baseline: base,
                };
            }
            exceeded_after_ambiguous = true;
        }
    }

    if exceeded_after_ambiguous
        && let Some(step) = first_ambiguous
    {
        RolloutParityVerdict::ChaoticAfterAmbiguousStep {
            first_ambiguous_step: step,
            max_err,
        }
    } else {
        RolloutParityVerdict::WithinF32Noise { max_err }
    }
}

/// Safe partial-pivoted Gauss–Jordan inversion of a dense `n × n` matrix.
fn invert_dense(n: usize, a: &[f64]) -> Option<Vec<f64>> {
    let mut aug = vec![0.0_f64; n * (2 * n)];
    for r in 0..n {
        for c in 0..n {
            let v = a[r * n + c];
            if !v.is_finite() {
                return None;
            }
            aug[r * 2 * n + c] = v;
        }
        aug[r * 2 * n + n + r] = 1.0;
    }

    for col in 0..n {
        let mut piv_row = col;
        let mut piv_abs = aug[col * 2 * n + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * 2 * n + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if !piv_abs.is_finite() || piv_abs < 1.0e-18 {
            return None;
        }
        if piv_row != col {
            for k in 0..(2 * n) {
                aug.swap(col * 2 * n + k, piv_row * 2 * n + k);
            }
        }
        let inv_piv = 1.0 / aug[col * 2 * n + col];
        for k in col..(2 * n) {
            aug[col * 2 * n + k] *= inv_piv;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r * 2 * n + col];
            if factor == 0.0 {
                continue;
            }
            for k in col..(2 * n) {
                let sub = factor * aug[col * 2 * n + k];
                aug[r * 2 * n + k] -= sub;
            }
        }
    }

    let mut inv = vec![0.0_f64; n * n];
    for r in 0..n {
        for c in 0..n {
            let v = aug[r * 2 * n + n + c];
            if !v.is_finite() {
                return None;
            }
            inv[r * n + c] = v;
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ga::{Mat3, Se3, So3, Vec3};
    use fs_mbd::articulated::com_frame::{com_crba_into, com_pos_into, default_tree_sparsity};
    use fs_mbd::articulated::tree_sparse::TreeSparseMatrix;
    use fs_mbd::articulated::{ArticulatedModel, BaseState, JointModel, Link, SpatialInertia};

    #[test]
    fn level1_stage_isolation_antipodal_quats_and_stiff_actuator_conditioning() {
        let reference = ForwardSnapshot {
            xpos: vec![0.1, 0.2, 0.3],
            xquat: vec![0.707_106_781_186_547_6, 0.0, 0.707_106_781_186_547_6, 0.0],
            actuator_force: vec![0.0],
            qfrc_actuator: vec![0.0],
            qacc: vec![1.25],
            ..Default::default()
        };

        // Antipodal quaternion (-q) with identical rotation must report 0 error.
        let mut cand = reference.clone();
        cand.xquat = reference.xquat.iter().map(|v| -v).collect();
        // High-gain servo (kp = 1e6) with 1-ULP f32 rounding on length = 1.0 -> ~0.12 N drift.
        let kp = 1.0e6;
        let f32_drift = kp * f64::from(f32::EPSILON);
        cand.actuator_force = vec![f32_drift];
        cand.qfrc_actuator = vec![2.0 * f32_drift];

        let tols = ForwardTolerances::default();
        let rep_no_extra = compare_forward_stages(&reference, &cand, &tols, &ExtraRoundingBounds::default());
        assert_eq!(
            rep_no_extra.first_failing_stage,
            Some(ParityStage::VelocityAndForces),
            "unconditioned stiff servo must flag VelocityAndForces"
        );
        assert!(rep_no_extra.field("xquat").unwrap().max_normalized_error < 1.0e-12);

        // Adding actuator_rounding_atol resolves the legitimate f32 servo rounding!
        let (f_atol, q_atol) = actuator_rounding_atol(
            &[AffineActuatorBoundSpec {
                gain_prm: [kp, 0.0, 0.0],
                bias_prm: [0.0, -kp, 0.0],
                clamped_input: 1.0,
                length: 1.0,
                velocity: 0.0,
            }],
            1,
            &[2.0],
        );
        let extra = ExtraRoundingBounds {
            actuator_force: f_atol,
            qfrc_actuator: q_atol,
            ..Default::default()
        };
        let rep_cond = compare_forward_stages(&reference, &cand, &tols, &extra);
        assert!(rep_cond.all_passed(), "conditioned report must pass: {rep_cond:?}");
    }

    #[test]
    fn crb_parallel_axis_mass_scale_bounds_light_distal_finger() {
        // Heavy torso + very light distal finger 2 m away -> huge CRB parallel-axis scale vs M_finger.
        let torso_i = SpatialInertia::new(
            40.0,
            Vec3::new(0.0, 0.0, 0.0),
            Mat3::from_rows([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]),
        )
        .unwrap();
        let finger_i = SpatialInertia::new(
            0.01,
            Vec3::new(0.02, 0.0, 0.0),
            Mat3::from_rows([
                [1.0e-5, 0.0, 0.0],
                [0.0, 1.0e-5, 0.0],
                [0.0, 0.0, 1.0e-5],
            ]),
        )
        .unwrap();
        let model = ArticulatedModel::new(vec![
            Link::new(
                "torso",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
                torso_i,
            ),
            Link::new(
                "finger",
                Some(0),
                Se3::from_parts(So3::identity(), Vec3::new(2.0, 0.0, 0.0)).unwrap(),
                JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
                finger_i,
            ),
        ])
        .unwrap();

        let mut com_ws = ComFrameWorkspace::new(&model);
        let pat = default_tree_sparsity(&model).unwrap();
        let mut mass_sp = TreeSparseMatrix::new(&pat);
        com_pos_into(&model, BaseState::stationary(Se3::identity()), &[0.3, -0.4], &mut com_ws).unwrap();
        com_crba_into(&model, &pat, &mut com_ws, &mut mass_sp).unwrap();

        let nv = model.dof_count();
        let mut mass_dense = vec![0.0_f64; nv * nv];
        for r in 0..nv {
            for c in 0..nv {
                mass_dense[r * nv + c] = mass_sp.entry(r, c);
            }
        }
        let scale = mass_matrix_scale(&model, &com_ws);
        // Parallel-axis scale on distal finger is much larger than true M[1,1].
        assert!(scale[1 * nv + 1] > mass_dense[1 * nv + 1]);

        let (m_atol, qacc_s_atol, qacc_atol) = mass_rounding_atol(
            nv,
            &mass_dense,
            &scale,
            &[1.0, 10.0],
            &[5.0, 0.1],
            &[1.0, 10.0],
            &[0.0, 0.0],
        )
        .expect("invertible M");
        assert!(m_atol[1 * nv + 1] > 0.0);
        assert!(qacc_s_atol[1] > qacc_s_atol[0]);
        assert!(qacc_atol[1] > 0.0);

        let mut rng = ParityRng::new(42);
        let dqfrc = float32_shadow_perturbation(nv, &mass_dense, &qacc_atol, &[0.0, 0.0], &mut rng);
        assert_eq!(dqfrc.len(), nv);
        assert!(dqfrc.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn order_insensitive_contact_matching_and_level3_rollout_verdicts() {
        // Reversed pair order (3,1) vs (1,3) and grazing contact near include_margin match cleanly.
        let r = vec![
            ParityContact {
                geom_a: 1,
                geom_b: 3,
                dist_m: -0.002,
                include_margin_m: 0.0,
            },
            ParityContact {
                geom_a: 2,
                geom_b: 5,
                dist_m: 0.000_005, // within 1e-5 grazing band -> ignored
                include_margin_m: 0.0,
            },
        ];
        let c = vec![ParityContact {
            geom_a: 3,
            geom_b: 1,
            dist_m: -0.002_001,
            include_margin_m: 0.0,
        }];
        assert!(has_grazing_contact(&r, DEFAULT_CONTACT_DIST_TOLERANCE_M));
        assert!(contact_mismatches(&r, &c, DEFAULT_CONTACT_DIST_TOLERANCE_M).is_empty());

        // Missing deep contact IS flagged under canonical (min, max) key.
        let c_missing: Vec<ParityContact> = Vec::new();
        let diff = contact_mismatches(&r, &c_missing, DEFAULT_CONTACT_DIST_TOLERANCE_M);
        assert_eq!(diff.get(&(1, 3)), Some(&(1, 0)));

        // Level-3 rollout classification: chaotic after ambiguous step vs genuine bug before ambiguity.
        assert!(matches!(
            classify_rollout_parity(
                &[1e-6, 2e-6, 0.5, 1.2],
                &[1e-6, 2e-6, 3e-6, 4e-6],
                &[false, false, true, false],
                10.0,
                1e-5,
            ),
            RolloutParityVerdict::ChaoticAfterAmbiguousStep {
                first_ambiguous_step: 2,
                ..
            }
        ));
        assert!(matches!(
            classify_rollout_parity(
                &[1e-6, 0.25, 0.5, 1.2],
                &[1e-6, 2e-6, 3e-6, 4e-6],
                &[false, false, true, false],
                10.0,
                1e-5,
            ),
            RolloutParityVerdict::GenuineParityBug {
                first_bug_step: 1,
                ..
            }
        ));
    }
}
