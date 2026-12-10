//! Three-level GPU (`f32`) ↔ CPU (`f64`) physics referee parity harness (MuJoCo
//! `doc/skills/parity/SKILL.md`, M1).
//!
//! Comparing raw multi-step trajectories between an accelerated `f32` engine
//! (e.g. Spark / GPU batch physics) and a `f64` CPU referee (FrankenSim)
//! without conditioning bounds produces false positives on:
//! 1. **Stiff affine actuators** (`k_p ~ 1e4..1e6`), where a single `f32` ULP in
//!    transmission length/velocity shifts `actuator_force` legitimately by
//!    `O(eps_f32 * (|g| |u| + |b|))`;
//! 2. **Parallel-axis cancellation in CRBA mass matrices**, where light distal
//!    links far from the subtree CoM accumulate `m |r|^2` terms much larger than
//!    the resulting entries of `M`; and
//! 3. **Contact ordering & threshold grazing**, where parallel narrowphase
//!    permutes slots, flips `(g1, g2)` pairs, or crosses `includemargin` within
//!    `1e-5 m` or `ccd_tolerance`.
//!
//! This module implements all three MuJoCo parity levels in pure, deterministic,
//! `#![forbid(unsafe_code)]` Rust with zero FMA and zero `HashMap`:
//! - **Level 1 (`evaluate_stage_parity`)**: 6-stage topological forward isolation
//!   with antipodal quaternion alignment, `actuator_rounding_atol`, and CRB
//!   `mass_rounding_atol`;
//! - **Order-insensitive contact matching (`contact_pair_mismatches`)** and
//!   **`f32` ambiguity classification (`detect_contact_ambiguity`)**;
//! - **Level 2/3 (`float32_force_perturbation`, `evaluate_rollout_parity`)**:
//!   distinguishes genuine parity defects from expected `f32` sensitivity and
//!   chaotic divergence triggered after an ambiguous grazing contact.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

/// IEEE-754 single-precision machine epsilon (`2^-23 ~= 1.1920929e-7`).
pub const FLOAT32_EPS: f64 = f32::EPSILON as f64;

/// Conservative ULP multiplier used for `f32` forward-error envelopes (MuJoCo parity skill).
pub const FLOAT32_ROUNDING_FACTOR: f64 = 8.0_f64;

/// Default contact threshold-grazing exclusion band around `includemargin` (`1e-5 m`).
pub const DEFAULT_CONTACT_DIST_TOLERANCE_M: f64 = 1.0e-5_f64;

/// Typed fail-closed errors for referee parity calculations.
#[derive(Debug, Clone, PartialEq)]
pub enum ParityError {
    /// Slice length mismatch between two inputs or against declared dimensions.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Non-finite scalar (`NaN` or `±inf`) encountered where a finite value is required.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Offending index.
        index: usize,
    },
    /// Invalid scalar parameter (e.g. negative tolerance).
    InvalidParameter {
        /// Diagnostic parameter name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Parent body or DoF index out of valid topological order / bounds.
    InvalidTopology {
        /// Diagnostic context.
        context: &'static str,
        /// Offending index.
        index: usize,
    },
    /// Dense mass matrix `M` was singular during `|M^{-1}|` conditioning bound inversion.
    SingularMassMatrix {
        /// Elimination pivot row where `|pivot| <= 1e-15`.
        row: usize,
    },
}

impl fmt::Display for ParityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "parity length mismatch for {field}: expected {expected}, got {actual}"
            ),
            Self::NonFinite { field, index } => {
                write!(f, "parity non-finite value in {field}[{index}]")
            }
            Self::InvalidParameter { field, value } => {
                write!(f, "parity invalid parameter {field}={value}")
            }
            Self::InvalidTopology { context, index } => {
                write!(f, "parity invalid topology in {context} at index {index}")
            }
            Self::SingularMassMatrix { row } => {
                write!(f, "parity singular mass matrix at pivot row {row}")
            }
        }
    }
}

impl std::error::Error for ParityError {}

/// Six topological forward-dynamics stages inspected in causal order.
///
/// The **first** stage whose normalized error exceeds `1.0` identifies the root-cause
/// subsystem rather than downstream error propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ParityStage {
    /// Stage 1: Forward kinematics (`xpos`, `xquat`, `site_xpos`, `subtree_com`).
    Kinematics = 1,
    /// Stage 2: Spatial/fixed tendons and actuator transmission lengths.
    TendonsAndLengths = 2,
    /// Stage 3: Composite rigid-body mass matrix `M`.
    MassMatrix = 3,
    /// Stage 4: Velocity-stage forces (`actuator_force`, `qfrc_actuator`, `qfrc_bias`, `qfrc_passive`).
    VelocityAndForces = 4,
    /// Stage 5: Unconstrained smooth dynamics (`qfrc_smooth`, `qacc_smooth`).
    SmoothDynamics = 5,
    /// Stage 6: Iterative constraint solver output (`qfrc_constraint`, `qacc`).
    ConstraintDynamics = 6,
}

/// Pair of `(atol, rtol)` tolerances for normalized error
/// `|ref - cand| / (atol + rtol * |ref| + extra_atol)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldTolerance {
    /// Absolute tolerance floor.
    pub atol: f64,
    /// Relative tolerance multiplier on `|ref|`.
    pub rtol: f64,
}

impl FieldTolerance {
    /// Construct a validated `(atol, rtol)` tolerance pair.
    #[must_use]
    pub const fn new(atol: f64, rtol: f64) -> Self {
        Self { atol, rtol }
    }
}

/// Default per-stage `(atol, rtol)` thresholds matching MuJoCo's parity skill table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageParityTolerances {
    /// Stage 1: `xpos`, `xquat`, `site_xpos`, `subtree_com` (`1e-5`, `1e-4`).
    pub kinematics: FieldTolerance,
    /// Stage 2: `ten_length`, `actuator_length` (`1e-5`, `1e-4`).
    pub tendons_and_lengths: FieldTolerance,
    /// Stage 3: mass matrix `M` (`1e-8`, `1e-5`).
    pub mass_matrix: FieldTolerance,
    /// Stage 4: `actuator_force`, `qfrc_actuator`, `qfrc_bias`, `qfrc_passive` (`1e-3`, `1e-3`).
    pub velocity_and_forces: FieldTolerance,
    /// Stage 5a: `qfrc_smooth` (`1e-3`, `1e-3`).
    pub qfrc_smooth: FieldTolerance,
    /// Stage 5b: `qacc_smooth` (`1e-2`, `1e-3`).
    pub qacc_smooth: FieldTolerance,
    /// Stage 6: `qfrc_constraint`, `qacc` (`1e-1`, `1e-2`).
    pub constraint_dynamics: FieldTolerance,
}

impl Default for StageParityTolerances {
    fn default() -> Self {
        Self {
            kinematics: FieldTolerance::new(1.0e-5, 1.0e-4),
            tendons_and_lengths: FieldTolerance::new(1.0e-5, 1.0e-4),
            mass_matrix: FieldTolerance::new(1.0e-8, 1.0e-5),
            velocity_and_forces: FieldTolerance::new(1.0e-3, 1.0e-3),
            qfrc_smooth: FieldTolerance::new(1.0e-3, 1.0e-3),
            qacc_smooth: FieldTolerance::new(1.0e-2, 1.0e-3),
            constraint_dynamics: FieldTolerance::new(1.0e-1, 1.0e-2),
        }
    }
}

/// One affine actuator descriptor for computing `actuator_rounding_atol`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineActuatorSample {
    /// Effective input magnitude `|u|` or `|act|` after range clamping.
    pub abs_input: f64,
    /// Transmission length `L`.
    pub length: f64,
    /// Transmission velocity `L_dot`.
    pub velocity: f64,
    /// Gain parameters `[g0, g1, g2]`.
    pub gain_prm: [f64; 3],
    /// Bias parameters `[b0, b1, b2]`.
    pub bias_prm: [f64; 3],
    /// Whether this actuator uses affine gain/bias (non-affine actuators get `0.0`).
    pub is_affine: bool,
}

/// Output of [`actuator_rounding_atol`].
#[derive(Debug, Clone, PartialEq)]
pub struct ActuatorRoundingBounds {
    /// Per-actuator `f32` rounding bound for `actuator_force` (length `nu`).
    pub actuator_force: Vec<f64>,
    /// Per-DoF `f32` rounding bound for `qfrc_actuator = |J_act|^T * actuator_force` (length `nv`).
    pub qfrc_actuator: Vec<f64>,
}

/// Compute componentwise `f32` rounding envelopes for stiff affine actuators
/// (`FLOAT32_ROUNDING_FACTOR * eps_f32 * (gain_terms * |input| + bias_terms)`)
/// and map them into generalized force space via `|moment|^T * force_atol`.
///
/// `moment_dense` is row-major `nu × nv`.
///
/// # Errors
/// Fails closed on mismatched lengths or non-finite parameters.
pub fn actuator_rounding_atol(
    actuators: &[AffineActuatorSample],
    moment_dense: &[f64],
    nv: usize,
) -> Result<ActuatorRoundingBounds, ParityError> {
    let nu = actuators.len();
    let expected_m = nu.saturating_mul(nv);
    if moment_dense.len() != expected_m {
        return Err(ParityError::LengthMismatch {
            field: "moment_dense",
            expected: expected_m,
            actual: moment_dense.len(),
        });
    }
    for (i, &v) in moment_dense.iter().enumerate() {
        if !v.is_finite() {
            return Err(ParityError::NonFinite {
                field: "moment_dense",
                index: i,
            });
        }
    }

    let mut force_atol = vec![0.0_f64; nu];
    for (i, a) in actuators.iter().enumerate() {
        if !(a.abs_input.is_finite()
            && a.abs_input >= 0.0
            && a.length.is_finite()
            && a.velocity.is_finite()
            && a.gain_prm.iter().all(|v| v.is_finite())
            && a.bias_prm.iter().all(|v| v.is_finite()))
        {
            return Err(ParityError::NonFinite {
                field: "actuators",
                index: i,
            });
        }
        if a.is_affine {
            let gain_terms = a.gain_prm[0].abs()
                + (a.gain_prm[1] * a.length).abs()
                + (a.gain_prm[2] * a.velocity).abs();
            let bias_terms = a.bias_prm[0].abs()
                + (a.bias_prm[1] * a.length).abs()
                + (a.bias_prm[2] * a.velocity).abs();
            force_atol[i] =
                FLOAT32_ROUNDING_FACTOR * FLOAT32_EPS * (gain_terms * a.abs_input + bias_terms);
        }
    }

    let mut qfrc_atol = vec![0.0_f64; nv];
    for i in 0..nu {
        let fi = force_atol[i];
        if fi == 0.0 {
            continue;
        }
        let row = &moment_dense[i * nv..(i + 1) * nv];
        for (d, &m_id) in row.iter().enumerate() {
            qfrc_atol[d] += m_id.abs() * fi;
        }
    }

    Ok(ActuatorRoundingBounds {
        actuator_force: force_atol,
        qfrc_actuator: qfrc_atol,
    })
}

/// Spatial inertia magnitude record for one body in subtree-CoM frame (MuJoCo `cinert`
/// layout: `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz, m*cx, m*cy, m*cz, mass]`).
pub type BodyCinert10 = [f64; 10];

/// Output of [`mass_rounding_atol`].
#[derive(Debug, Clone, PartialEq)]
pub struct MassRoundingBounds {
    /// Entrywise `f32` rounding envelope for dense `nv × nv` mass matrix `M`.
    pub mass_matrix: Vec<f64>,
    /// Per-DoF `f32` rounding envelope for `qacc_smooth = M^{-1} qfrc_smooth`.
    pub qacc_smooth: Vec<f64>,
    /// Per-DoF `f32` rounding envelope for constrained `qacc`.
    pub qacc: Vec<f64>,
}

/// Compute the parallel-axis cancellation scale matrix `scale[i, j]` (`nv × nv`) by
/// propagating `|cinert|` upward along `body_parent` and contracting `|cdof_j|^T |crb_b| |cdof_i|`.
///
/// `body_parent[b]` must be `None` for roots or `Some(p)` with `p < b` (topological order).
/// `dof_parent[i]` must be `None` for tree roots or `Some(p)` with `p < i`.
///
/// # Errors
/// Fails closed on mismatched slice lengths, non-finite inputs, or non-topological parents.
pub fn crb_mass_scale(
    body_parent: &[Option<usize>],
    body_cinert: &[BodyCinert10],
    dof_body: &[usize],
    dof_parent: &[Option<usize>],
    cdof: &[[f64; 6]],
    dof_armature: &[f64],
) -> Result<Vec<f64>, ParityError> {
    let nbody = body_parent.len();
    let nv = dof_body.len();
    if body_cinert.len() != nbody {
        return Err(ParityError::LengthMismatch {
            field: "body_cinert",
            expected: nbody,
            actual: body_cinert.len(),
        });
    }
    if dof_parent.len() != nv {
        return Err(ParityError::LengthMismatch {
            field: "dof_parent",
            expected: nv,
            actual: dof_parent.len(),
        });
    }
    if cdof.len() != nv {
        return Err(ParityError::LengthMismatch {
            field: "cdof",
            expected: nv,
            actual: cdof.len(),
        });
    }
    if dof_armature.len() != nv {
        return Err(ParityError::LengthMismatch {
            field: "dof_armature",
            expected: nv,
            actual: dof_armature.len(),
        });
    }

    // Build 6x6 elementwise-abs spatial inertia per body and accumulate upward.
    let mut inertia = vec![[[0.0_f64; 6]; 6]; nbody];
    for b in 0..nbody {
        let c = body_cinert[b];
        if !c.iter().all(|v| v.is_finite()) {
            return Err(ParityError::NonFinite {
                field: "body_cinert",
                index: b,
            });
        }
        let ab = [
            c[0].abs(),
            c[1].abs(),
            c[2].abs(),
            c[3].abs(),
            c[4].abs(),
            c[5].abs(),
            c[6].abs(),
            c[7].abs(),
            c[8].abs(),
            c[9].abs(),
        ];
        let mat = &mut inertia[b];
        // Upper-left 3x3 rotational block.
        mat[0][0] = ab[0];
        mat[1][1] = ab[1];
        mat[2][2] = ab[2];
        mat[0][1] = ab[3];
        mat[1][0] = ab[3];
        mat[0][2] = ab[4];
        mat[2][0] = ab[4];
        mat[1][2] = ab[5];
        mat[2][1] = ab[5];
        // Off-diagonal 3x3 |skew(m*c)| coupling blocks.
        mat[0][4] = ab[8];
        mat[1][3] = ab[8];
        mat[4][0] = ab[8];
        mat[3][1] = ab[8];
        mat[0][5] = ab[7];
        mat[2][3] = ab[7];
        mat[5][0] = ab[7];
        mat[3][2] = ab[7];
        mat[1][5] = ab[6];
        mat[2][4] = ab[6];
        mat[5][1] = ab[6];
        mat[4][2] = ab[6];
        // Lower-right 3x3 mass * I_3 block.
        mat[3][3] = ab[9];
        mat[4][4] = ab[9];
        mat[5][5] = ab[9];
    }

    for b in (0..nbody).rev() {
        if let Some(p) = body_parent[b] {
            if p >= b {
                return Err(ParityError::InvalidTopology {
                    context: "body_parent (must satisfy parent < child)",
                    index: b,
                });
            }
            let child = inertia[b];
            for r in 0..6 {
                for c in 0..6 {
                    inertia[p][r][c] += child[r][c];
                }
            }
        }
    }

    let mut scale = vec![0.0_f64; nv * nv];
    for i in 0..nv {
        let b = dof_body[i];
        if b >= nbody {
            return Err(ParityError::InvalidTopology {
                context: "dof_body",
                index: i,
            });
        }
        if !cdof[i].iter().all(|v| v.is_finite()) {
            return Err(ParityError::NonFinite {
                field: "cdof",
                index: i,
            });
        }
        if !dof_armature[i].is_finite() || dof_armature[i] < 0.0 {
            return Err(ParityError::InvalidParameter {
                field: "dof_armature",
                value: dof_armature[i],
            });
        }
        let abs_cdof_i = cdof[i].map(f64::abs);
        let mut crb_cdof = [0.0_f64; 6];
        for r in 0..6 {
            let mut acc = 0.0_f64;
            for c in 0..6 {
                acc += inertia[b][r][c] * abs_cdof_i[c];
            }
            crb_cdof[r] = acc;
        }
        let mut cur = Some(i);
        while let Some(j) = cur {
            let abs_cdof_j = cdof[j].map(f64::abs);
            let mut s = 0.0_f64;
            for r in 0..6 {
                s += abs_cdof_j[r] * crb_cdof[r];
            }
            scale[i * nv + j] = s;
            scale[j * nv + i] = s;
            let next = dof_parent[j];
            if let Some(p) = next
                && p >= j
            {
                return Err(ParityError::InvalidTopology {
                    context: "dof_parent (must satisfy parent < child)",
                    index: j,
                });
            }
            cur = next;
        }
        scale[i * nv + i] += dof_armature[i];
    }

    Ok(scale)
}

/// Compute componentwise `f32` forward-error bounds for `M`, `qacc_smooth`, and `qacc`
/// from dense symmetric mass matrix `mass_dense` (`nv × nv`) and its CRB parallel-axis
/// scale matrix `mass_scale` (`nv × nv`, e.g. from [`crb_mass_scale`]).
///
/// # Errors
/// Fails closed on mismatched lengths, non-finite inputs, or singular `mass_dense`.
pub fn mass_rounding_atol(
    nv: usize,
    mass_dense: &[f64],
    mass_scale: &[f64],
    qacc_smooth: &[f64],
    qfrc_smooth: &[f64],
    qacc: &[f64],
    qfrc_constraint: &[f64],
) -> Result<MassRoundingBounds, ParityError> {
    let nn = nv.saturating_mul(nv);
    check_len("mass_dense", mass_dense.len(), nn)?;
    check_len("mass_scale", mass_scale.len(), nn)?;
    check_len("qacc_smooth", qacc_smooth.len(), nv)?;
    check_len("qfrc_smooth", qfrc_smooth.len(), nv)?;
    check_len("qacc", qacc.len(), nv)?;
    check_len("qfrc_constraint", qfrc_constraint.len(), nv)?;
    check_finite("mass_dense", mass_dense)?;
    check_finite("mass_scale", mass_scale)?;
    check_finite("qacc_smooth", qacc_smooth)?;
    check_finite("qfrc_smooth", qfrc_smooth)?;
    check_finite("qacc", qacc)?;
    check_finite("qfrc_constraint", qfrc_constraint)?;

    if nv == 0 {
        return Ok(MassRoundingBounds {
            mass_matrix: Vec::new(),
            qacc_smooth: Vec::new(),
            qacc: Vec::new(),
        });
    }

    let inv_m = invert_dense_pivoted(nv, mass_dense)?;
    let factor = FLOAT32_ROUNDING_FACTOR * FLOAT32_EPS;

    let mass_matrix: Vec<f64> = mass_scale.iter().map(|&s| factor * s).collect();

    let eval_bound = |x: &[f64], f_abs: &[f64]| -> Vec<f64> {
        let mut rhs = vec![0.0_f64; nv];
        for r in 0..nv {
            let mut acc = f_abs[r];
            for c in 0..nv {
                acc += mass_scale[r * nv + c] * x[c].abs();
            }
            rhs[r] = acc;
        }
        let mut out = vec![0.0_f64; nv];
        for r in 0..nv {
            let mut acc = 0.0_f64;
            for c in 0..nv {
                acc += inv_m[r * nv + c].abs() * rhs[c];
            }
            out[r] = factor * acc;
        }
        out
    };

    let f_smooth_abs: Vec<f64> = qfrc_smooth.iter().map(|v| v.abs()).collect();
    let f_total_abs: Vec<f64> = qfrc_smooth
        .iter()
        .zip(qfrc_constraint.iter())
        .map(|(fs, fc)| fs.abs() + fc.abs())
        .collect();

    Ok(MassRoundingBounds {
        mass_matrix,
        qacc_smooth: eval_bound(qacc_smooth, &f_smooth_abs),
        qacc: eval_bound(qacc, &f_total_abs),
    })
}

/// Deterministic `f32`-ULP generalized force perturbation `dqfrc` for Level-3 CPU shadow
/// rollouts (MuJoCo `float32_perturbation`).
///
/// Computes `dqfrc = (M * (qacc_atol * u1) + qfrc_act_atol * u2) / FLOAT32_ROUNDING_FACTOR`
/// using a deterministic PCG32 PRNG keyed by `(seed, step_index)` with `u1, u2 in [-1, 1]`.
///
/// # Errors
/// Fails closed on mismatched lengths or non-finite inputs.
pub fn float32_force_perturbation(
    nv: usize,
    mass_dense: &[f64],
    qacc_atol: &[f64],
    qfrc_actuator_atol: Option<&[f64]>,
    seed: u64,
    step_index: u64,
) -> Result<Vec<f64>, ParityError> {
    check_len("mass_dense", mass_dense.len(), nv.saturating_mul(nv))?;
    check_len("qacc_atol", qacc_atol.len(), nv)?;
    check_finite("mass_dense", mass_dense)?;
    check_finite("qacc_atol", qacc_atol)?;
    if let Some(qa) = qfrc_actuator_atol {
        check_len("qfrc_actuator_atol", qa.len(), nv)?;
        check_finite("qfrc_actuator_atol", qa)?;
    }

    let mut rng = Pcg32::new(seed, step_index);
    let mut da = vec![0.0_f64; nv];
    for i in 0..nv {
        da[i] = qacc_atol[i] * rng.next_signed_unit();
    }
    let inv_factor = 1.0_f64 / FLOAT32_ROUNDING_FACTOR;
    let mut dqfrc = vec![0.0_f64; nv];
    for r in 0..nv {
        let mut acc = 0.0_f64;
        for c in 0..nv {
            acc += mass_dense[r * nv + c] * da[c];
        }
        if let Some(qa) = qfrc_actuator_atol {
            acc += qa[r] * rng.next_signed_unit();
        }
        dqfrc[r] = acc * inv_factor;
    }
    Ok(dqfrc)
}

/// One contact record for order-insensitive geom-pair parity matching.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanonicalContact {
    /// First geom identifier (need not be ordered relative to `geom_b`).
    pub geom_a: usize,
    /// Second geom identifier.
    pub geom_b: usize,
    /// Signed separation distance [m] (`< 0` penetration).
    pub dist_m: f64,
    /// Active contact threshold `margin - gap` [m].
    pub include_margin_m: f64,
    /// `true` for physics (`CONSTRAINT | PASSIVE`) contacts, `false` for sensor-only slots.
    pub is_exported_physics: bool,
}

impl CanonicalContact {
    /// Canonical unordered geom pair `(min, max)`.
    #[must_use]
    pub const fn canonical_pair(self) -> (usize, usize) {
        if self.geom_a <= self.geom_b {
            (self.geom_a, self.geom_b)
        } else {
            (self.geom_b, self.geom_a)
        }
    }

    /// Returns `true` if `|dist_m - include_margin_m| <= dist_tol`.
    #[must_use]
    pub fn is_grazing(self, dist_tol: f64) -> bool {
        (self.dist_m - self.include_margin_m).abs() <= dist_tol
    }
}

/// Compare two contact sets independent of array order and `(g1, g2)` orientation,
/// filtering out sensor-only slots and contacts grazing `includemargin` within `dist_tol`.
///
/// Returns a deterministic map `{(g_min, g_max): (ref_count, cand_count)}` containing
/// **only** geom pairs whose filtered contact counts disagree.
///
/// # Errors
/// Fails closed if `dist_tol < 0` or non-finite.
pub fn contact_pair_mismatches(
    ref_contacts: &[CanonicalContact],
    cand_contacts: &[CanonicalContact],
    dist_tol: f64,
) -> Result<BTreeMap<(usize, usize), (usize, usize)>, ParityError> {
    if !(dist_tol.is_finite() && dist_tol >= 0.0) {
        return Err(ParityError::InvalidParameter {
            field: "dist_tol",
            value: dist_tol,
        });
    }
    let ref_counts = filtered_contact_counts(ref_contacts, dist_tol);
    let cand_counts = filtered_contact_counts(cand_contacts, dist_tol);
    let mut mismatches = BTreeMap::new();
    for (&pair, &rc) in &ref_counts {
        let cc = cand_counts.get(&pair).copied().unwrap_or(0);
        if rc != cc {
            mismatches.insert(pair, (rc, cc));
        }
    }
    for (&pair, &cc) in &cand_counts {
        if !ref_counts.contains_key(&pair) {
            mismatches.insert(pair, (0, cc));
        }
    }
    Ok(mismatches)
}

/// Classification of whether a state's contact set is `f32` / CCD-tolerance ambiguous.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactAmbiguity {
    /// Contact counts are strictly separated from `includemargin` and invariant across all perturbations.
    Unambiguous,
    /// At least one exported physics contact lies within `dist_tol` of `includemargin`.
    GrazingThreshold,
    /// Contact counts changed under perturbation trial `trial_index` (`f32` rounding, `±ccd_tol`, or `10×/0.1× ccd_tol`).
    SensitiveToPerturbation {
        /// Zero-based index into `perturbed_contact_sets`.
        trial_index: usize,
    },
}

impl ContactAmbiguity {
    /// Returns `true` when contacts are ambiguous (`GrazingThreshold` or `SensitiveToPerturbation`).
    #[must_use]
    pub const fn is_ambiguous(self) -> bool {
        !matches!(self, Self::Unambiguous)
    }
}

/// Detect whether `base_contacts` is `f32`-ambiguous by checking threshold grazing
/// and comparing against a caller-supplied list of perturbed CPU evaluations
/// (e.g. `f32`-rounded state, `±ccd_tolerance` `qpos` nudges, and `10×`/`0.1×` `ccd_tolerance`).
///
/// # Errors
/// Fails closed if `dist_tol < 0` or non-finite.
pub fn detect_contact_ambiguity(
    base_contacts: &[CanonicalContact],
    perturbed_contact_sets: &[&[CanonicalContact]],
    dist_tol: f64,
) -> Result<ContactAmbiguity, ParityError> {
    if !(dist_tol.is_finite() && dist_tol >= 0.0) {
        return Err(ParityError::InvalidParameter {
            field: "dist_tol",
            value: dist_tol,
        });
    }
    if base_contacts
        .iter()
        .any(|c| c.is_exported_physics && c.is_grazing(dist_tol))
    {
        return Ok(ContactAmbiguity::GrazingThreshold);
    }
    let base_counts = filtered_contact_counts(base_contacts, dist_tol);
    for (trial_index, &trial_contacts) in perturbed_contact_sets.iter().enumerate() {
        let trial_counts = filtered_contact_counts(trial_contacts, dist_tol);
        if trial_counts != base_counts {
            return Ok(ContactAmbiguity::SensitiveToPerturbation { trial_index });
        }
    }
    Ok(ContactAmbiguity::Unambiguous)
}

/// One named field comparison sample fed into Level-1 topological stage isolation.
#[derive(Debug, Clone, Copy)]
pub struct StageFieldSample<'a> {
    /// Causal pipeline stage owning this field.
    pub stage: ParityStage,
    /// Human-readable field name (e.g. `"xpos"`, `"xquat"`, `"M"`, `"qacc"`).
    pub name: &'a str,
    /// Reference (`f64` CPU, actuation-conditioned for stages 5–6) flat values.
    pub reference: &'a [f64],
    /// Candidate (`f32` GPU or alternative backend) flat values.
    pub candidate: &'a [f64],
    /// `(atol, rtol)` tolerance pair.
    pub tolerance: FieldTolerance,
    /// Optional componentwise `extra_atol` envelope (from [`actuator_rounding_atol`] / [`mass_rounding_atol`]).
    pub extra_atol: Option<&'a [f64]>,
    /// When `true`, slices are packed `[w, x, y, z]` unit quaternions; antipodal sign `q ~ -q` is aligned per 4-tuple.
    pub is_quaternion_pack: bool,
}

/// Summary of the worst normalized error found in one field.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldParitySummary {
    /// Pipeline stage of this field.
    pub stage: ParityStage,
    /// Field name.
    pub name: String,
    /// Maximum normalized error `|ref - cand| / (atol + rtol * |ref| + extra_atol)` (`<= 1.0` passes).
    pub max_normalized_error: f64,
    /// Index of the worst element.
    pub worst_index: usize,
    /// Reference value at `worst_index`.
    pub ref_value: f64,
    /// Candidate value at `worst_index` (sign-aligned for quaternions).
    pub cand_value: f64,
    /// Whether `max_normalized_error <= 1.0`.
    pub passed: bool,
}

/// Level-1 topological stage-isolation parity report.
#[derive(Debug, Clone, PartialEq)]
pub struct StageParityReport {
    /// Per-field summaries sorted in ascending topological stage order.
    pub fields: Vec<FieldParitySummary>,
    /// Earliest causal stage with a failing field (`None` iff all fields passed).
    pub first_failing_stage: Option<ParityStage>,
    /// Name of the first failing field inside `first_failing_stage`.
    pub first_failing_field: Option<String>,
    /// `true` iff every field satisfied `max_normalized_error <= 1.0`.
    pub all_passed: bool,
}

/// Evaluate Level-1 forward parity across arbitrary fields, sorting strictly in
/// topological [`ParityStage`] order to isolate the earliest root-cause stage.
///
/// # Errors
/// Fails closed on mismatched lengths, non-finite inputs, or quaternion slices
/// whose length is not a multiple of 4.
pub fn evaluate_stage_parity(
    samples: &[StageFieldSample<'_>],
) -> Result<StageParityReport, ParityError> {
    let mut summaries = Vec::with_capacity(samples.len());
    for s in samples {
        let n = s.reference.len();
        check_len("candidate", s.candidate.len(), n)?;
        if let Some(ex) = s.extra_atol {
            check_len("extra_atol", ex.len(), n)?;
            check_finite("extra_atol", ex)?;
        }
        check_finite("reference", s.reference)?;
        check_finite("candidate", s.candidate)?;
        if !(s.tolerance.atol.is_finite()
            && s.tolerance.atol >= 0.0
            && s.tolerance.rtol.is_finite()
            && s.tolerance.rtol >= 0.0)
        {
            return Err(ParityError::InvalidParameter {
                field: "tolerance",
                value: s.tolerance.atol,
            });
        }
        if s.is_quaternion_pack && !n.is_multiple_of(4) {
            return Err(ParityError::LengthMismatch {
                field: "quaternion_pack (must be multiple of 4)",
                expected: n + (4 - n % 4),
                actual: n,
            });
        }

        let mut worst_err = 0.0_f64;
        let mut worst_idx = 0usize;
        let mut worst_ref = 0.0_f64;
        let mut worst_cand = 0.0_f64;

        for i in 0..n {
            let rv = s.reference[i];
            let cv = if s.is_quaternion_pack {
                let q0 = (i / 4) * 4;
                let dot = s.reference[q0] * s.candidate[q0]
                    + s.reference[q0 + 1] * s.candidate[q0 + 1]
                    + s.reference[q0 + 2] * s.candidate[q0 + 2]
                    + s.reference[q0 + 3] * s.candidate[q0 + 3];
                if dot < 0.0 {
                    -s.candidate[i]
                } else {
                    s.candidate[i]
                }
            } else {
                s.candidate[i]
            };
            let extra = s.extra_atol.map_or(0.0, |e| e[i].max(0.0));
            let denom = s.tolerance.atol + s.tolerance.rtol * rv.abs() + extra;
            let err = if denom > 0.0 {
                (rv - cv).abs() / denom
            } else if (rv - cv).abs() == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
            if err > worst_err {
                worst_err = err;
                worst_idx = i;
                worst_ref = rv;
                worst_cand = cv;
            }
        }

        summaries.push(FieldParitySummary {
            stage: s.stage,
            name: s.name.to_owned(),
            max_normalized_error: worst_err,
            worst_index: worst_idx,
            ref_value: worst_ref,
            cand_value: worst_cand,
            passed: worst_err <= 1.0_f64,
        });
    }

    // Preserve causal pipeline order while breaking ties deterministically by input order.
    summaries.sort_by_key(|f| f.stage);
    let first_fail = summaries.iter().find(|f| !f.passed);
    let first_failing_stage = first_fail.map(|f| f.stage);
    let first_failing_field = first_fail.map(|f| f.name.clone());
    let all_passed = first_fail.is_none();

    Ok(StageParityReport {
        fields: summaries,
        first_failing_stage,
        first_failing_field,
        all_passed,
    })
}

/// Level-2 / Level-3 rollout parity classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RolloutParityVerdict {
    /// Candidate stayed within `max(abs_floor, baseline_mult * f32_baseline)` at every step.
    WithinFloat32Envelope,
    /// Candidate exceeded the `f32` baseline only at or after an ambiguous grazing contact step.
    DivergedAfterAmbiguousContact {
        /// First step index where an ambiguous contact occurred.
        first_ambiguous_step: usize,
        /// First step index where candidate exceeded the `f32` baseline envelope.
        first_exceed_step: usize,
    },
    /// Genuine parity bug: candidate exceeded the `f32` baseline on a strictly unambiguous step
    /// with no prior contact ambiguity.
    GenuineParityDefect {
        /// First unambiguous step index where candidate exceeded the envelope.
        first_defect_step: usize,
    },
}

/// Summary report for Level-2 batched 1-step or Level-3 open-loop shadow rollout parity.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutParityReport {
    /// Rollout classification verdict.
    pub verdict: RolloutParityVerdict,
    /// Worst ratio `cand_err[t] / max(abs_floor, baseline_mult * f32_baseline[t])` across all steps.
    pub max_ratio_all_steps: f64,
    /// Worst ratio across unambiguous steps before any ambiguous contact occurred.
    pub max_ratio_clean_prefix: f64,
    /// Number of steps flagged ambiguous.
    pub ambiguous_step_count: usize,
}

/// Classify a Level-2 (batched single-step) or Level-3 (open-loop rollout) parity curve
/// against the `f32`-perturbed CPU shadow baseline and per-step ambiguity flags.
///
/// When `is_open_loop_rollout` is `true` (Level 3), once an ambiguous step occurs at `t0`,
/// subsequent steps `t >= t0` are treated as downstream of chaotic contact branching.
/// When `false` (Level 2 single-step from identical CPU pre-states), each step is
/// judged independently of earlier steps.
///
/// # Errors
/// Fails closed on length mismatches, non-finite values, or negative floors/multipliers.
pub fn evaluate_rollout_parity(
    cand_error: &[f64],
    f32_baseline: &[f64],
    ambiguous: &[bool],
    baseline_mult: f64,
    abs_floor: f64,
    is_open_loop_rollout: bool,
) -> Result<RolloutParityReport, ParityError> {
    let n = cand_error.len();
    check_len("f32_baseline", f32_baseline.len(), n)?;
    check_len("ambiguous", ambiguous.len(), n)?;
    check_finite("cand_error", cand_error)?;
    check_finite("f32_baseline", f32_baseline)?;
    if !(baseline_mult.is_finite() && baseline_mult > 0.0) {
        return Err(ParityError::InvalidParameter {
            field: "baseline_mult",
            value: baseline_mult,
        });
    }
    if !(abs_floor.is_finite() && abs_floor >= 0.0) {
        return Err(ParityError::InvalidParameter {
            field: "abs_floor",
            value: abs_floor,
        });
    }

    let mut first_ambiguous: Option<usize> = None;
    let mut first_exceed: Option<usize> = None;
    let mut first_clean_defect: Option<usize> = None;
    let mut max_ratio_all = 0.0_f64;
    let mut max_ratio_clean = 0.0_f64;
    let mut ambiguous_count = 0usize;

    for t in 0..n {
        if ambiguous[t] {
            ambiguous_count += 1;
            if first_ambiguous.is_none() {
                first_ambiguous = Some(t);
            }
        }
        let env = (baseline_mult * f32_baseline[t].abs()).max(abs_floor);
        let ratio = if env > 0.0 {
            cand_error[t].abs() / env
        } else if cand_error[t] == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        if ratio > max_ratio_all {
            max_ratio_all = ratio;
        }
        let step_tainted = if is_open_loop_rollout {
            first_ambiguous.is_some()
        } else {
            ambiguous[t]
        };
        if !step_tainted && ratio > max_ratio_clean {
            max_ratio_clean = ratio;
        }
        if ratio > 1.0 {
            if first_exceed.is_none() {
                first_exceed = Some(t);
            }
            if !step_tainted && first_clean_defect.is_none() {
                first_clean_defect = Some(t);
            }
        }
    }

    let verdict = if let Some(first_defect_step) = first_clean_defect {
        RolloutParityVerdict::GenuineParityDefect { first_defect_step }
    } else if let Some(first_exceed_step) = first_exceed {
        RolloutParityVerdict::DivergedAfterAmbiguousContact {
            first_ambiguous_step: first_ambiguous.unwrap_or(first_exceed_step),
            first_exceed_step,
        }
    } else {
        RolloutParityVerdict::WithinFloat32Envelope
    };

    Ok(RolloutParityReport {
        verdict,
        max_ratio_all_steps: max_ratio_all,
        max_ratio_clean_prefix: max_ratio_clean,
        ambiguous_step_count: ambiguous_count,
    })
}

// ---------------------------------------------------------------------------
// Internal deterministic helpers (zero unsafe, zero FMA, zero HashMap)
// ---------------------------------------------------------------------------

fn filtered_contact_counts(
    contacts: &[CanonicalContact],
    dist_tol: f64,
) -> BTreeMap<(usize, usize), usize> {
    let mut counts = BTreeMap::new();
    for &c in contacts {
        if !c.is_exported_physics || c.is_grazing(dist_tol) {
            continue;
        }
        *counts.entry(c.canonical_pair()).or_insert(0) += 1;
    }
    counts
}

fn invert_dense_pivoted(n: usize, a: &[f64]) -> Result<Vec<f64>, ParityError> {
    let mut aug = vec![0.0_f64; n * (2 * n)];
    for r in 0..n {
        for c in 0..n {
            aug[r * (2 * n) + c] = a[r * n + c];
        }
        aug[r * (2 * n) + n + r] = 1.0_f64;
    }
    for col in 0..n {
        let mut best_row = col;
        let mut best_val = aug[col * (2 * n) + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * (2 * n) + col].abs();
            if v > best_val {
                best_val = v;
                best_row = r;
            }
        }
        if !best_val.is_finite() || best_val <= 1.0e-15 {
            return Err(ParityError::SingularMassMatrix { row: col });
        }
        if best_row != col {
            for k in col..(2 * n) {
                aug.swap(col * (2 * n) + k, best_row * (2 * n) + k);
            }
        }
        let inv_piv = 1.0_f64 / aug[col * (2 * n) + col];
        for k in col..(2 * n) {
            aug[col * (2 * n) + k] *= inv_piv;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r * (2 * n) + col];
            if factor == 0.0 {
                continue;
            }
            for k in col..(2 * n) {
                aug[r * (2 * n) + k] -= factor * aug[col * (2 * n) + k];
            }
        }
    }
    let mut inv = vec![0.0_f64; n * n];
    for r in 0..n {
        for c in 0..n {
            inv[r * n + c] = aug[r * (2 * n) + n + c];
        }
    }
    Ok(inv)
}

struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (stream << 1) | 1,
        };
        let _ = rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        let _ = rng.next_u32();
        rng
    }

    fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    fn next_signed_unit(&mut self) -> f64 {
        let hi = u64::from(self.next_u32()) << 21;
        let lo = u64::from(self.next_u32() >> 11);
        let u01 = ((hi | lo) as f64) * (1.0_f64 / ((1u64 << 53) as f64));
        2.0_f64 * u01 - 1.0_f64
    }
}

fn check_len(field: &'static str, actual: usize, expected: usize) -> Result<(), ParityError> {
    if actual != expected {
        return Err(ParityError::LengthMismatch {
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

fn check_finite(field: &'static str, slice: &[f64]) -> Result<(), ParityError> {
    for (index, &v) in slice.iter().enumerate() {
        if !v.is_finite() {
            return Err(ParityError::NonFinite { field, index });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_parity_conditioning_bounds_and_antipodal_quaternions() {
        // 1. Stiff affine servo (kp = 1e5): 1 f32 ULP in length shifts force by ~0.012 N > 1e-3,
        //    which passes ONLY when actuator_rounding_atol is supplied!
        let act = [AffineActuatorSample {
            abs_input: 1.0,
            length: 1.0,
            velocity: 0.0,
            gain_prm: [1.0e5, 0.0, 0.0],
            bias_prm: [0.0, -1.0e5, 0.0],
            is_affine: true,
        }];
        let moment = [1.0, 0.5];
        let act_bounds = actuator_rounding_atol(&act, &moment, 2).expect("act bounds");
        let expected_f = FLOAT32_ROUNDING_FACTOR * FLOAT32_EPS * 2.0e5;
        assert!((act_bounds.actuator_force[0] - expected_f).abs() <= 1e-12);
        assert!((act_bounds.qfrc_actuator[1] - 0.5 * expected_f).abs() <= 1e-12);

        // 2. Parallel-axis cancellation CRB scale bound on a 2-link chain with distal finger far from root.
        let body_parent = [None, Some(0)];
        let cinert = [
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
            [0.01, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.1],
        ];
        let dof_body = [0usize, 1usize];
        let dof_parent = [None, Some(0)];
        let cdof = [
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.5, 0.0, 0.0],
        ];
        let armature = [0.02, 0.005];
        let scale = crb_mass_scale(
            &body_parent,
            &cinert,
            &dof_body,
            &dof_parent,
            &cdof,
            &armature,
        )
        .expect("crb scale");
        assert!(scale[0] > 1.0 && scale[3] > 0.2);

        let mass_dense = [1.05, 0.02, 0.02, 0.015];
        let mb = mass_rounding_atol(
            2,
            &mass_dense,
            &scale,
            &[2.0, -5.0],
            &[1.0, 0.2],
            &[1.5, -4.0],
            &[0.5, -0.3],
        )
        .expect("mass bounds");
        assert!(mb.qacc[1] > mb.qacc[0], "lighter distal DOF must receive larger f32 envelope");

        // 3. Level-1 stage isolation: antipodal quaternion (-q == q) passes Stage 1,
        //    while an injected Stage 4 force error is reported as the first failing stage.
        let tol = StageParityTolerances::default();
        let q_ref = [0.6, 0.0, 0.8, 0.0];
        let q_neg = [-0.6, 0.0, -0.8, 0.0]; // exact same SO(3) rotation!
        let rep = evaluate_stage_parity(&[
            StageFieldSample {
                stage: ParityStage::ConstraintDynamics,
                name: "qacc",
                reference: &[1.5, -4.0],
                candidate: &[1.5, -10.0], // fails Stage 6
                tolerance: tol.constraint_dynamics,
                extra_atol: Some(&mb.qacc),
                is_quaternion_pack: false,
            },
            StageFieldSample {
                stage: ParityStage::Kinematics,
                name: "xquat",
                reference: &q_ref,
                candidate: &q_neg, // antipodal passes!
                tolerance: tol.kinematics,
                extra_atol: None,
                is_quaternion_pack: true,
            },
            StageFieldSample {
                stage: ParityStage::VelocityAndForces,
                name: "qfrc_bias",
                reference: &[1.0, 0.5],
                candidate: &[1.0, 0.8], // fails Stage 4 -> MUST be reported as root cause!
                tolerance: tol.velocity_and_forces,
                extra_atol: None,
                is_quaternion_pack: false,
            },
        ])
        .expect("stage parity");
        assert!(!rep.all_passed);
        assert_eq!(rep.first_failing_stage, Some(ParityStage::VelocityAndForces));
        assert_eq!(rep.first_failing_field.as_deref(), Some("qfrc_bias"));
        assert!(rep.fields[0].passed && rep.fields[0].name == "xquat");
    }

    #[test]
    fn contact_matching_ambiguity_and_level3_shadow_rollout_verdicts() {
        // Order-insensitive + orientation-insensitive + grazing + sensor-slot filtering.
        let ref_c = [
            CanonicalContact {
                geom_a: 3,
                geom_b: 1,
                dist_m: -0.002,
                include_margin_m: 0.0,
                is_exported_physics: true,
            },
            CanonicalContact {
                geom_a: 4,
                geom_b: 5,
                dist_m: 5.0e-6, // grazing within 1e-5 -> excluded
                include_margin_m: 0.0,
                is_exported_physics: true,
            },
            CanonicalContact {
                geom_a: 7,
                geom_b: 8,
                dist_m: -0.01,
                include_margin_m: 0.0,
                is_exported_physics: false, // sensor-only -> excluded
            },
        ];
        let cand_c = [CanonicalContact {
            geom_a: 1,
            geom_b: 3, // reversed geom order!
            dist_m: -0.002001,
            include_margin_m: 0.0,
            is_exported_physics: true,
        }];
        let mm = contact_pair_mismatches(&ref_c, &cand_c, DEFAULT_CONTACT_DIST_TOLERANCE_M)
            .expect("mismatch");
        assert!(mm.is_empty());

        // Ambiguity detection flags grazing contact immediately.
        assert_eq!(
            detect_contact_ambiguity(&ref_c, &[], DEFAULT_CONTACT_DIST_TOLERANCE_M).expect("amb"),
            ContactAmbiguity::GrazingThreshold
        );
        // Clean base contact that drops in perturbation trial 1 is flagged SensitiveToPerturbation(1).
        let clean = [cand_c[0]];
        assert_eq!(
            detect_contact_ambiguity(&clean, &[&clean, &[]], DEFAULT_CONTACT_DIST_TOLERANCE_M)
                .expect("amb2"),
            ContactAmbiguity::SensitiveToPerturbation { trial_index: 1 }
        );

        // Level-3 rollout: divergence AFTER ambiguous step 2 is benign; divergence BEFORE is a defect!
        let benign = evaluate_rollout_parity(
            &[1e-6, 2e-6, 5e-4, 2e-2],
            &[1e-5, 1e-5, 1e-5, 1e-4],
            &[false, false, true, false],
            2.0,
            1e-6,
            true,
        )
        .expect("benign rollout");
        assert_eq!(
            benign.verdict,
            RolloutParityVerdict::DivergedAfterAmbiguousContact {
                first_ambiguous_step: 2,
                first_exceed_step: 2,
            }
        );

        let defect = evaluate_rollout_parity(
            &[1e-6, 5e-3, 5e-4, 2e-2],
            &[1e-5, 1e-5, 1e-5, 1e-4],
            &[false, false, true, false],
            2.0,
            1e-6,
            true,
        )
        .expect("defect rollout");
        assert_eq!(
            defect.verdict,
            RolloutParityVerdict::GenuineParityDefect {
                first_defect_step: 1,
            }
        );

        // Deterministic f32 force perturbation is reproducible by (seed, step_index).
        let p1 = float32_force_perturbation(2, &[1.0, 0.0, 0.0, 2.0], &[1e-4, 2e-4], None, 42, 7)
            .expect("p1");
        let p2 = float32_force_perturbation(2, &[1.0, 0.0, 0.0, 2.0], &[1e-4, 2e-4], None, 42, 7)
            .expect("p2");
        assert_eq!(p1, p2);
    }
}
