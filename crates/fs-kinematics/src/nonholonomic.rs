//! Nonholonomic Pfaffian velocity distributions `A(q) qdot = 0`, Lie-bracket
//! curvature and bracket-growth flags, Lagrange-d'Alembert virtual-work reaction
//! conventions, and strict Frobenius integrability refusal (NEVER silently
//! rewriting a nonholonomic velocity constraint as a positional constraint!).

use crate::det;

use crate::{KinematicsError, MAX_PFAFFIAN_DIM, matrix_rank_and_pivots};

/// Canonical reaction & work convention for Pfaffian velocity constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PfaffianWorkConvention {
    /// Physical Lagrange-d'Alembert principle: reaction covector `tau_c = A(q)^T lambda`
    /// performs identically zero virtual work `tau_c · delta_q = 0` on every virtual
    /// displacement `delta_q in ker A(q)` (NEVER variational vakonomic mechanics!).
    LagrangeDAlembert,
}

/// Built-in and user-defined smooth Pfaffian velocity constraint models `A(q) qdot = 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PfaffianModel {
    /// Planar rolling wheel / unicycle on `q = [x, y, theta]`:
    /// `sin(theta) xdot - cos(theta) ydot = 0` (`dim = 3`, 1 constraint, `dim D_0 = 2`,
    /// bracket `[g_1, g_2]` spans missing lateral translation => `growth = [2, 3, 3]`, nonholonomic!).
    RollingWheelUnicycle,
    /// Chaplygin sleigh / knife-edge skate on `q = [x, y, theta]` with contact offset `offset_a`:
    /// `sin(theta) xdot - cos(theta) ydot + offset_a * thetadot = 0` (`growth = [2, 3, 3]`, nonholonomic!).
    KnifeEdgeSleigh {
        /// Distance from reference point to knife-edge contact along body axis [m].
        offset_a: f64,
    },
    /// Rolling vertical disk on `q = [x, y, theta, phi]` with wheel radius `radius_m > 0`:
    /// 2 no-slip constraints:
    ///   `xdot - r cos(theta) phidot = 0`,
    ///   `ydot - r sin(theta) phidot = 0`
    /// (`dim = 4`, `dim D_0 = 2`, 1st bracket `[g_1, g_2]` gives lateral slip -> `dim D_1 = 3`,
    /// 2nd bracket `[g_1, [g_1, g_2]]` gives longitudinal spin slip -> `dim D_2 = 4`, step-3 nonholonomic!).
    RollingDisk {
        /// Wheel radius `r > 0` [m].
        radius_m: f64,
    },
    /// Holonomic (Frobenius-integrable!) control constraint on `q = [x, y, z]`:
    /// `x xdot + y ydot = 0` (exact differential `d(1/2 (x^2 + y^2)) = 0`, involutive:
    /// `[g_1, g_2] in D_0`, curvature `== 0`, `growth = [2, 2, 2]`).
    IntegrableCircleHolonomic,
}

/// Audited Frobenius / Lie-bracket distribution report for a Pfaffian constraint `A(q) qdot = 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct NonholonomicDistributionReport {
    /// Configuration dimension `n = dim(Q)`.
    pub config_dim: usize,
    /// Number of independent Pfaffian constraint covectors `k = rank(A(q))`.
    pub constraint_rank: usize,
    /// Distribution rank `m = n - k = dim D_0(q)`.
    pub distribution_dim: usize,
    /// Bracket-growth flag `[dim D_0, dim D_1, dim D_2]` where
    /// `D_1 = D_0 + [D_0, D_0]` and `D_2 = D_1 + [D_0, D_1]`.
    pub growth_vector: [usize; 3],
    /// Maximum Frobenius curvature residual `max_{i<j} ||A(q) [g_i, g_j](q)||_2`.
    /// Zero (to tolerance) iff the distribution is involutive (holonomic / integrable).
    pub bracket_curvature_norm: f64,
    /// True iff `bracket_curvature_norm <= tol` and `dim D_1 == dim D_0` (Frobenius integrable).
    pub frobenius_integrable: bool,
    /// Explicit physical reaction/work convention (always `LagrangeDAlembert`).
    pub work_convention: PfaffianWorkConvention,
    /// Verified Lagrange-d'Alembert virtual-work residual `max |lambda^T A(q) g_i(q)|`.
    pub lagrange_dalembert_virtual_work_residual: f64,
    /// Explicit orthonormal/clean velocity basis vectors `g_1(q), ..., g_m(q)` spanning `ker A(q)`.
    pub distribution_basis: Vec<Vec<f64>>,
}

/// Result of attempting positional reduction of a Pfaffian constraint (only emitted when
/// Frobenius involutivity is proved!).
#[derive(Debug, Clone, PartialEq)]
pub struct PositionalReductionCertificate {
    /// Underlying Frobenius report confirming `frobenius_integrable == true`.
    pub distribution_report: NonholonomicDistributionReport,
    /// Proof label explaining why positional reduction was admitted.
    pub proof_basis: &'static str,
}

impl PfaffianModel {
    /// Configuration space dimension `dim(Q)`.
    #[must_use]
    pub const fn config_dim(self) -> usize {
        match self {
            Self::RollingWheelUnicycle
            | Self::KnifeEdgeSleigh { .. }
            | Self::IntegrableCircleHolonomic => 3,
            Self::RollingDisk { .. } => 4,
        }
    }

    /// Number of Pfaffian constraint rows `k`.
    #[must_use]
    pub const fn constraint_rows(self) -> usize {
        match self {
            Self::RollingWheelUnicycle
            | Self::KnifeEdgeSleigh { .. }
            | Self::IntegrableCircleHolonomic => 1,
            Self::RollingDisk { .. } => 2,
        }
    }

    /// Validate model parameters and configuration point `q`.
    pub fn validate(&self, q: &[f64]) -> Result<(), KinematicsError> {
        let n = self.config_dim();
        if n > MAX_PFAFFIAN_DIM || q.len() != n || q.iter().any(|v| !v.is_finite()) {
            return Err(KinematicsError::InvalidInput(
                "Pfaffian configuration dimension mismatch or non-finite entry",
            ));
        }
        match *self {
            Self::RollingWheelUnicycle => Ok(()),
            Self::KnifeEdgeSleigh { offset_a } => {
                if !offset_a.is_finite() {
                    return Err(KinematicsError::InvalidInput(
                        "KnifeEdgeSleigh offset_a must be finite",
                    ));
                }
                Ok(())
            }
            Self::RollingDisk { radius_m } => {
                if !radius_m.is_finite() || radius_m <= 0.0 {
                    return Err(KinematicsError::InvalidInput(
                        "RollingDisk requires finite positive radius_m",
                    ));
                }
                Ok(())
            }
            Self::IntegrableCircleHolonomic => {
                if q[0] * q[0] + q[1] * q[1] <= 1.0e-16 {
                    return Err(KinematicsError::InvalidInput(
                        "IntegrableCircleHolonomic singular at origin (x=0, y=0)",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Evaluate the Pfaffian constraint matrix `A(q)` (`k x n`, row-major).
    pub fn constraint_matrix(&self, q: &[f64]) -> Result<Vec<f64>, KinematicsError> {
        self.validate(q)?;
        match *self {
            Self::RollingWheelUnicycle => {
                let th = q[2];
                Ok(vec![det::sin(th), -det::cos(th), 0.0])
            }
            Self::KnifeEdgeSleigh { offset_a } => {
                let th = q[2];
                Ok(vec![det::sin(th), -det::cos(th), offset_a])
            }
            Self::RollingDisk { radius_m } => {
                let th = q[2];
                Ok(vec![
                    1.0,
                    0.0,
                    0.0,
                    -radius_m * det::cos(th),
                    0.0,
                    1.0,
                    0.0,
                    -radius_m * det::sin(th),
                ])
            }
            Self::IntegrableCircleHolonomic => Ok(vec![q[0], q[1], 0.0]),
        }
    }

    /// Evaluate smooth local basis vector fields `G(q) = [g_1(q), ..., g_m(q)]` spanning `ker A(q)`
    /// exactly (`A(q) g_j(q) == 0` identically for all `q`).
    pub fn distribution_basis(&self, q: &[f64]) -> Result<Vec<Vec<f64>>, KinematicsError> {
        self.validate(q)?;
        match *self {
            Self::RollingWheelUnicycle => {
                let th = q[2];
                Ok(vec![
                    vec![det::cos(th), det::sin(th), 0.0], // forward roll
                    vec![0.0, 0.0, 1.0],                   // steering yaw
                ])
            }
            Self::KnifeEdgeSleigh { offset_a } => {
                let th = q[2];
                Ok(vec![
                    vec![det::cos(th), det::sin(th), 0.0],
                    vec![-offset_a * det::sin(th), offset_a * det::cos(th), 1.0],
                ])
            }
            Self::RollingDisk { radius_m } => {
                let th = q[2];
                Ok(vec![
                    vec![radius_m * det::cos(th), radius_m * det::sin(th), 0.0, 1.0], // roll forward
                    vec![0.0, 0.0, 1.0, 0.0],                                         // steer yaw
                ])
            }
            Self::IntegrableCircleHolonomic => {
                // Tangent to cylinder x^2 + y^2 = const: (-y, x, 0) and (0, 0, 1):
                Ok(vec![vec![-q[1], q[0], 0.0], vec![0.0, 0.0, 1.0]])
            }
        }
    }

    /// Compute the Lagrange-d'Alembert constraint reaction generalized force `tau_c = A(q)^T lambda`.
    pub fn lagrange_dalembert_reaction(
        &self,
        q: &[f64],
        lambda: &[f64],
    ) -> Result<Vec<f64>, KinematicsError> {
        let a = self.constraint_matrix(q)?;
        let k = self.constraint_rows();
        let n = self.config_dim();
        if lambda.len() != k || lambda.iter().any(|v| !v.is_finite()) {
            return Err(KinematicsError::InvalidInput(
                "Lagrange multiplier vector mismatch or non-finite entry",
            ));
        }
        let mut tau = vec![0.0_f64; n];
        for r in 0..k {
            for c in 0..n {
                tau[c] += a[r * n + c] * lambda[r];
            }
        }
        Ok(tau)
    }
}

/// Evaluate numerical Lie bracket `[u, v](q) = (Dv)(q) u(q) - (Du)(q) v(q)` using central differences
/// on smooth vector field evaluators `u_fn` and `v_fn`.
fn lie_bracket_eval<U, V>(
    q: &[f64],
    u_fn: &U,
    v_fn: &V,
    eps: f64,
) -> Result<Vec<f64>, KinematicsError>
where
    U: Fn(&[f64]) -> Result<Vec<f64>, KinematicsError>,
    V: Fn(&[f64]) -> Result<Vec<f64>, KinematicsError>,
{
    let n = q.len();
    let u0 = u_fn(q)?;
    let v0 = v_fn(q)?;
    let mut out = vec![0.0_f64; n];
    let mut qp = q.to_vec();
    let mut qm = q.to_vec();
    for j in 0..n {
        qp[j] = q[j] + eps;
        qm[j] = q[j] - eps;
        let dv_dj = v_fn(&qp)?
            .into_iter()
            .zip(v_fn(&qm)?)
            .map(|(a, b)| (a - b) / (2.0 * eps));
        let du_dj = u_fn(&qp)?
            .into_iter()
            .zip(u_fn(&qm)?)
            .map(|(a, b)| (a - b) / (2.0 * eps));
        for (i, (dv, du)) in dv_dj.zip(du_dj).enumerate() {
            out[i] += dv * u0[j] - du * v0[j];
        }
        qp[j] = q[j];
        qm[j] = q[j];
    }
    Ok(out)
}

/// Analyze a Pfaffian distribution at configuration `q`, computing its bracket-growth flag
/// `[dim D_0, dim D_1, dim D_2]`, Frobenius curvature norm `||A(q) [g_i, g_j](q)||`,
/// involutivity verdict, and Lagrange-d'Alembert virtual-work powerlessness residual.
pub fn analyze_pfaffian_distribution(
    model: PfaffianModel,
    q: &[f64],
    involutivity_tol: f64,
) -> Result<NonholonomicDistributionReport, KinematicsError> {
    model.validate(q)?;
    if !involutivity_tol.is_finite() || involutivity_tol <= 0.0 {
        return Err(KinematicsError::InvalidInput(
            "involutivity_tol must be finite positive",
        ));
    }
    let n = model.config_dim();
    let k = model.constraint_rows();
    let a = model.constraint_matrix(q)?;
    let (a_rank, _, _) = matrix_rank_and_pivots(&a, k, n, 1.0e-10);
    let basis = model.distribution_basis(q)?;
    let m = basis.len();
    let eps = 1.0e-6;

    // Helper: compute rank of a set of column vectors in R^n.
    let cols_rank = |cols: &[Vec<f64>]| -> usize {
        if cols.is_empty() {
            return 0;
        }
        let nc = cols.len();
        let mut mat = vec![0.0_f64; n * nc];
        for (c, col) in cols.iter().enumerate() {
            for r in 0..n {
                mat[r * nc + c] = col[r];
            }
        }
        matrix_rank_and_pivots(&mat, n, nc, 1.0e-8).0
    };

    let dim_d0 = cols_rank(&basis);
    let mut d1_cols = basis.clone();
    let mut first_brackets: Vec<(usize, usize, Vec<f64>)> = Vec::new();
    let mut max_curv = 0.0_f64;

    for i in 0..m {
        for j in (i + 1)..m {
            let br = lie_bracket_eval(
                q,
                &|qq| Ok(model.distribution_basis(qq)?[i].clone()),
                &|qq| Ok(model.distribution_basis(qq)?[j].clone()),
                eps,
            )?;
            // Curvature residual ||A(q) [g_i, g_j](q)||_2:
            let mut sq = 0.0_f64;
            for r in 0..k {
                let mut dot = 0.0;
                for c in 0..n {
                    dot += a[r * n + c] * br[c];
                }
                sq += dot * dot;
            }
            max_curv = max_curv.max(det::sqrt(sq));
            d1_cols.push(br.clone());
            first_brackets.push((i, j, br));
        }
    }
    let dim_d1 = cols_rank(&d1_cols);

    // Second-order iterated brackets [g_p, [g_i, g_j]] for step-3 distributions (like RollingDisk):
    let mut d2_cols = d1_cols;
    for p in 0..m {
        for &(i, j, _) in &first_brackets {
            let br2 = lie_bracket_eval(
                q,
                &|qq| Ok(model.distribution_basis(qq)?[p].clone()),
                &|qq| {
                    lie_bracket_eval(
                        qq,
                        &|q2| Ok(model.distribution_basis(q2)?[i].clone()),
                        &|q2| Ok(model.distribution_basis(q2)?[j].clone()),
                        eps,
                    )
                },
                1.0e-4,
            )?;
            d2_cols.push(br2);
        }
    }
    let dim_d2 = cols_rank(&d2_cols);

    // Verify Lagrange-d'Alembert virtual-work powerlessness: tau_c · g_i == 0 for all g_i in ker A(q).
    let lambda: Vec<f64> = (0..k).map(|r| 1.0 + 0.5 * (r as f64)).collect();
    let tau = model.lagrange_dalembert_reaction(q, &lambda)?;
    let mut vw_res = 0.0_f64;
    for g in &basis {
        let dot: f64 = tau.iter().zip(g).map(|(t, gi)| t * gi).sum();
        vw_res = vw_res.max(dot.abs());
    }

    let integrable = max_curv <= involutivity_tol && dim_d1 == dim_d0;
    Ok(NonholonomicDistributionReport {
        config_dim: n,
        constraint_rank: a_rank,
        distribution_dim: dim_d0,
        growth_vector: [dim_d0, dim_d1, dim_d2],
        bracket_curvature_norm: max_curv,
        frobenius_integrable: integrable,
        work_convention: PfaffianWorkConvention::LagrangeDAlembert,
        lagrange_dalembert_virtual_work_residual: vw_res,
        distribution_basis: basis,
    })
}

/// Attempt to rewrite a Pfaffian velocity constraint `A(q) qdot = 0` as a positional (holonomic)
/// constraint `h(q) = const`.
///
/// **Frobenius Refusal Law:** NEVER rewrites a non-involutive velocity constraint as a positional
/// constraint! Returns [`KinematicsError::NonholonomicFrobeniusRefusal`] whenever Lie-bracket
/// curvature is nonzero (`dim D_1 > dim D_0`).
pub fn attempt_positional_reduction(
    model: PfaffianModel,
    q: &[f64],
    involutivity_tol: f64,
) -> Result<PositionalReductionCertificate, KinematicsError> {
    let report = analyze_pfaffian_distribution(model, q, involutivity_tol)?;
    if !report.frobenius_integrable {
        return Err(KinematicsError::NonholonomicFrobeniusRefusal {
            bracket_curvature: report.bracket_curvature_norm,
            growth_vector: report.growth_vector,
        });
    }
    Ok(PositionalReductionCertificate {
        distribution_report: report,
        proof_basis: "frobenius_involutivity_verified_zero_lie_bracket_curvature",
    })
}
