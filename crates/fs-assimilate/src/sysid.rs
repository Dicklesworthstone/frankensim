//! Robotics System Identification (`sysid`): Rucker–Wensing (2022) 10-D
//! log-Cholesky pseudo-inertia manifold, bound-fixed delay-windowed time series,
//! bounded Levenberg–Marquardt least squares, and null-mode-aware parameter
//! uncertainty quantification.
//!
//! # Key Mathematical Properties
//! - **[`PseudoInertia10`]**: Every finite `theta in R^10` maps bijectively onto
//!   a strictly physically realizable rigid-body inertia (`mass > 0`, SPD `I_com`,
//!   and exact triangle inequality `I_1 + I_2 > I_3` by construction via
//!   `J = U U^T`, `Sigma_com = m * U_hat * U_hat^T > 0`).
//! - **[`apply_delayed_ts_window`]**: Slices measured trajectories once using
//!   static delay bounds `[min_delay_s, max_delay_s]` so the residual vector
//!   dimension remains invariant while optimizing sensor/actuator delays.
//! - **[`compute_sysid_covariance`]**: Computes parameter covariance and
//!   per-parameter standard errors from the eigendecomposition of `H = J^T J`
//!   using per-eigenvector max-entry normalization `max_k |V[k, i]|`, avoiding
//!   upstream MuJoCo `optimize.py:339`'s cross-eigenvector `V[:, j]` indexing bug.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;

/// Typed refusal returned by [`crate::sysid`] operations.
#[derive(Debug, Clone, PartialEq)]
pub enum SysIdError {
    /// Non-finite scalar or vector element.
    NonFinite {
        /// Offending field label.
        field: &'static str,
    },
    /// Invalid parameter domain or configuration.
    InvalidParameter {
        /// Offending field label.
        field: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// Input inertia violates positive mass, SPD, or the triangle inequality.
    UnphysicalInertia {
        /// Human-readable reason.
        detail: String,
    },
    /// Dimension mismatch between expected and actual buffers.
    DimensionMismatch {
        /// Offending field label.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// User residual or Jacobian callback returned an error string.
    CallbackFailed(String),
}

impl fmt::Display for SysIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { field } => write!(f, "sysid: non-finite value in {field}"),
            Self::InvalidParameter { field, detail } => {
                write!(f, "sysid: invalid {field}: {detail}")
            }
            Self::UnphysicalInertia { detail } => write!(f, "sysid: unphysical inertia: {detail}"),
            Self::DimensionMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "sysid: dimension mismatch in {field} (expected {expected}, got {actual})"
            ),
            Self::CallbackFailed(msg) => write!(f, "sysid: callback failed: {msg}"),
        }
    }
}

impl std::error::Error for SysIdError {}

// ---------------------------------------------------------------------------
// 1. Rucker–Wensing (2022) 10-D Log-Cholesky Pseudo-Inertia Manifold
// ---------------------------------------------------------------------------

/// Physical rigid-body inertial properties decoded from [`PseudoInertia10`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicalInertia {
    /// Strictly positive body mass `[kg]`.
    pub mass_kg: f64,
    /// Center of mass in body frame `[m]`.
    pub com_m: [f64; 3],
    /// Symmetric positive-definite rotational inertia about CoM in body frame
    /// (`row-major 3x3`, `[kg·m²]`), guaranteed to satisfy the triangle inequality.
    pub inertia_com: [[f64; 3]; 3],
    /// Symmetric positive-definite rotational inertia about body origin
    /// (`row-major 3x3`, `[kg·m²]`).
    pub inertia_origin: [[f64; 3]; 3],
    /// Linear inertial parameter vector about body origin:
    /// `[m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Iyz, Ixz]` (exact regressor order
    /// for `tau = Y(q, qvel, qacc) * pi`).
    pub pi_origin: [f64; 10],
}

/// Unconstrained Rucker–Wensing (2022) 10-D log-Cholesky parameterization of
/// strictly physically realizable 3D rigid-body inertia.
///
/// Parameter layout (matching MuJoCo 4.0 `sysid`):
/// `theta = [alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3]`, where:
/// - `alpha = 0.5 * ln(mass_kg)` (`U[3, 3] = exp(alpha) = sqrt(m)`)
/// - `[d1, d2, d3]` are logs of the normalized upper-Cholesky diagonal of
///   `Sigma_com / m` (`U[i, i] = exp(alpha + d_{i+1})`)
/// - `[s12, s23, s13]` are normalized upper-Cholesky shear entries
/// - `[t1, t2, t3]` equal the exact CoM position `com_m` in the body frame!
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PseudoInertia10 {
    /// Unconstrained 10-vector `[alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3]`.
    pub theta: [f64; 10],
}

impl PseudoInertia10 {
    /// Construct from an unconstrained 10-vector after checking finiteness.
    pub fn from_theta(theta: [f64; 10]) -> Result<Self, SysIdError> {
        if !theta.iter().all(|v| v.is_finite()) {
            return Err(SysIdError::NonFinite {
                field: "pseudo_inertia.theta",
            });
        }
        // Prevent overflow in `exp(2 * (alpha + d_i))`.
        let max_exp = 300.0_f64;
        if theta[0].abs() > max_exp
            || (theta[0] + theta[1]).abs() > max_exp
            || (theta[0] + theta[2]).abs() > max_exp
            || (theta[0] + theta[3]).abs() > max_exp
        {
            return Err(SysIdError::InvalidParameter {
                field: "pseudo_inertia.theta",
                detail: "log-scale entries exceed safe f64 exponent range [-300, 300]".to_owned(),
            });
        }
        Ok(Self { theta })
    }

    /// Encode strictly physical `(mass_kg, com_m, inertia_com)` into the unique
    /// unconstrained log-Cholesky vector `theta in R^10`.
    ///
    /// Fails closed with [`SysIdError::UnphysicalInertia`] if `mass_kg <= 0`,
    /// `inertia_com` is asymmetric beyond `1e-9 * scale`, not SPD, or violates
    /// the strict rigid-body triangle inequality `I_a + I_b > I_c`.
    pub fn from_mass_com_inertia_com(
        mass_kg: f64,
        com_m: [f64; 3],
        inertia_com: [[f64; 3]; 3],
    ) -> Result<Self, SysIdError> {
        if !mass_kg.is_finite() || !com_m.iter().all(|v| v.is_finite()) {
            return Err(SysIdError::NonFinite {
                field: "mass_or_com",
            });
        }
        for row in &inertia_com {
            if !row.iter().all(|v| v.is_finite()) {
                return Err(SysIdError::NonFinite {
                    field: "inertia_com",
                });
            }
        }
        if mass_kg <= 0.0 {
            return Err(SysIdError::UnphysicalInertia {
                detail: format!("mass_kg must be > 0, got {mass_kg}"),
            });
        }
        let max_i = inertia_com
            .iter()
            .flatten()
            .fold(0.0_f64, |a, &b| a.max(b.abs()))
            .max(1.0);
        let asym = (inertia_com[0][1] - inertia_com[1][0])
            .abs()
            .max((inertia_com[0][2] - inertia_com[2][0]).abs())
            .max((inertia_com[1][2] - inertia_com[2][1]).abs());
        if asym > 1.0e-9 * max_i {
            return Err(SysIdError::UnphysicalInertia {
                detail: format!("inertia_com is not symmetric (max asymmetry {asym})"),
            });
        }
        // Symmetrize within tolerance and form normalized second-moment tensor
        // S = Sigma_com / m = (0.5 * tr(I_com) * I_3 - I_com) / m.
        let i00 = inertia_com[0][0];
        let i11 = inertia_com[1][1];
        let i22 = inertia_com[2][2];
        let i01 = 0.5 * (inertia_com[0][1] + inertia_com[1][0]);
        let i02 = 0.5 * (inertia_com[0][2] + inertia_com[2][0]);
        let i12 = 0.5 * (inertia_com[1][2] + inertia_com[2][1]);
        let half_tr = 0.5 * (i00 + i11 + i22);
        let inv_m = 1.0 / mass_kg;

        let s00 = (half_tr - i00) * inv_m;
        let s11 = (half_tr - i11) * inv_m;
        let s22 = (half_tr - i22) * inv_m;
        let s01 = -i01 * inv_m;
        let s02 = -i02 * inv_m;
        let s12 = -i12 * inv_m;

        // Exact 3x3 reverse upper Cholesky U_hat * U_hat^T = S:
        if s22 <= 0.0 {
            return Err(SysIdError::UnphysicalInertia {
                detail: "Sigma_com is not positive definite (triangle inequality violated on z)"
                    .to_owned(),
            });
        }
        let u22 = s22.sqrt();
        let u12 = s12 / u22;
        let rem11 = s11 - u12 * u12;
        if rem11 <= 0.0 {
            return Err(SysIdError::UnphysicalInertia {
                detail: "Sigma_com is not positive definite (triangle inequality violated on yz)"
                    .to_owned(),
            });
        }
        let u11 = rem11.sqrt();
        let u02 = s02 / u22;
        let u01 = (s01 - u02 * u12) / u11;
        let rem00 = s00 - u01 * u01 - u02 * u02;
        if rem00 <= 0.0 {
            return Err(SysIdError::UnphysicalInertia {
                detail: "Sigma_com is not positive definite (triangle inequality violated on xyz)"
                    .to_owned(),
            });
        }
        let u00 = rem00.sqrt();

        let alpha = 0.5 * mass_kg.ln();
        Self::from_theta([
            alpha,
            u00.ln(),
            u11.ln(),
            u22.ln(),
            u01,
            u12,
            u02,
            com_m[0],
            com_m[1],
            com_m[2],
        ])
    }

    /// Encode strictly physical origin-frame inertial parameter vector
    /// `pi = [m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Iyz, Ixz]`.
    pub fn from_pi_origin(pi: [f64; 10]) -> Result<Self, SysIdError> {
        if !pi.iter().all(|v| v.is_finite()) {
            return Err(SysIdError::NonFinite { field: "pi_origin" });
        }
        let m = pi[0];
        if m <= 0.0 {
            return Err(SysIdError::UnphysicalInertia {
                detail: format!("mass must be > 0, got {m}"),
            });
        }
        let c = [pi[1] / m, pi[2] / m, pi[3] / m];
        let c2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        // Parallel-axis shift from origin back to CoM: I_com = I_origin - m*(||c||^2 I - c c^T).
        let ixx = pi[4] - m * (c2 - c[0] * c[0]);
        let iyy = pi[5] - m * (c2 - c[1] * c[1]);
        let izz = pi[6] - m * (c2 - c[2] * c[2]);
        let ixy = pi[7] + m * c[0] * c[1];
        let iyz = pi[8] + m * c[1] * c[2];
        let ixz = pi[9] + m * c[0] * c[2];
        Self::from_mass_com_inertia_com(
            m,
            c,
            [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
        )
    }

    /// Build the 4×4 upper-triangular Cholesky factor `U` with `J = U U^T`.
    #[must_use]
    pub fn upper_cholesky_4x4(&self) -> [[f64; 4]; 4] {
        let [alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3] = self.theta;
        let ea = alpha.exp();
        [
            [ea * d1.exp(), ea * s12, ea * s13, ea * t1],
            [0.0, ea * d2.exp(), ea * s23, ea * t2],
            [0.0, 0.0, ea * d3.exp(), ea * t3],
            [0.0, 0.0, 0.0, ea],
        ]
    }

    /// Build the symmetric positive-definite 4×4 pseudo-inertia matrix `J = U U^T`.
    #[must_use]
    pub fn pseudo_inertia_matrix(&self) -> [[f64; 4]; 4] {
        let u = self.upper_cholesky_4x4();
        let mut j = [[0.0_f64; 4]; 4];
        for r in 0..4 {
            for c in r..4 {
                let mut sum = 0.0;
                for k in c..4 {
                    sum += u[r][k] * u[c][k];
                }
                j[r][c] = sum;
                j[c][r] = sum;
            }
        }
        j
    }

    /// Decode strictly physically realizable mass, CoM, CoM inertia, origin
    /// inertia, and linear regressor vector `pi_origin`.
    #[must_use]
    pub fn to_physical(&self) -> PhysicalInertia {
        let [alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3] = self.theta;
        let m = (2.0 * alpha).exp();
        let com_m = [t1, t2, t3];
        let u00 = d1.exp();
        let u11 = d2.exp();
        let u22 = d3.exp();

        // Sigma_com = m * U_hat * U_hat^T (exact SPD -> exact triangle inequality!).
        let sc00 = m * (u00 * u00 + s12 * s12 + s13 * s13);
        let sc01 = m * (s12 * u11 + s13 * s23);
        let sc02 = m * (s13 * u22);
        let sc11 = m * (u11 * u11 + s23 * s23);
        let sc12 = m * (s23 * u22);
        let sc22 = m * (u22 * u22);

        let tr_sc = sc00 + sc11 + sc22;
        let inertia_com = [
            [tr_sc - sc00, -sc01, -sc02],
            [-sc01, tr_sc - sc11, -sc12],
            [-sc02, -sc12, tr_sc - sc22],
        ];

        // Sigma_origin = Sigma_com + m * c * c^T.
        let so00 = sc00 + m * t1 * t1;
        let so01 = sc01 + m * t1 * t2;
        let so02 = sc02 + m * t1 * t3;
        let so11 = sc11 + m * t2 * t2;
        let so12 = sc12 + m * t2 * t3;
        let so22 = sc22 + m * t3 * t3;
        let tr_so = so00 + so11 + so22;
        let inertia_origin = [
            [tr_so - so00, -so01, -so02],
            [-so01, tr_so - so11, -so12],
            [-so02, -so12, tr_so - so22],
        ];
        let pi_origin = [
            m,
            m * t1,
            m * t2,
            m * t3,
            inertia_origin[0][0],
            inertia_origin[1][1],
            inertia_origin[2][2],
            inertia_origin[0][1],
            inertia_origin[1][2],
            inertia_origin[0][2],
        ];
        PhysicalInertia {
            mass_kg: m,
            com_m,
            inertia_com,
            inertia_origin,
            pi_origin,
        }
    }

    /// Exact analytical `10 x 10` Jacobian `J_pi[row][col] = d(pi_origin[row]) / d(theta[col])`
    /// where `pi_origin = [m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Iyz, Ixz]`.
    #[must_use]
    pub fn pi_jacobian(&self) -> [[f64; 10]; 10] {
        let u = self.upper_cholesky_4x4();
        let ea = self.theta[0].exp();
        let mut jac = [[0.0_f64; 10]; 10];
        for col in 0..10 {
            let mut du = [[0.0_f64; 4]; 4];
            match col {
                0 => {
                    // dU / d(alpha) = U
                    du = u;
                }
                1 => du[0][0] = u[0][0],
                2 => du[1][1] = u[1][1],
                3 => du[2][2] = u[2][2],
                4 => du[0][1] = ea,
                5 => du[1][2] = ea,
                6 => du[0][2] = ea,
                7 => du[0][3] = ea,
                8 => du[1][3] = ea,
                9 => du[2][3] = ea,
                _ => unreachable!(),
            }
            // dJ = dU * U^T + U * dU^T
            let mut dj = [[0.0_f64; 4]; 4];
            for r in 0..4 {
                for c in r..4 {
                    let mut sum = 0.0;
                    for k in 0..4 {
                        sum += du[r][k] * u[c][k] + u[r][k] * du[c][k];
                    }
                    dj[r][c] = sum;
                    dj[c][r] = sum;
                }
            }
            let dtr = dj[0][0] + dj[1][1] + dj[2][2];
            jac[0][col] = dj[3][3];
            jac[1][col] = dj[0][3];
            jac[2][col] = dj[1][3];
            jac[3][col] = dj[2][3];
            jac[4][col] = dtr - dj[0][0];
            jac[5][col] = dtr - dj[1][1];
            jac[6][col] = dtr - dj[2][2];
            jac[7][col] = -dj[0][1];
            jac[8][col] = -dj[1][2];
            jac[9][col] = -dj[0][2];
        }
        jac
    }
}

/// Evaluate exact 3D rigid-body Newton–Euler spatial wrench `[fx, fy, fz, tx, ty, tz]`
/// in body frame for a body with origin-frame inertial parameter vector
/// `pi = [m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Iyz, Ixz]` under proper body-frame
/// linear acceleration `a_lin_body` (`a_origin - g_body`), angular velocity
/// `omega_body`, and angular acceleration `alpha_body`.
///
/// Exact linearity in `pi` makes this the canonical regressor oracle for rigid-body
/// inertial system identification (`wrench = Y(a, omega, alpha) * pi`).
#[must_use]
pub fn rigid_body_wrench_from_pi(
    pi: [f64; 10],
    a_lin_body: [f64; 3],
    omega_body: [f64; 3],
    alpha_body: [f64; 3],
) -> [f64; 6] {
    let m = pi[0];
    let h = [pi[1], pi[2], pi[3]];
    let i_mat = [
        [pi[4], pi[7], pi[9]],
        [pi[7], pi[5], pi[8]],
        [pi[9], pi[8], pi[6]],
    ];
    let w_x_h = cross3(omega_body, h);
    let w_x_wxh = cross3(omega_body, w_x_h);
    let a_x_h = cross3(alpha_body, h);
    // f = m * a_lin + alpha x h + omega x (omega x h)
    let f = [
        m * a_lin_body[0] + a_x_h[0] + w_x_wxh[0],
        m * a_lin_body[1] + a_x_h[1] + w_x_wxh[1],
        m * a_lin_body[2] + a_x_h[2] + w_x_wxh[2],
    ];
    let i_alpha = mat3_mul_vec(i_mat, alpha_body);
    let i_omega = mat3_mul_vec(i_mat, omega_body);
    let w_x_iw = cross3(omega_body, i_omega);
    let h_x_a = cross3(h, a_lin_body);
    // tau = I * alpha + omega x (I * omega) + h x a_lin
    let tau = [
        i_alpha[0] + w_x_iw[0] + h_x_a[0],
        i_alpha[1] + w_x_iw[1] + h_x_a[1],
        i_alpha[2] + w_x_iw[2] + h_x_a[2],
    ];
    [f[0], f[1], f[2], tau[0], tau[1], tau[2]]
}

// ---------------------------------------------------------------------------
// 2. Bound-Fixed Delay-Windowed TimeSeries & SignalTransform
// ---------------------------------------------------------------------------

/// Multi-channel time-stamped trajectory (`n_times x n_channels`, row-major).
#[derive(Debug, Clone, PartialEq)]
pub struct SysIdTimeSeries {
    /// Strictly increasing finite timestamps `[s]`.
    pub times_s: Vec<f64>,
    /// Row-major signal samples (`times_s.len() * channels`).
    pub data: Vec<f64>,
    /// Channel width (`>= 1`).
    pub channels: usize,
}

impl SysIdTimeSeries {
    /// Construct and validate a multi-channel [`SysIdTimeSeries`].
    pub fn new(times_s: Vec<f64>, data: Vec<f64>, channels: usize) -> Result<Self, SysIdError> {
        if channels == 0 {
            return Err(SysIdError::InvalidParameter {
                field: "channels",
                detail: "channels must be >= 1".to_owned(),
            });
        }
        if times_s.is_empty() {
            return Err(SysIdError::InvalidParameter {
                field: "times_s",
                detail: "time series must contain at least 1 sample".to_owned(),
            });
        }
        let expected = times_s
            .len()
            .checked_mul(channels)
            .ok_or_else(|| SysIdError::InvalidParameter {
                field: "data",
                detail: "times_s.len() * channels overflowed usize".to_owned(),
            })?;
        if data.len() != expected {
            return Err(SysIdError::DimensionMismatch {
                field: "data",
                expected,
                actual: data.len(),
            });
        }
        for (i, &t) in times_s.iter().enumerate() {
            if !t.is_finite() {
                return Err(SysIdError::NonFinite { field: "times_s" });
            }
            if i > 0 && t <= times_s[i - 1] {
                return Err(SysIdError::InvalidParameter {
                    field: "times_s",
                    detail: format!(
                        "times_s must be strictly increasing (index {i}: {} <= {})",
                        t,
                        times_s[i - 1]
                    ),
                });
            }
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(SysIdError::NonFinite { field: "data" });
        }
        Ok(Self {
            times_s,
            data,
            channels,
        })
    }

    /// Number of time samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times_s.len()
    }

    /// Always `false` for validated time series.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times_s.is_empty()
    }

    /// Slice of channels at sample index `row`.
    #[must_use]
    pub fn row(&self, row: usize) -> &[f64] {
        let start = row * self.channels;
        &self.data[start..start + self.channels]
    }

    /// Piecewise-linear interpolation at arbitrary finite `query_times_s`
    /// (clamped to first/last sample outside `[t_min, t_max]`).
    pub fn resample(&self, query_times_s: &[f64]) -> Result<Self, SysIdError> {
        if query_times_s.is_empty() {
            return Err(SysIdError::InvalidParameter {
                field: "query_times_s",
                detail: "query_times_s must be non-empty".to_owned(),
            });
        }
        for (i, &t) in query_times_s.iter().enumerate() {
            if !t.is_finite() {
                return Err(SysIdError::NonFinite {
                    field: "query_times_s",
                });
            }
            if i > 0 && t <= query_times_s[i - 1] {
                return Err(SysIdError::InvalidParameter {
                    field: "query_times_s",
                    detail: "query_times_s must be strictly increasing".to_owned(),
                });
            }
        }
        let n = self.times_s.len();
        let ch = self.channels;
        let mut out = vec![0.0_f64; query_times_s.len() * ch];
        for (qi, &tq) in query_times_s.iter().enumerate() {
            let dst = &mut out[qi * ch..(qi + 1) * ch];
            if tq <= self.times_s[0] || n == 1 {
                dst.copy_from_slice(self.row(0));
            } else if tq >= self.times_s[n - 1] {
                dst.copy_from_slice(self.row(n - 1));
            } else {
                let idx = self.times_s.partition_point(|&t| t <= tq);
                let hi = idx.min(n - 1);
                let lo = hi - 1;
                let dt = self.times_s[hi] - self.times_s[lo];
                let alpha = ((tq - self.times_s[lo]) / dt).clamp(0.0, 1.0);
                let r_lo = self.row(lo);
                let r_hi = self.row(hi);
                for c in 0..ch {
                    dst[c] = r_lo[c] + alpha * (r_hi[c] - r_lo[c]);
                }
            }
        }
        Ok(Self {
            times_s: query_times_s.to_vec(),
            data: out,
            channels: ch,
        })
    }
}

/// Signal calibration transform applied to predicted sensor trajectories:
/// `y_cal(t) = gain * y_pred(t - delay_s) + bias`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalTransform {
    /// Time delay `[s]` (`> 0` shifts predicted signal later in time).
    pub delay_s: f64,
    /// Multiplicative sensor scale factor (default `1.0`).
    pub gain: f64,
    /// Additive sensor offset (default `0.0`).
    pub bias: f64,
}

impl Default for SignalTransform {
    fn default() -> Self {
        Self {
            delay_s: 0.0,
            gain: 1.0,
            bias: 0.0,
        }
    }
}

impl SignalTransform {
    /// Apply `gain * predicted(t - delay_s) + bias` evaluated at `target_times_s`.
    pub fn apply(
        &self,
        predicted: &SysIdTimeSeries,
        target_times_s: &[f64],
    ) -> Result<SysIdTimeSeries, SysIdError> {
        if !self.delay_s.is_finite() || !self.gain.is_finite() || !self.bias.is_finite() {
            return Err(SysIdError::NonFinite {
                field: "signal_transform",
            });
        }
        let shifted: Vec<f64> = target_times_s.iter().map(|&t| t - self.delay_s).collect();
        let mut resampled = predicted.resample(&shifted)?;
        resampled.times_s = target_times_s.to_vec();
        for v in &mut resampled.data {
            *v = self.gain * (*v) + self.bias;
        }
        Ok(resampled)
    }
}

/// Slice `measured` to the invariant overlap window whose shifted timestamps
/// `t - delay` are guaranteed to stay inside `[pred_min, pred_max]` for EVERY
/// `delay in [min_delay_s, max_delay_s]` (MuJoCo 4.0 `apply_delayed_ts_window`).
///
/// Because this window depends solely on the fixed delay parameter bounds, the
/// residual vector dimension never jumps while optimizing `delay_s`.
pub fn apply_delayed_ts_window(
    measured: &SysIdTimeSeries,
    predicted: &SysIdTimeSeries,
    min_delay_s: f64,
    max_delay_s: f64,
) -> Result<SysIdTimeSeries, SysIdError> {
    if !min_delay_s.is_finite() || !max_delay_s.is_finite() {
        return Err(SysIdError::NonFinite {
            field: "delay_bounds",
        });
    }
    if min_delay_s > max_delay_s {
        return Err(SysIdError::InvalidParameter {
            field: "delay_bounds",
            detail: format!("min_delay_s ({min_delay_s}) > max_delay_s ({max_delay_s})"),
        });
    }
    let pred_min = predicted.times_s[0];
    let pred_max = predicted.times_s[predicted.times_s.len() - 1];
    let win_lo = pred_min + max_delay_s;
    let win_hi = pred_max + min_delay_s;

    let mut times_s = Vec::new();
    let mut data = Vec::new();
    for (i, &t) in measured.times_s.iter().enumerate() {
        if t >= win_lo - 1.0e-12 && t <= win_hi + 1.0e-12 {
            times_s.push(t);
            data.extend_from_slice(measured.row(i));
        }
    }
    if times_s.is_empty() {
        return Err(SysIdError::InvalidParameter {
            field: "delay_bounds",
            detail: format!(
                "empty delayed overlap window [{win_lo}, {win_hi}] against measured range [{}, {}]",
                measured.times_s[0],
                measured.times_s[measured.times_s.len() - 1]
            ),
        });
    }
    SysIdTimeSeries::new(times_s, data, measured.channels)
}

// ---------------------------------------------------------------------------
// 3. Bounded Levenberg–Marquardt SysID & Corrected Null-Mode Covariance
// ---------------------------------------------------------------------------

/// Configuration for [`sysid_lm_solve`] / [`sysid_lm_solve_fd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SysIdLmConfig {
    /// Maximum outer LM iterations (`>= 1`, default `80`).
    pub max_iterations: usize,
    /// Initial damping multiplier `lambda_0 > 0` (default `1e-3`).
    pub initial_lambda: f64,
    /// Relative cost reduction convergence tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative step norm convergence tolerance (default `1e-10`).
    pub xtol: f64,
    /// Projected gradient infinity-norm convergence tolerance (default `1e-10`).
    pub gtol: f64,
    /// Central finite-difference relative step size for [`sysid_lm_solve_fd`] (default `1e-6`).
    pub fd_rel_step: f64,
    /// Minimum absolute finite-difference step size (default `1e-7`).
    pub fd_min_step: f64,
    /// Enable Jacobian column-norm scaling (`x_scale = 'jac'`, default `true`).
    pub jac_column_scaling: bool,
}

impl Default for SysIdLmConfig {
    fn default() -> Self {
        Self {
            max_iterations: 80,
            initial_lambda: 1.0e-3,
            ftol: 1.0e-10,
            xtol: 1.0e-10,
            gtol: 1.0e-10,
            fd_rel_step: 1.0e-6,
            fd_min_step: 1.0e-7,
            jac_column_scaling: true,
        }
    }
}

/// Convergence reason reported by [`SysIdLmSolution`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysIdStopReason {
    /// Projected gradient norm fell below `gtol`.
    GradientTol,
    /// Relative step size fell below `xtol`.
    StepTol,
    /// Relative cost decrease fell below `ftol`.
    CostTol,
    /// Residual reached numerical zero.
    ZeroResidual,
    /// Reached `max_iterations` budget.
    MaxIterations,
}

/// Parameter uncertainty & null-mode identifiability audit from
/// [`compute_sysid_covariance`].
#[derive(Debug, Clone, PartialEq)]
pub struct SysIdCovariance {
    /// Unbiased noise variance estimate `s^2 = ||r*||_2^2 / max(1, m - p)`.
    pub residual_variance: f64,
    /// Pseudoinverse parameter covariance matrix `s^2 * H^+` (row-major `p x p`).
    pub covariance: Vec<f64>,
    /// Per-parameter standard error `sqrt(s^2 * inv_H_jj)` (`f64::INFINITY` for
    /// unidentifiable parameters participating in any null mode of `H = J^T J`).
    pub std_err: Vec<f64>,
    /// Eigenvalues of `H = J^T J` in ascending order.
    pub eigenvalues: Vec<f64>,
    /// Number of numerically zero eigenvalues (`lambda_i / lambda_max < thresh`).
    pub nullity: usize,
}

/// Result of [`sysid_lm_solve`] / [`sysid_lm_solve_fd`].
#[derive(Debug, Clone, PartialEq)]
pub struct SysIdLmSolution {
    /// Optimal box-feasible parameter vector (length `p`).
    pub x: Vec<f64>,
    /// Residual vector at `x` (length `m`).
    pub residual: Vec<f64>,
    /// Final Jacobian at `x` (`m x p`, row-major).
    pub jacobian: Vec<f64>,
    /// Final nonlinear least-squares cost `0.5 * ||r||_2^2`.
    pub cost: f64,
    /// Initial cost `0.5 * ||r_0||_2^2`.
    pub initial_cost: f64,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Number of residual evaluations performed.
    pub residual_evals: usize,
    /// Termination reason.
    pub stop_reason: SysIdStopReason,
    /// Uncertainty / null-mode identifiability analysis at `x`.
    pub covariance: SysIdCovariance,
}

/// Compute parameter covariance and per-parameter standard errors from the
/// optimal residual vector `residual` (length `m`) and Jacobian `jacobian`
/// (`m x p`, row-major), with exact per-eigenvector max-entry normalization
/// `max_k |V[k, i]|` (fixing MuJoCo `optimize.py:339`'s `V[:, j]` bug!).
pub fn compute_sysid_covariance(
    residual: &[f64],
    jacobian: &[f64],
    n_params: usize,
    lambda_zero_thresh: f64,
    v_zero_thresh: f64,
) -> Result<SysIdCovariance, SysIdError> {
    if !(lambda_zero_thresh.is_finite()
        && lambda_zero_thresh >= 0.0
        && v_zero_thresh.is_finite()
        && v_zero_thresh >= 0.0)
    {
        return Err(SysIdError::InvalidParameter {
            field: "thresholds",
            detail: "lambda_zero_thresh and v_zero_thresh must be finite and >= 0".to_owned(),
        });
    }
    if n_params == 0 {
        return Ok(SysIdCovariance {
            residual_variance: 0.0,
            covariance: Vec::new(),
            std_err: Vec::new(),
            eigenvalues: Vec::new(),
            nullity: 0,
        });
    }
    let m = residual.len();
    if jacobian.len() != m * n_params {
        return Err(SysIdError::DimensionMismatch {
            field: "jacobian",
            expected: m * n_params,
            actual: jacobian.len(),
        });
    }
    if !residual.iter().all(|v| v.is_finite()) || !jacobian.iter().all(|v| v.is_finite()) {
        return Err(SysIdError::NonFinite {
            field: "residual_or_jacobian",
        });
    }
    let r_sq: f64 = residual.iter().map(|&r| r * r).sum();
    let dof = m.saturating_sub(n_params).max(1) as f64;
    let s2 = r_sq / dof;

    // Build symmetric Gram matrix H = J^T J (p x p).
    let mut h = vec![0.0_f64; n_params * n_params];
    for i in 0..n_params {
        for j in i..n_params {
            let mut sum = 0.0;
            for r in 0..m {
                sum += jacobian[r * n_params + i] * jacobian[r * n_params + j];
            }
            h[i * n_params + j] = sum;
            h[j * n_params + i] = sum;
        }
    }

    let (eigenvalues, eigvecs) = jacobi_symmetric_nxn(&h, n_params);
    let lamb_max = eigenvalues
        .iter()
        .copied()
        .fold(0.0_f64, |a, b| a.max(b.abs()));

    // Precompute each eigenvector's own infinity norm `max_k |V[k, i]|` (column i!).
    let mut eigvec_col_max = vec![0.0_f64; n_params];
    for i in 0..n_params {
        let mut mx = 0.0_f64;
        for k in 0..n_params {
            mx = mx.max(eigvecs[k * n_params + i].abs());
        }
        eigvec_col_max[i] = mx.max(1.0e-300);
    }

    let mut nullity = 0usize;
    let mut is_zero = vec![false; n_params];
    for i in 0..n_params {
        if lamb_max <= 0.0 || eigenvalues[i] <= lamb_max * lambda_zero_thresh {
            is_zero[i] = true;
            nullity += 1;
        }
    }

    let mut std_err = vec![0.0_f64; n_params];
    for j in 0..n_params {
        let mut inv_h_jj = 0.0_f64;
        for i in 0..n_params {
            let v_ji = eigvecs[j * n_params + i];
            let significant = (v_ji.abs() / eigvec_col_max[i]) >= v_zero_thresh;
            if is_zero[i] {
                if significant {
                    inv_h_jj = f64::INFINITY;
                    break;
                }
            } else if significant {
                inv_h_jj += (v_ji * v_ji) / eigenvalues[i];
            }
        }
        std_err[j] = if inv_h_jj.is_infinite() {
            f64::INFINITY
        } else {
            (s2 * inv_h_jj.max(0.0)).sqrt()
        };
    }

    let mut covariance = vec![0.0_f64; n_params * n_params];
    for r in 0..n_params {
        for c in r..n_params {
            let mut sum = 0.0_f64;
            for i in 0..n_params {
                if !is_zero[i] {
                    sum += eigvecs[r * n_params + i] * eigvecs[c * n_params + i] / eigenvalues[i];
                }
            }
            let val = s2 * sum;
            covariance[r * n_params + c] = val;
            covariance[c * n_params + r] = val;
        }
    }

    Ok(SysIdCovariance {
        residual_variance: s2,
        covariance,
        std_err,
        eigenvalues,
        nullity,
    })
}

/// Solve a box-constrained nonlinear least-squares SysID problem
/// `min_{lo <= x <= hi} 0.5 * ||r(x)||_2^2` using damped Levenberg–Marquardt
/// with Jacobian column scaling, Fletcher gain-ratio damping, and projected
/// box-bound feasibility.
pub fn sysid_lm_solve<F>(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: SysIdLmConfig,
    mut eval_res_jac: F,
) -> Result<SysIdLmSolution, SysIdError>
where
    F: FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), String>,
{
    let p = x0.len();
    if p == 0 {
        return Err(SysIdError::InvalidParameter {
            field: "x0",
            detail: "parameter vector must be non-empty".to_owned(),
        });
    }
    if lower.len() != p || upper.len() != p {
        return Err(SysIdError::DimensionMismatch {
            field: "bounds",
            expected: p,
            actual: if lower.len() != p {
                lower.len()
            } else {
                upper.len()
            },
        });
    }
    if !x0.iter().all(|v| v.is_finite())
        || !config.initial_lambda.is_finite()
        || config.initial_lambda <= 0.0
        || !config.ftol.is_finite()
        || config.ftol < 0.0
        || !config.xtol.is_finite()
        || config.xtol < 0.0
        || !config.gtol.is_finite()
        || config.gtol < 0.0
        || config.max_iterations == 0
    {
        return Err(SysIdError::InvalidParameter {
            field: "config_or_x0",
            detail: "x0 must be finite, initial_lambda > 0, tolerances >= 0, max_iterations >= 1"
                .to_owned(),
        });
    }
    let mut x = vec![0.0_f64; p];
    for j in 0..p {
        if lower[j].is_nan() || upper[j].is_nan() || lower[j] > upper[j] {
            return Err(SysIdError::InvalidParameter {
                field: "bounds",
                detail: format!("invalid bound [{}, {}] at index {j}", lower[j], upper[j]),
            });
        }
        x[j] = x0[j].clamp(lower[j], upper[j]);
    }

    let mut residual_evals = 0usize;
    let (mut r, mut jmat) = eval_res_jac(&x).map_err(SysIdError::CallbackFailed)?;
    residual_evals += 1;
    let m = r.len();
    if m == 0 || jmat.len() != m * p {
        return Err(SysIdError::DimensionMismatch {
            field: "jacobian",
            expected: m * p,
            actual: jmat.len(),
        });
    }
    if !r.iter().all(|v| v.is_finite()) || !jmat.iter().all(|v| v.is_finite()) {
        return Err(SysIdError::NonFinite {
            field: "initial_residual_or_jacobian",
        });
    }
    let mut cost = 0.5 * dot(&r, &r);
    let initial_cost = cost;
    let mut lambda = config.initial_lambda;
    let mut stop_reason = SysIdStopReason::MaxIterations;
    let mut iterations = 0usize;

    let mut scale = vec![1.0_f64; p];
    let mut grad = vec![0.0_f64; p];
    let mut h_mat = vec![0.0_f64; p * p];
    let mut a_mat = vec![0.0_f64; p * p];
    let mut rhs = vec![0.0_f64; p];
    let mut step = vec![0.0_f64; p];
    let mut x_trial = vec![0.0_f64; p];

    for iter in 0..config.max_iterations {
        if cost <= 1.0e-30 {
            stop_reason = SysIdStopReason::ZeroResidual;
            break;
        }
        // Compute g = J^T r and column scales.
        for c in 0..p {
            let mut g_sum = 0.0;
            let mut col_sq = 0.0;
            for row in 0..m {
                let jrc = jmat[row * p + c];
                g_sum += jrc * r[row];
                col_sq += jrc * jrc;
            }
            grad[c] = g_sum;
            scale[c] = if config.jac_column_scaling {
                col_sq.sqrt().max(1.0e-6)
            } else {
                1.0
            };
        }

        // Projected gradient infinity norm (0 at active binding bounds pointing outward).
        let mut pg_inf = 0.0_f64;
        for c in 0..p {
            let at_lo = x[c] <= lower[c] + 1.0e-15 && grad[c] > 0.0;
            let at_hi = x[c] >= upper[c] - 1.0e-15 && grad[c] < 0.0;
            if !at_lo && !at_hi {
                pg_inf = pg_inf.max(grad[c].abs() / scale[c]);
            }
        }
        if pg_inf <= config.gtol {
            stop_reason = SysIdStopReason::GradientTol;
            break;
        }
        iterations = iter + 1;

        // Assemble H = J^T J.
        for i in 0..p {
            for j in i..p {
                let mut sum = 0.0;
                for row in 0..m {
                    sum += jmat[row * p + i] * jmat[row * p + j];
                }
                h_mat[i * p + j] = sum;
                h_mat[j * p + i] = sum;
            }
        }

        // Inner LM damping loop (Fletcher gain-ratio adaptation).
        let mut accepted = false;
        for _ in 0..24 {
            // Identify active bound-clamped variables whose steepest descent leaves box.
            a_mat.copy_from_slice(&h_mat);
            for i in 0..p {
                let clamped = (x[i] <= lower[i] + 1.0e-15 && grad[i] > 0.0)
                    || (x[i] >= upper[i] - 1.0e-15 && grad[i] < 0.0);
                if clamped {
                    for j in 0..p {
                        a_mat[i * p + j] = 0.0;
                        a_mat[j * p + i] = 0.0;
                    }
                    a_mat[i * p + i] = 1.0;
                    rhs[i] = 0.0;
                } else {
                    a_mat[i * p + i] += lambda * scale[i] * scale[i];
                    rhs[i] = -grad[i];
                }
            }

            if !solve_spd_cholesky(&a_mat, &rhs, &mut step) {
                lambda = (lambda * 10.0).min(1.0e12);
                continue;
            }

            let mut step_norm_sq = 0.0;
            let mut x_norm_sq = 0.0;
            for i in 0..p {
                let next = (x[i] + step[i]).clamp(lower[i], upper[i]);
                let eff = next - x[i];
                step[i] = eff;
                x_trial[i] = next;
                step_norm_sq += eff * eff;
                x_norm_sq += x[i] * x[i];
            }

            // Predicted quadratic reduction: -g^T dx - 0.5 dx^T H dx.
            let mut pred_red = 0.0_f64;
            for i in 0..p {
                let mut h_dx_i = 0.0;
                for j in 0..p {
                    h_dx_i += h_mat[i * p + j] * step[j];
                }
                pred_red += -grad[i] * step[i] - 0.5 * step[i] * h_dx_i;
            }

            if step_norm_sq.sqrt() <= config.xtol * (x_norm_sq.sqrt() + config.xtol) {
                stop_reason = SysIdStopReason::StepTol;
                accepted = false;
                break;
            }

            let eval = eval_res_jac(&x_trial).map_err(SysIdError::CallbackFailed)?;
            residual_evals += 1;
            let (r_new, j_new) = eval;
            if r_new.len() != m
                || j_new.len() != m * p
                || !r_new.iter().all(|v| v.is_finite())
                || !j_new.iter().all(|v| v.is_finite())
            {
                lambda = (lambda * 10.0).min(1.0e12);
                continue;
            }
            let cost_new = 0.5 * dot(&r_new, &r_new);
            let act_red = cost - cost_new;
            if act_red > 0.0 {
                let rho = if pred_red > 1.0e-30 {
                    act_red / pred_red
                } else {
                    1.0
                };
                x.copy_from_slice(&x_trial);
                r = r_new;
                jmat = j_new;
                let rel_cost_red = act_red / cost.max(1.0e-30);
                cost = cost_new;
                // Fletcher (1971) damping update.
                let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                lambda = (lambda * factor).clamp(1.0e-12, 1.0e12);
                accepted = true;
                if rel_cost_red <= config.ftol {
                    stop_reason = SysIdStopReason::CostTol;
                }
                break;
            }
            lambda = (lambda * 5.0).min(1.0e12);
        }

        if matches!(
            stop_reason,
            SysIdStopReason::StepTol | SysIdStopReason::CostTol
        ) || !accepted
        {
            if !accepted && stop_reason == SysIdStopReason::MaxIterations {
                stop_reason = SysIdStopReason::StepTol;
            }
            break;
        }
    }

    let covariance = compute_sysid_covariance(&r, &jmat, p, 1.0e-12, 1.0e-8)?;
    Ok(SysIdLmSolution {
        x,
        residual: r,
        jacobian: jmat,
        cost,
        initial_cost,
        iterations,
        residual_evals,
        stop_reason,
        covariance,
    })
}

/// Convenience finite-difference wrapper over [`sysid_lm_solve`] requiring only
/// a residual closure `eval_residual(x) -> Result<Vec<f64>, String>` (uses
/// bound-respecting central differences whenever interior, falling back to
/// one-sided differences right on a box boundary).
pub fn sysid_lm_solve_fd<F>(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: SysIdLmConfig,
    mut eval_residual: F,
) -> Result<SysIdLmSolution, SysIdError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, String>,
{
    if !(config.fd_rel_step.is_finite()
        && config.fd_rel_step > 0.0
        && config.fd_min_step.is_finite()
        && config.fd_min_step > 0.0)
    {
        return Err(SysIdError::InvalidParameter {
            field: "fd_step",
            detail: "fd_rel_step and fd_min_step must be finite and > 0".to_owned(),
        });
    }
    let p = x0.len();
    let lower_owned = lower.to_vec();
    let upper_owned = upper.to_vec();
    let mut x_work = vec![0.0_f64; p];
    let mut actual_res_evals = 0usize;
    let mut sol = sysid_lm_solve(x0, lower, upper, config, |x| {
        actual_res_evals += 1;
        let r0 = eval_residual(x)?;
        let m = r0.len();
        let mut jac = vec![0.0_f64; m * p];
        x_work.copy_from_slice(x);
        for c in 0..p {
            let span = upper_owned[c] - lower_owned[c];
            if span <= 0.0 {
                continue;
            }
            let h_nom = (config.fd_rel_step * x[c].abs().max(1.0)).max(config.fd_min_step);
            let h_plus = (upper_owned[c] - x[c]).min(h_nom);
            let h_minus = (x[c] - lower_owned[c]).min(h_nom);
            if h_plus > 0.0 && h_minus > 0.0 {
                let h = h_plus.min(h_minus);
                x_work[c] = x[c] + h;
                actual_res_evals += 1;
                let rp = eval_residual(&x_work)?;
                x_work[c] = x[c] - h;
                actual_res_evals += 1;
                let rm = eval_residual(&x_work)?;
                x_work[c] = x[c];
                if rp.len() != m || rm.len() != m {
                    return Err("residual length changed during finite difference".to_owned());
                }
                let inv_2h = 0.5 / h;
                for row in 0..m {
                    jac[row * p + c] = (rp[row] - rm[row]) * inv_2h;
                }
            } else if h_plus > 0.0 {
                x_work[c] = x[c] + h_plus;
                actual_res_evals += 1;
                let rp = eval_residual(&x_work)?;
                x_work[c] = x[c];
                if rp.len() != m {
                    return Err("residual length changed during finite difference".to_owned());
                }
                let inv_h = 1.0 / h_plus;
                for row in 0..m {
                    jac[row * p + c] = (rp[row] - r0[row]) * inv_h;
                }
            } else if h_minus > 0.0 {
                x_work[c] = x[c] - h_minus;
                actual_res_evals += 1;
                let rm = eval_residual(&x_work)?;
                x_work[c] = x[c];
                if rm.len() != m {
                    return Err("residual length changed during finite difference".to_owned());
                }
                let inv_h = 1.0 / h_minus;
                for row in 0..m {
                    jac[row * p + c] = (r0[row] - rm[row]) * inv_h;
                }
            }
        }
        Ok((r0, jac))
    })?;
    sol.residual_evals = actual_res_evals;
    Ok(sol)
}

// ---------------------------------------------------------------------------
// Internal linear algebra helpers (pure safe Rust, zero external deps)
// ---------------------------------------------------------------------------

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Dense symmetric SPD Cholesky solve `A x = b` (`n x n`). Returns `false` if not SPD.
fn solve_spd_cholesky(a: &[f64], b: &[f64], x_out: &mut [f64]) -> bool {
    let n = b.len();
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(sum.is_finite() && sum > 1.0e-30) {
                    return false;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    // Forward substitution L y = b
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * x_out[k];
        }
        x_out[i] = sum / l[i * n + i];
    }
    // Back substitution L^T x = y
    for i in (0..n).rev() {
        let mut sum = x_out[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x_out[k];
        }
        x_out[i] = sum / l[i * n + i];
    }
    x_out.iter().all(|v| v.is_finite())
}

/// Cyclic Jacobi symmetric eigensolver returning `(eigenvalues_ascending, V_row_major)`
/// where column `i` of `V` is the unit eigenvector for `eigenvalues[i]`.
fn jacobi_symmetric_nxn(h: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = h.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale = a
        .iter()
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()))
        .max(1.0e-30);
    let tol = 1.0e-14 * scale;

    for _sweep in 0..80 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let h_val = s / (1.0 + c);

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        let new_akp = akp - s * (akq + h_val * akp);
                        let new_akq = akq + s * (akp - h_val * akq);
                        a[k * n + p] = new_akp;
                        a[p * n + k] = new_akp;
                        a[k * n + q] = new_akq;
                        a[q * n + k] = new_akq;
                    }
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = vkp - s * (vkq + h_val * vkp);
                    v[k * n + q] = vkq + s * (vkp - h_val * vkq);
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }

    // Sort eigenvalues ascending and permute eigenvector columns accordingly.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&lhs, &rhs| a[lhs * n + lhs].total_cmp(&a[rhs * n + rhs]));
    let mut evals = Vec::with_capacity(n);
    let mut v_sorted = vec![0.0_f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        evals.push(a[old_col * n + old_col]);
        for row in 0..n {
            v_sorted[row * n + new_col] = v[row * n + old_col];
        }
    }
    (evals, v_sorted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pseudo_inertia_10_bijection_triangle_inequality_and_analytic_jacobian() {
        // 1. Round-trip bijection on a full rotated off-center rigid body.
        let mass = 3.25;
        let com = [0.14, -0.07, 0.22];
        let i_com = [
            [0.11, 0.014, -0.009],
            [0.014, 0.085, 0.011],
            [-0.009, 0.011, 0.068],
        ];
        let p10 =
            PseudoInertia10::from_mass_com_inertia_com(mass, com, i_com).expect("encode inertia");
        let phys = p10.to_physical();
        assert!((phys.mass_kg - mass).abs() < 1.0e-13);
        for k in 0..3 {
            assert!((phys.com_m[k] - com[k]).abs() < 1.0e-13);
            for l in 0..3 {
                assert!((phys.inertia_com[k][l] - i_com[k][l]).abs() < 1.0e-13);
            }
        }
        // Round-trip through origin-frame pi vector too!
        let p10_origin = PseudoInertia10::from_pi_origin(phys.pi_origin).expect("from_pi_origin");
        for k in 0..10 {
            assert!(
                (p10_origin.theta[k] - p10.theta[k]).abs() < 1.0e-12,
                "theta[{k}] mismatch: {} vs {}",
                p10_origin.theta[k],
                p10.theta[k]
            );
        }

        // 2. Unphysical triangle-inequality-violating inertia fails closed.
        let bad_i = [[0.03, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.09]];
        assert!(matches!(
            PseudoInertia10::from_mass_com_inertia_com(1.0, [0.0; 3], bad_i),
            Err(SysIdError::UnphysicalInertia { .. })
        ));

        // 3. Arbitrary unconstrained theta in R^10 ALWAYS produces strictly physical inertia!
        let samples = [
            [-2.5, -1.8, 0.9, -0.4, 2.3, -1.7, 0.8, -3.0, 2.0, 1.5],
            [1.7, 0.5, -2.2, 1.4, -0.9, 1.5, -2.1, 0.4, -0.8, 0.1],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        for theta in samples {
            let enc = PseudoInertia10::from_theta(theta).expect("valid theta");
            let ph = enc.to_physical();
            assert!(ph.mass_kg > 0.0);
            let flat = [
                ph.inertia_com[0][0],
                ph.inertia_com[0][1],
                ph.inertia_com[0][2],
                ph.inertia_com[1][0],
                ph.inertia_com[1][1],
                ph.inertia_com[1][2],
                ph.inertia_com[2][0],
                ph.inertia_com[2][1],
                ph.inertia_com[2][2],
            ];
            let (eigs, _) = jacobi_symmetric_nxn(&flat, 3);
            assert!(eigs[0] > 0.0 && eigs[1] > 0.0 && eigs[2] > 0.0);
            assert!(
                eigs[0] + eigs[1] > eigs[2],
                "triangle inequality must hold identically for theta={theta:?}: eigs={eigs:?}"
            );
        }

        // 4. Analytical 10x10 Jacobian d(pi_origin)/d(theta) matches central FD to < 1e-8!
        let jac_ana = p10.pi_jacobian();
        let eps = 1.0e-7;
        for col in 0..10 {
            let mut tp = p10.theta;
            let mut tm = p10.theta;
            tp[col] += eps;
            tm[col] -= eps;
            let pip = PseudoInertia10::from_theta(tp).unwrap().to_physical().pi_origin;
            let pim = PseudoInertia10::from_theta(tm).unwrap().to_physical().pi_origin;
            for row in 0..10 {
                let fd = (pip[row] - pim[row]) / (2.0 * eps);
                assert!(
                    (jac_ana[row][col] - fd).abs() < 1.0e-7,
                    "pi_jacobian[{row}][{col}]={} vs fd={fd}",
                    jac_ana[row][col]
                );
            }
        }
    }

    #[test]
    fn delayed_ts_window_and_lm_recover_rigid_body_inertia_and_sensor_delay() {
        // Generate an exciting smooth 3D rigid-body motion trajectory (0..2.0 s, 200 Hz)
        // and synthesize delayed+scaled+biased wrench observations.
        let true_mass = 2.4;
        let true_com = [0.11, -0.06, 0.09];
        let true_icom = [
            [0.075, 0.008, -0.006],
            [0.008, 0.058, 0.005],
            [-0.006, 0.005, 0.044],
        ];
        let true_p10 =
            PseudoInertia10::from_mass_com_inertia_com(true_mass, true_com, true_icom).unwrap();
        let true_pi = true_p10.to_physical().pi_origin;
        let true_delay_s = 0.0175;
        let true_gain = 1.04;
        let true_bias = -0.15;

        let n_steps = 220usize;
        let dt = 0.01;
        let mut times = Vec::with_capacity(n_steps);
        let mut a_hist = Vec::with_capacity(n_steps);
        let mut w_hist = Vec::with_capacity(n_steps);
        let mut alpha_hist = Vec::with_capacity(n_steps);
        let mut true_wrench_flat = Vec::with_capacity(n_steps * 6);
        for i in 0..n_steps {
            let t = (i as f64) * dt;
            times.push(t);
            let a = [
                1.8 * (2.3 * t).sin() + 0.7 * (5.1 * t).cos(),
                -1.4 * (3.1 * t).cos() + 0.9 * (4.7 * t).sin(),
                9.81 + 1.2 * (1.9 * t).sin() - 0.6 * (6.2 * t).cos(),
            ];
            let w = [
                1.5 * (2.7 * t).cos() - 0.5 * (5.9 * t).sin(),
                -1.2 * (3.5 * t).sin() + 0.8 * (4.3 * t).cos(),
                1.1 * (2.1 * t + 0.4).sin() + 0.7 * (6.7 * t).cos(),
            ];
            let alpha = [
                -1.5 * 2.7 * (2.7 * t).sin() - 0.5 * 5.9 * (5.9 * t).cos(),
                -1.2 * 3.5 * (3.5 * t).cos() - 0.8 * 4.3 * (4.3 * t).sin(),
                1.1 * 2.1 * (2.1 * t + 0.4).cos() - 0.7 * 6.7 * (6.7 * t).sin(),
            ];
            a_hist.push(a);
            w_hist.push(w);
            alpha_hist.push(alpha);
            true_wrench_flat.extend_from_slice(&rigid_body_wrench_from_pi(true_pi, a, w, alpha));
        }

        let pred_true_ts = SysIdTimeSeries::new(times.clone(), true_wrench_flat, 6).unwrap();
        let measured_full = SignalTransform {
            delay_s: true_delay_s,
            gain: true_gain,
            bias: true_bias,
        }
        .apply(&pred_true_ts, &times)
        .unwrap();

        // Bound-fixed windowing keeps residual length invariant over delay in [0.0, 0.05]!
        let measured_win =
            apply_delayed_ts_window(&measured_full, &pred_true_ts, 0.0, 0.05).unwrap();
        assert!(measured_win.len() >= 200 && measured_win.len() < n_steps);

        // Optimize 12 parameters: 10-D unconstrained PseudoInertia10 + sensor delay_s + bias!
        // (Fix gain = true_gain so overall mass-vs-gain scale ambiguity does not create a null mode.)
        let mut x0 = Vec::with_capacity(12);
        let init_p10 = PseudoInertia10::from_mass_com_inertia_com(
            1.6,
            [0.0, 0.0, 0.0],
            [[0.04, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.04]],
        )
        .unwrap();
        x0.extend_from_slice(&init_p10.theta);
        x0.push(0.005); // initial delay guess
        x0.push(0.0); // initial bias guess

        let mut lo = vec![-10.0; 10];
        let mut hi = vec![10.0; 10];
        lo.push(0.0);
        hi.push(0.05);
        lo.push(-5.0);
        hi.push(5.0);

        let sol = sysid_lm_solve_fd(&x0, &lo, &hi, SysIdLmConfig::default(), |x| {
            let mut th = [0.0; 10];
            th.copy_from_slice(&x[..10]);
            let p10 = PseudoInertia10::from_theta(th).map_err(|e| e.to_string())?;
            let pi = p10.to_physical().pi_origin;
            let mut raw = Vec::with_capacity(n_steps * 6);
            for i in 0..n_steps {
                raw.extend_from_slice(&rigid_body_wrench_from_pi(
                    pi,
                    a_hist[i],
                    w_hist[i],
                    alpha_hist[i],
                ));
            }
            let pred_ts = SysIdTimeSeries::new(times.clone(), raw, 6).map_err(|e| e.to_string())?;
            let cal = SignalTransform {
                delay_s: x[10],
                gain: true_gain,
                bias: x[11],
            }
            .apply(&pred_ts, &measured_win.times_s)
            .map_err(|e| e.to_string())?;
            let res: Vec<f64> = cal
                .data
                .iter()
                .zip(measured_win.data.iter())
                .map(|(&p, &m)| p - m)
                .collect();
            Ok(res)
        })
        .expect("LM sysid solve");

        let mut th_hat = [0.0; 10];
        th_hat.copy_from_slice(&sol.x[..10]);
        let phys_hat = PseudoInertia10::from_theta(th_hat).unwrap().to_physical();
        assert!(
            sol.cost < 1.0e-10,
            "LM cost did not converge: initial={}, final={}, stop={:?}",
            sol.initial_cost,
            sol.cost,
            sol.stop_reason
        );
        assert!(
            (phys_hat.mass_kg - true_mass).abs() < 1.0e-5,
            "mass_hat={} vs true={true_mass}",
            phys_hat.mass_kg
        );
        for k in 0..3 {
            assert!((phys_hat.com_m[k] - true_com[k]).abs() < 1.0e-5);
            for l in 0..3 {
                assert!((phys_hat.inertia_com[k][l] - true_icom[k][l]).abs() < 1.0e-5);
            }
        }
        assert!(
            (sol.x[10] - true_delay_s).abs() < 1.0e-5,
            "delay_hat={} vs true={true_delay_s}",
            sol.x[10]
        );
        assert!(
            (sol.x[11] - true_bias).abs() < 1.0e-5,
            "bias_hat={} vs true={true_bias}",
            sol.x[11]
        );
        assert_eq!(sol.covariance.nullity, 0);
        assert!(sol.covariance.std_err.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn sysid_covariance_fixes_mujoco_column_max_bug_on_unobservable_parameters() {
        // 3 parameters, 6 residuals:
        // - param 0 is cleanly observable (orthogonal column [1, -1, 1, -1, 1, -1])
        // - params 1 and 2 have IDENTICAL columns [1, 1, 1, 1, 1, 1], creating an exact
        //   coupled null-mode v_null = [0, 1/sqrt(2), -1/sqrt(2)]!
        // Under corrected per-eigenvector max-entry normalization:
        // - nullity == 1
        // - std_err[0] is finite and exact: sqrt(s^2 / 6)
        // - std_err[1] == INFINITY AND std_err[2] == INFINITY!
        let residual = [0.1, -0.1, 0.2, -0.2, 0.05, -0.05];
        let jacobian = [
            1.0, 1.0, 1.0, //
            -1.0, 1.0, 1.0, //
            1.0, 1.0, 1.0, //
            -1.0, 1.0, 1.0, //
            1.0, 1.0, 1.0, //
            -1.0, 1.0, 1.0,
        ];
        let cov = compute_sysid_covariance(&residual, &jacobian, 3, 1.0e-12, 1.0e-8)
            .expect("compute covariance");
        assert_eq!(cov.nullity, 1);
        let expected_s2 = residual.iter().map(|r| r * r).sum::<f64>() / 3.0;
        let expected_se0 = (expected_s2 / 6.0).sqrt();
        assert!(
            (cov.std_err[0] - expected_se0).abs() < 1.0e-12,
            "std_err[0]={} != {expected_se0}",
            cov.std_err[0]
        );
        assert!(cov.std_err[1].is_infinite(), "param 1 is unidentifiable");
        assert!(cov.std_err[2].is_infinite(), "param 2 is unidentifiable");

        // Zero-residual initial guess reports 0 iterations and exact FD residual count (1 + 2*p = 5).
        let sol_zero = sysid_lm_solve_fd(
            &[2.0, -3.0],
            &[-10.0, -10.0],
            &[10.0, 10.0],
            SysIdLmConfig::default(),
            |x| Ok(vec![x[0] - 2.0, x[1] + 3.0]),
        )
        .expect("zero-residual initial guess");
        assert_eq!(sol_zero.stop_reason, SysIdStopReason::ZeroResidual);
        assert_eq!(sol_zero.iterations, 0);
        assert_eq!(sol_zero.residual_evals, 5);
    }
}
