//! Rucker–Wensing (2022) 10-D log-Cholesky pseudo-inertia manifold for strictly
//! physical rigid-body system identification (MuJoCo 4.0 `sysid` `InertiaType.Pseudo`,
//! Rucker & Wensing, *Smooth Parameterization of Rigid-Body Inertia*, IEEE RA-L 2022).
//!
//! Every unconstrained vector `θ = [alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3] ∈ ℝ¹⁰`
//! maps smoothly and bijectively to a physically realizable 3D rigid-body inertia
//! `(m, com, I_com)` guaranteed by construction to satisfy:
//! - strictly positive mass `m = exp(2 * alpha) > 0`,
//! - symmetric positive-definite rotational inertia `I_com ≻ 0`,
//! - strict triangle inequalities `λ_1 + λ_2 > λ_3` (equivalently, positive-definite
//!   `4 × 4` pseudo-inertia `J = U Uᵀ ≻ 0` and second-moment matrix `Σ_c = m U₃ U₃ᵀ ≻ 0`).
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]`.
//! - Zero heap allocations, zero `.mul_add` / FMA, zero `HashMap`.
//! - Uses `fs_math::det::{exp, ln, sqrt}` for bit-reproducible transcendentals.

#![forbid(unsafe_code)]

use core::fmt;
use fs_math::det;

const SYMMETRY_TOL: f64 = 64.0 * f64::EPSILON;
const MIN_CHOLESKY_PIVOT_SQ: f64 = 1.0e-30;

/// Refusal errors for [`LogCholeskyInertia`] and [`RigidBodyInertia`] conversions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PseudoInertiaError {
    /// A supplied scalar input is NaN or infinite.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Scalar index within the field.
        index: usize,
    },
    /// Mass is non-positive or non-finite.
    NonPositiveMass {
        /// Rejected mass value.
        mass: f64,
    },
    /// An inertia or pseudo-inertia matrix failed symmetry validation.
    NonSymmetric {
        /// Diagnostic matrix name.
        field: &'static str,
        /// Maximum absolute asymmetry `|A[i,j] - A[j,i]|`.
        defect: f64,
    },
    /// The `4 × 4` pseudo-inertia (or `3 × 3` COM second-moment matrix `Σ_c`) is not
    /// strictly positive definite (violates mass positivity, SPD inertia, or the
    /// physical triangle inequality `I_1 + I_2 > I_3`).
    NonPhysicalInertia {
        /// Diagnostic pivot index (`0..3` for `Σ_c`, `3` for mass).
        pivot_index: usize,
        /// Non-positive squared pivot encountered during reverse Cholesky.
        pivot_sq: f64,
    },
    /// Invalid physical box bound specification (non-positive multiplier or inverted range).
    InvalidBounds {
        /// Diagnostic field name.
        field: &'static str,
        /// Lower bound value.
        lower: f64,
        /// Upper bound value.
        upper: f64,
    },
}

impl fmt::Display for PseudoInertiaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NonFinite { field, index } => {
                write!(f, "non-finite value in {field}[{index}]")
            }
            Self::NonPositiveMass { mass } => {
                write!(f, "mass must be strictly positive and finite, got {mass}")
            }
            Self::NonSymmetric { field, defect } => {
                write!(f, "matrix {field} is not symmetric (max defect {defect:.3e})")
            }
            Self::NonPhysicalInertia {
                pivot_index,
                pivot_sq,
            } => write!(
                f,
                "non-physical inertia (reverse Cholesky pivot {pivot_index} has squared value {pivot_sq:.3e} <= 0)"
            ),
            Self::InvalidBounds {
                field,
                lower,
                upper,
            } => write!(f, "invalid bounds for {field}: [{lower}, {upper}]"),
        }
    }
}

impl std::error::Error for PseudoInertiaError {}

/// Canonical 10-D inertial parameter vector in body-origin coordinates:
/// `π = [m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`, where `h = m * com` and
/// `I_origin = I_com + m * ((com · com) I₃ - com comᵀ)` is linear in `π` for
/// rigid-body inverse dynamics `τ = Y(q, v, a) π`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InertialParams {
    /// Body mass `m > 0` `[kg]`.
    pub mass: f64,
    /// First moment of mass `h = m * com` `[kg·m]`.
    pub first_moment: [f64; 3],
    /// Symmetric rotational inertia about the body-frame origin `[kg·m²]` in
    /// `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` order.
    pub inertia_origin_sym6: [f64; 6],
}

impl InertialParams {
    /// Pack into the canonical 10-element array `[m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`.
    #[must_use]
    pub const fn to_array(self) -> [f64; 10] {
        [
            self.mass,
            self.first_moment[0],
            self.first_moment[1],
            self.first_moment[2],
            self.inertia_origin_sym6[0],
            self.inertia_origin_sym6[1],
            self.inertia_origin_sym6[2],
            self.inertia_origin_sym6[3],
            self.inertia_origin_sym6[4],
            self.inertia_origin_sym6[5],
        ]
    }

    /// Unpack from `[m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`.
    #[must_use]
    pub const fn from_array(pi: [f64; 10]) -> Self {
        Self {
            mass: pi[0],
            first_moment: [pi[1], pi[2], pi[3]],
            inertia_origin_sym6: [pi[4], pi[5], pi[6], pi[7], pi[8], pi[9]],
        }
    }

    /// Expand `inertia_origin_sym6` into a symmetric `3 × 3` matrix.
    #[must_use]
    pub const fn inertia_origin_mat3(self) -> [[f64; 3]; 3] {
        let s = self.inertia_origin_sym6;
        [[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]]
    }

    /// Construct the `4 × 4` pseudo-inertia matrix `J = [Σ, h; hᵀ, m]`, where
    /// `Σ = 0.5 * tr(I_origin) * I₃ - I_origin`.
    ///
    /// # Errors
    /// Refuses non-finite entries.
    pub fn to_pseudoinertia(self) -> Result<[[f64; 4]; 4], PseudoInertiaError> {
        check_finite_slice("inertial_params", &self.to_array())?;
        let i_bar = self.inertia_origin_mat3();
        let half_tr = 0.5 * (i_bar[0][0] + i_bar[1][1] + i_bar[2][2]);
        let sigma = [
            [half_tr - i_bar[0][0], -i_bar[0][1], -i_bar[0][2]],
            [-i_bar[1][0], half_tr - i_bar[1][1], -i_bar[1][2]],
            [-i_bar[2][0], -i_bar[2][1], half_tr - i_bar[2][2]],
        ];
        let h = self.first_moment;
        Ok([
            [sigma[0][0], sigma[0][1], sigma[0][2], h[0]],
            [sigma[1][0], sigma[1][1], sigma[1][2], h[1]],
            [sigma[2][0], sigma[2][1], sigma[2][2], h[2]],
            [h[0], h[1], h[2], self.mass],
        ])
    }

    /// Convert to COM-frame `(mass, com, inertia_com)` via the parallel-axis theorem.
    ///
    /// # Errors
    /// Refuses non-finite inputs or non-positive mass.
    pub fn to_rigid_body_inertia(self) -> Result<RigidBodyInertia, PseudoInertiaError> {
        check_finite_slice("inertial_params", &self.to_array())?;
        if !self.mass.is_finite() || self.mass <= 0.0 {
            return Err(PseudoInertiaError::NonPositiveMass { mass: self.mass });
        }
        let inv_m = 1.0 / self.mass;
        let c = [
            self.first_moment[0] * inv_m,
            self.first_moment[1] * inv_m,
            self.first_moment[2] * inv_m,
        ];
        let c2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        let i_bar = self.inertia_origin_mat3();
        let mut i_com = [[0.0_f64; 3]; 3];
        for r in 0..3 {
            for col in 0..3 {
                let delta = if r == col { 1.0 } else { 0.0 };
                let shift = self.mass * (c2 * delta - c[r] * c[col]);
                i_com[r][col] = i_bar[r][col] - shift;
            }
        }
        Ok(RigidBodyInertia {
            mass: self.mass,
            com: c,
            inertia_com: i_com,
        })
    }
}

/// Physical rigid-body inertia expressed at the body's center of mass (`com`).
/// Maps 1-to-1 with `fs_mbd::articulated::SpatialInertia`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBodyInertia {
    /// Positive mass `m > 0` `[kg]`.
    pub mass: f64,
    /// Center of mass position in the body frame `[m]`.
    pub com: [f64; 3],
    /// Symmetric `3 × 3` rotational inertia tensor about `com` `[kg·m²]`.
    pub inertia_com: [[f64; 3]; 3],
}

impl RigidBodyInertia {
    /// Validate physical realizability (`m > 0`, symmetric `I_com`, strictly positive
    /// COM second-moment matrix `Σ_c = 0.5 tr(I_com) I₃ - I_com ≻ 0`).
    ///
    /// # Errors
    /// Refuses non-finite, non-positive-mass, asymmetric, or triangle-inequality-violating inputs.
    pub fn validate(self) -> Result<(), PseudoInertiaError> {
        let _ = LogCholeskyInertia::from_rigid_body_inertia(self)?;
        Ok(())
    }

    /// Convert to body-origin linear inertial parameters `π` via the parallel-axis theorem.
    ///
    /// # Errors
    /// Refuses non-finite, non-positive-mass, or asymmetric inputs.
    pub fn to_inertial_params(self) -> Result<InertialParams, PseudoInertiaError> {
        validate_rigid_body_basic(self)?;
        let m = self.mass;
        let c = self.com;
        let c2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        let mut ib = [[0.0_f64; 3]; 3];
        for r in 0..3 {
            for col in 0..3 {
                let delta = if r == col { 1.0 } else { 0.0 };
                let sym = 0.5 * (self.inertia_com[r][col] + self.inertia_com[col][r]);
                ib[r][col] = sym + m * (c2 * delta - c[r] * c[col]);
            }
        }
        Ok(InertialParams {
            mass: m,
            first_moment: [m * c[0], m * c[1], m * c[2]],
            inertia_origin_sym6: [ib[0][0], ib[1][1], ib[2][2], ib[0][1], ib[0][2], ib[1][2]],
        })
    }
}

/// Unconstrained 10-D Rucker–Wensing log-Cholesky pseudo-inertia coordinates:
/// `θ = [alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3]`
/// (matches MuJoCo 4.0 `model_modifier.py:236-355` ordering verbatim).
///
/// The upper-triangular Cholesky factor of the `4 × 4` pseudo-inertia `J = U Uᵀ` is:
/// ```text
/// U = exp(alpha) * [ exp(d1)   s12      s13     t1 ]
///                  [    0    exp(d2)    s23     t2 ]
///                  [    0       0     exp(d3)   t3 ]
///                  [    0       0        0       1 ]
/// ```
/// Consequently:
/// - `mass = exp(2 * alpha) > 0`,
/// - `com  = [t1, t2, t3]` identically,
/// - `Σ_c  = mass * U₃ U₃ᵀ ≻ 0`, guaranteeing `I_com = tr(Σ_c) I₃ - Σ_c` is SPD and
///   satisfies all three strict triangle inequalities for every finite `θ ∈ ℝ¹⁰`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogCholeskyInertia {
    /// Log-scale parameter (`mass = exp(2 * alpha)`).
    pub alpha: f64,
    /// Log-stretch diagonal parameters `[d1, d2, d3]` of `U₃`.
    pub log_diag: [f64; 3],
    /// Upper-triangular shear parameters `[s12, s23, s13]` of `U₃`.
    pub shear: [f64; 3],
    /// Center-of-mass translation parameters `[t1, t2, t3]` (`= com`).
    pub translation: [f64; 3],
}

/// Physical-space box bound specification converted into unconstrained `θ` box bounds
/// (matching MuJoCo `body_inertia_param` for `InertiaType.Pseudo`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PseudoInertiaBoundsSpec {
    /// Multiplicative bounds `[lo_mult, hi_mult]` on mass (`0 < lo_mult <= hi_mult`).
    pub mass_mult: [f64; 2],
    /// Multiplicative bounds `[lo_mult, hi_mult]` on principal stretch variance `exp(2*d_i)` (`0 < lo_mult <= hi_mult`).
    pub stretch_mult: [f64; 2],
    /// Additive bounds `[lo_off, hi_off]` on shear parameters `[s12, s23, s13]` (`lo_off <= hi_off`).
    pub shear_offset: [f64; 2],
    /// Additive bounds `[lo_off, hi_off]` on COM position `[t1, t2, t3]` `[m]` (`lo_off <= hi_off`).
    pub com_offset: [f64; 2],
}

impl Default for PseudoInertiaBoundsSpec {
    fn default() -> Self {
        Self {
            mass_mult: [0.1, 10.0],
            stretch_mult: [0.1, 10.0],
            shear_offset: [-0.5, 0.5],
            com_offset: [-0.25, 0.25],
        }
    }
}

impl LogCholeskyInertia {
    /// Construct from the canonical 10-element vector
    /// `[alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3]`.
    ///
    /// # Errors
    /// Refuses any non-finite element.
    pub fn from_array(theta: [f64; 10]) -> Result<Self, PseudoInertiaError> {
        check_finite_slice("theta", &theta)?;
        Ok(Self {
            alpha: theta[0],
            log_diag: [theta[1], theta[2], theta[3]],
            shear: [theta[4], theta[5], theta[6]],
            translation: [theta[7], theta[8], theta[9]],
        })
    }

    /// Pack into `[alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3]`.
    #[must_use]
    pub const fn to_array(self) -> [f64; 10] {
        [
            self.alpha,
            self.log_diag[0],
            self.log_diag[1],
            self.log_diag[2],
            self.shear[0],
            self.shear[1],
            self.shear[2],
            self.translation[0],
            self.translation[1],
            self.translation[2],
        ]
    }

    /// Exact inverse map from a physically realizable COM-frame [`RigidBodyInertia`]
    /// to unconstrained `θ ∈ ℝ¹⁰`.
    ///
    /// Factors the normalized COM second-moment matrix `C = Σ_c / m` directly (avoiding
    /// parallel-axis cancellation when `‖com‖` is large).
    ///
    /// # Errors
    /// Refuses non-finite, non-positive mass, asymmetric `inertia_com`, or inertia tensors
    /// violating SPD / strict triangle inequalities.
    pub fn from_rigid_body_inertia(body: RigidBodyInertia) -> Result<Self, PseudoInertiaError> {
        validate_rigid_body_basic(body)?;
        let m = body.mass;
        let inv_m = 1.0 / m;
        let alpha = 0.5 * det::ln(m);

        // Symmetrize within SYMMETRY_TOL and form normalized COM second-moment matrix C = Σ_c / m.
        let i00 = body.inertia_com[0][0];
        let i11 = body.inertia_com[1][1];
        let i22 = body.inertia_com[2][2];
        let i01 = 0.5 * (body.inertia_com[0][1] + body.inertia_com[1][0]);
        let i02 = 0.5 * (body.inertia_com[0][2] + body.inertia_com[2][0]);
        let i12 = 0.5 * (body.inertia_com[1][2] + body.inertia_com[2][1]);
        let half_tr = 0.5 * (i00 + i11 + i22);
        let c = [
            [(half_tr - i00) * inv_m, -i01 * inv_m, -i02 * inv_m],
            [-i01 * inv_m, (half_tr - i11) * inv_m, -i12 * inv_m],
            [-i02 * inv_m, -i12 * inv_m, (half_tr - i22) * inv_m],
        ];

        let (log_diag, shear) = reverse_cholesky_3x3(c)?;
        Ok(Self {
            alpha,
            log_diag,
            shear,
            translation: body.com,
        })
    }

    /// Exact inverse map from a `4 × 4` symmetric positive-definite pseudo-inertia `J`.
    ///
    /// # Errors
    /// Refuses non-finite, asymmetric, or non-SPD `4 × 4` matrices.
    pub fn from_pseudoinertia(j: [[f64; 4]; 4]) -> Result<Self, PseudoInertiaError> {
        for r in 0..4 {
            check_finite_slice("pseudoinertia", &j[r])?;
        }
        let mut scale = 0.0_f64;
        for row in &j {
            for &v in row {
                scale = scale.max(v.abs());
            }
        }
        let tol = SYMMETRY_TOL * scale.max(1.0);
        for r in 0..4 {
            for c in (r + 1)..4 {
                let defect = (j[r][c] - j[c][r]).abs();
                if defect > tol {
                    return Err(PseudoInertiaError::NonSymmetric {
                        field: "pseudoinertia",
                        defect,
                    });
                }
            }
        }
        let m = j[3][3];
        if !m.is_finite() || m <= MIN_CHOLESKY_PIVOT_SQ {
            return Err(PseudoInertiaError::NonPhysicalInertia {
                pivot_index: 3,
                pivot_sq: m,
            });
        }
        let inv_m = 1.0 / m;
        let alpha = 0.5 * det::ln(m);
        let t = [
            0.5 * (j[0][3] + j[3][0]) * inv_m,
            0.5 * (j[1][3] + j[3][1]) * inv_m,
            0.5 * (j[2][3] + j[3][2]) * inv_m,
        ];
        // Schur complement C = (Σ - m * t * t^T) / m = Σ / m - t * t^T.
        let mut c = [[0.0_f64; 3]; 3];
        for r in 0..3 {
            for col in 0..3 {
                let sym = 0.5 * (j[r][col] + j[col][r]);
                c[r][col] = sym * inv_m - t[r] * t[col];
            }
        }
        let (log_diag, shear) = reverse_cholesky_3x3(c)?;
        Ok(Self {
            alpha,
            log_diag,
            shear,
            translation: t,
        })
    }

    /// Exact inverse map from body-origin inertial parameters `π`.
    ///
    /// # Errors
    /// Refuses non-finite or non-physically-realizable inertial parameters.
    pub fn from_inertial_params(pi: InertialParams) -> Result<Self, PseudoInertiaError> {
        let body = pi.to_rigid_body_inertia()?;
        Self::from_rigid_body_inertia(body)
    }

    /// Build the upper-triangular `4 × 4` Cholesky factor `U(θ)` such that `J = U Uᵀ`.
    ///
    /// # Errors
    /// Refuses overflow to non-finite values when `alpha` or `log_diag` is too large.
    pub fn cholesky_factor_u(self) -> Result<[[f64; 4]; 4], PseudoInertiaError> {
        check_finite_slice("theta", &self.to_array())?;
        let ea = det::exp(self.alpha);
        let u = [
            [
                ea * det::exp(self.log_diag[0]),
                ea * self.shear[0],
                ea * self.shear[2],
                ea * self.translation[0],
            ],
            [
                0.0,
                ea * det::exp(self.log_diag[1]),
                ea * self.shear[1],
                ea * self.translation[1],
            ],
            [0.0, 0.0, ea * det::exp(self.log_diag[2]), ea * self.translation[2]],
            [0.0, 0.0, 0.0, ea],
        ];
        for r in 0..4 {
            check_finite_slice("cholesky_u", &u[r])?;
        }
        Ok(u)
    }

    /// Forward map `θ → J = U Uᵀ` (`4 × 4` SPD pseudo-inertia matrix).
    ///
    /// # Errors
    /// Refuses non-finite inputs or exponential overflow.
    pub fn to_pseudoinertia(self) -> Result<[[f64; 4]; 4], PseudoInertiaError> {
        let u = self.cholesky_factor_u()?;
        let mut j = [[0.0_f64; 4]; 4];
        for r in 0..4 {
            for c in r..4 {
                let mut sum = 0.0_f64;
                for k in c..4 {
                    sum += u[r][k] * u[c][k];
                }
                j[r][c] = sum;
                j[c][r] = sum;
            }
        }
        for r in 0..4 {
            check_finite_slice("pseudoinertia", &j[r])?;
        }
        Ok(j)
    }

    /// Forward map `θ → π = [m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`.
    ///
    /// # Errors
    /// Refuses non-finite inputs or exponential overflow.
    pub fn to_inertial_params(self) -> Result<InertialParams, PseudoInertiaError> {
        let j = self.to_pseudoinertia()?;
        Ok(inertial_params_from_j(j))
    }

    /// Forward map `θ → (m, com, I_com)` without parallel-axis cancellation.
    ///
    /// # Errors
    /// Refuses non-finite inputs or exponential overflow.
    pub fn to_rigid_body_inertia(self) -> Result<RigidBodyInertia, PseudoInertiaError> {
        check_finite_slice("theta", &self.to_array())?;
        let ea = det::exp(self.alpha);
        let mass = ea * ea;
        let u00 = det::exp(self.log_diag[0]);
        let u11 = det::exp(self.log_diag[1]);
        let u22 = det::exp(self.log_diag[2]);
        let s12 = self.shear[0];
        let s23 = self.shear[1];
        let s13 = self.shear[2];

        // Σ_c = mass * (U_3 U_3^T)
        let sc00 = mass * (u00 * u00 + s12 * s12 + s13 * s13);
        let sc01 = mass * (s12 * u11 + s13 * s23);
        let sc02 = mass * (s13 * u22);
        let sc11 = mass * (u11 * u11 + s23 * s23);
        let sc12 = mass * (s23 * u22);
        let sc22 = mass * (u22 * u22);
        let tr = sc00 + sc11 + sc22;

        let inertia_com = [
            [tr - sc00, -sc01, -sc02],
            [-sc01, tr - sc11, -sc12],
            [-sc02, -sc12, tr - sc22],
        ];
        if !mass.is_finite() || mass <= 0.0 {
            return Err(PseudoInertiaError::NonPositiveMass { mass });
        }
        for r in 0..3 {
            check_finite_slice("inertia_com", &inertia_com[r])?;
        }
        Ok(RigidBodyInertia {
            mass,
            com: self.translation,
            inertia_com,
        })
    }

    /// Exact analytical `10 × 10` Jacobian `∂π / ∂θ` (row-major `[row_pi][col_theta]`),
    /// where `π = [m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` and
    /// `θ = [alpha, d1, d2, d3, s12, s23, s13, t1, t2, t3]`.
    ///
    /// # Errors
    /// Refuses non-finite inputs or exponential overflow.
    pub fn jacobian_pi_wrt_theta(self) -> Result<[[f64; 10]; 10], PseudoInertiaError> {
        let u = self.cholesky_factor_u()?;
        let ea = u[3][3];
        let j = self.to_pseudoinertia()?;
        let pi = inertial_params_from_j(j).to_array();

        let mut jac = [[0.0_f64; 10]; 10];
        // Column 0 (alpha): U scales linearly with exp(alpha), so J = U U^T scales by exp(2*alpha).
        for row in 0..10 {
            jac[row][0] = 2.0 * pi[row];
        }

        // Columns 1..10: each parameter perturbs exactly one entry U[p, q] by scale `du`.
        let entries: [(usize, usize, usize, f64); 9] = [
            (1, 0, 0, u[0][0]), // d1  -> U[0,0]
            (2, 1, 1, u[1][1]), // d2  -> U[1,1]
            (3, 2, 2, u[2][2]), // d3  -> U[2,2]
            (4, 0, 1, ea),      // s12 -> U[0,1]
            (5, 1, 2, ea),      // s23 -> U[1,2]
            (6, 0, 2, ea),      // s13 -> U[0,2]
            (7, 0, 3, ea),      // t1  -> U[0,3]
            (8, 1, 3, ea),      // t2  -> U[1,3]
            (9, 2, 3, ea),      // t3  -> U[2,3]
        ];

        for (col, p, q, du) in entries {
            // dJ = (du * E_{p,q}) U^T + U (du * E_{q,p})
            // Nonzero only in row p and column p:
            //   dJ[p, r] += du * U[r, q]
            //   dJ[r, p] += du * U[r, q]
            let mut dj = [[0.0_f64; 4]; 4];
            for r in 0..4 {
                let contrib = du * u[r][q];
                dj[p][r] += contrib;
                dj[r][p] += contrib;
            }
            let dpi = inertial_params_from_j(dj).to_array();
            for row in 0..10 {
                jac[row][col] = dpi[row];
            }
        }

        for row in 0..10 {
            check_finite_slice("jacobian_pi_wrt_theta", &jac[row])?;
        }
        Ok(jac)
    }

    /// Reverse-mode pullback `grad_theta = (∂π / ∂θ)ᵀ grad_pi` for gradient/Gauss–Newton
    /// optimization directly in unconstrained `θ` space.
    ///
    /// # Errors
    /// Refuses non-finite `self` or `grad_pi`, or exponential overflow.
    pub fn pullback_pi_gradient(self, grad_pi: [f64; 10]) -> Result<[f64; 10], PseudoInertiaError> {
        check_finite_slice("grad_pi", &grad_pi)?;
        let jac = self.jacobian_pi_wrt_theta()?;
        let mut grad_theta = [0.0_f64; 10];
        for col in 0..10 {
            let mut sum = 0.0_f64;
            for row in 0..10 {
                sum += jac[row][col] * grad_pi[row];
            }
            grad_theta[col] = sum;
        }
        check_finite_slice("grad_theta", &grad_theta)?;
        Ok(grad_theta)
    }

    /// Convert physical-space relative/additive bounds around `self` into lower/upper
    /// box bounds `(lower, upper)` on `θ` (matching MuJoCo `body_inertia_param`).
    ///
    /// # Errors
    /// Refuses non-positive multipliers, inverted intervals, or non-finite inputs.
    pub fn theta_box_bounds(
        self,
        spec: PseudoInertiaBoundsSpec,
    ) -> Result<([f64; 10], [f64; 10]), PseudoInertiaError> {
        check_finite_slice("theta", &self.to_array())?;
        validate_pos_bounds("mass_mult", spec.mass_mult)?;
        validate_pos_bounds("stretch_mult", spec.stretch_mult)?;
        validate_ordered_bounds("shear_offset", spec.shear_offset)?;
        validate_ordered_bounds("com_offset", spec.com_offset)?;

        let half_ln_mass = [0.5 * det::ln(spec.mass_mult[0]), 0.5 * det::ln(spec.mass_mult[1])];
        let half_ln_stretch = [
            0.5 * det::ln(spec.stretch_mult[0]),
            0.5 * det::ln(spec.stretch_mult[1]),
        ];

        let lo = [
            self.alpha + half_ln_mass[0],
            self.log_diag[0] + half_ln_stretch[0],
            self.log_diag[1] + half_ln_stretch[0],
            self.log_diag[2] + half_ln_stretch[0],
            self.shear[0] + spec.shear_offset[0],
            self.shear[1] + spec.shear_offset[0],
            self.shear[2] + spec.shear_offset[0],
            self.translation[0] + spec.com_offset[0],
            self.translation[1] + spec.com_offset[0],
            self.translation[2] + spec.com_offset[0],
        ];
        let hi = [
            self.alpha + half_ln_mass[1],
            self.log_diag[0] + half_ln_stretch[1],
            self.log_diag[1] + half_ln_stretch[1],
            self.log_diag[2] + half_ln_stretch[1],
            self.shear[0] + spec.shear_offset[1],
            self.shear[1] + spec.shear_offset[1],
            self.shear[2] + spec.shear_offset[1],
            self.translation[0] + spec.com_offset[1],
            self.translation[1] + spec.com_offset[1],
            self.translation[2] + spec.com_offset[1],
        ];
        Ok((lo, hi))
    }

    /// Smooth manifold interpolation `(1 - s) * self + s * other` in log-Cholesky space:
    /// every point for any finite `s` (even extrapolation!) remains strictly physically
    /// realizable.
    ///
    /// # Errors
    /// Refuses non-finite `self`, `other`, or `s`.
    pub fn lerp(self, other: Self, s: f64) -> Result<Self, PseudoInertiaError> {
        if !s.is_finite() {
            return Err(PseudoInertiaError::NonFinite {
                field: "lerp.s",
                index: 0,
            });
        }
        let a = self.to_array();
        let b = other.to_array();
        check_finite_slice("lerp.a", &a)?;
        check_finite_slice("lerp.b", &b)?;
        let om = 1.0 - s;
        let mut out = [0.0_f64; 10];
        for i in 0..10 {
            out[i] = om * a[i] + s * b[i];
        }
        Self::from_array(out)
    }
}

/// Linear map from any symmetric `4 × 4` matrix `J = [Σ, h; hᵀ, m]` to
/// `π = [m, hx, hy, hz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` (`I_bar = tr(Σ) I₃ - Σ`).
#[inline]
fn inertial_params_from_j(j: [[f64; 4]; 4]) -> InertialParams {
    let tr_sigma = j[0][0] + j[1][1] + j[2][2];
    InertialParams {
        mass: j[3][3],
        first_moment: [j[0][3], j[1][3], j[2][3]],
        inertia_origin_sym6: [
            tr_sigma - j[0][0],
            tr_sigma - j[1][1],
            tr_sigma - j[2][2],
            -j[0][1],
            -j[0][2],
            -j[1][2],
        ],
    }
}

/// Reverse upper-triangular Cholesky `C = U₃ U₃ᵀ` for a `3 × 3` symmetric SPD matrix `C`,
/// returning `(log_diag = [ln(u00), ln(u11), ln(u22)], shear = [u01, u12, u02])`.
fn reverse_cholesky_3x3(c: [[f64; 3]; 3]) -> Result<([f64; 3], [f64; 3]), PseudoInertiaError> {
    let p2 = c[2][2];
    if !p2.is_finite() || p2 <= MIN_CHOLESKY_PIVOT_SQ {
        return Err(PseudoInertiaError::NonPhysicalInertia {
            pivot_index: 2,
            pivot_sq: p2,
        });
    }
    let u22 = det::sqrt(p2);
    let u12 = c[1][2] / u22;
    let u02 = c[0][2] / u22;

    let p1 = c[1][1] - u12 * u12;
    if !p1.is_finite() || p1 <= MIN_CHOLESKY_PIVOT_SQ {
        return Err(PseudoInertiaError::NonPhysicalInertia {
            pivot_index: 1,
            pivot_sq: p1,
        });
    }
    let u11 = det::sqrt(p1);
    let u01 = (c[0][1] - u02 * u12) / u11;

    let p0 = c[0][0] - u02 * u02 - u01 * u01;
    if !p0.is_finite() || p0 <= MIN_CHOLESKY_PIVOT_SQ {
        return Err(PseudoInertiaError::NonPhysicalInertia {
            pivot_index: 0,
            pivot_sq: p0,
        });
    }
    let u00 = det::sqrt(p0);

    Ok(([det::ln(u00), det::ln(u11), det::ln(u22)], [u01, u12, u02]))
}

fn validate_rigid_body_basic(body: RigidBodyInertia) -> Result<(), PseudoInertiaError> {
    if !body.mass.is_finite() || body.mass <= 0.0 {
        return Err(PseudoInertiaError::NonPositiveMass { mass: body.mass });
    }
    check_finite_slice("com", &body.com)?;
    let mut scale = 0.0_f64;
    for r in 0..3 {
        check_finite_slice("inertia_com", &body.inertia_com[r])?;
        for &v in &body.inertia_com[r] {
            scale = scale.max(v.abs());
        }
    }
    let tol = SYMMETRY_TOL * scale.max(1.0);
    for r in 0..3 {
        for c in (r + 1)..3 {
            let defect = (body.inertia_com[r][c] - body.inertia_com[c][r]).abs();
            if defect > tol {
                return Err(PseudoInertiaError::NonSymmetric {
                    field: "inertia_com",
                    defect,
                });
            }
        }
    }
    Ok(())
}

fn check_finite_slice(field: &'static str, slice: &[f64]) -> Result<(), PseudoInertiaError> {
    for (index, &v) in slice.iter().enumerate() {
        if !v.is_finite() {
            return Err(PseudoInertiaError::NonFinite { field, index });
        }
    }
    Ok(())
}

fn validate_pos_bounds(field: &'static str, bounds: [f64; 2]) -> Result<(), PseudoInertiaError> {
    if !bounds[0].is_finite()
        || !bounds[1].is_finite()
        || bounds[0] <= 0.0
        || bounds[0] > bounds[1]
    {
        return Err(PseudoInertiaError::InvalidBounds {
            field,
            lower: bounds[0],
            upper: bounds[1],
        });
    }
    Ok(())
}

fn validate_ordered_bounds(field: &'static str, bounds: [f64; 2]) -> Result<(), PseudoInertiaError> {
    if !bounds[0].is_finite() || !bounds[1].is_finite() || bounds[0] > bounds[1] {
        return Err(PseudoInertiaError::InvalidBounds {
            field,
            lower: bounds[0],
            upper: bounds[1],
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64, label: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{label}: got {a:.16e}, expected {b:.16e} (err {:.3e} > {tol:.3e})",
            (a - b).abs()
        );
    }

    #[test]
    fn round_trip_bijection_and_parallel_axis_theorem_for_solid_box_and_random_thetas() {
        // Exact analytical solid cuboid: m = 3.5 kg, dims (0.4, 0.2, 0.6), offset COM.
        let m = 3.5;
        let (lx, ly, lz) = (0.4, 0.2, 0.6);
        let box_body = RigidBodyInertia {
            mass: m,
            com: [0.15, -0.22, 0.37],
            inertia_com: [
                [m * (ly * ly + lz * lz) / 12.0, 0.0, 0.0],
                [0.0, m * (lx * lx + lz * lz) / 12.0, 0.0],
                [0.0, 0.0, m * (lx * lx + ly * ly) / 12.0],
            ],
        };
        let theta = LogCholeskyInertia::from_rigid_body_inertia(box_body).unwrap();
        let recovered = theta.to_rigid_body_inertia().unwrap();
        close(recovered.mass, box_body.mass, 1.0e-14, "box mass");
        for i in 0..3 {
            close(recovered.com[i], box_body.com[i], 1.0e-14, "box com");
            for j in 0..3 {
                close(
                    recovered.inertia_com[i][j],
                    box_body.inertia_com[i][j],
                    1.0e-14,
                    "box I_com",
                );
            }
        }

        // Cross-check J = U U^T <-> InertialParams <-> LogCholeskyInertia round-trip on
        // 32 diverse unconstrained θ vectors (including negative shear, large COM offset, anisotropic stretch).
        let mut seed = 0x517c_c1b7_2722_0a95_u64;
        let mut next_f64 = || -> f64 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = (seed >> 11) as f64 / ((1_u64 << 53) as f64);
            2.0 * bits - 1.0
        };

        for case in 0..32 {
            let raw = [
                1.5 * next_f64(),
                1.2 * next_f64(),
                1.2 * next_f64(),
                1.2 * next_f64(),
                1.5 * next_f64(),
                1.5 * next_f64(),
                1.5 * next_f64(),
                3.0 * next_f64(),
                3.0 * next_f64(),
                3.0 * next_f64(),
            ];
            let th = LogCholeskyInertia::from_array(raw).unwrap();
            let body = th.to_rigid_body_inertia().unwrap();
            let pi = th.to_inertial_params().unwrap();
            let pi_from_body = body.to_inertial_params().unwrap();
            let j = th.to_pseudoinertia().unwrap();
            let j_from_pi = pi.to_pseudoinertia().unwrap();

            for i in 0..10 {
                let scale = pi.to_array()[i].abs().max(1.0);
                close(
                    pi.to_array()[i],
                    pi_from_body.to_array()[i],
                    1.0e-12 * scale,
                    "pi consistency",
                );
            }
            for r in 0..4 {
                for c in 0..4 {
                    let scale = j[r][c].abs().max(1.0);
                    close(j[r][c], j_from_pi[r][c], 1.0e-12 * scale, "J consistency");
                }
            }

            // Round-trip from RigidBodyInertia and from 4x4 J recover θ to machine precision.
            let th_from_body = LogCholeskyInertia::from_rigid_body_inertia(body).unwrap();
            let th_from_j = LogCholeskyInertia::from_pseudoinertia(j).unwrap();
            let th_from_pi = LogCholeskyInertia::from_inertial_params(pi).unwrap();
            for i in 0..10 {
                close(
                    th_from_body.to_array()[i],
                    raw[i],
                    1.0e-11,
                    &format!("case {case} theta from body[{i}]"),
                );
                close(
                    th_from_j.to_array()[i],
                    raw[i],
                    1.0e-9,
                    &format!("case {case} theta from J[{i}]"),
                );
                close(
                    th_from_pi.to_array()[i],
                    raw[i],
                    1.0e-9,
                    &format!("case {case} theta from pi[{i}]"),
                );
            }

            // Check strict physical triangle inequality via principal minors of Σ_c = 0.5*tr(I)*I - I.
            let tr = body.inertia_com[0][0] + body.inertia_com[1][1] + body.inertia_com[2][2];
            assert!(body.mass > 0.0);
            assert!(0.5 * tr - body.inertia_com[0][0] > 0.0);
            assert!(0.5 * tr - body.inertia_com[1][1] > 0.0);
            assert!(0.5 * tr - body.inertia_com[2][2] > 0.0);
        }
    }

    #[test]
    fn analytical_jacobian_and_pullback_match_central_fd_plus_bounds_and_refusals() {
        let th = LogCholeskyInertia::from_array([
            0.35, -0.4, 0.2, -0.15, 0.28, -0.33, 0.19, 0.5, -0.3, 0.7,
        ])
        .unwrap();
        let jac = th.jacobian_pi_wrt_theta().unwrap();
        let eps = 1.0e-6;
        let base = th.to_array();
        for col in 0..10 {
            let mut tp = base;
            let mut tm = base;
            tp[col] += eps;
            tm[col] -= eps;
            let pip = LogCholeskyInertia::from_array(tp)
                .unwrap()
                .to_inertial_params()
                .unwrap()
                .to_array();
            let pim = LogCholeskyInertia::from_array(tm)
                .unwrap()
                .to_inertial_params()
                .unwrap()
                .to_array();
            for row in 0..10 {
                let fd = (pip[row] - pim[row]) / (2.0 * eps);
                let scale = jac[row][col].abs().max(1.0);
                close(
                    jac[row][col],
                    fd,
                    1.0e-7 * scale,
                    &format!("J[{row},{col}] vs central FD"),
                );
            }
        }

        // Pullback directional derivative oracle: grad_theta · dtheta == grad_pi · (J dtheta).
        let grad_pi = [1.2, -0.5, 0.8, -1.1, 2.0, -0.7, 1.5, 0.4, -0.9, 0.6];
        let grad_th = th.pullback_pi_gradient(grad_pi).unwrap();
        let dir = [0.1, -0.2, 0.15, 0.05, -0.12, 0.08, -0.07, 0.25, -0.18, 0.11];
        let lhs: f64 = (0..10).map(|k| grad_th[k] * dir[k]).sum();
        let mut tp = base;
        let mut tm = base;
        for k in 0..10 {
            tp[k] += eps * dir[k];
            tm[k] -= eps * dir[k];
        }
        let pip = LogCholeskyInertia::from_array(tp)
            .unwrap()
            .to_inertial_params()
            .unwrap()
            .to_array();
        let pim = LogCholeskyInertia::from_array(tm)
            .unwrap()
            .to_inertial_params()
            .unwrap()
            .to_array();
        let rhs: f64 = (0..10)
            .map(|r| grad_pi[r] * (pip[r] - pim[r]) / (2.0 * eps))
            .sum();
        close(lhs, rhs, 1.0e-7, "pullback directional derivative");

        // Box bounds map physical mass/stretch multipliers accurately.
        let spec = PseudoInertiaBoundsSpec {
            mass_mult: [0.25, 4.0],
            stretch_mult: [0.5, 2.0],
            shear_offset: [-0.2, 0.3],
            com_offset: [-0.1, 0.1],
        };
        let (lo, hi) = th.theta_box_bounds(spec).unwrap();
        let m0 = th.to_rigid_body_inertia().unwrap().mass;
        let m_lo = LogCholeskyInertia::from_array(lo)
            .unwrap()
            .to_rigid_body_inertia()
            .unwrap()
            .mass;
        let m_hi = LogCholeskyInertia::from_array(hi)
            .unwrap()
            .to_rigid_body_inertia()
            .unwrap()
            .mass;
        close(m_lo, 0.25 * m0, 1.0e-13, "lower mass bound");
        close(m_hi, 4.0 * m0, 1.0e-13, "upper mass bound");

        // Extrapolated lerp remains strictly physically realizable.
        let th2 = LogCholeskyInertia::from_array([
            -0.2, 0.1, -0.3, 0.4, -0.1, 0.2, -0.25, -0.4, 0.6, -0.1,
        ])
        .unwrap();
        let extrap = th.lerp(th2, 1.75).unwrap();
        extrap.to_rigid_body_inertia().unwrap().validate().unwrap();

        // Physical refusals: triangle-inequality violation I_1 + I_2 < I_3 (e.g. diag(1, 1, 3)).
        let bad_triangle = RigidBodyInertia {
            mass: 2.0,
            com: [0.0, 0.0, 0.0],
            inertia_com: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]],
        };
        assert!(matches!(
            LogCholeskyInertia::from_rigid_body_inertia(bad_triangle),
            Err(PseudoInertiaError::NonPhysicalInertia { .. })
        ));
        assert!(matches!(
            LogCholeskyInertia::from_rigid_body_inertia(RigidBodyInertia {
                mass: 0.0,
                com: [0.0; 3],
                inertia_com: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            }),
            Err(PseudoInertiaError::NonPositiveMass { .. })
        ));
        assert!(matches!(
            LogCholeskyInertia::from_rigid_body_inertia(RigidBodyInertia {
                mass: 1.0,
                com: [0.0; 3],
                inertia_com: [[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            }),
            Err(PseudoInertiaError::NonSymmetric { .. })
        ));
    }
}
