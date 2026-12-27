//! Two-Riccati $H_\infty$ robust control synthesis (Doyle-Glover-Khargonekar-Francis
//! 1989 / Glover-Doyle 1988), mixed-sensitivity loop shaping, independent
//! frequency-domain $H_\infty$ norm verification, classical gain/phase margins,
//! and Tustin sampled-data discretization.
//!
//! # Guarantees & Honesty
//!
//! - Every synthesized controller certifies **both** Riccati residuals (`X_inf`,
//!   `Y_inf`), the coupling spectral radius `rho(X_inf Y_inf) < gamma^2`, strict
//!   closed-loop Hurwitz stability `max Re(lambda(A_cl)) < 0`, AND an independent
//!   frequency-domain evaluation of `sup_omega sigma_max(T_zw(j omega)) < gamma`.
//! - Classical gain margin (dB) and phase margin (deg) are computed separately
//!   from the open-loop frequency response `L(j omega) = P(j omega) K(j omega)`.
//! - A plain-language model-error summary translates `1 / gamma` via the Small
//!   Gain Theorem into the largest unmodeled multiplicative/unstructured plant
//!   error guaranteed to preserve closed-loop stability.

#![forbid(unsafe_code)]

use std::f64::consts::PI;

use fs_math::det;

use crate::ControlError;
use crate::linearize::{
    DenseMat, LinearModel, invert, max_real_eigenvalue, solve_care_indefinite, solve_lu,
    spectral_radius, sym_eigenvalues,
};

/// Continuous-time generalized plant for $H_\infty$ synthesis:
///
/// ```text
///   x_dot = A x + B1 w + B2 u
///   z     = C1 x        + D12 u
///   y     = C2 x + D21 w
/// ```
///
/// (`D11 = 0`, `D22 = 0`, full column rank `D12`, full row rank `D21`).
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralizedPlant {
    /// State matrix (`n x n`).
    pub a: DenseMat,
    /// Exogenous disturbance input matrix (`n x m1`).
    pub b1: DenseMat,
    /// Control input matrix (`n x m2`).
    pub b2: DenseMat,
    /// Regulated performance output state matrix (`p1 x n`).
    pub c1: DenseMat,
    /// Measured output state matrix (`p2 x n`).
    pub c2: DenseMat,
    /// Regulated output control feedthrough (`p1 x m2`, full column rank).
    pub d12: DenseMat,
    /// Measured output disturbance feedthrough (`p2 x m1`, full row rank).
    pub d21: DenseMat,
}

/// First-order mixed-sensitivity loop-shaping weights for a strictly proper
/// continuous-time physical plant `P(s) = (A_p, B_p, C_p, 0)`.
///
/// Shapes:
/// - Tracking / disturbance sensitivity weight `W1(s) = omega_b / (s + omega_b * a_s)`
///   (DC gain `1 / a_s`, crossover bandwidth `omega_b` rad/s, strictly proper so `D11 = 0`).
/// - Control effort penalty `W2 = control_weight * I` (caps control authority `||W2 K S||_inf < gamma`).
/// - Multiplicative plant uncertainty weight `W3(s) = (tau s + r0) / ((tau / r_inf) s + 1)`
///   (`r0` low-frequency relative plant error, `r_inf` high-frequency error, crossover `1/tau`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixedSensitivityWeights {
    /// Target closed-loop tracking bandwidth [rad/s].
    pub bandwidth_rad_s: f64,
    /// Low-frequency sensitivity floor `A_S in (0, 1)` (e.g., `0.02` for 2% DC tracking).
    pub steady_state_error_floor: f64,
    /// Constant control-effort weight `w_u > 0`.
    pub control_weight: f64,
    /// Low-frequency relative multiplicative plant uncertainty `r0 >= 0` (e.g., `0.15`).
    pub low_freq_uncertainty: f64,
    /// High-frequency relative multiplicative plant uncertainty `r_inf > r0` (e.g., `2.0`).
    pub high_freq_uncertainty: f64,
    /// Frequency where multiplicative uncertainty weight reaches ~1 [rad/s].
    pub uncertainty_crossover_rad_s: f64,
    /// Measurement-noise weight `w_n > 0` on the sensor channel.
    pub sensor_noise_weight: f64,
}

impl MixedSensitivityWeights {
    /// Build the continuous-time mixed-sensitivity [`GeneralizedPlant`] for a square
    /// physical plant `plant` (`p == m`, strictly proper `D == 0`).
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] if the plant is discrete, non-square, has non-zero `D`,
    /// or any weight parameter is out of its positive physical domain.
    pub fn build_generalized_plant(
        &self,
        plant: &LinearModel,
    ) -> Result<GeneralizedPlant, ControlError> {
        if plant.dt_s.is_some() {
            return Err(ControlError::InvalidParameter {
                what: "MixedSensitivityWeights requires a continuous-time plant",
            });
        }
        let np = plant.state_dim();
        let m = plant.input_dim();
        let p = plant.output_dim();
        if np == 0 || m == 0 || p != m {
            return Err(ControlError::InvalidParameter {
                what: "MixedSensitivityWeights requires a square non-empty plant (p == m)",
            });
        }
        if plant.d.inf_norm() > 1e-12 {
            return Err(ControlError::InvalidParameter {
                what: "MixedSensitivityWeights requires a strictly proper plant (D = 0)",
            });
        }
        if !(self.bandwidth_rad_s.is_finite()
            && self.bandwidth_rad_s > 0.0
            && self.steady_state_error_floor.is_finite()
            && self.steady_state_error_floor > 0.0
            && self.steady_state_error_floor < 1.0
            && self.control_weight.is_finite()
            && self.control_weight > 0.0
            && self.low_freq_uncertainty.is_finite()
            && self.low_freq_uncertainty >= 0.0
            && self.high_freq_uncertainty.is_finite()
            && self.high_freq_uncertainty > self.low_freq_uncertainty
            && self.uncertainty_crossover_rad_s.is_finite()
            && self.uncertainty_crossover_rad_s > 0.0
            && self.sensor_noise_weight.is_finite()
            && self.sensor_noise_weight > 0.0)
        {
            return Err(ControlError::InvalidParameter {
                what: "invalid MixedSensitivityWeights parameters",
            });
        }

        // Augmented state: x = [x_p (np); x_1 (p); x_3 (p)]
        //   x_p_dot = A_p x_p + B_p u
        //   x_1_dot = -(w_b * a_s) x_1 + (r - C_p x_p)
        //   x_3_dot = -p_3 x_3 + C_p x_p,  where tau = 1 / w_u_cross, p_3 = r_inf / tau
        // Regulated output z = [z_1 (p); z_2 (m); z_3 (p)]:
        //   z_1 = w_b x_1
        //   z_2 = control_weight * u
        //   z_3 = (r0 - r_inf) * p_3 * x_3 + r_inf * C_p x_p
        // Exogenous input w = [r (p); n (p)]
        // Measured error output y = r - C_p x_p + w_n * n
        let n = np + 2 * p;
        let m1 = 2 * p;
        let m2 = m;
        let p1 = 2 * p + m;
        let p2 = p;

        let p1_pole = self.bandwidth_rad_s * self.steady_state_error_floor;
        let tau = 1.0 / self.uncertainty_crossover_rad_s;
        let p3_pole = self.high_freq_uncertainty / tau;
        let c3_gain = (self.low_freq_uncertainty - self.high_freq_uncertainty) * p3_pole;

        let mut a = DenseMat::zeros(n, n);
        a.set_submatrix(0, 0, &plant.a);
        // x_1_dot = -C_p x_p - p1_pole x_1
        a.set_submatrix(np, 0, &plant.c.scale(-1.0));
        for i in 0..p {
            a.set(np + i, np + i, -p1_pole);
        }
        // x_3_dot = C_p x_p - p3_pole x_3
        a.set_submatrix(np + p, 0, &plant.c);
        for i in 0..p {
            a.set(np + p + i, np + p + i, -p3_pole);
        }

        let mut b1 = DenseMat::zeros(n, m1);
        for i in 0..p {
            b1.set(np + i, i, 1.0); // r feeds x_1_dot
        }

        let mut b2 = DenseMat::zeros(n, m2);
        b2.set_submatrix(0, 0, &plant.b);

        let mut c1 = DenseMat::zeros(p1, n);
        for i in 0..p {
            c1.set(i, np + i, self.bandwidth_rad_s);
        }
        // z_3 = r_inf * C_p x_p + c3_gain * x_3
        c1.set_submatrix(p + m, 0, &plant.c.scale(self.high_freq_uncertainty));
        for i in 0..p {
            c1.set(p + m + i, np + p + i, c3_gain);
        }

        let mut d12 = DenseMat::zeros(p1, m2);
        for i in 0..m {
            d12.set(p + i, i, self.control_weight);
        }

        let mut c2 = DenseMat::zeros(p2, n);
        c2.set_submatrix(0, 0, &plant.c.scale(-1.0));

        let mut d21 = DenseMat::zeros(p2, m1);
        for i in 0..p {
            d21.set(i, i, 1.0);
            d21.set(i, p + i, self.sensor_noise_weight);
        }

        Ok(GeneralizedPlant {
            a,
            b1,
            b2,
            c1,
            c2,
            d12,
            d21,
        })
    }
}

/// Configuration for two-Riccati $H_\infty$ gamma-iteration synthesis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HinfConfig {
    /// Initial lower bound on `gamma` (> 0).
    pub gamma_min: f64,
    /// Maximum `gamma` bracket before refusing as infeasible.
    pub gamma_max: f64,
    /// Relative bisection tolerance on `gamma` (e.g., `1e-2`).
    pub gamma_rtol: f64,
    /// Safety factor (> 1.0) applied above the smallest feasible bisected `gamma`
    /// so the returned central controller stays away from the Riccati singularity.
    pub suboptimal_backoff: f64,
    /// Maximum bisection steps.
    pub max_bisection_steps: usize,
    /// Number of log-spaced frequency points for independent $H_\infty$ norm verification.
    pub freq_grid_points: usize,
}

impl Default for HinfConfig {
    fn default() -> Self {
        Self {
            gamma_min: 0.05,
            gamma_max: 100.0,
            gamma_rtol: 1e-2,
            suboptimal_backoff: 1.05,
            max_bisection_steps: 32,
            freq_grid_points: 200,
        }
    }
}

/// Classical single-loop frequency-domain stability margins computed independently
/// from the open-loop transfer function `L(j omega) = P(j omega) K(j omega)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopMargins {
    /// Gain margin [dB] (`f64::INFINITY` if phase never crosses `-180 deg`).
    pub gain_margin_db: f64,
    /// Phase crossover frequency `omega_pc` [rad/s], if one exists.
    pub phase_crossover_rad_s: Option<f64>,
    /// Phase margin [deg] (`f64::INFINITY` if loop gain never reaches `0 dB`).
    pub phase_margin_deg: f64,
    /// Gain crossover frequency `omega_gc` [rad/s], if one exists.
    pub gain_crossover_rad_s: Option<f64>,
}

/// Continuous-time central $H_\infty$ controller `K(s) = (A_K, B_K, C_K, D_K)`
/// (operating on measured error `y = r - y_p` to produce control `u`).
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousController {
    /// Controller state matrix (`n x n`).
    pub a: DenseMat,
    /// Controller input matrix (`n x p2`).
    pub b: DenseMat,
    /// Controller output matrix (`m2 x n`).
    pub c: DenseMat,
    /// Controller feedthrough matrix (`m2 x p2`).
    pub d: DenseMat,
}

impl ContinuousController {
    /// Discretize the continuous-time controller via bilinear (Tustin) transform
    /// for sampled-data execution against a nonlinear assembly.
    ///
    /// # Errors
    /// Propagates [`LinearModel::discretize_tustin`] errors.
    pub fn to_discrete_tustin(&self, dt_s: f64) -> Result<DiscreteController, ControlError> {
        let model = LinearModel {
            a: self.a.clone(),
            b: self.b.clone(),
            c: self.c.clone(),
            d: self.d.clone(),
            x_eq: vec![0.0; self.a.rows()],
            u_eq: vec![0.0; self.b.cols()],
            y_eq: vec![0.0; self.c.rows()],
            dt_s: None,
            equilibrium_residual: 0.0,
        };
        let disc = model.discretize_tustin(dt_s)?;
        Ok(DiscreteController {
            a: disc.a,
            b: disc.b,
            c: disc.c,
            d: disc.d,
            dt_s,
            state: vec![0.0; self.a.rows()],
        })
    }
}

/// Sampled-data discrete linear dynamic controller `x_{k+1} = A x_k + B e_k`,
/// `u_k = C x_k + D e_k`.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscreteController {
    /// Discrete state matrix.
    pub a: DenseMat,
    /// Discrete input matrix.
    pub b: DenseMat,
    /// Discrete output matrix.
    pub c: DenseMat,
    /// Discrete feedthrough matrix.
    pub d: DenseMat,
    /// Sample period [s].
    pub dt_s: f64,
    /// Internal controller state `x_k`.
    pub state: Vec<f64>,
}

impl DiscreteController {
    /// Reset internal controller state to zero.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
    }

    /// Evaluate `u_k = C x_k + D e_k` and advance `x_{k+1} = A x_k + B e_k`.
    ///
    /// # Errors
    /// [`ControlError::InvalidSample`] on input mismatch or non-finite values.
    pub fn step(&mut self, error_input: &[f64]) -> Result<Vec<f64>, ControlError> {
        if error_input.len() != self.b.cols() || !error_input.iter().all(|v| v.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "DiscreteController step input length or finiteness invalid",
            });
        }
        let cx = self.c.mul_vec(&self.state)?;
        let de = self.d.mul_vec(error_input)?;
        let u: Vec<f64> = cx.iter().zip(&de).map(|(a, b)| a + b).collect();

        let ax = self.a.mul_vec(&self.state)?;
        let be = self.b.mul_vec(error_input)?;
        let next_state: Vec<f64> = ax.iter().zip(&be).map(|(a, b)| a + b).collect();
        if !u.iter().chain(&next_state).all(|v| v.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "DiscreteController step produced non-finite output or state",
            });
        }
        self.state = next_state;
        Ok(u)
    }
}

/// Complete $H_\infty$ synthesis result with Riccati certificates, independent
/// frequency-domain norm check, and Small-Gain model-error translation.
#[derive(Clone, Debug, PartialEq)]
pub struct HinfSynthesisReport {
    /// Synthesized central continuous-time controller `K(s)`.
    pub controller: ContinuousController,
    /// Certified $H_\infty$ upper bound `gamma` (`||T_zw||_inf < gamma`).
    pub gamma_bound: f64,
    /// Independently measured peak singular value `sup_omega sigma_max(T_zw(j omega))`.
    pub achieved_hinf_norm: f64,
    /// Frequency [rad/s] where the peak singular value occurred.
    pub peak_frequency_rad_s: f64,
    /// Largest real part of closed-loop eigenvalues of `F_l(G, K)` (strictly `< 0`).
    pub max_closed_loop_real_eig: f64,
    /// Residual of the `X_inf` state-feedback Riccati equation.
    pub x_riccati_residual: f64,
    /// Residual of the `Y_inf` output-injection Riccati equation.
    pub y_riccati_residual: f64,
    /// Coupling ratio `rho(X_inf Y_inf) / gamma^2` (strictly `< 1`).
    pub coupling_ratio: f64,
    /// Unstructured Small-Gain robustness bound `1 / gamma`.
    pub guaranteed_model_error_bound: f64,
    /// Plain-language explanation of the guaranteed model-error margin.
    pub model_error_summary: String,
    /// Gamma-iteration evaluations performed.
    pub gamma_evaluations: usize,
}

struct GammaTrial {
    controller: ContinuousController,
    x_res: f64,
    y_res: f64,
    coupling_ratio: f64,
    max_cl_re: f64,
    a_cl: DenseMat,
    b_cl: DenseMat,
    c_cl: DenseMat,
}

fn try_dgkf_at_gamma(gp: &GeneralizedPlant, gamma: f64) -> Result<GammaTrial, ControlError> {
    let n = gp.a.rows();
    let m1 = gp.b1.cols();
    let m2 = gp.b2.cols();
    let p1 = gp.c1.rows();
    let p2 = gp.c2.rows();

    if gp.a.cols() != n
        || gp.b1.rows() != n
        || gp.b2.rows() != n
        || gp.c1.cols() != n
        || gp.c2.cols() != n
        || gp.d12.rows() != p1
        || gp.d12.cols() != m2
        || gp.d21.rows() != p2
        || gp.d21.cols() != m1
    {
        return Err(ControlError::InvalidParameter {
            what: "GeneralizedPlant matrix dimensions are inconsistent",
        });
    }

    let g2_inv = 1.0 / (gamma * gamma);
    let r_u = gp.d12.transpose().mul(&gp.d12)?.symmetrize();
    let r_u_inv = invert(&r_u)?;
    let r_y = gp.d21.mul(&gp.d21.transpose())?.symmetrize();
    let r_y_inv = invert(&r_y)?;

    // 1. State-feedback Riccati X_inf:
    //    A_X = A - B2 R_u^-1 D12^T C1
    //    R_X = B2 R_u^-1 B2^T - gamma^-2 B1 B1^T
    //    Q_X = C1^T (I - D12 R_u^-1 D12^T) C1
    let d12t_c1 = gp.d12.transpose().mul(&gp.c1)?;
    let a_x = gp.a.sub(&gp.b2.mul(&r_u_inv)?.mul(&d12t_c1)?)?;
    let b1_b1t = gp.b1.mul(&gp.b1.transpose())?;
    let r_x = gp
        .b2
        .mul(&r_u_inv)?
        .mul(&gp.b2.transpose())?
        .sub(&b1_b1t.scale(g2_inv))?
        .symmetrize();
    let proj_u = DenseMat::eye(p1).sub(&gp.d12.mul(&r_u_inv)?.mul(&gp.d12.transpose())?)?;
    let q_x = gp.c1.transpose().mul(&proj_u)?.mul(&gp.c1)?.symmetrize();
    let sol_x = solve_care_indefinite(&a_x, &r_x, &q_x)?;

    // 2. Output-injection Riccati Y_inf (dual):
    //    A_Y = A - B1 D21^T R_y^-1 C2
    //    R_Y = C2^T R_y^-1 C2 - gamma^-2 C1^T C1
    //    Q_Y = B1 (I - D21^T R_y^-1 D21) B1^T
    //    Solve A_Y Y + Y A_Y^T - Y R_Y Y + Q_Y = 0 via solve_care_indefinite(A_Y^T, R_Y, Q_Y).
    let b1_d21t = gp.b1.mul(&gp.d21.transpose())?;
    let a_y = gp.a.sub(&b1_d21t.mul(&r_y_inv)?.mul(&gp.c2)?)?;
    let c1t_c1 = gp.c1.transpose().mul(&gp.c1)?;
    let r_y_ric = gp
        .c2
        .transpose()
        .mul(&r_y_inv)?
        .mul(&gp.c2)?
        .sub(&c1t_c1.scale(g2_inv))?
        .symmetrize();
    let proj_y = DenseMat::eye(m1).sub(&gp.d21.transpose().mul(&r_y_inv)?.mul(&gp.d21)?)?;
    let q_y = gp.b1.mul(&proj_y)?.mul(&gp.b1.transpose())?.symmetrize();
    let sol_y = solve_care_indefinite(&a_y.transpose(), &r_y_ric, &q_y)?;

    // 3. Spectral-radius coupling condition rho(X Y) < gamma^2.
    let xy = sol_x.x.mul(&sol_y.x)?;
    let rho_xy = spectral_radius(&xy)?;
    let coupling_ratio = rho_xy * g2_inv;
    if !(coupling_ratio.is_finite() && coupling_ratio < 1.0 - 1e-6) {
        return Err(ControlError::NumericalRange {
            what: "DGKF coupling condition rho(X Y) < gamma^2 violated",
        });
    }

    // 4. Construct central controller K(s) = (A_K, B_K, C_K, 0) (Glover-Doyle 1988).
    let f2 = r_u_inv
        .mul(&gp.b2.transpose().mul(&sol_x.x)?.add(&d12t_c1)?)?
        .scale(-1.0);
    let l2 = sol_y
        .x
        .mul(&gp.c2.transpose())?
        .add(&b1_d21t)?
        .mul(&r_y_inv)?
        .scale(-1.0);
    let z_inv = DenseMat::eye(n).sub(&sol_y.x.mul(&sol_x.x)?.scale(g2_inv))?;
    let z_mat = invert(&z_inv)?;

    let b_k = z_mat.mul(&l2)?.scale(-1.0);
    let c_k = f2;
    let c2_hat = gp
        .c2
        .add(&gp.d21.mul(&gp.b1.transpose())?.mul(&sol_x.x)?.scale(g2_inv))?;
    let a_k = gp
        .a
        .add(&b1_b1t.mul(&sol_x.x)?.scale(g2_inv))?
        .add(&gp.b2.mul(&c_k)?)?
        .add(&z_mat.mul(&l2)?.mul(&c2_hat)?)?;
    let d_k = DenseMat::zeros(m2, p2);

    // 5. Explicitly form closed-loop F_l(G, K) and verify Hurwitz stability.
    let mut a_cl = DenseMat::zeros(2 * n, 2 * n);
    a_cl.set_submatrix(0, 0, &gp.a);
    a_cl.set_submatrix(0, n, &gp.b2.mul(&c_k)?);
    a_cl.set_submatrix(n, 0, &b_k.mul(&gp.c2)?);
    a_cl.set_submatrix(n, n, &a_k);
    let max_cl_re = max_real_eigenvalue(&a_cl)?;
    if !(max_cl_re.is_finite() && max_cl_re < -1e-8) {
        return Err(ControlError::NumericalRange {
            what: "central H-infinity controller failed closed-loop Hurwitz check",
        });
    }

    let mut b_cl = DenseMat::zeros(2 * n, m1);
    b_cl.set_submatrix(0, 0, &gp.b1);
    b_cl.set_submatrix(n, 0, &b_k.mul(&gp.d21)?);
    let mut c_cl = DenseMat::zeros(p1, 2 * n);
    c_cl.set_submatrix(0, 0, &gp.c1);
    c_cl.set_submatrix(0, n, &gp.d12.mul(&c_k)?);

    Ok(GammaTrial {
        controller: ContinuousController {
            a: a_k,
            b: b_k,
            c: c_k,
            d: d_k,
        },
        x_res: sol_x.residual_inf,
        y_res: sol_y.residual_inf,
        coupling_ratio,
        max_cl_re,
        a_cl,
        b_cl,
        c_cl,
    })
}

/// Evaluate the complex frequency response `G(j omega) = D + C (j omega I - A)^-1 B`
/// returning `(real_part, imag_part)`.
///
/// # Errors
/// [`ControlError::NumericalRange`] if `j omega I - A` is singular.
pub fn frequency_response(
    a: &DenseMat,
    b: &DenseMat,
    c: &DenseMat,
    d: &DenseMat,
    omega_rad_s: f64,
) -> Result<(DenseMat, DenseMat), ControlError> {
    let n = a.rows();
    let m = b.cols();
    // Solve [[-A, -w I], [w I, -A]] [Xr; Xi] = [B; 0].
    let mut sys = DenseMat::zeros(2 * n, 2 * n);
    let neg_a = a.scale(-1.0);
    sys.set_submatrix(0, 0, &neg_a);
    sys.set_submatrix(n, n, &neg_a);
    for i in 0..n {
        sys.set(i, n + i, -omega_rad_s);
        sys.set(n + i, i, omega_rad_s);
    }
    let mut rhs = DenseMat::zeros(2 * n, m);
    rhs.set_submatrix(0, 0, b);
    let sol = solve_lu(&sys, &rhs)?;
    let xr = sol.submatrix(0, 0, n, m);
    let xi = sol.submatrix(n, 0, n, m);
    let gr = d.add(&c.mul(&xr)?)?;
    let gi = c.mul(&xi)?;
    Ok((gr, gi))
}

/// Largest singular value `sigma_max(G_r + j G_i)` of a complex matrix.
///
/// # Errors
/// Propagates [`sym_eigenvalues`] errors.
pub fn max_singular_value_complex(gr: &DenseMat, gi: &DenseMat) -> Result<f64, ControlError> {
    let m = gr.cols();
    // Hermitian M = G^* G = (Gr^T Gr + Gi^T Gi) + j (Gr^T Gi - Gi^T Gr).
    let mr = gr.transpose().mul(gr)?.add(&gi.transpose().mul(gi)?)?;
    let mi = gr.transpose().mul(gi)?.sub(&gi.transpose().mul(gr)?)?;
    let mut real_block = DenseMat::zeros(2 * m, 2 * m);
    real_block.set_submatrix(0, 0, &mr);
    real_block.set_submatrix(m, m, &mr);
    real_block.set_submatrix(0, m, &mi.scale(-1.0));
    real_block.set_submatrix(m, 0, &mi);
    let eigs = sym_eigenvalues(&real_block)?;
    let lmax = eigs.last().copied().unwrap_or(0.0).max(0.0);
    Ok(det::sqrt(lmax))
}

/// Evaluate peak singular value of `(A, B, C, D)` across a log-spaced frequency grid
/// spanning `[omega_min, omega_max]` plus DC (`omega = 0`).
fn evaluate_hinf_norm(
    a: &DenseMat,
    b: &DenseMat,
    c: &DenseMat,
    d: &DenseMat,
    grid_points: usize,
) -> Result<(f64, f64), ControlError> {
    let n_pts = grid_points.max(40);
    let w_min = 1e-4_f64;
    let w_max = 1e5_f64;
    let log_min = det::ln(w_min);
    let log_max = det::ln(w_max);

    let (gr0, gi0) = frequency_response(a, b, c, d, 0.0)?;
    let mut peak = max_singular_value_complex(&gr0, &gi0)?;
    let mut peak_w = 0.0_f64;

    for i in 0..n_pts {
        let frac = (i as f64) / ((n_pts - 1) as f64);
        let w = det::exp(log_min + frac * (log_max - log_min));
        let (gr, gi) = frequency_response(a, b, c, d, w)?;
        let sv = max_singular_value_complex(&gr, &gi)?;
        if sv > peak {
            peak = sv;
            peak_w = w;
        }
    }

    // Local golden-section refinement around peak_w when interior.
    if peak_w > w_min && peak_w < w_max {
        let mut lo = det::ln(peak_w) - (log_max - log_min) / (n_pts as f64);
        let mut hi = det::ln(peak_w) + (log_max - log_min) / (n_pts as f64);
        const PHI: f64 = 0.618_033_988_749_894_9;
        for _ in 0..16 {
            let x1 = hi - PHI * (hi - lo);
            let x2 = lo + PHI * (hi - lo);
            let w1 = det::exp(x1);
            let w2 = det::exp(x2);
            let (gr1, gi1) = frequency_response(a, b, c, d, w1)?;
            let (gr2, gi2) = frequency_response(a, b, c, d, w2)?;
            let s1 = max_singular_value_complex(&gr1, &gi1)?;
            let s2 = max_singular_value_complex(&gr2, &gi2)?;
            if s1 > peak {
                peak = s1;
                peak_w = w1;
            }
            if s2 > peak {
                peak = s2;
                peak_w = w2;
            }
            if s1 < s2 {
                lo = x1;
            } else {
                hi = x2;
            }
        }
    }

    Ok((peak, peak_w))
}

/// Synthesize a suboptimal central $H_\infty$ controller via two-Riccati DGKF
/// gamma-iteration with independent closed-loop verification.
///
/// # Errors
/// [`ControlError::InvalidParameter`] on bad config/plant dimensions or
/// [`ControlError::NumericalRange`] if no stabilizing controller exists within
/// `[gamma_min, gamma_max]`.
pub fn synthesize_hinf(
    gp: &GeneralizedPlant,
    config: HinfConfig,
) -> Result<HinfSynthesisReport, ControlError> {
    if !(config.gamma_min.is_finite()
        && config.gamma_min > 0.0
        && config.gamma_max.is_finite()
        && config.gamma_max > config.gamma_min
        && config.gamma_rtol.is_finite()
        && config.gamma_rtol > 0.0
        && config.suboptimal_backoff.is_finite()
        && config.suboptimal_backoff >= 1.0)
    {
        return Err(ControlError::InvalidParameter {
            what: "invalid HinfConfig gamma bounds or tolerances",
        });
    }

    let mut evals = 0usize;
    // 1. Find an upper bracket gamma_hi that succeeds.
    let mut gamma_lo = config.gamma_min;
    let mut gamma_hi = config.gamma_min;
    let mut best_trial: Option<(f64, GammaTrial)> = None;

    while gamma_hi <= config.gamma_max {
        evals += 1;
        match try_dgkf_at_gamma(gp, gamma_hi) {
            Ok(trial) => {
                best_trial = Some((gamma_hi, trial));
                break;
            }
            Err(_) => {
                gamma_lo = gamma_hi;
                if gamma_hi >= config.gamma_max {
                    break;
                }
                gamma_hi = (gamma_hi * 2.0).min(config.gamma_max);
            }
        }
    }

    let Some((mut hi, mut best)) = best_trial else {
        return Err(ControlError::NumericalRange {
            what: "no feasible H-infinity controller found up to gamma_max",
        });
    };

    // 2. Bisect down to gamma_rtol.
    let mut lo = gamma_lo;
    for _ in 0..config.max_bisection_steps {
        if hi - lo <= config.gamma_rtol * hi {
            break;
        }
        let mid = 0.5 * (lo + hi);
        evals += 1;
        match try_dgkf_at_gamma(gp, mid) {
            Ok(trial) => {
                hi = mid;
                best = trial;
            }
            Err(_) => {
                lo = mid;
            }
        }
    }

    // 3. Apply suboptimal backoff so the returned controller is well-conditioned.
    let final_gamma = (hi * config.suboptimal_backoff).min(config.gamma_max);
    let (gamma_bound, chosen) = if final_gamma > hi {
        evals += 1;
        match try_dgkf_at_gamma(gp, final_gamma) {
            Ok(trial) => (final_gamma, trial),
            Err(_) => (hi, best),
        }
    } else {
        (hi, best)
    };

    let d_zero = DenseMat::zeros(gp.c1.rows(), gp.b1.cols());
    let (achieved_hinf_norm, peak_frequency_rad_s) = evaluate_hinf_norm(
        &chosen.a_cl,
        &chosen.b_cl,
        &chosen.c_cl,
        &d_zero,
        config.freq_grid_points,
    )?;
    if !(achieved_hinf_norm.is_finite() && achieved_hinf_norm <= gamma_bound * (1.0 + 1e-4)) {
        return Err(ControlError::NumericalRange {
            what: "independent frequency-domain H-infinity norm exceeded gamma bound",
        });
    }

    let err_bound = 1.0 / gamma_bound;
    let pct = 100.0 * err_bound;
    let model_error_summary = format!(
        "Guaranteed ||T_zw||_inf < {gamma_bound:.4} (measured {achieved_hinf_norm:.4} at {peak_frequency_rad_s:.3} rad/s): \
         by the Small Gain Theorem, closed-loop stability holds for any stable unstructured model perturbation \
         of normalized gain up to {err_bound:.4} ({pct:.1}% of the weighted channel scale)."
    );

    Ok(HinfSynthesisReport {
        controller: chosen.controller,
        gamma_bound,
        achieved_hinf_norm,
        peak_frequency_rad_s,
        max_closed_loop_real_eig: chosen.max_cl_re,
        x_riccati_residual: chosen.x_res,
        y_riccati_residual: chosen.y_res,
        coupling_ratio: chosen.coupling_ratio,
        guaranteed_model_error_bound: err_bound,
        model_error_summary,
        gamma_evaluations: evals,
    })
}

/// Compute classical Gain Margin (dB) and Phase Margin (deg) independently
/// from the SISO open-loop frequency response `L(j omega) = P(j omega) K(j omega)`.
///
/// # Errors
/// [`ControlError::InvalidParameter`] if either `plant` or `controller` is not SISO.
pub fn compute_siso_loop_margins(
    plant: &LinearModel,
    controller: &ContinuousController,
    grid_points: usize,
) -> Result<LoopMargins, ControlError> {
    if plant.dt_s.is_some()
        || plant.input_dim() != 1
        || plant.output_dim() != 1
        || controller.b.cols() != 1
        || controller.c.rows() != 1
    {
        return Err(ControlError::InvalidParameter {
            what: "compute_siso_loop_margins requires continuous-time SISO plant and controller",
        });
    }
    let eval_l = |w: f64| -> Result<(f64, f64), ControlError> {
        let (pr, pi) = frequency_response(&plant.a, &plant.b, &plant.c, &plant.d, w)?;
        let (kr, ki) =
            frequency_response(&controller.a, &controller.b, &controller.c, &controller.d, w)?;
        let (a, b) = (pr.get(0, 0), pi.get(0, 0));
        let (c, d) = (kr.get(0, 0), ki.get(0, 0));
        Ok((a * c - b * d, a * d + b * c))
    };

    let n_pts = grid_points.max(200);
    let log_min = det::ln(1e-3);
    let log_max = det::ln(1e5);

    let mut min_gm_db = f64::INFINITY;
    let mut best_w_pc = None;
    let mut min_pm_deg = f64::INFINITY;
    let mut best_w_gc = None;

    let mut prev_w = det::exp(log_min);
    let (mut prev_re, mut prev_im) = eval_l(prev_w)?;
    let mut prev_mag = det::hypot(prev_re, prev_im);

    for i in 1..n_pts {
        let frac = (i as f64) / ((n_pts - 1) as f64);
        let w = det::exp(log_min + frac * (log_max - log_min));
        let (re, im) = eval_l(w)?;
        let mag = det::hypot(re, im);

        // Gain crossover: |L(jw)| crosses 1.0.
        if (prev_mag - 1.0) * (mag - 1.0) <= 0.0 && (prev_mag - mag).abs() > 0.0 {
            let mut a = det::ln(prev_w);
            let mut b = det::ln(w);
            let fa_sign = prev_mag - 1.0;
            for _ in 0..24 {
                let mid = 0.5 * (a + b);
                let (mr, mi) = eval_l(det::exp(mid))?;
                let fm = det::hypot(mr, mi) - 1.0;
                if fa_sign * fm <= 0.0 {
                    b = mid;
                } else {
                    a = mid;
                }
            }
            let w_gc = det::exp(0.5 * (a + b));
            let (gr, gi) = eval_l(w_gc)?;
            let phase_deg = det::atan2(gi, gr) * (180.0 / PI);
            let mut pm = 180.0 + phase_deg;
            while pm > 180.0 {
                pm -= 360.0;
            }
            while pm <= -180.0 {
                pm += 360.0;
            }
            if pm < min_pm_deg {
                min_pm_deg = pm;
                best_w_gc = Some(w_gc);
            }
        }

        // Phase crossover: Im(L(jw)) crosses 0 with Re(L(jw)) < 0.
        if prev_im * im <= 0.0 && (prev_re < 0.0 || re < 0.0) && (prev_im - im).abs() > 0.0 {
            let mut a = det::ln(prev_w);
            let mut b = det::ln(w);
            let fa_sign = prev_im;
            for _ in 0..24 {
                let mid = 0.5 * (a + b);
                let (_, mi) = eval_l(det::exp(mid))?;
                if fa_sign * mi <= 0.0 {
                    b = mid;
                } else {
                    a = mid;
                }
            }
            let w_pc = det::exp(0.5 * (a + b));
            let (pr, _) = eval_l(w_pc)?;
            if pr < -1e-12 {
                let gm_db = -20.0 * det::ln(-pr) / det::ln(10.0);
                if gm_db < min_gm_db {
                    min_gm_db = gm_db;
                    best_w_pc = Some(w_pc);
                }
            }
        }

        prev_w = w;
        prev_re = re;
        prev_im = im;
        prev_mag = mag;
    }

    Ok(LoopMargins {
        gain_margin_db: min_gm_db,
        phase_crossover_rad_s: best_w_pc,
        phase_margin_deg: min_pm_deg,
        gain_crossover_rad_s: best_w_gc,
    })
}

/// Check strict continuous-time closed-loop Hurwitz stability of negative-feedback
/// interconnection `u = K (r - P u)` for a perturbed physical plant `plant`.
///
/// Returns `max Re(lambda(A_cl))` (stable iff strictly `< 0`).
///
/// # Errors
/// Propagates [`max_real_eigenvalue`] or shape errors.
pub fn closed_loop_max_real_eigenvalue(
    plant: &LinearModel,
    controller: &ContinuousController,
) -> Result<f64, ControlError> {
    let np = plant.state_dim();
    let nk = controller.a.rows();
    if plant.dt_s.is_some()
        || plant.input_dim() != controller.c.rows()
        || plant.output_dim() != controller.b.cols()
    {
        return Err(ControlError::InvalidParameter {
            what: "closed-loop check requires compatible continuous-time plant and controller",
        });
    }
    // x_p_dot = (A_p - B_p D_K C_p) x_p + B_p C_K x_K
    // x_K_dot = -B_K C_p x_p + A_K x_K
    let mut a_cl = DenseMat::zeros(np + nk, np + nk);
    let a11 = plant.a.sub(&plant.b.mul(&controller.d)?.mul(&plant.c)?)?;
    let a12 = plant.b.mul(&controller.c)?;
    let a21 = controller.b.mul(&plant.c)?.scale(-1.0);
    a_cl.set_submatrix(0, 0, &a11);
    a_cl.set_submatrix(0, np, &a12);
    a_cl.set_submatrix(np, 0, &a21);
    a_cl.set_submatrix(np, np, &controller.a);
    max_real_eigenvalue(&a_cl)
}
