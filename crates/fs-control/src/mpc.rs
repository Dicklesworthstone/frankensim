//! Constrained finite-horizon Model Predictive Control (MPC) with DARE
//! terminal cost, fixed-budget dual QP solver, and certified suboptimality
//! error bound.
//!
//! # Key properties
//!
//! - When no input or state/output constraint is active and the terminal cost
//!   is the exact Discrete Algebraic Riccati Equation solution `P` from
//!   [`solve_dare`], the receding-horizon first move `u_0` equals the
//!   infinite-horizon LQR control law to floating-point round-off.
//! - Every solve runs within a declared fixed iteration budget and reports
//!   its primal constraint violation, duality gap, and an explicit upper bound
//!   on the remaining distance to the exact QP optimizer `||U - U*||_2`.
//! - If constraints are mutually infeasible from the current state, the solver
//!   reports `infeasible = true` and the exact remaining violation rather than
//!   silently clipping or ignoring the constraint.

#![forbid(unsafe_code)]

use fs_math::det;

use crate::ControlError;
use crate::linearize::{
    DareSolution, DenseMat, LinearModel, cholesky, cholesky_solve_vec, solve_dare, solve_lu,
    sym_eigenvalues,
};

/// Linear inequality constraint applied to every predicted state `x_k` (`k = 1..=N`)
/// in physical coordinates: `lower <= weights^T x_k <= upper`.
#[derive(Clone, Debug, PartialEq)]
pub struct StateConstraint {
    /// Human-readable label (e.g., `"winding_current_a"`).
    pub name: &'static str,
    /// Linear combination weights of length `n` (state dimension).
    pub weights: Vec<f64>,
    /// Lower bound in physical units (`f64::NEG_INFINITY` for unbounded below).
    pub lower: f64,
    /// Upper bound in physical units (`f64::INFINITY` for unbounded above).
    pub upper: f64,
}

/// Configuration for a linear-quadratic constrained [`MpcController`].
#[derive(Clone, Debug, PartialEq)]
pub struct MpcConfig {
    /// Prediction and control horizon `N >= 1`.
    pub horizon: usize,
    /// State cost weight matrix `Q` (`n x n`, symmetric PSD).
    pub q: DenseMat,
    /// Input cost weight matrix `R` (`m x m`, symmetric PD).
    pub r: DenseMat,
    /// Optional explicit terminal state cost `P` (`n x n`, symmetric PSD).
    /// When `None`, the exact DARE solution is computed automatically so
    /// unconstrained MPC matches infinite-horizon LQR identically.
    pub terminal_p: Option<DenseMat>,
    /// Physical box bounds `(u_min, u_max)` for each input channel (`len == m`).
    pub input_bounds: Vec<(f64, f64)>,
    /// Additional linear state constraints enforced over `k = 1..=N`.
    pub state_constraints: Vec<StateConstraint>,
    /// Fixed iteration budget for the dual QP solver.
    pub max_qp_iterations: usize,
    /// Primal feasibility and duality-gap stopping tolerance.
    pub qp_tolerance: f64,
}

/// Diagnostic certificate returned by one [`MpcController::compute`] step.
#[derive(Clone, Debug, PartialEq)]
pub struct MpcSolveReport {
    /// First receding-horizon control move `u_0` in physical units.
    pub control: Vec<f64>,
    /// Full optimal horizon sequence `[u_0, ..., u_{N-1}]` in physical units.
    pub horizon_controls: Vec<Vec<f64>>,
    /// QP iterations consumed (`0` when unconstrained optimum is feasible).
    pub qp_iterations: usize,
    /// Whether the QP met `qp_tolerance` within `max_qp_iterations`.
    pub converged: bool,
    /// True if constraints appeared mutually infeasible from the current state.
    pub infeasible: bool,
    /// Maximum positive violation `max(0, max_i (G U - w)_i)` across all constraints.
    pub primal_violation: f64,
    /// Non-negative primal-dual optimality gap `P(U) - D(lambda)` (valid when feasible).
    pub duality_gap: f64,
    /// Rigorous bound on remaining optimizer error `||U - U*||_2 <= sqrt(2 * gap / lambda_min(H))`
    /// when primal feasible (`f64::INFINITY` if infeasible).
    pub optimizer_error_bound: f64,
    /// Number of active inequality constraints at the returned solution.
    pub active_constraints: usize,
    /// Maximum predicted violation of each named [`StateConstraint`] along the horizon.
    pub state_constraint_violations: Vec<(&'static str, f64)>,
}

/// Pre-factored constrained receding-horizon Model Predictive Controller.
#[derive(Clone, Debug)]
pub struct MpcController {
    model: LinearModel,
    horizon: usize,
    /// DARE solution when computed (exact LQR reference).
    dare: Option<DareSolution>,
    /// Condensed prediction matrix `Phi` (`(N*n) x n`).
    phi: DenseMat,
    /// Condensed prediction matrix `Gamma` (`(N*n) x (N*m)`).
    gamma: DenseMat,
    /// Condensed Hessian `H = Gamma^T Q_bar Gamma + R_bar` (`(N*m) x (N*m)`).
    hessian: DenseMat,
    /// Lower Cholesky factor `L` such that `L L^T = H`.
    hessian_chol: DenseMat,
    /// Smallest eigenvalue of `H` (strictly `> 0`, certifies `optimizer_error_bound`).
    hessian_min_eig: f64,
    /// `Gamma^T Q_bar` precomputed for fast linear-term updates.
    gamma_t_qbar: DenseMat,
    /// `R_bar` block-diagonal input weight.
    r_bar: DenseMat,
    /// Inequality matrix `G` (`p x (N*m)`).
    ineq_g: DenseMat,
    /// Constant part of RHS `w_const` (`p`) before subtracting `W_x * dx_0`.
    ineq_w_const: Vec<f64>,
    /// State-dependent part `W_x` (`p x n`) so `w(dx_0) = w_const - W_x * dx_0`.
    ineq_wx: DenseMat,
    /// Precomputed `H^-1 G^T` (`(N*m) x p`).
    h_inv_gt: DenseMat,
    /// Precomputed dual Hessian `M = G H^-1 G^T` (`p x p`).
    dual_m: DenseMat,
    /// Input box bounds in delta coordinates `(u_min - u_eq, u_max - u_eq)`.
    input_bounds_delta: Vec<(f64, f64)>,
    /// State constraints kept for named violation reporting.
    state_constraints: Vec<StateConstraint>,
    max_qp_iterations: usize,
    qp_tolerance: f64,
}

impl MpcController {
    /// Build and pre-factor a constrained MPC controller for a discrete [`LinearModel`].
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] on invalid model/weights/bounds/horizon, or
    /// [`ControlError::NumericalRange`] if DARE or Cholesky factorization fails.
    pub fn new(model: LinearModel, config: MpcConfig) -> Result<Self, ControlError> {
        if model.dt_s.is_none() {
            return Err(ControlError::InvalidParameter {
                what: "MpcController requires a discrete-time LinearModel",
            });
        }
        let n = model.state_dim();
        let m = model.input_dim();
        if n == 0 || m == 0 || config.horizon == 0 {
            return Err(ControlError::InvalidParameter {
                what: "MPC requires positive state_dim, input_dim, and horizon",
            });
        }
        if config.q.rows() != n
            || config.q.cols() != n
            || config.r.rows() != m
            || config.r.cols() != m
        {
            return Err(ControlError::InvalidParameter {
                what: "MPC Q or R dimensions do not match LinearModel",
            });
        }
        if config.input_bounds.len() != m {
            return Err(ControlError::InvalidParameter {
                what: "MPC input_bounds length must equal input_dim",
            });
        }
        for &(lo, hi) in &config.input_bounds {
            if lo.is_nan() || hi.is_nan() || lo > hi {
                return Err(ControlError::InvalidParameter {
                    what: "MPC input bound has lo > hi or NaN",
                });
            }
        }
        for sc in &config.state_constraints {
            if sc.weights.len() != n
                || !sc.weights.iter().all(|v| v.is_finite())
                || sc.lower.is_nan()
                || sc.upper.is_nan()
                || sc.lower > sc.upper
            {
                return Err(ControlError::InvalidParameter {
                    what: "invalid MPC StateConstraint weights or bounds",
                });
            }
        }
        if config.max_qp_iterations == 0
            || !(config.qp_tolerance.is_finite() && config.qp_tolerance > 0.0)
        {
            return Err(ControlError::InvalidParameter {
                what: "MPC QP budget and tolerance must be positive and finite",
            });
        }

        let (p_term, dare) = match config.terminal_p {
            Some(p) => {
                if p.rows() != n || p.cols() != n {
                    return Err(ControlError::InvalidParameter {
                        what: "MPC terminal_p dimension mismatch",
                    });
                }
                (p.symmetrize(), None)
            }
            None => {
                let sol = solve_dare(&model.a, &model.b, &config.q, &config.r)?;
                (sol.p.clone(), Some(sol))
            }
        };

        let horizon = config.horizon;
        let hn = horizon * n;
        let hm = horizon * m;

        // Build prediction matrices Phi ((N*n) x n) and Gamma ((N*n) x (N*m)).
        let mut a_pows = Vec::with_capacity(horizon + 1);
        a_pows.push(DenseMat::eye(n));
        for k in 1..=horizon {
            a_pows.push(a_pows[k - 1].mul(&model.a)?);
        }
        let mut phi = DenseMat::zeros(hn, n);
        let mut gamma = DenseMat::zeros(hn, hm);
        for k in 0..horizon {
            phi.set_submatrix(k * n, 0, &a_pows[k + 1]);
            for j in 0..=k {
                let blk = a_pows[k - j].mul(&model.b)?;
                gamma.set_submatrix(k * n, j * m, &blk);
            }
        }

        // Build block-diagonal Q_bar and R_bar.
        let mut q_bar = DenseMat::zeros(hn, hn);
        let q_sym = config.q.symmetrize();
        for k in 0..(horizon - 1) {
            q_bar.set_submatrix(k * n, k * n, &q_sym);
        }
        q_bar.set_submatrix((horizon - 1) * n, (horizon - 1) * n, &p_term);

        let mut r_bar = DenseMat::zeros(hm, hm);
        let r_sym = config.r.symmetrize();
        for k in 0..horizon {
            r_bar.set_submatrix(k * m, k * m, &r_sym);
        }

        let gamma_t_qbar = gamma.transpose().mul(&q_bar)?;
        let hessian = gamma_t_qbar.mul(&gamma)?.add(&r_bar)?.symmetrize();
        let hessian_chol = cholesky(&hessian)?;
        let h_eigs = sym_eigenvalues(&hessian)?;
        let hessian_min_eig = h_eigs.first().copied().unwrap_or(0.0);
        if !(hessian_min_eig.is_finite() && hessian_min_eig > 0.0) {
            return Err(ControlError::NumericalRange {
                what: "condensed MPC Hessian is not strictly positive definite",
            });
        }

        // Assemble inequality constraints G U <= w_const - W_x dx_0.
        let mut g_rows: Vec<Vec<f64>> = Vec::new();
        let mut w_const: Vec<f64> = Vec::new();
        let mut wx_rows: Vec<Vec<f64>> = Vec::new();

        // 1. Input box bounds over k = 0..horizon.
        for k in 0..horizon {
            for j in 0..m {
                let (lo, hi) = config.input_bounds[j];
                let u_eq_j = model.u_eq[j];
                if hi.is_finite() {
                    let mut row = vec![0.0; hm];
                    row[k * m + j] = 1.0;
                    g_rows.push(row);
                    w_const.push(hi - u_eq_j);
                    wx_rows.push(vec![0.0; n]);
                }
                if lo.is_finite() {
                    let mut row = vec![0.0; hm];
                    row[k * m + j] = -1.0;
                    g_rows.push(row);
                    w_const.push(u_eq_j - lo);
                    wx_rows.push(vec![0.0; n]);
                }
            }
        }

        // 2. State constraints over k = 1..=horizon (block row k-1 of Phi / Gamma).
        for sc in &config.state_constraints {
            let eq_val: f64 = sc
                .weights
                .iter()
                .zip(&model.x_eq)
                .map(|(w, x)| w * x)
                .sum();
            for k in 0..horizon {
                let mut g_u = vec![0.0; hm];
                for col in 0..hm {
                    let mut acc = 0.0;
                    for s in 0..n {
                        acc += sc.weights[s] * gamma.get(k * n + s, col);
                    }
                    g_u[col] = acc;
                }
                let mut g_x = vec![0.0; n];
                for col in 0..n {
                    let mut acc = 0.0;
                    for s in 0..n {
                        acc += sc.weights[s] * phi.get(k * n + s, col);
                    }
                    g_x[col] = acc;
                }
                if sc.upper.is_finite() {
                    g_rows.push(g_u.clone());
                    w_const.push(sc.upper - eq_val);
                    wx_rows.push(g_x.clone());
                }
                if sc.lower.is_finite() {
                    g_rows.push(g_u.iter().map(|v| -v).collect());
                    w_const.push(eq_val - sc.lower);
                    wx_rows.push(g_x.iter().map(|v| -v).collect());
                }
            }
        }

        let p_ineq = g_rows.len();
        let mut ineq_g = DenseMat::zeros(p_ineq, hm);
        let mut ineq_wx = DenseMat::zeros(p_ineq, n);
        for r in 0..p_ineq {
            for c in 0..hm {
                ineq_g.set(r, c, g_rows[r][c]);
            }
            for c in 0..n {
                ineq_wx.set(r, c, wx_rows[r][c]);
            }
        }

        let mut h_inv_gt = DenseMat::zeros(hm, p_ineq);
        for r in 0..p_ineq {
            let col = cholesky_solve_vec(&hessian_chol, &g_rows[r])?;
            for i in 0..hm {
                h_inv_gt.set(i, r, col[i]);
            }
        }
        let dual_m = if p_ineq > 0 {
            ineq_g.mul(&h_inv_gt)?.symmetrize()
        } else {
            DenseMat::zeros(0, 0)
        };
        let input_bounds_delta: Vec<(f64, f64)> = config
            .input_bounds
            .iter()
            .enumerate()
            .map(|(j, &(lo, hi))| (lo - model.u_eq[j], hi - model.u_eq[j]))
            .collect();

        Ok(Self {
            model,
            horizon,
            dare,
            phi,
            gamma,
            hessian,
            hessian_chol,
            hessian_min_eig,
            gamma_t_qbar,
            r_bar,
            ineq_g,
            ineq_w_const: w_const,
            ineq_wx,
            h_inv_gt,
            dual_m,
            input_bounds_delta,
            state_constraints: config.state_constraints,
            max_qp_iterations: config.max_qp_iterations,
            qp_tolerance: config.qp_tolerance,
        })
    }

    /// Underlying discrete linear model.
    #[must_use]
    pub const fn model(&self) -> &LinearModel {
        &self.model
    }

    /// Prediction and control horizon `N`.
    #[must_use]
    pub const fn horizon(&self) -> usize {
        self.horizon
    }

    /// Fixed QP iteration budget.
    #[must_use]
    pub const fn max_qp_iterations(&self) -> usize {
        self.max_qp_iterations
    }

    /// Primal feasibility and duality-gap stopping tolerance.
    #[must_use]
    pub const fn qp_tolerance(&self) -> f64 {
        self.qp_tolerance
    }

    /// Input box bounds in delta coordinates `(u_min - u_eq, u_max - u_eq)`.
    #[must_use]
    pub fn input_bounds_delta(&self) -> &[(f64, f64)] {
        &self.input_bounds_delta
    }

    /// Named linear state constraints enforced over the horizon.
    #[must_use]
    pub fn state_constraints(&self) -> &[StateConstraint] {
        &self.state_constraints
    }

    /// Exact infinite-horizon DARE/LQR solution, when `terminal_p` defaulted to DARE.
    #[must_use]
    pub const fn dare(&self) -> Option<&DareSolution> {
        self.dare.as_ref()
    }

    /// Compute the receding-horizon optimal control move at physical state `x`
    /// tracking physical target `(x_ref, u_ref)`.
    ///
    /// # Errors
    /// [`ControlError::InvalidSample`] on dimension/finiteness mismatch or
    /// [`ControlError::NumericalRange`] on numerical failure.
    pub fn compute(
        &self,
        x: &[f64],
        x_ref: &[f64],
        u_ref: &[f64],
    ) -> Result<MpcSolveReport, ControlError> {
        let (report, _) = self.compute_with_active(x, x_ref, u_ref)?;
        Ok(report)
    }

    /// Exact active-set KKT Jacobian `d(u_0) / d[x, x_ref, u_ref]` (`m x (2n + m)`)
    /// at the QP solution for `(x, x_ref, u_ref)`.
    ///
    /// On the interior of any active-set face (including the unconstrained LQR
    /// region), this matches the true receding-horizon directional derivative to
    /// floating-point round-off. At an active-set switching boundary it returns
    /// the active-branch Newton representative.
    ///
    /// # Errors
    /// [`ControlError::InvalidSample`] on dimension/finiteness mismatch or
    /// [`ControlError::NumericalRange`] if the active KKT solve fails.
    pub fn jacobian_u0(
        &self,
        x: &[f64],
        x_ref: &[f64],
        u_ref: &[f64],
    ) -> Result<DenseMat, ControlError> {
        let (report, active) = self.compute_with_active(x, x_ref, u_ref)?;
        let n = self.model.state_dim();
        let m = self.model.input_dim();
        let hm = self.horizon * m;
        let n_in = 2 * n + m;
        let mut jac = DenseMat::zeros(m, n_in);
        if report.infeasible {
            return Ok(jac);
        }

        // Assemble B_g = d(g) / d[x, x_ref, u_ref] ((N*m) x (2n + m)):
        //   g = Gamma^T Q_bar (Phi dx0 - (1_N x I_n) dx_ref) - R_bar (1_N x I_m) du_ref
        let gtqb_phi = self.gamma_t_qbar.mul(&self.phi)?;
        let mut b_g = DenseMat::zeros(hm, n_in);
        b_g.set_submatrix(0, 0, &gtqb_phi);
        for r in 0..hm {
            for s in 0..n {
                let mut sum = 0.0;
                for k in 0..self.horizon {
                    sum += self.gamma_t_qbar.get(r, k * n + s);
                }
                b_g.set(r, n + s, -sum);
            }
            for j in 0..m {
                let mut sum = 0.0;
                for k in 0..self.horizon {
                    sum += self.r_bar.get(r, k * m + j);
                }
                b_g.set(r, 2 * n + j, -sum);
            }
        }

        // Optional reduced active-set dual Hessian M_AA.
        let na = active.len();
        let m_aa = if na > 0 {
            let mut mat = DenseMat::zeros(na, na);
            for (ii, &ri) in active.iter().enumerate() {
                for (jj, &cj) in active.iter().enumerate() {
                    mat.set(ii, jj, self.dual_m.get(ri, cj));
                }
            }
            Some(mat)
        } else {
            None
        };
        let m_aa_chol = m_aa.as_ref().and_then(|mat| cholesky(mat).ok());

        for col in 0..n_in {
            let neg_bg_col: Vec<f64> = (0..hm).map(|r| -b_g.get(r, col)).collect();
            let mut du = cholesky_solve_vec(&self.hessian_chol, &neg_bg_col)?;
            if na > 0 {
                let mut rhs = vec![0.0; na];
                for (ii, &row_idx) in active.iter().enumerate() {
                    let mut dot = 0.0;
                    for j in 0..hm {
                        dot += self.ineq_g.get(row_idx, j) * du[j];
                    }
                    if col < n {
                        dot += self.ineq_wx.get(row_idx, col);
                    }
                    rhs[ii] = dot;
                }
                let dlam = if let Some(ref chol) = m_aa_chol {
                    cholesky_solve_vec(chol, &rhs)?
                } else if let Some(ref mat) = m_aa {
                    let rhs_mat = DenseMat::from_row_major(na, 1, rhs)?;
                    let sol = solve_lu(mat, &rhs_mat)?;
                    (0..na).map(|i| sol.get(i, 0)).collect()
                } else {
                    Vec::new()
                };
                for (ii, &row_idx) in active.iter().enumerate() {
                    let dl = dlam[ii];
                    if dl != 0.0 {
                        for j in 0..m {
                            du[j] -= dl * self.h_inv_gt.get(j, row_idx);
                        }
                    }
                }
            }
            for j in 0..m {
                if !du[j].is_finite() {
                    return Err(ControlError::NumericalRange {
                        what: "MPC active-set sensitivity produced non-finite derivative",
                    });
                }
                jac.set(j, col, du[j]);
            }
        }
        Ok(jac)
    }

    fn compute_with_active(
        &self,
        x: &[f64],
        x_ref: &[f64],
        u_ref: &[f64],
    ) -> Result<(MpcSolveReport, Vec<usize>), ControlError> {
        let n = self.model.state_dim();
        let m = self.model.input_dim();
        if x.len() != n || x_ref.len() != n || u_ref.len() != m {
            return Err(ControlError::InvalidSample {
                what: "MPC compute vector length mismatch",
            });
        }
        if !x.iter().chain(x_ref).chain(u_ref).all(|v| v.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "MPC compute inputs must be finite",
            });
        }

        let dx0: Vec<f64> = x
            .iter()
            .zip(&self.model.x_eq)
            .map(|(a, b)| a - b)
            .collect();
        let dx_ref: Vec<f64> = x_ref
            .iter()
            .zip(&self.model.x_eq)
            .map(|(a, b)| a - b)
            .collect();
        let du_ref: Vec<f64> = u_ref
            .iter()
            .zip(&self.model.u_eq)
            .map(|(a, b)| a - b)
            .collect();

        let hm = self.horizon * m;

        // err_x = Phi * dx0 - X_ref
        let mut err_x = self.phi.mul_vec(&dx0)?;
        for k in 0..self.horizon {
            for i in 0..n {
                err_x[k * n + i] -= dx_ref[i];
            }
        }
        let mut u_ref_bar = vec![0.0; hm];
        for k in 0..self.horizon {
            for j in 0..m {
                u_ref_bar[k * m + j] = du_ref[j];
            }
        }
        // g = Gamma^T Q_bar (Phi dx0 - X_ref) - R_bar U_ref
        let g1 = self.gamma_t_qbar.mul_vec(&err_x)?;
        let g2 = self.r_bar.mul_vec(&u_ref_bar)?;
        let g: Vec<f64> = g1.iter().zip(&g2).map(|(a, b)| a - b).collect();

        // Unconstrained solution U_unc = -H^-1 g.
        let neg_g: Vec<f64> = g.iter().map(|v| -v).collect();
        let u_unc = cholesky_solve_vec(&self.hessian_chol, &neg_g)?;

        let p_ineq = self.ineq_g.rows();
        if p_ineq == 0 {
            let report = self.build_report(&dx0, &u_unc, 0, true, false, 0.0, 0.0, 0)?;
            return Ok((report, Vec::new()));
        }

        // w = w_const - W_x dx0
        let wx_dx0 = self.ineq_wx.mul_vec(&dx0)?;
        let w: Vec<f64> = self
            .ineq_w_const
            .iter()
            .zip(&wx_dx0)
            .map(|(a, b)| a - b)
            .collect();

        // d = w - G U_unc (slack at unconstrained optimum: negative means violated)
        let g_u_unc = self.ineq_g.mul_vec(&u_unc)?;
        let d: Vec<f64> = w.iter().zip(&g_u_unc).map(|(wi, gui)| wi - gui).collect();
        let unc_viol = d.iter().map(|&di| (-di).max(0.0)).fold(0.0_f64, f64::max);
        if unc_viol <= self.qp_tolerance {
            let report = self.build_report(&dx0, &u_unc, 0, true, false, unc_viol, 0.0, 0)?;
            return Ok((report, Vec::new()));
        }

        // Solve strictly convex QP via Goldfarb-Idnani (1983) dual active-set method
        // within the declared fixed iteration budget `max_qp_iterations`.
        // Every iterate maintains exact stationarity `u = u_unc - H^-1 G_A^T lam_A`,
        // dual feasibility `lam_A >= 0`, and active-set primal equality `G_A u = w_A`.
        let mut active: Vec<usize> = Vec::with_capacity(hm.min(p_ineq));
        let mut lam_active: Vec<f64> = Vec::with_capacity(hm.min(p_ineq));
        let mut u_cur = u_unc.clone();
        let mut iters = 0usize;
        let mut converged = false;
        let mut infeasible = false;
        let mut primal_viol: f64;

        let recompute_u =
            |act: &[usize], lam_a: &[f64], extra: Option<(usize, f64)>| -> Vec<f64> {
                let mut u = u_unc.clone();
                for (&row_idx, &lv) in act.iter().zip(lam_a) {
                    if lv != 0.0 {
                        for j in 0..hm {
                            u[j] -= lv * self.h_inv_gt.get(j, row_idx);
                        }
                    }
                }
                if let Some((row_idx, lv)) = extra {
                    if lv != 0.0 {
                        for j in 0..hm {
                            u[j] -= lv * self.h_inv_gt.get(j, row_idx);
                        }
                    }
                }
                u
            };

        let eval_violation = |u: &[f64], row: usize| -> f64 {
            let mut dot = 0.0;
            for j in 0..hm {
                dot += self.ineq_g.get(row, j) * u[j];
            }
            dot - w[row]
        };

        let mut pending_dual: Option<(usize, f64)> = None;

        'outer: while iters < self.max_qp_iterations {
            // 1. Find most violated inactive inequality constraint.
            let mut p_idx = None;
            let mut max_v = self.qp_tolerance;
            for i in 0..p_ineq {
                if active.contains(&i) {
                    continue;
                }
                let v = eval_violation(&u_cur, i);
                if v > max_v {
                    max_v = v;
                    p_idx = Some(i);
                }
            }
            let Some(p_row) = p_idx else {
                primal_viol = 0.0;
                for i in 0..p_ineq {
                    primal_viol = primal_viol.max(eval_violation(&u_cur, i));
                }
                converged = true;
                break 'outer;
            };

            // 2. Partial/full step loop to bring constraint `p_row` into the active set,
            //    tracking its accumulating dual multiplier `lam_p >= 0` across partial steps.
            let mut lam_p = 0.0_f64;
            loop {
                if iters >= self.max_qp_iterations {
                    if lam_p > 0.0 {
                        pending_dual = Some((p_row, lam_p));
                    }
                    break 'outer;
                }
                iters += 1;

                let na = active.len();
                // Solve M_AA r = M_{A, p_row} (response of active multipliers to +1 on lam_p).
                let r: Vec<f64> = if na == 0 {
                    Vec::new()
                } else {
                    let mut m_aa = DenseMat::zeros(na, na);
                    let mut rhs = DenseMat::zeros(na, 1);
                    for (ii, &ri) in active.iter().enumerate() {
                        rhs.set(ii, 0, self.dual_m.get(ri, p_row));
                        for (jj, &cj) in active.iter().enumerate() {
                            m_aa.set(ii, jj, self.dual_m.get(ri, cj));
                        }
                    }
                    if let Ok(chol) = cholesky(&m_aa) {
                        let rhs_vec: Vec<f64> = (0..na).map(|i| rhs.get(i, 0)).collect();
                        cholesky_solve_vec(&chol, &rhs_vec)?
                    } else {
                        let s = solve_lu(&m_aa, &rhs)?;
                        (0..na).map(|i| s.get(i, 0)).collect()
                    }
                };

                // Primal step direction z = H^-1 (g_p - G_A^T r).
                // When na >= hm, G_A already spans R^hm so z is mathematically 0.
                let mut gp_dot_z = 0.0;
                if na < hm {
                    let mut z = vec![0.0; hm];
                    for j in 0..hm {
                        let mut val = self.h_inv_gt.get(j, p_row);
                        for (k, &ak) in active.iter().enumerate() {
                            val -= r[k] * self.h_inv_gt.get(j, ak);
                        }
                        z[j] = val;
                    }
                    for j in 0..hm {
                        gp_dot_z += self.ineq_g.get(p_row, j) * z[j];
                    }
                }
                let m_pp = self.dual_m.get(p_row, p_row).abs().max(1.0);

                // Maximum dual step before an active multiplier reaches zero.
                let mut t1 = f64::INFINITY;
                let mut drop_pos = None;
                for (k, &rk) in r.iter().enumerate() {
                    if rk > 1e-13 {
                        let ratio = lam_active[k] / rk;
                        if ratio < t1 {
                            t1 = ratio;
                            drop_pos = Some(k);
                        }
                    }
                }

                // Full step to satisfy constraint `p_row`.
                let v_p = eval_violation(&u_cur, p_row);
                let t2 = if na < hm && gp_dot_z > 1e-11 * m_pp {
                    (v_p / gp_dot_z).max(0.0)
                } else {
                    f64::INFINITY
                };

                // Farkas certificate of primal infeasibility:
                // z == 0 (g_p = G_A^T r with r <= 0) while g_p^T u > w_p.
                if !t1.is_finite() && !t2.is_finite() {
                    infeasible = true;
                    break 'outer;
                }

                if t2 <= t1 {
                    // Full step: add `p_row` with accumulated multiplier `lam_p + t2`.
                    for (k, &rk) in r.iter().enumerate() {
                        lam_active[k] = (lam_active[k] - t2 * rk).max(0.0);
                    }
                    lam_p += t2;
                    active.push(p_row);
                    lam_active.push(lam_p);
                    pending_dual = None;
                    u_cur = recompute_u(&active, &lam_active, None);
                    break;
                }

                // Partial step: drop blocking constraint `drop_pos`, accumulate `lam_p += t1`,
                // and continue reducing violation on `p_row`.
                for (k, &rk) in r.iter().enumerate() {
                    lam_active[k] = (lam_active[k] - t1 * rk).max(0.0);
                }
                lam_p += t1;
                if let Some(pos) = drop_pos {
                    active.remove(pos);
                    lam_active.remove(pos);
                } else {
                    infeasible = true;
                    break 'outer;
                }
                u_cur = recompute_u(&active, &lam_active, Some((p_row, lam_p)));
                pending_dual = Some((p_row, lam_p));
            }
        }

        // Compute final primal violation across all constraints.
        primal_viol = 0.0;
        for i in 0..p_ineq {
            primal_viol = primal_viol.max(eval_violation(&u_cur, i));
        }
        if !infeasible && primal_viol <= self.qp_tolerance {
            converged = true;
        }

        // Compute rigorous duality gap P(u_feas) - D(lam) certifying
        // ||u_cur - u*||_2 <= sqrt(2 * gap / lambda_min(H)).
        // Note: L(u_cur, lam) = D(lam) identically because
        // grad P(u_cur) + G_A^T lam_A + g_p lam_p = 0.
        let eval_primal_obj = |u: &[f64]| -> Result<f64, ControlError> {
            let hu = self.hessian.mul_vec(u)?;
            let mut val = 0.0;
            for j in 0..hm {
                val += 0.5 * u[j] * hu[j] + g[j] * u[j];
            }
            Ok(val)
        };
        let dual_obj = {
            let p_u = eval_primal_obj(&u_cur)?;
            let mut compl = 0.0;
            for (&row_idx, &lv) in active.iter().zip(&lam_active) {
                compl += lv * eval_violation(&u_cur, row_idx);
            }
            if let Some((row_idx, lv)) = pending_dual {
                compl += lv * eval_violation(&u_cur, row_idx);
            }
            p_u + compl
        };

        let duality_gap = if infeasible {
            f64::INFINITY
        } else if primal_viol <= self.qp_tolerance {
            let mut raw = 0.0;
            for (&row_idx, &lv) in active.iter().zip(&lam_active) {
                raw += lv * (-eval_violation(&u_cur, row_idx)).max(0.0);
            }
            raw.max(0.0)
        } else {
            // Early budget termination: check simple primal-feasible witnesses to obtain
            // a mathematically rigorous upper bound P(u_feas) - D(lam) >= P(u*) - D(lam).
            let mut best_gap = f64::INFINITY;
            let zero_u = vec![0.0; hm];
            let mut box_u = u_cur.clone();
            for k in 0..self.horizon {
                for j in 0..m {
                    let (lo, hi) = self.input_bounds_delta[j];
                    box_u[k * m + j] = box_u[k * m + j].clamp(lo, hi);
                }
            }
            for cand in [&u_ref_bar, &zero_u, &box_u] {
                let mut v_max = 0.0_f64;
                for i in 0..p_ineq {
                    v_max = v_max.max(eval_violation(cand, i));
                }
                if v_max <= self.qp_tolerance {
                    let p_cand = eval_primal_obj(cand)?;
                    let gap = (p_cand - dual_obj).max(0.0);
                    if gap < best_gap {
                        best_gap = gap;
                    }
                }
            }
            best_gap
        };

        let active_constraints = lam_active.iter().filter(|&&v| v > 1e-10).count();
        let report = self.build_report(
            &dx0,
            &u_cur,
            iters,
            converged,
            infeasible,
            primal_viol,
            duality_gap,
            active_constraints,
        )?;
        Ok((report, active))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_report(
        &self,
        dx0: &[f64],
        u_sol: &[f64],
        qp_iterations: usize,
        converged: bool,
        infeasible: bool,
        primal_violation: f64,
        duality_gap: f64,
        active_constraints: usize,
    ) -> Result<MpcSolveReport, ControlError> {
        let n = self.model.state_dim();
        let m = self.model.input_dim();
        let mut horizon_controls = Vec::with_capacity(self.horizon);
        for k in 0..self.horizon {
            let mut uk = Vec::with_capacity(m);
            for j in 0..m {
                uk.push(self.model.u_eq[j] + u_sol[k * m + j]);
            }
            horizon_controls.push(uk);
        }
        let control = horizon_controls[0].clone();

        // Compute predicted state trajectory for named constraint checks.
        let phi_dx = self.phi.mul_vec(dx0)?;
        let gam_u = self.gamma.mul_vec(u_sol)?;
        let mut state_constraint_violations = Vec::with_capacity(self.state_constraints.len());
        for sc in &self.state_constraints {
            let mut max_v = 0.0_f64;
            for k in 0..self.horizon {
                let mut val = 0.0;
                for s in 0..n {
                    let x_ks = self.model.x_eq[s] + phi_dx[k * n + s] + gam_u[k * n + s];
                    val += sc.weights[s] * x_ks;
                }
                if sc.upper.is_finite() && val - sc.upper > max_v {
                    max_v = val - sc.upper;
                }
                if sc.lower.is_finite() && sc.lower - val > max_v {
                    max_v = sc.lower - val;
                }
            }
            state_constraint_violations.push((sc.name, max_v));
        }

        let optimizer_error_bound = if infeasible || !duality_gap.is_finite() {
            f64::INFINITY
        } else {
            det::sqrt((2.0 * duality_gap / self.hessian_min_eig).max(0.0))
        };

        Ok(MpcSolveReport {
            control,
            horizon_controls,
            qp_iterations,
            converged,
            infeasible,
            primal_violation,
            duality_gap,
            optimizer_error_bound,
            active_constraints,
            state_constraint_violations,
        })
    }
}
