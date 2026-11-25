//! Sparse port-Hamiltonian systems for blocks too large for dense `n × n` storage.
//!
//! Structure:
//! `dx/dt = (J - R) Q x + G u`, `y = G^T Q x`, `H(x) = 1/2 x^T Q x`
//! with sparse CSR operators `J` (skew-symmetric), `R` (symmetric PSD),
//! `Q` (symmetric PSD), and `G` (`n × m`).
//!
//! Structural admission validates finiteness, shapes, skew/symmetry in `O(nnz)`
//! via exact transpose merge, and positive semidefiniteness via an `O(nnz)`
//! Gershgorin certificate with sparse multifrontal LDL^T inertia fallback
//! (`fs_sparse::SymbolicLdlt`) — never allocating an `n × n` dense matrix.
//!
//! Midpoint discretization `x_1 - x_0 = dt ((J - R) Q x_mid + G u)` with
//! `x_mid = (x_0 + x_1) / 2` satisfies the discrete energy balance
//! `H(x_1) - H(x_0) = -dt e_mid^T R e_mid + dt u^T y_mid` identically to solver
//! tolerance and guarantees unconditional invertibility of the linear operator
//! `M(dt) = I - (dt / 2) (J - R) Q` for every `dt > 0`.

use core::fmt;

use fs_sparse::ops;
use fs_sparse::{Coo, Csr, DirectOrdering, LdltOptions, SparseApplyError, SymbolicLdlt};

use crate::{PSD_TOL, SYM_TOL, arithmetic_rounding_floor};

/// Typed refusal from sparse port-Hamiltonian admission, stepping, or Component
/// boundary validation.
#[derive(Debug, Clone, PartialEq)]
pub enum SparsePhsError {
    /// Cooperative cancellation requested before results were published.
    Cancelled,
    /// Matrix or vector shape mismatch or empty state space.
    Dimension {
        /// Which operand disagreed.
        what: &'static str,
    },
    /// A coefficient, state, input, or intermediate arithmetic value was non-finite.
    NonFinite {
        /// Which quantity was non-finite.
        what: &'static str,
    },
    /// `J`, `R`, or `Q` violated its required symmetry or skew-symmetry class.
    NotSymmetric {
        /// Which operator failed.
        what: &'static str,
    },
    /// `R` or `Q` failed positive-semidefiniteness admission or runtime dissipation sign.
    NotPsd {
        /// Which operator failed.
        what: &'static str,
    },
    /// Sparse LDL^T structural admission failed.
    Factor {
        /// Underlying factorization diagnostic.
        detail: String,
    },
    /// Invalid port layout or Component port metadata.
    PortContract {
        /// Underlying contract diagnostic.
        detail: String,
    },
    /// Invalid solve configuration, step duration, temperature, or buffer argument.
    Invalid {
        /// Rejected argument or invariant.
        what: &'static str,
    },
    /// Matrix-free Krylov solve failed to reach its required residual bound.
    SolveDidNotConverge {
        /// Achieved relative residual norm.
        residual: f64,
        /// Required relative residual tolerance.
        tolerance: f64,
    },
    /// Discrete First Law balance defect exceeded equation-residual and rounding bounds.
    Balance {
        /// `supplied - dissipated - delta_h` [J].
        defect_j: f64,
        /// Allowed equation-work plus rounding bound [J].
        tolerance_j: f64,
    },
}

impl fmt::Display for SparsePhsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("sparse port-Hamiltonian operation cancelled"),
            Self::Dimension { what } => {
                write!(f, "sparse port-Hamiltonian dimension mismatch: {what}")
            }
            Self::NonFinite { what } => {
                write!(f, "sparse port-Hamiltonian non-finite value: {what}")
            }
            Self::NotSymmetric { what } => {
                write!(f, "sparse port-Hamiltonian {what} violates its symmetry class")
            }
            Self::NotPsd { what } => {
                write!(f, "sparse port-Hamiltonian {what} is not positive semidefinite")
            }
            Self::Factor { detail } => {
                write!(f, "sparse port-Hamiltonian sparse admission failed: {detail}")
            }
            Self::PortContract { detail } => {
                write!(f, "sparse port-Hamiltonian port contract refused: {detail}")
            }
            Self::Invalid { what } => write!(f, "sparse port-Hamiltonian refused: {what}"),
            Self::SolveDidNotConverge {
                residual,
                tolerance,
            } => write!(
                f,
                "sparse port-Hamiltonian linear solve did not converge: residual {residual:.3e} > tolerance {tolerance:.3e}"
            ),
            Self::Balance {
                defect_j,
                tolerance_j,
            } => write!(
                f,
                "sparse port-Hamiltonian energy balance defect {defect_j:.3e} J exceeds {tolerance_j:.3e} J"
            ),
        }
    }
}

impl std::error::Error for SparsePhsError {}

/// Controls for the matrix-free Krylov solves of a [`SparsePortHamiltonian`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparsePhsSolveConfig {
    /// GMRES/FGMRES restart subspace size (`>= 1`).
    pub restart: usize,
    /// Maximum restart cycles per linear solve (`>= 1`).
    pub max_cycles: usize,
    /// Admitted Euclidean relative residual ceiling for `M(dt) dx = rhs`.
    pub tolerance: f64,
}

impl Default for SparsePhsSolveConfig {
    fn default() -> Self {
        Self {
            restart: 32,
            max_cycles: 64,
            tolerance: 1.0e-12,
        }
    }
}

impl SparsePhsSolveConfig {
    /// Validate solver budgets and tolerances.
    ///
    /// # Errors
    /// [`SparsePhsError::Invalid`] if any budget is zero or tolerance is non-positive/non-finite.
    pub fn validate(&self) -> Result<(), SparsePhsError> {
        if self.restart == 0
            || self.max_cycles == 0
            || !(self.tolerance.is_finite() && self.tolerance > 0.0)
        {
            return Err(SparsePhsError::Invalid {
                what: "positive Krylov restart, cycle budget, and finite tolerance required",
            });
        }
        Ok(())
    }
}

/// Admitted sparse quadratic port-Hamiltonian system:
/// `dx/dt = (J - R) Q x + G u`, `y = G^T Q x`, `H(x) = 1/2 x^T Q x`.
#[derive(Debug, Clone, PartialEq)]
pub struct SparsePortHamiltonian {
    n: usize,
    m: usize,
    j: Csr,
    jt: Csr,
    r: Csr,
    rt: Csr,
    q: Csr,
    qt: Csr,
    g: Csr,
    gt: Csr,
}

impl SparsePortHamiltonian {
    /// Admit a sparse quadratic port-Hamiltonian system from canonical CSR matrices.
    ///
    /// Every matrix is checked for finite entries and shape compatibility;
    /// `J` is verified skew-symmetric, `R` and `Q` are verified symmetric
    /// positive semidefinite without constructing any dense `n × n` matrix.
    ///
    /// # Errors
    /// Returns [`SparsePhsError`] on shape, finiteness, symmetry, or PSD failure.
    pub fn new(j: Csr, r: Csr, q: Csr, g: Csr) -> Result<Self, SparsePhsError> {
        let n = j.nrows();
        let m = g.ncols();
        if n == 0 {
            return Err(SparsePhsError::Dimension {
                what: "state dimension n must be positive",
            });
        }
        if j.ncols() != n
            || r.nrows() != n
            || r.ncols() != n
            || q.nrows() != n
            || q.ncols() != n
            || g.nrows() != n
        {
            return Err(SparsePhsError::Dimension {
                what: "J, R, Q must be n×n and G must be n×m",
            });
        }
        check_csr_finite(&j, "J")?;
        check_csr_finite(&r, "R")?;
        check_csr_finite(&q, "Q")?;
        check_csr_finite(&g, "G")?;

        let jt = ops::transpose(&j);
        let rt = ops::transpose(&r);
        let qt = ops::transpose(&q);
        let gt = ops::transpose(&g);

        require_sparse_skew(&j, &jt, "J")?;
        require_sparse_symmetric(&r, &rt, "R")?;
        require_sparse_symmetric(&q, &qt, "Q")?;
        require_sparse_psd(&r, "R")?;
        require_sparse_psd(&q, "Q")?;

        Ok(Self {
            n,
            m,
            j,
            jt,
            r,
            rt,
            q,
            qt,
            g,
            gt,
        })
    }

    /// Construct an admitted [`SparsePortHamiltonian`] from row-major dense slices
    /// (skipping exact zeros into canonical CSR before running sparse admission).
    ///
    /// Intended for small models, fixtures, and sparse-vs-dense parity checks.
    ///
    /// # Errors
    /// Refuses mismatched dense slice lengths or any structural admission violation.
    pub fn from_dense(
        n: usize,
        m: usize,
        j: &[f64],
        r: &[f64],
        q: &[f64],
        g: &[f64],
    ) -> Result<Self, SparsePhsError> {
        let square = n.checked_mul(n).ok_or(SparsePhsError::Dimension {
            what: "n*n overflows usize",
        })?;
        let rect = n.checked_mul(m).ok_or(SparsePhsError::Dimension {
            what: "n*m overflows usize",
        })?;
        if n == 0 || j.len() != square || r.len() != square || q.len() != square || g.len() != rect
        {
            return Err(SparsePhsError::Dimension {
                what: "dense slice length mismatch",
            });
        }
        let j_csr = dense_to_csr(n, n, j, "J")?;
        let r_csr = dense_to_csr(n, n, r, "R")?;
        let q_csr = dense_to_csr(n, n, q, "Q")?;
        let g_csr = dense_to_csr(n, m, g, "G")?;
        Self::new(j_csr, r_csr, q_csr, g_csr)
    }

    /// State dimension `n`.
    #[must_use]
    pub const fn state_dim(&self) -> usize {
        self.n
    }

    /// Power-port dimension `m`.
    #[must_use]
    pub const fn port_dim(&self) -> usize {
        self.m
    }

    /// Skew-symmetric interconnection matrix `J` (`n × n`).
    #[must_use]
    pub fn j(&self) -> &Csr {
        &self.j
    }

    /// Symmetric PSD dissipation matrix `R` (`n × n`).
    #[must_use]
    pub fn r(&self) -> &Csr {
        &self.r
    }

    /// Symmetric PSD quadratic energy matrix `Q` (`n × n`).
    #[must_use]
    pub fn q(&self) -> &Csr {
        &self.q
    }

    /// Port input matrix `G` (`n × m`).
    #[must_use]
    pub fn g(&self) -> &Csr {
        &self.g
    }

    /// Precomputed transpose `G^T` (`m × n`).
    #[must_use]
    pub fn gt(&self) -> &Csr {
        &self.gt
    }

    /// Stored nonzeros across the primary sparse operators `(J, R, Q, G)`.
    #[must_use]
    pub fn nnz_total(&self) -> usize {
        self.j.nnz() + self.r.nnz() + self.q.nnz() + self.g.nnz()
    }

    /// Evaluate stored quadratic energy `H(x) = 1/2 x^T Q x` [J].
    ///
    /// # Errors
    /// Refuses wrong state length or non-finite state/energy values.
    pub fn hamiltonian(&self, x: &[f64]) -> Result<f64, SparsePhsError> {
        check_vec(x, self.n, "state")?;
        let mut qx = vec![0.0; self.n];
        self.q.spmv(x, &mut qx);
        let mut acc = 0.0;
        for (&xi, &qxi) in x.iter().zip(&qx) {
            acc = xi.mul_add(qxi, acc);
        }
        let energy = 0.5 * acc;
        if !energy.is_finite() {
            return Err(SparsePhsError::NonFinite {
                what: "Hamiltonian H(x)",
            });
        }
        Ok(energy)
    }

    /// Cancellation-stable polarized energy difference `H(new) - H(old)` [J].
    ///
    /// Uses `H(b) - H(a) = 1/2 [(b - a)^T Q (b + a) + a^T (Q - Q^T) b]`, which
    /// avoids catastrophic cancellation between nearly equal endpoint energies
    /// while remaining exact for any admitted tiny rounding asymmetry in `Q`.
    ///
    /// # Errors
    /// Refuses wrong lengths or non-finite states/energy difference.
    pub fn delta_hamiltonian_polarized(
        &self,
        old: &[f64],
        new: &[f64],
    ) -> Result<f64, SparsePhsError> {
        check_vec(old, self.n, "accepted state")?;
        check_vec(new, self.n, "candidate state")?;
        let mut dx = vec![0.0; self.n];
        let mut xsum = vec![0.0; self.n];
        for i in 0..self.n {
            dx[i] = new[i] - old[i];
            xsum[i] = new[i] + old[i];
        }
        let mut q_xsum = vec![0.0; self.n];
        self.q.spmv(&xsum, &mut q_xsum);
        let mut q_new = vec![0.0; self.n];
        let mut qt_new = vec![0.0; self.n];
        self.q.spmv(new, &mut q_new);
        self.qt.spmv(new, &mut qt_new);

        let mut sym_term = 0.0;
        let mut asym_term = 0.0;
        for i in 0..self.n {
            sym_term = dx[i].mul_add(q_xsum[i], sym_term);
            asym_term = old[i].mul_add(q_new[i] - qt_new[i], asym_term);
        }
        let delta = 0.5 * (sym_term + asym_term);
        if !delta.is_finite() {
            return Err(SparsePhsError::NonFinite {
                what: "polarized energy change",
            });
        }
        Ok(delta)
    }

    /// Write effort `e = Q x` into `effort`.
    ///
    /// # Errors
    /// Refuses mismatched dimensions or non-finite inputs/outputs.
    pub fn effort_into(&self, x: &[f64], effort: &mut [f64]) -> Result<(), SparsePhsError> {
        check_vec(x, self.n, "state")?;
        check_len(effort, self.n, "effort")?;
        self.q.spmv(x, effort);
        check_finite(effort, "effort")
    }

    /// Write transposed effort action `out = Q^T v`.
    ///
    /// # Errors
    /// Refuses mismatched dimensions or non-finite inputs/outputs.
    pub fn effort_transpose_into(&self, v: &[f64], out: &mut [f64]) -> Result<(), SparsePhsError> {
        check_vec(v, self.n, "vector")?;
        check_len(out, self.n, "Q^T output")?;
        self.qt.spmv(v, out);
        check_finite(out, "Q^T output")
    }

    /// Write port output `y = G^T effort` into `output`.
    ///
    /// # Errors
    /// Refuses mismatched dimensions or non-finite values.
    pub fn output_from_effort_into(
        &self,
        effort: &[f64],
        output: &mut [f64],
    ) -> Result<(), SparsePhsError> {
        check_vec(effort, self.n, "effort")?;
        check_len(output, self.m, "port output")?;
        self.gt.spmv(effort, output);
        check_finite(output, "port output")
    }

    /// Write port input force `out = G u`.
    ///
    /// # Errors
    /// Refuses mismatched dimensions or non-finite values.
    pub fn input_map_into(&self, u: &[f64], out: &mut [f64]) -> Result<(), SparsePhsError> {
        check_vec(u, self.m, "port input")?;
        check_len(out, self.n, "G*u output")?;
        self.g.spmv(u, out);
        check_finite(out, "G*u output")
    }

    /// Write `out = (J - R) effort`.
    ///
    /// # Errors
    /// Refuses mismatched dimensions or non-finite values.
    pub fn apply_j_minus_r(&self, effort: &[f64], out: &mut [f64]) -> Result<(), SparsePhsError> {
        check_vec(effort, self.n, "effort")?;
        check_len(out, self.n, "(J-R)e output")?;
        let mut r_e = vec![0.0; self.n];
        self.j.spmv(effort, out);
        self.r.spmv(effort, &mut r_e);
        for (o, &re) in out.iter_mut().zip(&r_e) {
            *o -= re;
        }
        check_finite(out, "(J-R)e output")
    }

    /// Write `out = (J^T - R^T) w`.
    ///
    /// # Errors
    /// Refuses mismatched dimensions or non-finite values.
    pub fn apply_jt_minus_rt(&self, w: &[f64], out: &mut [f64]) -> Result<(), SparsePhsError> {
        check_vec(w, self.n, "cotangent")?;
        check_len(out, self.n, "(J^T-R^T)w output")?;
        let mut rt_w = vec![0.0; self.n];
        self.jt.spmv(w, out);
        self.rt.spmv(w, &mut rt_w);
        for (o, &rtw) in out.iter_mut().zip(&rt_w) {
            *o -= rtw;
        }
        check_finite(out, "(J^T-R^T)w output")
    }

    /// Write `out = (R + R^T) effort` (the exact gradient of `e^T R e`).
    ///
    /// # Errors
    /// Refuses mismatched dimensions or non-finite values.
    pub fn apply_r_plus_rt(&self, effort: &[f64], out: &mut [f64]) -> Result<(), SparsePhsError> {
        check_vec(effort, self.n, "effort")?;
        check_len(out, self.n, "(R+R^T)e output")?;
        let mut rt_e = vec![0.0; self.n];
        self.r.spmv(effort, out);
        self.rt.spmv(effort, &mut rt_e);
        for (o, &rte) in out.iter_mut().zip(&rt_e) {
            *o += rte;
        }
        check_finite(out, "(R+R^T)e output")
    }

    /// Physical dissipation rate `e^T R e >= 0` [W].
    ///
    /// A tiny negative value strictly within floating-point rounding of a zero
    /// eigenvalue of `R` is clamped to `0.0`; a negative rate beyond the
    /// rounding floor refuses as [`SparsePhsError::NotPsd`].
    ///
    /// # Errors
    /// Refuses wrong length, non-finite arithmetic, or negative dissipation beyond rounding.
    pub fn dissipation_rate(&self, effort: &[f64]) -> Result<f64, SparsePhsError> {
        check_vec(effort, self.n, "effort")?;
        let mut re = vec![0.0; self.n];
        self.r.spmv(effort, &mut re);
        let mut rate = 0.0;
        let mut abs_magnitude = 0.0;
        for (row, (&ei, &rei)) in effort.iter().zip(&re).enumerate() {
            rate = ei.mul_add(rei, rate);
            let (cols, vals) = self.r.row(row);
            let mut row_abs = 0.0;
            for (&c, &v) in cols.iter().zip(vals) {
                row_abs = v.abs().mul_add(effort[c].abs(), row_abs);
            }
            abs_magnitude = ei.abs().mul_add(row_abs, abs_magnitude);
        }
        if !rate.is_finite() || !abs_magnitude.is_finite() {
            return Err(SparsePhsError::NonFinite {
                what: "dissipation rate",
            });
        }
        let floor = arithmetic_rounding_floor(16_usize.saturating_add(self.n.saturating_mul(4)), abs_magnitude);
        if rate < -floor {
            return Err(SparsePhsError::NotPsd { what: "R" });
        }
        Ok(rate.max(0.0))
    }

    /// Upper bound on port work terms `sum_{i,j} |G_{i,j} * e_i * u_j * dt|` for
    /// rounding-floor accounting under opposing port cancellation.
    ///
    /// # Errors
    /// Refuses wrong dimensions or non-finite values.
    pub fn port_work_magnitude(
        &self,
        effort: &[f64],
        u: &[f64],
        dt_s: f64,
    ) -> Result<f64, SparsePhsError> {
        check_vec(effort, self.n, "effort")?;
        check_vec(u, self.m, "port input")?;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(SparsePhsError::Invalid {
                what: "positive finite dt_s required",
            });
        }
        let mut total = 0.0;
        for (row, &ei) in effort.iter().enumerate() {
            let (cols, vals) = self.g.row(row);
            for (&col, &gij) in cols.iter().zip(vals) {
                total += ((gij * ei) * u[col] * dt_s).abs();
            }
        }
        if !total.is_finite() {
            return Err(SparsePhsError::NonFinite {
                what: "port work magnitude",
            });
        }
        Ok(total)
    }

    /// Compute the midpoint step right-hand side `rhs = dt * ((J - R) Q x_0 + G u)`
    /// for `M(dt) dx = rhs`, where `x_1 = x_0 + dx`.
    ///
    /// # Errors
    /// Refuses invalid dimensions, non-positive `dt_s`, or non-finite values.
    pub fn midpoint_rhs(
        &self,
        old: &[f64],
        dt_s: f64,
        u: &[f64],
        rhs: &mut [f64],
    ) -> Result<(), SparsePhsError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(SparsePhsError::Invalid {
                what: "positive finite dt_s required",
            });
        }
        check_vec(old, self.n, "accepted state")?;
        check_vec(u, self.m, "port input")?;
        check_len(rhs, self.n, "midpoint RHS")?;
        let mut e0 = vec![0.0; self.n];
        let mut jr_e0 = vec![0.0; self.n];
        let mut gu = vec![0.0; self.n];
        self.effort_into(old, &mut e0)?;
        self.apply_j_minus_r(&e0, &mut jr_e0)?;
        self.input_map_into(u, &mut gu)?;
        for i in 0..self.n {
            rhs[i] = dt_s * (jr_e0[i] + gu[i]);
        }
        check_finite(rhs, "midpoint RHS")
    }

    /// Evaluate the midpoint stage residual
    /// `r(x_1) = (x_1 - x_0) - dt * ((J - R) Q ((x_0 + x_1)/2) + G u)`.
    ///
    /// # Errors
    /// Refuses invalid dimensions, non-positive `dt_s`, or non-finite values.
    pub fn midpoint_residual(
        &self,
        old: &[f64],
        next: &[f64],
        dt_s: f64,
        u: &[f64],
        residual: &mut [f64],
    ) -> Result<(), SparsePhsError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(SparsePhsError::Invalid {
                what: "positive finite dt_s required",
            });
        }
        check_vec(old, self.n, "accepted state")?;
        check_vec(next, self.n, "candidate state")?;
        check_vec(u, self.m, "port input")?;
        check_len(residual, self.n, "midpoint residual")?;
        let mid: Vec<f64> = old.iter().zip(next).map(|(&a, &b)| 0.5 * (a + b)).collect();
        let mut e_mid = vec![0.0; self.n];
        let mut jr_e = vec![0.0; self.n];
        let mut gu = vec![0.0; self.n];
        self.effort_into(&mid, &mut e_mid)?;
        self.apply_j_minus_r(&e_mid, &mut jr_e)?;
        self.input_map_into(u, &mut gu)?;
        for i in 0..self.n {
            residual[i] = (next[i] - old[i]) - dt_s * (jr_e[i] + gu[i]);
        }
        check_finite(residual, "midpoint residual")
    }

    /// Apply the linear midpoint operator `out = [I - (dt / 2) (J - R) Q] v`,
    /// polling `cancelled` inside every sparse SpMV.
    ///
    /// # Errors
    /// Refuses cancellation, invalid dimensions, non-positive `dt_s`, or non-finite values.
    pub fn apply_midpoint_operator(
        &self,
        dt_s: f64,
        v: &[f64],
        out: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), SparsePhsError> {
        if cancelled() {
            return Err(SparsePhsError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(SparsePhsError::Invalid {
                what: "positive finite dt_s required",
            });
        }
        check_vec(v, self.n, "operator input")?;
        check_len(out, self.n, "operator output")?;
        let mut qv = vec![0.0; self.n];
        let mut j_qv = vec![0.0; self.n];
        let mut r_qv = vec![0.0; self.n];
        spmv_checked(&self.q, v, &mut qv, &mut cancelled)?;
        spmv_checked(&self.j, &qv, &mut j_qv, &mut cancelled)?;
        spmv_checked(&self.r, &qv, &mut r_qv, &mut cancelled)?;
        let half_dt = 0.5 * dt_s;
        let mut staged = vec![0.0; self.n];
        for i in 0..self.n {
            staged[i] = v[i] - half_dt * (j_qv[i] - r_qv[i]);
        }
        check_finite(&staged, "midpoint operator output")?;
        if cancelled() {
            return Err(SparsePhsError::Cancelled);
        }
        out.copy_from_slice(&staged);
        Ok(())
    }

    /// Apply the exact transpose `out = [I - (dt / 2) Q^T (J^T - R^T)] w`,
    /// polling `cancelled` inside every sparse SpMV.
    ///
    /// # Errors
    /// Refuses cancellation, invalid dimensions, non-positive `dt_s`, or non-finite values.
    pub fn apply_midpoint_operator_transpose(
        &self,
        dt_s: f64,
        w: &[f64],
        out: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), SparsePhsError> {
        if cancelled() {
            return Err(SparsePhsError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(SparsePhsError::Invalid {
                what: "positive finite dt_s required",
            });
        }
        check_vec(w, self.n, "transpose operator input")?;
        check_len(out, self.n, "transpose operator output")?;
        let mut jt_w = vec![0.0; self.n];
        let mut rt_w = vec![0.0; self.n];
        let mut diff = vec![0.0; self.n];
        let mut qt_diff = vec![0.0; self.n];
        spmv_checked(&self.jt, w, &mut jt_w, &mut cancelled)?;
        spmv_checked(&self.rt, w, &mut rt_w, &mut cancelled)?;
        for i in 0..self.n {
            diff[i] = jt_w[i] - rt_w[i];
        }
        spmv_checked(&self.qt, &diff, &mut qt_diff, &mut cancelled)?;
        let half_dt = 0.5 * dt_s;
        let mut staged = vec![0.0; self.n];
        for i in 0..self.n {
            staged[i] = w[i] - half_dt * qt_diff[i];
        }
        check_finite(&staged, "midpoint transpose operator output")?;
        if cancelled() {
            return Err(SparsePhsError::Cancelled);
        }
        out.copy_from_slice(&staged);
        Ok(())
    }

    /// Deterministic snapshot identity words covering dimensions and all four
    /// canonical CSR matrices `(J, R, Q, G)`.
    pub fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            u64::from_le_bytes(*b"sphsv001"),
            self.n as u64,
            self.m as u64,
        ]);
        for matrix in [&self.j, &self.r, &self.q, &self.g] {
            words.push(matrix.nrows() as u64);
            words.push(matrix.ncols() as u64);
            words.push(matrix.nnz() as u64);
            for row in 0..matrix.nrows() {
                let (cols, vals) = matrix.row(row);
                words.push(cols.len() as u64);
                for (&col, &val) in cols.iter().zip(vals) {
                    words.push(col as u64);
                    words.push(val.to_bits());
                }
            }
        }
    }
}

fn spmv_checked(
    matrix: &Csr,
    x: &[f64],
    y: &mut [f64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), SparsePhsError> {
    matrix
        .spmv_with_checkpoint(x, y, || if cancelled() { Err(()) } else { Ok(()) })
        .map_err(|error| match error {
            SparseApplyError::Interrupted(()) => SparsePhsError::Cancelled,
            SparseApplyError::DimensionOverflow => SparsePhsError::Dimension {
                what: "sparse apply dimension overflow",
            },
            SparseApplyError::DimensionMismatch { .. } => SparsePhsError::Dimension {
                what: "sparse apply buffer mismatch",
            },
            SparseApplyError::Allocation => SparsePhsError::Invalid {
                what: "sparse apply scratch allocation refused",
            },
        })
}

fn check_len(slice: &[f64], expected: usize, what: &'static str) -> Result<(), SparsePhsError> {
    if slice.len() != expected {
        return Err(SparsePhsError::Dimension { what });
    }
    Ok(())
}

fn check_finite(slice: &[f64], what: &'static str) -> Result<(), SparsePhsError> {
    if slice.iter().any(|value| !value.is_finite()) {
        return Err(SparsePhsError::NonFinite { what });
    }
    Ok(())
}

fn check_vec(slice: &[f64], expected: usize, what: &'static str) -> Result<(), SparsePhsError> {
    check_len(slice, expected, what)?;
    check_finite(slice, what)
}

fn dense_to_csr(
    nrows: usize,
    ncols: usize,
    dense: &[f64],
    what: &'static str,
) -> Result<Csr, SparsePhsError> {
    let mut coo = Coo::new(nrows, ncols);
    for r in 0..nrows {
        for c in 0..ncols {
            let value = dense[r * ncols + c];
            if !value.is_finite() {
                return Err(SparsePhsError::NonFinite { what });
            }
            if value != 0.0 {
                coo.push(r, c, value);
            }
        }
    }
    Ok(coo.assemble())
}

fn check_csr_finite(matrix: &Csr, what: &'static str) -> Result<(), SparsePhsError> {
    for row in 0..matrix.nrows() {
        let (_, vals) = matrix.row(row);
        if vals.iter().any(|value| !value.is_finite()) {
            return Err(SparsePhsError::NonFinite { what });
        }
    }
    Ok(())
}

fn sparse_scale(matrix: &Csr) -> f64 {
    let mut max_abs = 0.0_f64;
    for row in 0..matrix.nrows() {
        for &val in matrix.row(row).1 {
            max_abs = max_abs.max(val.abs());
        }
    }
    max_abs
}

fn require_sparse_skew(a: &Csr, at: &Csr, what: &'static str) -> Result<(), SparsePhsError> {
    let scale = sparse_scale(a);
    if scale == 0.0 {
        return Ok(());
    }
    let tol = SYM_TOL * scale;
    for r in 0..a.nrows() {
        let (ca, va) = a.row(r);
        let (cb, vb) = at.row(r);
        let (mut i, mut j) = (0usize, 0usize);
        while i < ca.len() || j < cb.len() {
            let next_a = ca.get(i).copied().unwrap_or(usize::MAX);
            let next_b = cb.get(j).copied().unwrap_or(usize::MAX);
            let col = next_a.min(next_b);
            let xa = if next_a == col {
                let v = va[i];
                i += 1;
                v
            } else {
                0.0
            };
            let xb = if next_b == col {
                let v = vb[j];
                j += 1;
                v
            } else {
                0.0
            };
            if (xa + xb).abs() > tol {
                return Err(SparsePhsError::NotSymmetric { what });
            }
        }
    }
    Ok(())
}

fn require_sparse_symmetric(a: &Csr, at: &Csr, what: &'static str) -> Result<(), SparsePhsError> {
    let scale = sparse_scale(a);
    if scale == 0.0 {
        return Ok(());
    }
    let tol = SYM_TOL * scale;
    for r in 0..a.nrows() {
        let (ca, va) = a.row(r);
        let (cb, vb) = at.row(r);
        let (mut i, mut j) = (0usize, 0usize);
        while i < ca.len() || j < cb.len() {
            let next_a = ca.get(i).copied().unwrap_or(usize::MAX);
            let next_b = cb.get(j).copied().unwrap_or(usize::MAX);
            let col = next_a.min(next_b);
            let xa = if next_a == col {
                let v = va[i];
                i += 1;
                v
            } else {
                0.0
            };
            let xb = if next_b == col {
                let v = vb[j];
                j += 1;
                v
            } else {
                0.0
            };
            if (xa - xb).abs() > tol {
                return Err(SparsePhsError::NotSymmetric { what });
            }
        }
    }
    Ok(())
}

fn require_sparse_psd(a: &Csr, what: &'static str) -> Result<(), SparsePhsError> {
    let scale = sparse_scale(a);
    if scale == 0.0 {
        return Ok(());
    }
    let n = a.nrows();
    let tol = PSD_TOL * scale;

    // O(nnz) Gershgorin fast-path: diagonal negativity immediately proves
    // non-PSD (e_r^T A e_r < -tol), while diagonal dominance immediately
    // proves all eigenvalues >= -tol with zero factorization.
    let mut gershgorin_min = f64::INFINITY;
    for r in 0..n {
        let (cols, vals) = a.row(r);
        let mut diag = 0.0;
        let mut off_abs = 0.0;
        for (&c, &v) in cols.iter().zip(vals) {
            if c == r {
                diag = v;
            } else {
                off_abs += v.abs();
            }
        }
        if diag < -tol {
            return Err(SparsePhsError::NotPsd { what });
        }
        gershgorin_min = gershgorin_min.min(diag - off_abs);
    }
    if gershgorin_min >= -tol {
        return Ok(());
    }

    // General sparse symmetric PSD certificate via Sylvester inertia on
    // symmetrize(A) + 2 * PSD_TOL * scale * I using sparse multifrontal LDL^T.
    // Every genuinely PSD matrix has all shifted eigenvalues >= +PSD_TOL*scale
    // (well above LDL^T zero_pivot_rel ~ 5.7e-14*scale) and inertia.negative == 0.
    let sym = ops::symmetrize(a);
    let shift = 2.0 * tol;
    let shifted = add_diagonal_shift(&sym, shift);
    let symbolic = SymbolicLdlt::analyze(&shifted, DirectOrdering::Amd).map_err(|error| {
        SparsePhsError::Factor {
            detail: format!("{what} symbolic analysis: {error}"),
        }
    })?;
    let factor = symbolic
        .factor(&shifted, &LdltOptions::default())
        .map_err(|error| match error {
            fs_sparse::LdltError::PivotBreakdown { .. } => SparsePhsError::NotPsd { what },
            other => SparsePhsError::Factor {
                detail: format!("{what} numeric factorization: {other}"),
            },
        })?;
    if factor.inertia().negative > 0 {
        return Err(SparsePhsError::NotPsd { what });
    }
    Ok(())
}

fn add_diagonal_shift(a: &Csr, shift: f64) -> Csr {
    let n = a.nrows();
    let mut coo = Coo::new(n, n);
    for r in 0..n {
        let (cols, vals) = a.row(r);
        let mut saw_diag = false;
        for (&c, &v) in cols.iter().zip(vals) {
            if c == r {
                coo.push(r, c, v + shift);
                saw_diag = true;
            } else {
                coo.push(r, c, v);
            }
        }
        if !saw_diag {
            coo.push(r, r, shift);
        }
    }
    coo.assemble()
}
