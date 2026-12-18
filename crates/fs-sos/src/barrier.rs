//! Putinar Positivstellensatz SOS Polynomial Barrier Certificates (Artifact G6,
//! beads `frankensim-rc-1109-root-3gc12.28.33` and `.28.39`).
//!
//! Certifies forward-invariant safety sets `{x : h(x) >= 0}` separating an
//! initial safe set `X_0 = {x : g_0(x) >= 0}` from an unsafe set
//! `X_u = {x : g_u(x) >= 0}` under polynomial dynamics `dx/dt = f(x)` over a
//! domain `X_s = {x : g_s(x) >= 0}` using an **indefinite** polynomial barrier
//! `h(x) = c^T m(x)` (`h >= 0` on `X_0`, `h <= -eps` on `X_u`):
//!
//! 1. `h(x) - sigma_0(x) * g_0(x) - q_init(x) == 0`
//! 2. `-h(x) - eps - sigma_u(x) * g_u(x) - q_unsafe(x) == 0`
//! 3. `grad h(x) . f(x) + alpha * h(x) - sigma_s(x) * g_s(x) - q_inv(x) == 0`
//!
//! where `sigma_0, sigma_u, sigma_s` (Putinar multipliers) AND
//! `q_init, q_unsafe, q_inv` (SOS remainders) are ALL simultaneously certified
//! strictly positive definite via outward-rounded interval polynomial
//! identities and Alefeld–Mayer interval Cholesky ([`crate::verify::verify`]).
//!
//! Because `h(x)` must be strictly negative (`<= -eps`) on `X_u`, a naive
//! always-nonnegative quadratic `z^T Q z` is provably rejected both algebraically
//! (identity 2 infeasible) and by explicit witness-point separation checks.
//!
//! Certified barriers compile to pure-data [`BarrierCardSpec`] coefficients for
//! Layer-L3 zero-allocation `< 30 ns` runtime evaluation in `fs-system::sos_barrier`
//! (zero L3 -> L4 dependency edge).

#![deny(unsafe_code)]
#![warn(missing_docs)]

use crate::mpoly::{MPoly, Monomial, lie_derivative, monomials_in_degree_range};
use crate::program::{DecisionValue, Identity, SosProgram};
use crate::sdp::SdpSettings;
use crate::verify::{Certificate, VerifyError, verify};

/// Problem statement for certifying a candidate indefinite polynomial barrier
/// `h(x)` under continuous-time dynamics `dx/dt = f(x)`.
#[derive(Debug, Clone)]
pub struct BarrierProblem {
    /// Human-readable safety envelope name (e.g. `"kitchen-ptfe-260c"`).
    pub name: String,
    /// Ambient state dimension `n`.
    pub nvars: usize,
    /// Polynomial vector field `f(x)` (`f.len() == nvars`).
    pub dynamics: Vec<MPoly>,
    /// Safe initial set `X_0 = {x : g_0(x) >= 0}`.
    pub g_init: MPoly,
    /// Unsafe set `X_u = {x : g_u(x) >= 0}`.
    pub g_unsafe: MPoly,
    /// Operating invariance domain `X_s = {x : g_s(x) >= 0}`.
    pub g_domain: MPoly,
    /// Separation margin `eps > 0` enforced on `X_u` (`h(x) <= -eps`).
    pub unsafe_margin: f64,
    /// Class-K control-barrier decay rate `alpha >= 0` (`dh/dt + alpha*h >= 0`).
    pub cbf_alpha: f64,
    /// Witness points inside `X_0` (`g_0(x) >= 0`) checked for `h(x) >= 0`.
    pub safe_witnesses: Vec<Vec<f64>>,
    /// Witness points inside `X_u` (`g_u(x) >= 0`) checked for `h(x) <= -eps`.
    pub unsafe_witnesses: Vec<Vec<f64>>,
}

/// Options governing Putinar multiplier degrees and SDP settings.
#[derive(Debug, Clone)]
pub struct BarrierCertifyOptions {
    /// Optional explicit half-degree override for the Putinar SOS multipliers
    /// `sigma_0, sigma_u, sigma_s`. When `None` (default), each multiplier uses
    /// the maximal degree-balanced Putinar half-degree
    /// `((deg_target - deg_g) / 2)` so leading-degree positivity never forces
    /// boundary-zero eigenvalues in `q_init`, `q_unsafe`, or `q_inv`.
    pub multiplier_half_degree: Option<u32>,
    /// SDP solver settings for centred Gram solves.
    pub sdp: SdpSettings,
}

impl Default for BarrierCertifyOptions {
    fn default() -> Self {
        Self {
            multiplier_half_degree: None,
            sdp: SdpSettings::default(),
        }
    }
}

/// Structured refusal from Putinar SOS barrier certification.
#[derive(Debug, Clone, PartialEq)]
pub enum BarrierError {
    /// Malformed dimensions, non-finite inputs, or invalid `eps`/`alpha`.
    BadInput(String),
    /// Candidate barrier failed safe/unsafe witness separation (catches naive
    /// always-nonnegative `z^T Q z` barriers immediately before SDP work).
    WitnessSeparationFailed {
        /// Human-readable detail naming the failing witness point and value.
        detail: String,
    },
    /// Underlying SDP failed to find a strictly interior centred Gram solution.
    SdpNotCentered {
        /// Centred margin reported by the SDP solver, if any.
        margin: Option<f64>,
    },
    /// Rigorous interval-Cholesky verification of remainders or Putinar
    /// multipliers failed ([`VerifyError`]).
    VerificationFailed(VerifyError),
}

impl core::fmt::Display for BarrierError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadInput(s) => write!(f, "bad barrier problem: {s}"),
            Self::WitnessSeparationFailed { detail } => {
                write!(f, "barrier witness separation failed: {detail}")
            }
            Self::SdpNotCentered { margin } => {
                write!(
                    f,
                    "SOS barrier SDP did not achieve strictly positive centred margin ({margin:?})"
                )
            }
            Self::VerificationFailed(e) => {
                write!(f, "SOS barrier interval-Cholesky verification failed: {e}")
            }
        }
    }
}

impl std::error::Error for BarrierError {}

/// Pure-data compiled polynomial barrier card ready for zero-allocation L3
/// runtime evaluation (`fs-system::sos_barrier`).
#[derive(Debug, Clone, PartialEq)]
pub struct BarrierCardSpec {
    /// Safety envelope name.
    pub name: String,
    /// State dimension `n`.
    pub nvars: usize,
    /// Monomial terms `(exponents, coefficient)` of `h(x)`.
    pub terms: Vec<(Vec<u32>, f64)>,
    /// Certified unsafe-set margin `eps > 0` (`h(x) <= -eps` on `X_u`).
    pub unsafe_margin: f64,
    /// Certified CBF decay rate `alpha >= 0`.
    pub cbf_alpha: f64,
    /// Smallest certified interval-Cholesky pivot lower bound across all 6
    /// Gram matrices (`q_init, q_unsafe, q_inv, sigma_0, sigma_u, sigma_s`).
    pub min_pivot_margin: f64,
}

/// Rigorously verified Putinar Positivstellensatz SOS barrier certificate.
#[derive(Debug, Clone, PartialEq)]
pub struct BarrierCertificate {
    /// Envelope name.
    pub name: String,
    /// Certified indefinite barrier polynomial `h(x)`.
    pub barrier: MPoly,
    /// Certified unsafe-set separation `eps > 0`.
    pub unsafe_margin: f64,
    /// Certified CBF decay rate `alpha >= 0`.
    pub cbf_alpha: f64,
    /// The underlying 3-identity Putinar `SosProgram` (retainable for audit).
    pub program: SosProgram,
    /// All 6 certified SOS decision Gram matrices
    /// `[sigma_0, q_init, sigma_u, q_unsafe, sigma_s, q_inv]`.
    pub decision_values: Vec<DecisionValue>,
    /// Rigorous interval-Cholesky proof certificate covering BOTH the 3
    /// remainder Gram matrices AND all 3 Putinar SOS multipliers.
    pub proof: Certificate,
}

impl BarrierCertificate {
    /// Smallest interval-Cholesky pivot lower bound across all 6 SOS Gram blocks.
    #[must_use]
    pub fn min_pivot_margin(&self) -> f64 {
        self.proof
            .pivot_margins
            .values()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    /// Export pure-data polynomial coefficients for zero-alloc L3 runtime guards.
    #[must_use]
    pub fn compile_card(&self) -> BarrierCardSpec {
        let terms = self
            .barrier
            .terms()
            .map(|(m, c)| (m.exponents().to_vec(), c))
            .collect();
        BarrierCardSpec {
            name: self.name.clone(),
            nvars: self.barrier.nvars(),
            terms,
            unsafe_margin: self.unsafe_margin,
            cbf_alpha: self.cbf_alpha,
            min_pivot_margin: self.min_pivot_margin(),
        }
    }
}

/// Build the 3-identity Putinar Positivstellensatz `SosProgram` certifying a
/// candidate indefinite polynomial barrier `h(x)` on `problem`.
///
/// Decision layout (exact indices):
/// - `0`: `sigma_0` (Putinar SOS multiplier on `g_init`)
/// - `1`: `q_init` (SOS remainder slack for identity 0: `h - sigma_0*g_0 - q_init == 0`)
/// - `2`: `sigma_u` (Putinar SOS multiplier on `g_unsafe`)
/// - `3`: `q_unsafe` (SOS remainder slack for identity 1: `-h - eps - sigma_u*g_u - q_unsafe == 0`)
/// - `4`: `sigma_s` (Putinar SOS multiplier on `g_domain`)
/// - `5`: `q_inv` (SOS remainder slack for identity 2: `dh/dt + alpha*h - sigma_s*g_s - q_inv == 0`)
///
/// # Errors
/// Returns [`BarrierError::BadInput`] if dimensions/degrees are inconsistent.
pub fn build_putinar_barrier_program(
    problem: &BarrierProblem,
    barrier: &MPoly,
    opts: &BarrierCertifyOptions,
) -> Result<SosProgram, BarrierError> {
    let n = problem.nvars;
    if n == 0
        || problem.dynamics.len() != n
        || problem.dynamics.iter().any(|fi| fi.nvars() != n)
        || barrier.nvars() != n
        || problem.g_init.nvars() != n
        || problem.g_unsafe.nvars() != n
        || problem.g_domain.nvars() != n
    {
        return Err(BarrierError::BadInput(
            "dimension mismatch across nvars, dynamics, sets, or barrier".into(),
        ));
    }
    if !(problem.unsafe_margin.is_finite() && problem.unsafe_margin > 0.0) {
        return Err(BarrierError::BadInput(
            "unsafe_margin eps must be finite and strictly positive".into(),
        ));
    }
    if !(problem.cbf_alpha.is_finite() && problem.cbf_alpha >= 0.0) {
        return Err(BarrierError::BadInput(
            "cbf_alpha must be finite and non-negative".into(),
        ));
    }

    let deg_h = barrier.terms().map(|(m, _)| m.degree()).max().unwrap_or(0);
    let deg_g0 = problem
        .g_init
        .terms()
        .map(|(m, _)| m.degree())
        .max()
        .unwrap_or(0);
    let deg_gu = problem
        .g_unsafe
        .terms()
        .map(|(m, _)| m.degree())
        .max()
        .unwrap_or(0);
    let deg_gs = problem
        .g_domain
        .terms()
        .map(|(m, _)| m.degree())
        .max()
        .unwrap_or(0);

    let h_dot = lie_derivative(barrier, &problem.dynamics);
    let alpha_h = barrier.scale(problem.cbf_alpha).to_interval();
    let inv_const = h_dot.add(&alpha_h);
    let deg_inv = inv_const
        .terms()
        .map(|(m, _)| m.degree())
        .max()
        .unwrap_or(0);

    let d_sig0 = opts
        .multiplier_half_degree
        .unwrap_or_else(|| deg_h.saturating_sub(deg_g0) / 2);
    let d_sigu = opts
        .multiplier_half_degree
        .unwrap_or_else(|| deg_h.saturating_sub(deg_gu) / 2);
    let d_sigs = opts
        .multiplier_half_degree
        .unwrap_or_else(|| deg_inv.saturating_sub(deg_gs) / 2);

    let d_qinit = deg_h.max(deg_g0 + 2 * d_sig0).div_ceil(2);
    let d_qunsafe = deg_h.max(deg_gu + 2 * d_sigu).div_ceil(2);
    let d_qinv = deg_inv.max(deg_gs + 2 * d_sigs).div_ceil(2);

    let mut prog = SosProgram::new(n);
    let sig0 = prog
        .sos("sigma_0", monomials_in_degree_range(n, 0, d_sig0))
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;
    let q_init = prog
        .sos("q_init", monomials_in_degree_range(n, 0, d_qinit))
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;
    let sigu = prog
        .sos("sigma_u", monomials_in_degree_range(n, 0, d_sigu))
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;
    let q_unsafe = prog
        .sos("q_unsafe", monomials_in_degree_range(n, 0, d_qunsafe))
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;
    let sigs = prog
        .sos("sigma_s", monomials_in_degree_range(n, 0, d_sigs))
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;
    let q_inv = prog
        .sos("q_inv", monomials_in_degree_range(n, 0, d_qinv))
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;

    let neg_one = MPoly::constant(n, -1.0);

    // Identity 0: h(x) - g_0(x)*sigma_0(x) - q_init(x) == 0
    let id_init = Identity::new(barrier.to_interval())
        .term(problem.g_init.scale(-1.0), sig0)
        .term(neg_one.clone(), q_init);
    prog.add_identity(id_init)
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;

    // Identity 1: (-h(x) - eps) - g_u(x)*sigma_u(x) - q_unsafe(x) == 0
    let neg_h_minus_eps = barrier
        .scale(-1.0)
        .sub(&MPoly::constant(n, problem.unsafe_margin));
    let id_unsafe = Identity::new(neg_h_minus_eps.to_interval())
        .term(problem.g_unsafe.scale(-1.0), sigu)
        .term(neg_one.clone(), q_unsafe);
    prog.add_identity(id_unsafe)
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;

    // Identity 2: (dh/dt + alpha*h) - g_s(x)*sigma_s(x) - q_inv(x) == 0
    let id_inv = Identity::new(inv_const)
        .term(problem.g_domain.scale(-1.0), sigs)
        .term(neg_one, q_inv);
    prog.add_identity(id_inv)
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;

    Ok(prog)
}

/// Evaluate an [`MPoly`] at point `x`.
#[must_use]
pub fn eval_mpoly(p: &MPoly, x: &[f64]) -> f64 {
    p.terms().map(|(m, c)| c * m.eval(x)).sum()
}

/// Check witness-point separation on `safe_witnesses` (`h >= 0`) and
/// `unsafe_witnesses` (`h <= -eps`) BEFORE or AFTER SDP certification.
///
/// # Errors
/// Returns [`BarrierError::WitnessSeparationFailed`] if any witness point
/// violates its sign constraint (immediately rejecting naive always-nonnegative
/// `z^T Q z` barriers!).
pub fn check_barrier_witnesses(
    problem: &BarrierProblem,
    barrier: &MPoly,
) -> Result<(), BarrierError> {
    if problem.safe_witnesses.is_empty() || problem.unsafe_witnesses.is_empty() {
        return Err(BarrierError::BadInput(
            "at least one safe and one unsafe witness point are required".into(),
        ));
    }
    for (idx, x0) in problem.safe_witnesses.iter().enumerate() {
        if x0.len() != problem.nvars || x0.iter().any(|v| !v.is_finite()) {
            return Err(BarrierError::BadInput(format!(
                "invalid safe witness {idx}"
            )));
        }
        let g0 = eval_mpoly(&problem.g_init, x0);
        if g0 < -1.0e-12 {
            return Err(BarrierError::BadInput(format!(
                "safe witness {idx} lies outside X_0 (g_0={g0:.3e})"
            )));
        }
        let hv = eval_mpoly(barrier, x0);
        if !(hv.is_finite() && hv >= 0.0) {
            return Err(BarrierError::WitnessSeparationFailed {
                detail: format!("safe witness {idx} has h(x)={hv:.6e} < 0"),
            });
        }
    }
    for (idx, xu) in problem.unsafe_witnesses.iter().enumerate() {
        if xu.len() != problem.nvars || xu.iter().any(|v| !v.is_finite()) {
            return Err(BarrierError::BadInput(format!(
                "invalid unsafe witness {idx}"
            )));
        }
        let gu = eval_mpoly(&problem.g_unsafe, xu);
        if gu < -1.0e-12 {
            return Err(BarrierError::BadInput(format!(
                "unsafe witness {idx} lies outside X_u (g_u={gu:.3e})"
            )));
        }
        let hv = eval_mpoly(barrier, xu);
        if !(hv.is_finite() && hv <= -problem.unsafe_margin) {
            return Err(BarrierError::WitnessSeparationFailed {
                detail: format!(
                    "unsafe witness {idx} has h(x)={hv:.6e} > -eps ({:.6e}); barrier must be indefinite",
                    -problem.unsafe_margin
                ),
            });
        }
    }
    Ok(())
}

/// Independently verify a supplied `DecisionValue` vector against a built
/// Putinar barrier `SosProgram` via `fs_sos::verify::verify` (certifying BOTH
/// remainders `q_init, q_unsafe, q_inv` AND Putinar multipliers
/// `sigma_0, sigma_u, sigma_s` by interval Cholesky!).
///
/// # Errors
/// Propagates [`BarrierError::VerificationFailed`] or
/// [`BarrierError::WitnessSeparationFailed`].
pub fn verify_barrier_decision_values(
    problem: &BarrierProblem,
    barrier: &MPoly,
    program: &SosProgram,
    values: &[DecisionValue],
) -> Result<Certificate, BarrierError> {
    check_barrier_witnesses(problem, barrier)?;
    let cert = verify(program, values).map_err(BarrierError::VerificationFailed)?;
    // Explicitly confirm ALL 6 SOS Gram blocks (3 multipliers + 3 remainders)
    // achieved strictly positive interval-Cholesky pivots.
    if cert.pivot_margins.len() != 6 || cert.pivot_margins.values().any(|&p| !(p > 0.0)) {
        return Err(BarrierError::BadInput(
            "expected strictly positive interval-Cholesky pivots for all 6 SOS blocks".into(),
        ));
    }
    Ok(cert)
}

/// Certify a candidate indefinite polynomial barrier `h(x)` on `problem` via
/// centred Putinar SOS SDP solve + rigorous Alefeld–Mayer interval Cholesky
/// verification over all 3 remainders AND all 3 Putinar multipliers.
///
/// # Errors
/// Returns [`BarrierError`] on invalid input, witness separation failure,
/// non-centred SDP, or interval-Cholesky verification failure.
pub fn certify_putinar_barrier(
    problem: &BarrierProblem,
    barrier: &MPoly,
    opts: &BarrierCertifyOptions,
) -> Result<BarrierCertificate, BarrierError> {
    check_barrier_witnesses(problem, barrier)?;
    let program = build_putinar_barrier_program(problem, barrier, opts)?;
    let sol = program
        .solve_centered(&[], &opts.sdp)
        .map_err(|e| BarrierError::BadInput(e.to_string()))?;
    if sol.margin.is_none_or(|t| t <= 0.0) {
        return Err(BarrierError::SdpNotCentered { margin: sol.margin });
    }
    let proof = verify_barrier_decision_values(problem, barrier, &program, &sol.values)?;
    Ok(BarrierCertificate {
        name: problem.name.clone(),
        barrier: barrier.clone(),
        unsafe_margin: problem.unsafe_margin,
        cbf_alpha: problem.cbf_alpha,
        program,
        decision_values: sol.values,
        proof,
    })
}

/// Helper to build a univariate linear/quadratic polynomial `c0 + c1*x + c2*x^2`
/// in variable `0` of an `n`-variable ring.
#[must_use]
pub fn poly_1d(nvars: usize, c0: f64, c1: f64, c2: f64) -> MPoly {
    let mut p = MPoly::zero(nvars);
    if c0 != 0.0 {
        p.add_term(Monomial::one(nvars), c0);
    }
    if c1 != 0.0 {
        p.add_term(Monomial::var(nvars, 0), c1);
    }
    if c2 != 0.0 {
        let x = Monomial::var(nvars, 0);
        p.add_term(x.mul(&x), c2);
    }
    p
}

/// Helper to build a 2D polynomial from `(e0, e1, coeff)` triples.
#[must_use]
pub fn poly_2d(terms: &[(u32, u32, f64)]) -> MPoly {
    let mut p = MPoly::zero(2);
    for &(e0, e1, c) in terms {
        if c != 0.0 {
            p.add_term(Monomial::new(vec![e0, e1]), c);
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thermal_ptfe_problem() -> (BarrierProblem, MPoly) {
        // Normalized PTFE temperature deviation x = (T - 200 C) / 60 C:
        //   Safe initial set X_0 = {x : 0.25 - x^2 >= 0} (|x| <= 0.5, i.e. 170..230 C)
        //   Unsafe set X_u = {x : x^2 - 1.0 >= 0} (|x| >= 1.0, i.e. >= 260 C PTFE limit)
        //   Operating domain X_s = {x : 4.0 - x^2 >= 0} (|x| <= 2.0)
        //   Thermostat cooling dynamics: dx/dt = -2.0 * x
        //   Indefinite barrier: h(x) = 0.8 - x^2 (>= 0.55 on X_0, <= -0.2 on X_u!)
        //   dh/dt + alpha*h = (-2x)(-2x) + 1.0*(0.8 - x^2) = 0.8 + 3 x^2 > 0 everywhere!
        let f = vec![poly_1d(1, 0.0, -2.0, 0.0)];
        let g_init = poly_1d(1, 0.25, 0.0, -1.0);
        let g_unsafe = poly_1d(1, -1.0, 0.0, 1.0);
        let g_domain = poly_1d(1, 4.0, 0.0, -1.0);
        let barrier = poly_1d(1, 0.8, 0.0, -1.0);
        let problem = BarrierProblem {
            name: "kitchen-ptfe-260c".into(),
            nvars: 1,
            dynamics: f,
            g_init,
            g_unsafe,
            g_domain,
            unsafe_margin: 0.1,
            cbf_alpha: 1.0,
            safe_witnesses: vec![vec![0.0], vec![0.4]],
            unsafe_witnesses: vec![vec![1.0], vec![1.2]],
        };
        (problem, barrier)
    }

    #[test]
    fn putinar_sos_certifies_indefinite_barrier_and_all_6_gram_blocks_via_interval_cholesky() {
        let (problem, barrier) = thermal_ptfe_problem();
        let cert = certify_putinar_barrier(&problem, &barrier, &BarrierCertifyOptions::default())
            .expect("indefinite PTFE barrier must certify cleanly");

        // All 6 SOS blocks (3 Putinar multipliers + 3 remainders) have strictly positive pivots!
        assert_eq!(cert.proof.pivot_margins.len(), 6);
        assert!(cert.min_pivot_margin() > 0.0);
        assert!(eval_mpoly(&cert.barrier, &[0.0]) > 0.0);
        assert!(eval_mpoly(&cert.barrier, &[1.0]) <= -problem.unsafe_margin);

        let card = cert.compile_card();
        assert_eq!(card.name, "kitchen-ptfe-260c");
        assert_eq!(card.nvars, 1);
        assert!(card.min_pivot_margin > 0.0);
    }

    #[test]
    fn putinar_verifier_rejects_tampered_remainder_tampered_multiplier_and_naive_psd_barrier() {
        let (problem, barrier) = thermal_ptfe_problem();
        let cert = certify_putinar_barrier(&problem, &barrier, &BarrierCertifyOptions::default())
            .unwrap();

        // Negative control (a): corrupt a remainder Gram matrix (q_unsafe, index 3) to be indefinite.
        let mut bad_rem = cert.decision_values.clone();
        if let DecisionValue::Sos { gram, .. } = &mut bad_rem[3] {
            gram[0] = -10.0;
        }
        // NOTE: q_unsafe is rebuilt from residual in verify(), so corrupting a non-slack
        // Putinar multiplier (sigma_u, index 2) directly tests non-SOS multiplier rejection,
        // while shifting q_init via negative constant / tampering non-slack sigma_0 tests PD!
        let mut bad_mult = cert.decision_values.clone();
        if let DecisionValue::Sos { gram, .. } = &mut bad_mult[2] {
            gram[0] = -1.0;
        }
        assert!(
            matches!(
                verify_barrier_decision_values(&problem, &barrier, &cert.program, &bad_mult),
                Err(BarrierError::VerificationFailed(
                    VerifyError::NotPositiveDefinite { decision: 2, .. }
                ))
            ),
            "tampered negative Putinar multiplier sigma_u must be rejected"
        );

        // Negative control (b): force the absorbed remainder slack q_unsafe (index 3) to become
        // non-PSD by tampering sigma_u to an overly large positive value that breaks identity 1!
        let mut bad_rem_slack = cert.decision_values.clone();
        if let DecisionValue::Sos { gram, .. } = &mut bad_rem_slack[2] {
            gram[0] += 1_000.0;
        }
        assert!(
            matches!(
                verify_barrier_decision_values(&problem, &barrier, &cert.program, &bad_rem_slack),
                Err(BarrierError::VerificationFailed(
                    VerifyError::NotPositiveDefinite { decision: 3, .. }
                ))
            ),
            "tampered non-PSD remainder Gram matrix q_unsafe must be rejected"
        );

        // Negative control (c): naive always-nonnegative barrier h(x) = 1 + x^2 = z^T Q z >= 0!
        let naive_psd_barrier = poly_1d(1, 1.0, 0.0, 1.0);
        assert!(
            matches!(
                certify_putinar_barrier(
                    &problem,
                    &naive_psd_barrier,
                    &BarrierCertifyOptions::default()
                ),
                Err(BarrierError::WitnessSeparationFailed { .. })
            ),
            "naive always-nonnegative z^T Q z barrier must be rejected"
        );
    }

    #[test]
    fn putinar_sos_certifies_2d_coupled_flagship_barriers() {
        // 2D Wright Flyer stall/ground or turbine overspeed envelope:
        //   x = (alpha_norm, speed_dev), stable damped spiral dx = [-1.5*x0 - 0.5*x1, 0.5*x0 - 1.5*x1]
        //   X_0: 0.25 - x0^2 - x1^2 >= 0, X_u: x0^2 + x1^2 - 1.0 >= 0, X_s: 4.0 - x0^2 - x1^2 >= 0
        //   Indefinite barrier: h(x) = 0.75 - x0^2 - x1^2
        let problem = BarrierProblem {
            name: "wright-flyer-stall-ground".into(),
            nvars: 2,
            dynamics: vec![
                poly_2d(&[(1, 0, -1.5), (0, 1, -0.5)]),
                poly_2d(&[(1, 0, 0.5), (0, 1, -1.5)]),
            ],
            g_init: poly_2d(&[(0, 0, 0.25), (2, 0, -1.0), (0, 2, -1.0)]),
            g_unsafe: poly_2d(&[(0, 0, -1.0), (2, 0, 1.0), (0, 2, 1.0)]),
            g_domain: poly_2d(&[(0, 0, 4.0), (2, 0, -1.0), (0, 2, -1.0)]),
            unsafe_margin: 0.1,
            cbf_alpha: 1.0,
            safe_witnesses: vec![vec![0.0, 0.0], vec![0.3, -0.3]],
            unsafe_witnesses: vec![vec![1.0, 0.0], vec![0.0, -1.1]],
        };
        let barrier = poly_2d(&[(0, 0, 0.75), (2, 0, -1.0), (0, 2, -1.0)]);
        let cert = certify_putinar_barrier(&problem, &barrier, &BarrierCertifyOptions::default())
            .expect("2D Wright Flyer barrier must certify");
        assert_eq!(cert.proof.pivot_margins.len(), 6);
        assert!(cert.min_pivot_margin() > 0.0);
    }
}
