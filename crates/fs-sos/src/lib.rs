//! fs-sos — proof-carrying optimization (sum-of-squares certificates). Layer: L4.
//!
//! A lower bound proven by SAMPLING can be wrong (it can miss the true minimum).
//! A SUM-OF-SQUARES identity `p(x) − γ = Σ qᵢ(x)²` instead proves `p(x) ≥ γ`.
//! This crate separates a tolerance-based coefficient diagnostic
//! ([`SosCertificate::verify`]) from APIs that may make value claims:
//! [`SosCertificate::certified_bound_global`] admits only exact non-constant
//! residual cancellation, while [`SosCertificate::certified_bound_on`] encloses
//! residual error on one finite radius.
//!
//! Included: univariate [`Poly`] arithmetic; [`certify_quadratic`] (a
//! completed-square `f64` result + its SOS certificate); [`is_psd`] (the
//! SDP-feasibility core, by an in-house Jacobi eigensolver); and
//! [`lyapunov_certifies_stability`] (an SOS/quadratic Lyapunov stability
//! certificate for a linear system).
//!
//! Deterministic for a fixed build and ISA; exact residual accounting uses
//! `fs-ivl` expansions and `fs-math` error-free transforms.
//!
//! ## Multivariate proof-carrying optimization (plan §9.8)
//!
//! - [`mpoly`]: multivariate polynomials over `f64` ([`MPoly`]) and over
//!   outward-rounded intervals ([`IPoly`]), graded monomial bases, and
//!   interval-enclosed Lie derivatives.
//! - [`sdp`]: an in-house primal–dual interior-point solver (HKM direction,
//!   Mehrotra predictor–corrector) for block SDPs with free variables.
//! - [`program`]: SOS programs — scalar / free-polynomial / SOS decisions and
//!   polynomial identities — lowered to the block SDP, with a CENTRED solve
//!   that maximizes a uniform Gram margin for certification.
//! - [`verify`]: the theorem-maker. Residuals are enclosed with interval
//!   arithmetic and absorbed into a slack Gram matrix; positive definiteness
//!   is proved by the interval Cholesky method (Alefeld–Mayer). The SDP is
//!   untrusted: a wrong numerical answer can only produce a refusal.
//! - [`global`]: Lasserre/Putinar relaxations returning a certified
//!   enclosure `lower ≤ min p ≤ upper` with moment-based minimizer
//!   extraction.
//! - [`roa`]: SOS Lyapunov certificates of regions of attraction for
//!   polynomial dynamics — "stable" as a proven set.

pub mod barrier;
mod dense;
pub mod global;
pub mod mpoly;
pub mod program;
pub mod roa;
pub mod sdp;
pub mod verify;

pub use barrier::{
    BarrierCardSpec, BarrierCertifyOptions, BarrierCertificate, BarrierError, BarrierProblem,
    build_putinar_barrier_program, certify_putinar_barrier, check_barrier_witnesses, eval_mpoly,
    poly_1d, poly_2d, verify_barrier_decision_values,
};
pub use global::{GlobalBound, GlobalError, GlobalOptions, minimize};
pub use mpoly::{IPoly, MPoly, Monomial, lie_derivative, monomials_in_degree_range};
pub use program::{
    Decision, DecisionId, DecisionKind, DecisionValue, Identity, SosError, SosProgram, SosSolution,
};
pub use roa::{
    RoaCertificate, RoaError, RoaOptions, certify_roa, certify_roa_with, solve_lyapunov,
};
pub use sdp::{SdpError, SdpProblem, SdpRow, SdpSettings, SdpSolution, SdpStatus};
pub use verify::{Certificate, VerifyError, interval_cholesky_pd, verify};

/// A univariate polynomial, coefficients ascending (`coeffs[i]` multiplies `xⁱ`).
#[derive(Debug, Clone, PartialEq)]
pub struct Poly {
    coeffs: Vec<f64>,
}

impl Poly {
    /// A polynomial from ascending coefficients (only exact `0.0` trailing
    /// terms are trimmed; tiny nonzero coefficients are preserved).
    #[must_use]
    pub fn new(coeffs: Vec<f64>) -> Poly {
        let mut p = Poly { coeffs };
        p.trim();
        p
    }

    /// A constant polynomial.
    #[must_use]
    pub fn constant(c: f64) -> Poly {
        Poly::new(vec![c])
    }

    fn trim(&mut self) {
        while self.coeffs.len() > 1 && self.coeffs.last().is_some_and(|&c| c == 0.0) {
            self.coeffs.pop();
        }
    }

    /// The coefficients (ascending).
    #[must_use]
    pub fn coeffs(&self) -> &[f64] {
        &self.coeffs
    }

    /// The degree.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    /// Evaluate at `x` (Horner).
    #[must_use]
    pub fn eval(&self, x: f64) -> f64 {
        self.coeffs.iter().rev().fold(0.0, |acc, &c| acc * x + c)
    }

    /// Sum.
    #[must_use]
    pub fn add(&self, other: &Poly) -> Poly {
        let n = self.coeffs.len().max(other.coeffs.len());
        let coeffs = (0..n)
            .map(|i| {
                self.coeffs.get(i).copied().unwrap_or(0.0)
                    + other.coeffs.get(i).copied().unwrap_or(0.0)
            })
            .collect();
        Poly::new(coeffs)
    }

    /// Difference.
    #[must_use]
    pub fn sub(&self, other: &Poly) -> Poly {
        let n = self.coeffs.len().max(other.coeffs.len());
        let coeffs = (0..n)
            .map(|i| {
                self.coeffs.get(i).copied().unwrap_or(0.0)
                    - other.coeffs.get(i).copied().unwrap_or(0.0)
            })
            .collect();
        Poly::new(coeffs)
    }

    /// Product.
    #[must_use]
    pub fn mul(&self, other: &Poly) -> Poly {
        if self.coeffs.is_empty() || other.coeffs.is_empty() {
            return Poly::constant(0.0);
        }
        let mut coeffs = vec![0.0; self.coeffs.len() + other.coeffs.len() - 1];
        for (i, &a) in self.coeffs.iter().enumerate() {
            for (j, &b) in other.coeffs.iter().enumerate() {
                coeffs[i + j] += a * b;
            }
        }
        Poly::new(coeffs)
    }

    /// The largest absolute coefficient (a supremum-style norm; `0` for the zero
    /// polynomial).
    #[must_use]
    pub fn max_abs_coeff(&self) -> f64 {
        self.coeffs.iter().map(|c| c.abs()).fold(0.0, f64::max)
    }
}

/// The square `q·q`.
#[must_use]
pub fn square(q: &Poly) -> Poly {
    q.mul(q)
}

/// Smallest rounded product magnitude (`2^-968`, biased IEEE-754 binary64
/// exponent 55) for which `fs_math::eft::two_prod` is guaranteed free of
/// subnormal tail underflow (`e_a + e_b >= -970 => e_a + e_b - 104 >= -1074`).
const TWO_PROD_MIN_EXACT: f64 = f64::from_bits(55_u64 << 52);

/// Upper limit on `sum(|acc|) + sum(|prod|)` before calling
/// `fs_ivl::expansion::expansion_diff`, keeping every intermediate `two_sum`
/// step finite so expansion arithmetic cannot panic on overflow.
const EXPANSION_SUM_MAX_MAG: f64 = 0.5 * f64::MAX;

/// Build a zero-eliminated, increasing-magnitude expansion from an exact EFT
/// `(tail, head)` pair with `|tail| <= |head|`.
fn nonzero2(lo: f64, hi: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(2);
    if lo != 0.0 {
        out.push(lo);
    }
    if hi != 0.0 {
        out.push(hi);
    }
    out
}

/// Rigorous outward-rounded upper enclosure of `|Σ eᵢ|` (via `Σ |eᵢ|`) using
/// `fs_ivl::Interval` summation over arbitrary-length Shewchuk expansion limbs.
///
/// Returns `None` if any limb is non-finite. An empty or all-zero expansion
/// returns the exact degenerate interval `[0.0, 0.0]`.
fn expansion_abs_interval(e: &[f64]) -> Option<fs_ivl::Interval> {
    use fs_ivl::Interval;
    let mut acc: Option<Interval> = None;
    for &limb in e {
        if !limb.is_finite() {
            return None;
        }
        if limb == 0.0 {
            continue;
        }
        let term = Interval::point(limb.abs());
        acc = Some(match acc {
            None => term,
            Some(prev) => prev + term,
        });
    }
    Some(acc.unwrap_or_else(|| Interval::point(0.0)))
}

/// A sum-of-squares certificate: the claim `p(x) − lower_bound = Σ squaresᵢ(x)²`,
/// which (if it holds as a polynomial identity) PROVES `p(x) ≥ lower_bound`.
#[derive(Debug, Clone, PartialEq)]
pub struct SosCertificate {
    /// The polynomials whose squares sum to `p − lower_bound`.
    pub squares: Vec<Poly>,
    /// The certified lower bound.
    pub lower_bound: f64,
}

impl SosCertificate {
    /// The certificate residual: the largest absolute coefficient of
    /// `p − lower_bound − Σ squaresᵢ²` (nominally `0`).
    #[must_use]
    pub fn residual(&self, p: &Poly) -> f64 {
        let mut acc = p.sub(&Poly::constant(self.lower_bound));
        for q in &self.squares {
            acc = acc.sub(&square(q));
        }
        acc.max_abs_coeff()
    }

    /// Does the DECOMPOSITION IDENTITY hold within `tol` in coefficient
    /// ∞-norm? This is a statement about the algebra of the certificate,
    /// NOT a value bound: a residual with tiny coefficients can be
    /// arbitrarily negative far from the origin (r(x) = −tol − tol·x is
    /// −tol·(1+10⁶) at x = 10⁶), so passing `verify` must never be
    /// converted into a global `p ≥ lower_bound` claim (bead wa8i S2 —
    /// the old `certified_bound(tol)` did exactly that and forged
    /// certificates). Use [`SosCertificate::certified_bound_global`] or
    /// [`SosCertificate::certified_bound_on`] for value claims.
    #[must_use]
    pub fn verify(&self, p: &Poly, tol: f64) -> bool {
        self.residual(p) <= tol
    }

    /// The EXACT residual coefficients of `p − lower_bound − Σ qᵢ²` as
    /// zero-eliminated `fs-ivl` expansions: every product and sum of `f64`
    /// coefficients is exactly representable within the finite non-underflowing
    /// domain, so these are the true residual coefficients with NO rounding
    /// (the substrate for rigorous value claims). Returns `None` if any input
    /// is non-finite or if an intermediate EFT/expansion step overflows or
    /// could lose a subnormal `two_prod` tail.
    fn residual_expansions(&self, p: &Poly) -> Option<Vec<Vec<f64>>> {
        use fs_ivl::expansion::expansion_diff;
        use fs_math::eft::{two_prod, two_sum};
        if !self.lower_bound.is_finite()
            || !p.coeffs().iter().all(|c| c.is_finite())
            || !self
                .squares
                .iter()
                .all(|q| q.coeffs().iter().all(|c| c.is_finite()))
        {
            return None;
        }
        // Degree bound of the residual.
        let deg_p = p.coeffs().len();
        let deg_sq = self
            .squares
            .iter()
            .map(|q| {
                let d = q.coeffs().len();
                if d == 0 { 0 } else { 2 * d - 1 }
            })
            .max()
            .unwrap_or(0);
        let len = deg_p.max(deg_sq).max(1);
        let mut acc: Vec<Vec<f64>> = Vec::with_capacity(len);
        for j in 0..len {
            let c = p.coeffs().get(j).copied().unwrap_or(0.0);
            if j == 0 {
                // p₀ − lower_bound must itself be exact: use a zero-eliminated
                // two-component difference expansion, refusing overflow.
                let (hi, lo) = two_sum(c, -self.lower_bound);
                if !(hi.is_finite() && lo.is_finite()) {
                    return None;
                }
                acc.push(nonzero2(lo, hi));
            } else if c == 0.0 {
                acc.push(Vec::new());
            } else {
                acc.push(vec![c]);
            }
        }
        for q in &self.squares {
            let qc = q.coeffs();
            for (i, &qi) in qc.iter().enumerate() {
                if qi == 0.0 {
                    continue;
                }
                for (j, &qj) in qc.iter().enumerate() {
                    if qj == 0.0 {
                        continue;
                    }
                    let (hi, lo) = two_prod(qi, qj);
                    if !(hi.is_finite() && lo.is_finite()) || hi.abs() < TWO_PROD_MIN_EXACT {
                        return None;
                    }
                    let prod = nonzero2(lo, hi);
                    let k = i + j;
                    if acc[k].is_empty() {
                        acc[k] = prod.into_iter().map(|x| -x).collect();
                    } else {
                        let combined_mag =
                            expansion_abs_interval(&acc[k])? + expansion_abs_interval(&prod)?;
                        if !(combined_mag.hi() <= EXPANSION_SUM_MAX_MAG) {
                            return None;
                        }
                        acc[k] = expansion_diff(&acc[k], &prod);
                    }
                }
            }
        }
        Some(acc)
    }

    /// GLOBAL certified bound: `Some(b)` only when all inputs are finite, exact
    /// residual expansion arithmetic stays within the finite exact domain, and
    /// every non-constant residual coefficient is EXACTLY zero (expansion sign
    /// 0), in which case `p − lower_bound = Σ qᵢ² + r₀` identically and
    /// `p(x) ≥ lower_bound − |r₀|` for ALL real x — a theorem, not a
    /// tolerance. Degrades `lower_bound` by the exact outward-rounded `|r₀|`
    /// interval enclosure and returns `None` when the resulting bound is
    /// non-finite.
    #[must_use]
    pub fn certified_bound_global(&self, p: &Poly) -> Option<f64> {
        use fs_ivl::Interval;
        use fs_ivl::expansion::expansion_sign;
        let res = self.residual_expansions(p)?;
        for e in res.iter().skip(1) {
            if expansion_sign(e) != 0 {
                return None;
            }
        }
        let r0 = match res.first() {
            Some(e) => expansion_abs_interval(e)?,
            None => Interval::point(0.0),
        };
        let bound = if r0.hi() == 0.0 {
            self.lower_bound
        } else {
            (Interval::new(self.lower_bound, self.lower_bound) - r0).lo()
        };
        bound.is_finite().then_some(bound)
    }

    /// RADIUS-SCOPED certified bound: for any finite `radius > 0`,
    /// `p(x) ≥ returned` for all |x| ≤ radius — true for EVERY
    /// certificate by the triangle inequality
    /// (p = lb + Σq² + r ≥ lb − Σⱼ|rⱼ|·Rʲ), with both the expansion limb
    /// magnitude sums and `lower_bound − envelope` computed through
    /// outward-rounded `fs_ivl::Interval` arithmetic. Returns `None` unless
    /// `radius` is finite and positive, all inputs are finite, exact residual
    /// expansion arithmetic succeeds without overflow or subnormal product
    /// loss, and the resulting lower bound is finite. A lying certificate does
    /// not break soundness here: its large residual simply degrades the
    /// returned bound into uselessness (or `None` on overflow), never as a
    /// false claim.
    #[must_use]
    pub fn certified_bound_on(&self, p: &Poly, radius: f64) -> Option<f64> {
        use fs_ivl::Interval;
        if !(radius.is_finite() && radius > 0.0) {
            return None;
        }
        let res = self.residual_expansions(p)?;
        let r_iv = Interval::new(radius, radius);
        let mut envelope: Option<Interval> = None;
        let mut pow = Interval::point(1.0);
        for (j, e) in res.iter().enumerate() {
            if j == 1 {
                pow = r_iv;
            } else if j > 1 {
                pow = pow * r_iv;
            }
            let mag = expansion_abs_interval(e)?;
            if mag.hi() == 0.0 {
                continue;
            }
            if !mag.hi().is_finite() || !pow.hi().is_finite() {
                return None;
            }
            let term = if j == 0 {
                mag
            } else {
                Interval::point(mag.hi()) * pow
            };
            if !term.hi().is_finite() {
                return None;
            }
            envelope = Some(match envelope {
                None => term,
                Some(prev) => prev + term,
            });
        }
        let bound = match envelope {
            None => self.lower_bound,
            Some(env) => (Interval::new(self.lower_bound, self.lower_bound) - env).lo(),
        };
        bound.is_finite().then_some(bound)
    }
}

/// The completed-square `f64` result for `a·x² + b·x + c` (`a > 0`) with its
/// SOS certificate:
/// `p(x) − (c − b²/4a) = (√a·x + b/2√a)²` in exact arithmetic.
///
/// Returns `None` when the coefficients or derived certificate values are
/// non-finite, or when `a <= 0` (not bounded below by a square).
#[must_use]
pub fn certify_quadratic(a: f64, b: f64, c: f64) -> Option<SosCertificate> {
    if !(a.is_finite() && a > 0.0 && b.is_finite() && c.is_finite()) {
        return None;
    }
    let lower_bound = c - b * b / (4.0 * a);
    let root_a = a.sqrt();
    // q(x) = √a·x + b/(2√a).
    let q0 = b / (2.0 * root_a);
    if !(lower_bound.is_finite() && root_a.is_finite() && q0.is_finite()) {
        return None;
    }
    let q = Poly::new(vec![q0, root_a]);
    Some(SosCertificate {
        squares: vec![q],
        lower_bound,
    })
}

/// Is the symmetric matrix positive semidefinite (min eigenvalue `>= −tol`)?
/// The feasibility core of the SDP the full Lasserre hierarchy solves.
#[must_use]
pub fn is_psd(matrix: &[Vec<f64>], tol: f64) -> bool {
    min_eigenvalue(matrix) >= -tol
}

/// Does the quadratic Lyapunov function `V(x) = xᵀPx` certify asymptotic
/// stability of the 2-D linear system `ẋ = Ax`? True iff `P ≻ 0` and
/// `−(AᵀP + PA) ≻ 0` (Lyapunov's theorem) — a sound SOS/quadratic stability
/// certificate. Finding such a `P` is the SDP (staged); this VERIFIES a candidate.
#[must_use]
pub fn lyapunov_certifies_stability(a: [[f64; 2]; 2], p: [[f64; 2]; 2]) -> bool {
    let pm = vec![vec![p[0][0], p[0][1]], vec![p[1][0], p[1][1]]];
    // Aᵀ P + P A.
    let at = [[a[0][0], a[1][0]], [a[0][1], a[1][1]]];
    let atp = matmul2(at, p);
    let pa = matmul2(p, a);
    let q = [
        [-(atp[0][0] + pa[0][0]), -(atp[0][1] + pa[0][1])],
        [-(atp[1][0] + pa[1][0]), -(atp[1][1] + pa[1][1])],
    ];
    let qm = vec![vec![q[0][0], q[0][1]], vec![q[1][0], q[1][1]]];
    // strict definiteness: min eigenvalue > 0 (small positive threshold).
    min_eigenvalue(&pm) > 1e-9 && min_eigenvalue(&qm) > 1e-9
}

fn matmul2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

/// The smallest eigenvalue of a symmetric matrix, by cyclic Jacobi rotations.
// A dense symmetric eigen-kernel: `m[i][j]` is inherently 2D-indexed, so the
// index loops are the correct, readable form.
#[allow(clippy::needless_range_loop)]
fn min_eigenvalue(a: &[Vec<f64>]) -> f64 {
    let n = a.len();
    if n == 0 {
        return 0.0;
    }
    // Operate on the SYMMETRIC part (M+Mᵀ)/2. A quadratic form xᵀMx equals
    // xᵀ((M+Mᵀ)/2)x, and the cyclic-Jacobi kernel below is only valid for a
    // symmetric matrix — it reads the upper triangle (`m[p][q]`) and never
    // consults `m[q][p]`. Without this projection a NON-symmetric input yields
    // meaningless "eigenvalues" (e.g. it returns the raw diagonal when the
    // upper triangle is zero) and could FORGE a PSD / Lyapunov-stability
    // certificate — see `non_symmetric_input_cannot_forge_a_certificate`.
    // `midpoint(x, x) == x` exactly, so a symmetric input is unchanged bitwise.
    let mut m: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::midpoint(a[i][j], a[j][i])).collect())
        .collect();
    for _ in 0..100 {
        let mut off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                off += m[i][j] * m[i][j];
            }
        }
        if off <= 1e-28 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if m[p][q].abs() <= 1e-20 {
                    continue;
                }
                let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (mkp, mkq) = (m[k][p], m[k][q]);
                    m[k][p] = c * mkp - s * mkq;
                    m[k][q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let (mpk, mqk) = (m[p][k], m[q][k]);
                    m[p][k] = c * mpk - s * mqk;
                    m[q][k] = s * mpk + c * mqk;
                }
            }
        }
    }
    (0..n).map(|i| m[i][i]).fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_prod_min_exact_constant_matches_2_pow_minus_968() {
        assert_eq!(TWO_PROD_MIN_EXACT.to_bits(), 2.0_f64.powi(-968).to_bits());
    }

    #[test]
    fn expansion_abs_interval_encloses_long_limb_sum_beyond_4_ulps() {
        // 64 copies of 2^-53 added after 1.0 are swallowed by round-to-nearest
        // `estimate` (returning 1.0, off by 32 ULPs, defeating a 4-ULP nudge).
        let mut limbs = Vec::with_capacity(65);
        limbs.push(1.0);
        limbs.resize(65, 2.0_f64.powi(-53));
        assert_eq!(
            fs_ivl::expansion::estimate(&limbs).to_bits(),
            1.0_f64.to_bits()
        );
        let exact_sum = 1.0 + 64.0 * 2.0_f64.powi(-53);
        let enclosed = expansion_abs_interval(&limbs).expect("all limbs finite");
        assert!(
            enclosed.hi() >= exact_sum,
            "interval limb sum {} understated exact sum {exact_sum}",
            enclosed.hi()
        );
        // Empty and signed-zero limbs remain exact point zero.
        let zero = expansion_abs_interval(&[-0.0, 0.0]).expect("zeros finite");
        assert_eq!(zero.lo(), 0.0);
        assert_eq!(zero.hi(), 0.0);
        // Non-finite limbs are refused.
        assert_eq!(expansion_abs_interval(&[1.0, f64::NAN]), None);
        assert_eq!(expansion_abs_interval(&[f64::INFINITY]), None);
    }
}
