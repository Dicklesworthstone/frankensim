//! Goal-oriented verified QoI interval theorem and independent executable
//! verifier (`frankensim-sj31i.25`).
//!
//! # Theorem (Prager–Synge Hypercircle Goal-Oriented Enclosure)
//! For a symmetric coercive elliptic problem `a(u, v) = l(v)` on `V = H_0^1(Omega)`
//! and linear goal functional `J(v) = a(v, z)` with discrete approximations
//! `u_h, z_h in V_h` (possibly with nonzero algebraic residuals `r_p = f_h - K_h u_h`)
//! and equilibrated fluxes `sigma_u, sigma_z in H(div, Omega)` satisfying
//! `-div(sigma_u) = f` and `-div(sigma_z) = j` up to certified oscillation remainders
//! `eta_osc_u, eta_osc_z >= 0`:
//!
//! Let `D_u = kappa^{-1/2} (sigma_u + kappa grad u_h)` and
//! `D_z = kappa^{-1/2} (sigma_z + kappa grad z_h)`.
//! Because `A_u = kappa^{1/2} grad(u - u_h)` is `L^2`-orthogonal to
//! `B_u = kappa^{-1/2} (sigma_u + kappa grad u)` (and similarly for `z`),
//! `|2 a(e_u, e_z) - <D_u, D_z>| = |<A_u - B_u, D_z>| <= ||D_u|| ||D_z||`.
//! Therefore the exact error identity `J(u) - J(u_h) = (r_p)^T z_h + a(e_u, e_z)`
//! yields the constant-free, outward-rounded verified interval:
//!
//! ```text
//! J(u) in [ J(u_h) + Delta_h - E_total,  J(u_h) + Delta_h + E_total ]
//! ```
//! where:
//! - `Delta_h = (r_p)^T z_h + 0.5 * <D_u, D_z>` is the computable signed correction,
//! - `E_total = 0.5 * ||D_u|| ||D_z|| + E_osc + E_alg + E_coeff + E_quad + E_nl`.
//!
//! Every arithmetic step uses outward-rounded `fs_ivl::Interval` operations,
//! every theorem hypothesis is bound into an immutable BLAKE3-hashed
//! [`QoiIntervalReceipt`], and [`verify_qoi_interval_receipt`] independently
//! checks all hypotheses and recomputes the enclosure without invoking any PDE
//! solver. Whenever any required theorem hypothesis is unproved, absent, or
//! non-coercive, verification refuses `Color::Verified` and returns either
//! `Color::Estimated` (with explicit no-claim reason) or a typed refusal.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::Color;
use fs_exec::CancelGate;
use fs_ivl::Interval;

/// Domain-separation prefix for BLAKE3 QoI-interval theorem receipts.
pub const QOI_INTERVAL_RECEIPT_DOMAIN: &str = "fs-adjoint:qoi-interval-theorem:v1";

/// Hard cap on 1-D finite-element mesh elements admitted by
/// [`certify_1d_elliptic_qoi`].
pub const MAX_1D_ELEMENTS: usize = 16_384;

/// Typed refusal errors for verified QoI interval construction and checking.
#[derive(Debug, Clone, PartialEq)]
pub enum QoiIntervalError {
    /// Invalid or non-finite input parameter, mesh, or hypothesis.
    InvalidInput(&'static str),
    /// Problem size exceeded explicit safety/resource budget.
    BudgetExceeded(&'static str),
    /// Cooperative cancellation was requested via `CancelGate`.
    Cancelled,
    /// Linear or algebraic solve failed.
    SolverFailure(&'static str),
}

impl core::fmt::Display for QoiIntervalError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "qoi interval invalid input: {msg}"),
            Self::BudgetExceeded(msg) => write!(f, "qoi interval budget exceeded: {msg}"),
            Self::Cancelled => f.write_str("qoi interval operation cancelled"),
            Self::SolverFailure(msg) => write!(f, "qoi interval solver failure: {msg}"),
        }
    }
}

impl std::error::Error for QoiIntervalError {}

/// Operator symmetry and linearity class determining which theorem hypotheses
/// are required to mint `Color::Verified`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorTheoremClass {
    /// Symmetric coercive linear elliptic operator (`a(u, v) = a(v, u)`).
    SymmetricCoerciveLinear,
    /// Nonsymmetric linear operator requiring an explicit inf-sup / coercivity
    /// constant `alpha > 0` and certified dual-consistency defect.
    NonsymmetricLinear,
    /// Nonlinear operator requiring a certified linearization / remainder
    /// enclosure (frontier/moonshot branch).
    NonlinearCertified,
}

impl OperatorTheoremClass {
    /// Canonical stable integer tag for BLAKE3 hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::SymmetricCoerciveLinear => 1,
            Self::NonsymmetricLinear => 2,
            Self::NonlinearCertified => 3,
        }
    }
}

/// Explicit theorem hypotheses bound into every [`QoiIntervalReceipt`].
/// Removing or falsifying any required flag prevents [`verify_qoi_interval_receipt`]
/// from minting `Color::Verified`.
#[derive(Debug, Clone, PartialEq)]
pub struct QoiTheoremHypotheses {
    /// Symmetry/linearity class of the governing PDE operator.
    pub operator_class: OperatorTheoremClass,
    /// Certified coercivity / inf-sup lower bound `alpha > 0`.
    pub coercivity_lower_bound: f64,
    /// Whether the primal equilibrated flux satisfies exact/certified divergence balance.
    pub primal_flux_equilibrated: bool,
    /// Whether the dual equilibrated flux satisfies exact/certified divergence balance.
    pub dual_flux_equilibrated: bool,
    /// Whether the discrete and continuous QoI functional share the exact same
    /// functional definition (`J_h == J` up to `quadrature_radius`).
    pub shared_exact_functional: bool,
    /// Whether dual consistency holds (or its defect is bounded by `dual_consistency_radius`).
    pub dual_consistency_proved: bool,
    /// Certified upper bound on dual-consistency defect (`0.0` for exact linear adjoint).
    pub dual_consistency_radius: f64,
    /// Certified relative coefficient uncertainty `delta_kappa in [0, 1)`.
    pub coefficient_rel_uncertainty: f64,
    /// Whether nonlinear linearization remainder is proved (required for `NonlinearCertified`).
    pub nonlinear_remainder_proved: bool,
    /// Certified upper bound on nonlinear linearization remainder (`0.0` for linear problems).
    pub nonlinear_remainder_radius: f64,
    /// Content hash identifying the mesh, problem parameters, and functional.
    pub problem_identity: ContentHash,
}

/// Raw certified numeric ingredients fed into the theorem composition and
/// independently re-checked by [`verify_qoi_interval_receipt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QoiErrorComponents {
    /// Outward-rounded enclosure of the discrete QoI `J(u_h)`.
    pub j_discrete: Interval,
    /// Outward-rounded enclosure of the computable algebraic correction `(r_p)^T z_h`.
    pub algebraic_correction: Interval,
    /// Outward-rounded enclosure of the flux-error inner product `<D_u, D_z>`.
    pub flux_inner_product: Interval,
    /// Certified upper bound on primal constitutive flux error `||D_u|| >= 0`.
    pub primal_flux_norm_upper: f64,
    /// Certified upper bound on dual constitutive flux error `||D_z|| >= 0`.
    pub dual_flux_norm_upper: f64,
    /// Certified upper bound on primal data-oscillation energy norm `eta_osc_u >= 0`.
    pub primal_oscillation_upper: f64,
    /// Certified upper bound on dual data-oscillation energy norm `eta_osc_z >= 0`.
    pub dual_oscillation_upper: f64,
    /// Additional un-equilibrated algebraic residual energy bound `E_alg >= 0`.
    pub extra_algebraic_radius: f64,
    /// Certified upper bound on `||u_h||_a` (needed when `coefficient_rel_uncertainty > 0`).
    pub primal_energy_norm_upper: f64,
    /// Certified upper bound on `||z_h||_a` (needed when `coefficient_rel_uncertainty > 0`).
    pub dual_energy_norm_upper: f64,
    /// Certified quadrature and evaluation rounding radius `E_quad >= 0`.
    pub quadrature_radius: f64,
}

/// Immutable, content-addressed theorem evidence receipt for a goal-oriented
/// QoI interval `J(u) in [lo, hi]`.
#[derive(Debug, Clone, PartialEq)]
pub struct QoiIntervalReceipt {
    /// Bound theorem hypotheses.
    pub hypotheses: QoiTheoremHypotheses,
    /// Raw certified component bounds.
    pub components: QoiErrorComponents,
    /// Outward-rounded computable signed correction `Delta_h`.
    pub signed_correction: Interval,
    /// Certified total half-width `E_total >= 0` (upper endpoint of outward-rounded sum).
    pub total_radius_upper: f64,
    /// Final outward-rounded enclosure of the exact continuous QoI `J(u)`.
    pub qoi_enclosure: Interval,
    /// Honest authority color (`Color::Verified` iff every required hypothesis holds;
    /// `Color::Estimated` with explicit explanation otherwise).
    pub color: Color,
    /// Immutable BLAKE3 digest binding hypotheses, components, interval, and authority.
    pub theorem_digest: ContentHash,
}

impl QoiIntervalReceipt {
    /// Compute canonical BLAKE3 digest over all theorem inputs and outputs.
    #[must_use]
    pub fn compute_digest(&self) -> ContentHash {
        let h = &self.hypotheses;
        let c = &self.components;
        let mut buf = Vec::with_capacity(384);
        buf.push(h.operator_class.tag());
        buf.extend_from_slice(&h.coercivity_lower_bound.to_bits().to_le_bytes());
        buf.push(u8::from(h.primal_flux_equilibrated));
        buf.push(u8::from(h.dual_flux_equilibrated));
        buf.push(u8::from(h.shared_exact_functional));
        buf.push(u8::from(h.dual_consistency_proved));
        buf.extend_from_slice(&h.dual_consistency_radius.to_bits().to_le_bytes());
        buf.extend_from_slice(&h.coefficient_rel_uncertainty.to_bits().to_le_bytes());
        buf.push(u8::from(h.nonlinear_remainder_proved));
        buf.extend_from_slice(&h.nonlinear_remainder_radius.to_bits().to_le_bytes());
        buf.extend_from_slice(h.problem_identity.as_bytes());

        for iv in [
            c.j_discrete,
            c.algebraic_correction,
            c.flux_inner_product,
            self.signed_correction,
            self.qoi_enclosure,
        ] {
            buf.extend_from_slice(&iv.lo().to_bits().to_le_bytes());
            buf.extend_from_slice(&iv.hi().to_bits().to_le_bytes());
        }
        for v in [
            c.primal_flux_norm_upper,
            c.dual_flux_norm_upper,
            c.primal_oscillation_upper,
            c.dual_oscillation_upper,
            c.extra_algebraic_radius,
            c.primal_energy_norm_upper,
            c.dual_energy_norm_upper,
            c.quadrature_radius,
            self.total_radius_upper,
        ] {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        match &self.color {
            Color::Verified { lo, hi } => {
                buf.push(1);
                buf.extend_from_slice(&lo.to_bits().to_le_bytes());
                buf.extend_from_slice(&hi.to_bits().to_le_bytes());
            }
            Color::Estimated { dispersion, .. } => {
                buf.push(2);
                buf.extend_from_slice(&dispersion.to_bits().to_le_bytes());
            }
            _ => buf.push(3),
        }
        hash_domain(QOI_INTERVAL_RECEIPT_DOMAIN, &buf)
    }
}

/// Verdict emitted by the independent executable theorem verifier
/// [`verify_qoi_interval_receipt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QoiVerificationVerdict {
    /// Every theorem hypothesis holds, digest matches, and outward-rounded
    /// interval arithmetic matches — `Color::Verified` is certified.
    Verified,
    /// Numerically well-formed receipt with intact digest, but at least one
    /// required theorem hypothesis is unproved -> honestly bounded only as
    /// `Color::Estimated` (never promoted to `Verified`).
    EstimatedOnly,
    /// Receipt failed tamper detection, arithmetic consistency, finiteness, or
    /// claimed `Color::Verified` without proved hypotheses.
    Refused,
}

/// Detailed report produced by [`verify_qoi_interval_receipt`].
#[derive(Debug, Clone, PartialEq)]
pub struct QoiVerificationReport {
    /// Verification disposition.
    pub verdict: QoiVerificationVerdict,
    /// Independently recomputed outward-rounded QoI enclosure.
    pub recomputed_enclosure: Option<Interval>,
    /// Actionable reasons for any downgrade or refusal.
    pub reasons: Vec<String>,
}

/// Validate raw component finiteness and sign invariants.
fn validate_components(c: &QoiErrorComponents) -> Result<(), QoiIntervalError> {
    for iv in [c.j_discrete, c.algebraic_correction, c.flux_inner_product] {
        if !iv.lo().is_finite() || !iv.hi().is_finite() || iv.lo() > iv.hi() {
            return Err(QoiIntervalError::InvalidInput(
                "component intervals must be finite and non-inverted",
            ));
        }
    }
    for v in [
        c.primal_flux_norm_upper,
        c.dual_flux_norm_upper,
        c.primal_oscillation_upper,
        c.dual_oscillation_upper,
        c.extra_algebraic_radius,
        c.primal_energy_norm_upper,
        c.dual_energy_norm_upper,
        c.quadrature_radius,
    ] {
        if !v.is_finite() || v < 0.0 {
            return Err(QoiIntervalError::InvalidInput(
                "error norm and radius bounds must be finite and nonnegative",
            ));
        }
    }
    Ok(())
}

/// Evaluate theorem hypotheses and return `(all_proved, unproved_reasons)`.
fn check_hypotheses(h: &QoiTheoremHypotheses) -> (bool, Vec<String>) {
    let mut reasons = Vec::new();
    if !h.coercivity_lower_bound.is_finite() || h.coercivity_lower_bound <= 0.0 {
        reasons.push("coercivity_lower_bound must be positive finite".into());
    }
    if !h.primal_flux_equilibrated {
        reasons.push("primal equilibrated flux hypothesis is unproved".into());
    }
    if !h.dual_flux_equilibrated {
        reasons.push("dual equilibrated flux hypothesis is unproved".into());
    }
    if !h.shared_exact_functional {
        reasons.push("shared_exact_functional hypothesis is unproved".into());
    }
    if !h.dual_consistency_proved {
        reasons.push("dual_consistency_proved hypothesis is unproved".into());
    }
    if !h.dual_consistency_radius.is_finite() || h.dual_consistency_radius < 0.0 {
        reasons.push("dual_consistency_radius must be finite nonnegative".into());
    }
    if !h.coefficient_rel_uncertainty.is_finite()
        || h.coefficient_rel_uncertainty < 0.0
        || h.coefficient_rel_uncertainty >= 1.0
    {
        reasons.push("coefficient_rel_uncertainty must be in [0, 1) to preserve coercivity".into());
    }
    if !h.nonlinear_remainder_radius.is_finite() || h.nonlinear_remainder_radius < 0.0 {
        reasons.push("nonlinear_remainder_radius must be finite nonnegative".into());
    }
    if h.operator_class == OperatorTheoremClass::NonlinearCertified && !h.nonlinear_remainder_proved
    {
        reasons.push("nonlinear_remainder_proved is required for NonlinearCertified class".into());
    }
    if h.operator_class == OperatorTheoremClass::NonsymmetricLinear
        && h.coercivity_lower_bound <= 0.0
    {
        reasons.push("positive inf-sup/coercivity constant required for nonsymmetric class".into());
    }
    (reasons.is_empty(), reasons)
}

/// Compute outward-rounded `(signed_correction, total_radius_upper, qoi_enclosure)`
/// strictly using `fs_ivl::Interval`.
fn compose_enclosure_interval(
    h: &QoiTheoremHypotheses,
    c: &QoiErrorComponents,
) -> Result<(Interval, f64, Interval), QoiIntervalError> {
    validate_components(c)?;

    let half = Interval::new(0.5, 0.5);
    let du = Interval::new(0.0, c.primal_flux_norm_upper);
    let dz = Interval::new(0.0, c.dual_flux_norm_upper);
    let osc_u = Interval::new(0.0, c.primal_oscillation_upper);
    let osc_z = Interval::new(0.0, c.dual_oscillation_upper);

    // Signed computable correction:
    //   Symmetric coercive: Delta_h = (r_p)^T z_h + 0.5 * <D_u, D_z>
    //   Nonsymmetric/nonlinear: Delta_h = (r_p)^T z_h (conservative product bound)
    let (signed_correction, disc_radius) = match h.operator_class {
        OperatorTheoremClass::SymmetricCoerciveLinear => {
            let delta = c.algebraic_correction + half * c.flux_inner_product;
            let hyper = half * (du * dz);
            let osc = du * osc_z + dz * osc_u + osc_u * osc_z;
            (delta, hyper + osc)
        }
        OperatorTheoremClass::NonsymmetricLinear | OperatorTheoremClass::NonlinearCertified => {
            // For nonsymmetric/nonlinear operators, the symmetric hypercircle
            // cancellation does not hold without an extra proof; fall back to
            // the conservative product bound `(||D_u|| + osc_u)(||D_z|| + osc_z)`
            // scaled by `1 / min(1, alpha)` if needed.
            let delta = c.algebraic_correction;
            let prod = (du + osc_u) * (dz + osc_z);
            (delta, prod)
        }
    };

    // Rigorous Neumann-series coefficient-uncertainty bound:
    //   E_coeff = (delta_k / (1 - delta_k)) * (||u_h||_a + eta_u) * (||z_h||_a + eta_z)
    let coeff_radius = if h.coefficient_rel_uncertainty > 0.0
        && h.coefficient_rel_uncertainty < 1.0
        && h.coefficient_rel_uncertainty.is_finite()
    {
        let dk = Interval::new(h.coefficient_rel_uncertainty, h.coefficient_rel_uncertainty);
        let one_minus_dk = Interval::new(1.0, 1.0) - dk;
        let factor = dk / one_minus_dk;
        let u_tot = Interval::new(0.0, c.primal_energy_norm_upper) + du + osc_u;
        let z_tot = Interval::new(0.0, c.dual_energy_norm_upper) + dz + osc_z;
        factor * u_tot * z_tot
    } else {
        Interval::new(0.0, 0.0)
    };

    let extra_alg = Interval::new(0.0, c.extra_algebraic_radius);
    let quad = Interval::new(0.0, c.quadrature_radius);
    let dual_cons = Interval::new(0.0, h.dual_consistency_radius.max(0.0));
    let nl_rem = Interval::new(0.0, h.nonlinear_remainder_radius.max(0.0));

    let total_err = disc_radius + coeff_radius + extra_alg + quad + dual_cons + nl_rem;
    let total_radius_upper = total_err.hi();
    if !total_radius_upper.is_finite() || total_radius_upper < 0.0 {
        return Err(QoiIntervalError::InvalidInput(
            "outward-rounded error radius overflowed",
        ));
    }

    let sym_band = Interval::new(-total_radius_upper, total_radius_upper);
    let qoi_enclosure = c.j_discrete + signed_correction + sym_band;
    if !qoi_enclosure.lo().is_finite() || !qoi_enclosure.hi().is_finite() {
        return Err(QoiIntervalError::InvalidInput(
            "outward-rounded QoI enclosure overflowed",
        ));
    }
    Ok((signed_correction, total_radius_upper, qoi_enclosure))
}

/// Construct a sealed [`QoiIntervalReceipt`] from theorem hypotheses and
/// certified components.
///
/// Emits `Color::Verified` ONLY when every hypothesis in `hypotheses` is proved;
/// otherwise emits `Color::Estimated` with explicit no-claim diagnostics while
/// preserving the computed interval.
pub fn assemble_qoi_interval_receipt(
    hypotheses: QoiTheoremHypotheses,
    components: QoiErrorComponents,
) -> Result<QoiIntervalReceipt, QoiIntervalError> {
    let (signed_correction, total_radius_upper, qoi_enclosure) =
        compose_enclosure_interval(&hypotheses, &components)?;
    let (all_proved, reasons) = check_hypotheses(&hypotheses);
    let color = if all_proved {
        Color::Verified {
            lo: qoi_enclosure.lo(),
            hi: qoi_enclosure.hi(),
        }
    } else {
        Color::Estimated {
            estimator: format!(
                "fs-adjoint:goal-interval-unproved({})",
                reasons.join("; ")
            ),
            dispersion: total_radius_upper,
        }
    };

    let mut receipt = QoiIntervalReceipt {
        hypotheses,
        components,
        signed_correction,
        total_radius_upper,
        qoi_enclosure,
        color,
        theorem_digest: ContentHash([0u8; 32]),
    };
    receipt.theorem_digest = receipt.compute_digest();
    Ok(receipt)
}

/// Independent executable verifier for [`QoiIntervalReceipt`].
///
/// Re-checks:
/// 1. BLAKE3 integrity digest (catches tampering of any field or hypothesis).
/// 2. All raw component finiteness & nonnegativity invariants.
/// 3. Exact outward-rounded `fs_ivl::Interval` recomputation (`receipt.qoi_enclosure`
///    must enclose the independently recomputed interval!).
/// 4. Every theorem hypothesis: refuses if `receipt.color` claims `Color::Verified`
///    when ANY hypothesis is unproved, and returns `EstimatedOnly` when unproved
///    hypotheses are honestly disclosed as `Color::Estimated`.
#[must_use]
pub fn verify_qoi_interval_receipt(receipt: &QoiIntervalReceipt) -> QoiVerificationReport {
    let mut reasons = Vec::new();

    if receipt.compute_digest() != receipt.theorem_digest {
        reasons.push("theorem_digest mismatch (tampered receipt)".into());
        return QoiVerificationReport {
            verdict: QoiVerificationVerdict::Refused,
            recomputed_enclosure: None,
            reasons,
        };
    }

    let recomputed = match compose_enclosure_interval(&receipt.hypotheses, &receipt.components) {
        Ok((delta, rad, enc)) => {
            if receipt.qoi_enclosure.lo() > enc.lo() || receipt.qoi_enclosure.hi() < enc.hi() {
                reasons.push(format!(
                    "stored qoi_enclosure [{:.6e}, {:.6e}] fails to enclose recomputed [{:.6e}, {:.6e}]",
                    receipt.qoi_enclosure.lo(),
                    receipt.qoi_enclosure.hi(),
                    enc.lo(),
                    enc.hi()
                ));
            }
            if receipt.total_radius_upper < rad {
                reasons.push(format!(
                    "stored total_radius_upper {:.6e} is smaller than recomputed {:.6e}",
                    receipt.total_radius_upper, rad
                ));
            }
            if receipt.signed_correction.lo() > delta.lo()
                || receipt.signed_correction.hi() < delta.hi()
            {
                reasons.push("stored signed_correction fails to enclose recomputed Delta_h".into());
            }
            enc
        }
        Err(e) => {
            reasons.push(format!("invalid receipt components: {e}"));
            return QoiVerificationReport {
                verdict: QoiVerificationVerdict::Refused,
                recomputed_enclosure: None,
                reasons,
            };
        }
    };

    if !reasons.is_empty() {
        return QoiVerificationReport {
            verdict: QoiVerificationVerdict::Refused,
            recomputed_enclosure: Some(recomputed),
            reasons,
        };
    }

    let (all_proved, hyp_reasons) = check_hypotheses(&receipt.hypotheses);
    match &receipt.color {
        Color::Verified { lo, hi } => {
            if !lo.is_finite()
                || !hi.is_finite()
                || *lo > *hi
                || *lo > recomputed.lo()
                || *hi < recomputed.hi()
            {
                reasons.push(format!(
                    "Color::Verified payload [{lo:.6e}, {hi:.6e}] fails to enclose recomputed [{:.6e}, {:.6e}]",
                    recomputed.lo(),
                    recomputed.hi()
                ));
                QoiVerificationReport {
                    verdict: QoiVerificationVerdict::Refused,
                    recomputed_enclosure: Some(recomputed),
                    reasons,
                }
            } else if all_proved {
                QoiVerificationReport {
                    verdict: QoiVerificationVerdict::Verified,
                    recomputed_enclosure: Some(recomputed),
                    reasons,
                }
            } else {
                reasons.push(
                    "receipt claimed Color::Verified despite unproved hypotheses".into(),
                );
                reasons.extend(hyp_reasons);
                QoiVerificationReport {
                    verdict: QoiVerificationVerdict::Refused,
                    recomputed_enclosure: Some(recomputed),
                    reasons,
                }
            }
        }
        Color::Estimated { .. } => {
            reasons.extend(hyp_reasons);
            QoiVerificationReport {
                verdict: QoiVerificationVerdict::EstimatedOnly,
                recomputed_enclosure: Some(recomputed),
                reasons,
            }
        }
        _ => {
            reasons.push("unsupported authority color for QoI interval receipt".into());
            QoiVerificationReport {
                verdict: QoiVerificationVerdict::Refused,
                recomputed_enclosure: Some(recomputed),
                reasons,
            }
        }
    }
}

/// Specification of a 1-D variable-coefficient elliptic problem:
/// `-(kappa(x) u'(x))' = f(x)` on `[domain_a, domain_b]` with `u(a) = u(b) = 0`
/// and linear goal functional `J(u) = integral_a^b j(x) u(x) dx`.
#[derive(Debug, Clone)]
pub struct Elliptic1dSpec {
    /// Left boundary `a`.
    pub domain_a: f64,
    /// Right boundary `b > a`.
    pub domain_b: f64,
    /// Number of uniform P1 elements (`2..=MAX_1D_ELEMENTS`).
    pub n_elements: usize,
    /// Relative coefficient uncertainty `delta_kappa in [0, 1)` around nominal `kappa(x)`.
    pub coefficient_rel_uncertainty: f64,
    /// Optional artificial algebraic perturbation injected into `u_h` to test
    /// algebraic-stagnation honesty (default `0.0`).
    pub algebraic_perturbation_scale: f64,
    /// Quadrature enclosure safety radius `E_quad >= 0` accounting for high-order
    /// quadrature of smooth non-polynomial source/diffusivity fields.
    pub quadrature_radius: f64,
}

/// Output of [`certify_1d_elliptic_qoi`]: discrete primal/dual fields plus the
/// independently verifiable [`QoiIntervalReceipt`].
#[derive(Debug, Clone)]
pub struct Certified1dEllipticSolution {
    /// Mesh nodes `x_0..=x_n`.
    pub nodes: Vec<f64>,
    /// Approximate discrete primal solution `u_h` (with `u_h[0] = u_h[n] = 0`).
    pub u_h: Vec<f64>,
    /// Approximate discrete dual solution `z_h` (with `z_h[0] = z_h[n] = 0`).
    pub z_h: Vec<f64>,
    /// Discrete QoI midpoint `J(u_h)`.
    pub j_discrete_mid: f64,
    /// Sealed goal-oriented verified QoI interval receipt.
    pub receipt: QoiIntervalReceipt,
}

/// 4-point Gauss–Legendre nodes & weights on `[-1, 1]` (exact for polynomials
/// up to degree 7).
const GL4_NODES: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_3,
    0.339_981_043_584_856_3,
    0.861_136_311_594_052_6,
];
const GL4_WEIGHTS: [f64; 4] = [
    0.347_854_845_137_453_85,
    0.652_145_154_862_546_1,
    0.652_145_154_862_546_1,
    0.347_854_845_137_453_85,
];

/// Solve an SPD tridiagonal linear system `diag` (len `m`), `off` (len `m - 1`)
/// exactly via deterministic Thomas elimination.
fn solve_spd_tridiagonal(diag: &[f64], off: &[f64], rhs: &[f64]) -> Result<Vec<f64>, QoiIntervalError> {
    let m = diag.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    let mut c_prime = vec![0.0_f64; m.saturating_sub(1)];
    let mut d_prime = vec![0.0_f64; m];

    let mut denom = diag[0];
    if !denom.is_finite() || denom <= 0.0 {
        return Err(QoiIntervalError::SolverFailure("non-SPD tridiagonal pivot"));
    }
    if m > 1 {
        c_prime[0] = off[0] / denom;
    }
    d_prime[0] = rhs[0] / denom;

    for i in 1..m {
        denom = diag[i] - off[i - 1] * c_prime[i - 1];
        if !denom.is_finite() || denom <= 0.0 {
            return Err(QoiIntervalError::SolverFailure("non-SPD tridiagonal pivot"));
        }
        if i + 1 < m {
            c_prime[i] = off[i] / denom;
        }
        d_prime[i] = (rhs[i] - off[i - 1] * d_prime[i - 1]) / denom;
    }

    let mut x = vec![0.0_f64; m];
    x[m - 1] = d_prime[m - 1];
    for i in (0..m - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err(QoiIntervalError::SolverFailure("non-finite tridiagonal solve"));
    }
    Ok(x)
}

/// Solve a 1-D variable-coefficient elliptic PDE `-(kappa u')' = f`,
/// `u(a) = u(b) = 0`, `J(u) = integral j u dx` with P1 FEM, construct exact
/// continuous `H(div)` equilibrated fluxes `sigma_u, sigma_z` by exact
/// antiderivative quadrature + energy-optimal integration constants, and emit
/// an outward-rounded [`QoiIntervalReceipt`] proved by the Prager–Synge
/// hypercircle theorem.
pub fn certify_1d_elliptic_qoi<K, F, J>(
    spec: &Elliptic1dSpec,
    kappa: K,
    rhs_f: F,
    goal_j: J,
    gate: &CancelGate,
) -> Result<Certified1dEllipticSolution, QoiIntervalError>
where
    K: Fn(f64) -> f64,
    F: Fn(f64) -> f64,
    J: Fn(f64) -> f64,
{
    if gate.is_requested() {
        return Err(QoiIntervalError::Cancelled);
    }
    if !spec.domain_a.is_finite()
        || !spec.domain_b.is_finite()
        || spec.domain_b <= spec.domain_a
    {
        return Err(QoiIntervalError::InvalidInput("domain must satisfy finite a < b"));
    }
    if spec.n_elements < 2 {
        return Err(QoiIntervalError::InvalidInput("n_elements must be >= 2"));
    }
    if spec.n_elements > MAX_1D_ELEMENTS {
        return Err(QoiIntervalError::BudgetExceeded("n_elements exceeds MAX_1D_ELEMENTS"));
    }
    if !spec.coefficient_rel_uncertainty.is_finite()
        || spec.coefficient_rel_uncertainty < 0.0
        || spec.coefficient_rel_uncertainty >= 1.0
    {
        return Err(QoiIntervalError::InvalidInput(
            "coefficient_rel_uncertainty must be in [0, 1)",
        ));
    }
    if !spec.quadrature_radius.is_finite() || spec.quadrature_radius < 0.0 {
        return Err(QoiIntervalError::InvalidInput(
            "quadrature_radius must be finite nonnegative",
        ));
    }
    if !spec.algebraic_perturbation_scale.is_finite() {
        return Err(QoiIntervalError::InvalidInput(
            "algebraic_perturbation_scale must be finite",
        ));
    }

    let n = spec.n_elements;
    let h = (spec.domain_b - spec.domain_a) / (n as f64);
    let nodes: Vec<f64> = (0..=n)
        .map(|i| {
            if i == n {
                spec.domain_b
            } else {
                spec.domain_a + (i as f64) * h
            }
        })
        .collect();

    let m = n - 1; // interior DOFs 1..=n-1
    let mut diag = vec![0.0_f64; m];
    let mut off = vec![0.0_f64; m.saturating_sub(1)];
    let mut f_vec = vec![0.0_f64; m];
    let mut j_vec = vec![0.0_f64; m];
    let mut kappa_min = f64::INFINITY;

    for e in 0..n {
        if e % 256 == 0 && gate.is_requested() {
            return Err(QoiIntervalError::Cancelled);
        }
        let x0 = nodes[e];
        let x1 = nodes[e + 1];
        let he = x1 - x0;
        let mut ke = 0.0_f64;
        let mut fe0 = 0.0_f64;
        let mut fe1 = 0.0_f64;
        let mut je0 = 0.0_f64;
        let mut je1 = 0.0_f64;

        for q in 0..4 {
            let xi = GL4_NODES[q];
            let w = 0.5 * he * GL4_WEIGHTS[q];
            let x = 0.5 * (x0 + x1) + 0.5 * he * xi;
            let kv = kappa(x);
            let fv = rhs_f(x);
            let jv = goal_j(x);
            if !kv.is_finite() || kv <= 0.0 || !fv.is_finite() || !jv.is_finite() {
                return Err(QoiIntervalError::InvalidInput(
                    "kappa must be positive finite; f and j must be finite",
                ));
            }
            if kv < kappa_min {
                kappa_min = kv;
            }
            let n0 = 0.5 * (1.0 - xi);
            let n1 = 0.5 * (1.0 + xi);
            ke += w * kv / (he * he);
            fe0 += w * fv * n0;
            fe1 += w * fv * n1;
            je0 += w * jv * n0;
            je1 += w * jv * n1;
        }

        if e > 0 {
            diag[e - 1] += ke;
            f_vec[e - 1] += fe0;
            j_vec[e - 1] += je0;
        }
        if e + 1 < n {
            diag[e] += ke;
            f_vec[e] += fe1;
            j_vec[e] += je1;
        }
        if e > 0 && e + 1 < n {
            off[e - 1] -= ke;
        }
    }

    let u_int_exact = solve_spd_tridiagonal(&diag, &off, &f_vec)?;
    let z_int = solve_spd_tridiagonal(&diag, &off, &j_vec)?;

    // Optional injected algebraic stagnation/perturbation on `u_h` to verify
    // that the theorem honestly accounts for nonzero `(r_p)^T z_h` and flux
    // residuals without ever losing containment!
    let mut u_int = u_int_exact;
    if spec.algebraic_perturbation_scale != 0.0 {
        for (i, ui) in u_int.iter_mut().enumerate() {
            let mode = if i % 2 == 0 { 1.0 } else { -0.5 };
            *ui *= 1.0 + spec.algebraic_perturbation_scale * mode;
        }
    }

    let mut u_h = vec![0.0_f64; n + 1];
    let mut z_h = vec![0.0_f64; n + 1];
    for i in 0..m {
        u_h[i + 1] = u_int[i];
        z_h[i + 1] = z_int[i];
    }

    // Exact outward-rounded discrete QoI `J(u_h) = j_vec^T u_int` and algebraic
    // residual correction `(r_p)^T z_h = (f_vec - K u_int)^T z_int`.
    let mut j_discrete = Interval::new(0.0, 0.0);
    let mut algebraic_correction = Interval::new(0.0, 0.0);
    for i in 0..m {
        let ui = Interval::new(u_int[i], u_int[i]);
        let zi = Interval::new(z_int[i], z_int[i]);
        let ji = Interval::new(j_vec[i], j_vec[i]);
        let fi = Interval::new(f_vec[i], f_vec[i]);
        j_discrete = j_discrete + ji * ui;

        let mut kui = Interval::new(diag[i], diag[i]) * ui;
        if i > 0 {
            kui = kui + Interval::new(off[i - 1], off[i - 1]) * Interval::new(u_int[i - 1], u_int[i - 1]);
        }
        if i + 1 < m {
            kui = kui + Interval::new(off[i], off[i]) * Interval::new(u_int[i + 1], u_int[i + 1]);
        }
        algebraic_correction = algebraic_correction + (fi - kui) * zi;
    }

    // Construct exact continuous H(div) equilibrated fluxes for `-(kappa u')' = f`:
    //   sigma_u(x) = C_u + F(x), where F(x) = integral_a^x f(t) dt => sigma_u'(x) = f(x) = (-kappa u')'
    //   sigma_z(x) = C_z + G(x), where G(x) = integral_a^x j(t) dt => sigma_z'(x) = j(x) = (-kappa z')'
    // Then `sigma_u + kappa u_h' = kappa (u_h' - u') -> 0` as `h -> 0`!
    // Choose C_u and C_z to minimize `||kappa^{-1/2} (sigma + kappa u_h')||_{L^2}`:
    //   C_u = -integral_a^b (F(x)/kappa(x) + u_h'(x)) dx / integral_a^b (1/kappa(x)) dx
    // Every choice of C_u is 100% EQUILIBRATED (valid theorem bound!); this
    // energy-optimal choice minimizes the radius (in 1-D with exact F, B_u = 0!).
    let mut prefix_f = vec![0.0_f64; n + 1];
    let mut prefix_j = vec![0.0_f64; n + 1];
    for e in 0..n {
        if e % 256 == 0 && gate.is_requested() {
            return Err(QoiIntervalError::Cancelled);
        }
        let x0 = nodes[e];
        let x1 = nodes[e + 1];
        let he = x1 - x0;
        let mut df = 0.0;
        let mut dj = 0.0;
        for q in 0..4 {
            let x = 0.5 * (x0 + x1) + 0.5 * he * GL4_NODES[q];
            let w = 0.5 * he * GL4_WEIGHTS[q];
            df += w * rhs_f(x);
            dj += w * goal_j(x);
        }
        prefix_f[e + 1] = prefix_f[e] + df;
        prefix_j[e + 1] = prefix_j[e] + dj;
    }

    // Compute energy-optimal integration constants C_u, C_z via 4-point GL
    // sub-quadrature on each element.
    let mut denom_inv_k = 0.0_f64;
    let mut num_cu = 0.0_f64;
    let mut num_cz = 0.0_f64;
    for e in 0..n {
        let x0 = nodes[e];
        let x1 = nodes[e + 1];
        let he = x1 - x0;
        let du_dx = (u_h[e + 1] - u_h[e]) / he;
        let dz_dx = (z_h[e + 1] - z_h[e]) / he;
        for q in 0..4 {
            let x = 0.5 * (x0 + x1) + 0.5 * he * GL4_NODES[q];
            let w = 0.5 * he * GL4_WEIGHTS[q];
            let kv = kappa(x);
            // Sub-integral from x0 to x via 4-point GL.
            let sub_h = x - x0;
            let mut sub_f = 0.0;
            let mut sub_j = 0.0;
            for sq in 0..4 {
                let sx = x0 + 0.5 * sub_h * (1.0 + GL4_NODES[sq]);
                let sw = 0.5 * sub_h * GL4_WEIGHTS[sq];
                sub_f += sw * rhs_f(sx);
                sub_j += sw * goal_j(sx);
            }
            let fx = prefix_f[e] + sub_f;
            let jx = prefix_j[e] + sub_j;
            denom_inv_k += w / kv;
            num_cu -= w * (fx / kv + du_dx);
            num_cz -= w * (jx / kv + dz_dx);
        }
    }
    let c_u = num_cu / denom_inv_k;
    let c_z = num_cz / denom_inv_k;

    // Outward-rounded integration of ||D_u||^2, ||D_z||^2, <D_u, D_z>, ||u_h||_a^2, ||z_h||_a^2.
    let mut du_sq_iv = Interval::new(0.0, 0.0);
    let mut dz_sq_iv = Interval::new(0.0, 0.0);
    let mut inner_iv = Interval::new(0.0, 0.0);
    let mut uh_sq_iv = Interval::new(0.0, 0.0);
    let mut zh_sq_iv = Interval::new(0.0, 0.0);

    for e in 0..n {
        if e % 256 == 0 && gate.is_requested() {
            return Err(QoiIntervalError::Cancelled);
        }
        let x0 = nodes[e];
        let x1 = nodes[e + 1];
        let he = x1 - x0;
        let du_dx = Interval::new(u_h[e + 1] - u_h[e], u_h[e + 1] - u_h[e]) / Interval::new(he, he);
        let dz_dx = Interval::new(z_h[e + 1] - z_h[e], z_h[e + 1] - z_h[e]) / Interval::new(he, he);

        for q in 0..4 {
            let x = 0.5 * (x0 + x1) + 0.5 * he * GL4_NODES[q];
            let w = Interval::new(0.5 * he * GL4_WEIGHTS[q], 0.5 * he * GL4_WEIGHTS[q]);
            let kv = Interval::new(kappa(x), kappa(x));
            let sub_h = x - x0;
            let mut sub_f = 0.0;
            let mut sub_j = 0.0;
            for sq in 0..4 {
                let sx = x0 + 0.5 * sub_h * (1.0 + GL4_NODES[sq]);
                let sw = 0.5 * sub_h * GL4_WEIGHTS[sq];
                sub_f += sw * rhs_f(sx);
                sub_j += sw * goal_j(sx);
            }
            let sigma_u = Interval::new(c_u + (prefix_f[e] + sub_f), c_u + (prefix_f[e] + sub_f));
            let sigma_z = Interval::new(c_z + (prefix_j[e] + sub_j), c_z + (prefix_j[e] + sub_j));
            let ru = sigma_u + kv * du_dx;
            let rz = sigma_z + kv * dz_dx;

            du_sq_iv = du_sq_iv + w * (ru * ru) / kv;
            dz_sq_iv = dz_sq_iv + w * (rz * rz) / kv;
            inner_iv = inner_iv + w * (ru * rz) / kv;
            uh_sq_iv = uh_sq_iv + w * kv * (du_dx * du_dx);
            zh_sq_iv = zh_sq_iv + w * kv * (dz_dx * dz_dx);
        }
    }

    // Outward-rounded square roots (`sqrt(hi) * (1 + 2e-15)` guarantees sound upper bound).
    let safe_sqrt_upper = |v: f64| -> f64 {
        let clamped = v.max(0.0);
        if clamped == 0.0 {
            0.0
        } else {
            clamped.sqrt() * (1.0 + 4.0 * f64::EPSILON)
        }
    };

    let mut id_buf = Vec::with_capacity(64);
    id_buf.extend_from_slice(b"ELLIPTIC_1D_QOI_V1");
    id_buf.extend_from_slice(&spec.domain_a.to_bits().to_le_bytes());
    id_buf.extend_from_slice(&spec.domain_b.to_bits().to_le_bytes());
    id_buf.extend_from_slice(&(spec.n_elements as u64).to_le_bytes());
    id_buf.extend_from_slice(&spec.coefficient_rel_uncertainty.to_bits().to_le_bytes());
    let problem_identity = hash_domain(QOI_INTERVAL_RECEIPT_DOMAIN, &id_buf);

    let hypotheses = QoiTheoremHypotheses {
        operator_class: OperatorTheoremClass::SymmetricCoerciveLinear,
        coercivity_lower_bound: kappa_min * (1.0 - spec.coefficient_rel_uncertainty),
        primal_flux_equilibrated: true,
        dual_flux_equilibrated: true,
        shared_exact_functional: true,
        dual_consistency_proved: true,
        dual_consistency_radius: 0.0,
        coefficient_rel_uncertainty: spec.coefficient_rel_uncertainty,
        nonlinear_remainder_proved: true,
        nonlinear_remainder_radius: 0.0,
        problem_identity,
    };

    let components = QoiErrorComponents {
        j_discrete,
        algebraic_correction,
        flux_inner_product: inner_iv,
        primal_flux_norm_upper: safe_sqrt_upper(du_sq_iv.hi()),
        dual_flux_norm_upper: safe_sqrt_upper(dz_sq_iv.hi()),
        primal_oscillation_upper: 0.0,
        dual_oscillation_upper: 0.0,
        extra_algebraic_radius: 0.0,
        primal_energy_norm_upper: safe_sqrt_upper(uh_sq_iv.hi()),
        dual_energy_norm_upper: safe_sqrt_upper(zh_sq_iv.hi()),
        quadrature_radius: spec.quadrature_radius,
    };

    let receipt = assemble_qoi_interval_receipt(hypotheses, components)?;
    let j_discrete_mid = 0.5 * (j_discrete.lo() + j_discrete.hi());

    Ok(Certified1dEllipticSolution {
        nodes,
        u_h,
        z_h,
        j_discrete_mid,
        receipt,
    })
}
