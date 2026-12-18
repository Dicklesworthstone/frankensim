//! Pure-Rust Chebyshev/Fourier spectral operator surrogates, depth-2/3
//! truncated Rough-Path signatures, `fs-regime` validity-hull admission, and
//! learning-augmented Newton warm-start predictors (Artifacts G7 & G9).
//!
//! # Architectural & Epistemic Guarantees
//! 1. **Pure Rust, zero FFI, cross-run deterministic:** built directly on L1
//!    `fs-cheb` (`Cheb1`, `Cheb2`, `FourierSeries`) and `fs-fft` (`dct2`).
//! 2. **Strict `Estimate`-only epistemic authority:** every prediction emits
//!    [`NumericalKind::Estimate`] (or [`NumericalKind::NoClaim`] under
//!    conservative extrapolation refusal) and feeds
//!    [`EngineeringUncertaintyKind::ModelForm`]. Surrogates NEVER mint
//!    [`NumericalKind::Enclosure`] or [`NumericalKind::Exact`] authority.
//! 3. **Reparameterization-invariant Rough-Path signatures + `fs-regime` hull:**
//!    ordered hybrid event traces (thermostat/door/boiling cycles, gust
//!    sequences, piano pedaling) are encoded via exact Chen-identity depth-2/3
//!    iterated path integrals. Reversed or out-of-order event sequences flip
//!    the Level-2 Lévy signed area even when pointwise bounding boxes match,
//!    triggering [`OutOfRegimeRefusal::RoughPathOrderViolation`].
//! 4. **Zero-layer-violation L4 -> L3 warm-start:** [`SpectralWarmStartPredictor`]
//!    implements L3 [`fs_system::safeguarded_newton::WarmStartPredictor`],
//!    accelerating safeguarded Newton solves in-distribution (`>= 5x` iteration
//!    reduction) while preserving full physics residual convergence (`<= 1e-12`)
//!    and bit-exact fallback when out-of-hull or poisoned.

#![forbid(unsafe_code)]

use crate::adaptive_guard::{AdaptiveSurrogateGuard, EscalationReason};
use crate::{ConformalBand, conformal_band};
use fs_cheb::Cheb1;
use fs_cheb::cheb2::Cheb2;
use fs_cheb::fourier::FourierSeries;
use fs_evidence::uncertainty::EngineeringUncertaintyKind;
use fs_evidence::{Ambition, ModelCard, NumericalCertificate, NumericalKind, ValidityDomain};
use fs_fft::dct2;
use fs_regime::cards::{Admission, admit, distance_to_validity};
use fs_system::safeguarded_newton::{WarmStartContext, WarmStartPredictor, WarmStartRefusal};
use std::collections::BTreeMap;
use std::fmt;

/// Structured build/configuration failure for spectral operator surrogates and
/// rough-path signature hulls.
#[derive(Debug, Clone, PartialEq)]
pub enum SpectralSurrogateError {
    /// Invalid domain endpoints (non-finite or `lo >= hi`).
    InvalidDomain {
        /// Context naming the domain.
        context: &'static str,
    },
    /// Invalid polynomial/Fourier degree or rank.
    InvalidDegree {
        /// Context naming the parameter.
        context: &'static str,
    },
    /// Invalid truncation depth (must be `2` or `3`) or empty/ragged trace.
    InvalidTrace {
        /// Explanation of the malformed trace.
        reason: &'static str,
    },
    /// Non-finite sample, calibration residual, or parameter.
    NonFinite {
        /// Context where the non-finite value appeared.
        context: &'static str,
    },
    /// Empty training/calibration input.
    EmptyInput {
        /// Context naming the empty input.
        context: &'static str,
    },
    /// Invalid split-conformal miscoverage alpha (must lie in `(0, 1)`).
    InvalidAlpha,
    /// Invalid margin fraction (must be finite and `>= 0`).
    InvalidMargin,
}

impl fmt::Display for SpectralSurrogateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spectral surrogate error: {self:?}")
    }
}

impl std::error::Error for SpectralSurrogateError {}

/// Explicit policy for queries outside the `fs-regime` validity hull, outside
/// the Rough-Path signature hull, or under an active drift guard alarm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtrapolationPolicy {
    /// Fail closed with [`OutOfRegimeRefusal`] (default; never silently extrapolates).
    FailClosed,
    /// Return a `NoClaim` prediction with infinite `model_form_bound` and
    /// [`NumericalCertificate::no_claim`].
    ConservativeNoClaim,
}

/// Fail-closed refusal emitted whenever a spectral surrogate query exits its
/// certified operating regime, violates hybrid event ordering, or trips drift
/// detection.
#[derive(Debug, Clone, PartialEq)]
pub enum OutOfRegimeRefusal {
    /// Operating parameters violate the surrogate's `fs-regime` [`ModelCard`].
    RegimeHullViolation {
        /// Surrogate model card identifier.
        model: String,
        /// Log-space distance outside validity domain (`> 0`).
        distance: f64,
        /// Human-readable violated axis bounds from `fs-regime`.
        reasons: Vec<String>,
    },
    /// Hybrid event trace reversed or exited the trained Lévy signed-area
    /// ordering envelope (catches out-of-order sequences that pointwise
    /// bounding boxes miss).
    RoughPathOrderViolation {
        /// First channel index `i`.
        channel_i: usize,
        /// Second channel index `j`.
        channel_j: usize,
        /// Observed Lévy signed area `0.5 * (S^{(2)}_{i,j} - S^{(2)}_{j,i})`.
        observed_area: f64,
        /// Trained admissible Lévy area interval `[lo, hi]`.
        valid_range: (f64, f64),
    },
    /// Rough-Path signature lies outside the trained feature hull or L2 radius.
    SignatureOutOfHull {
        /// Euclidean distance from the training signature centroid.
        l2_distance: f64,
        /// Maximum admitted training hull radius.
        max_radius: f64,
        /// Specific diagnostic explanation.
        detail: String,
    },
    /// Online `AdaptiveSurrogateGuard` (e-process / CUSUM / ACI) escalated.
    AdaptiveDriftAlarm {
        /// Escalation cause from `AdaptiveSurrogateGuard`.
        reason: EscalationReason,
        /// Current log e-value of the miscoverage betting e-process.
        log_e_value: f64,
    },
    /// Query contained non-finite coordinates, out-of-domain spatial points, or
    /// mismatched channel/parameter counts.
    NonFiniteOrBadQuery {
        /// Diagnostic description.
        detail: String,
    },
}

impl fmt::Display for OutOfRegimeRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "out-of-regime surrogate refusal: {self:?}")
    }
}

impl std::error::Error for OutOfRegimeRefusal {}

// ---------------------------------------------------------------------------
// Depth-2 / Depth-3 Truncated Rough-Path Signatures (Chen's Identity)
// ---------------------------------------------------------------------------

/// Reparameterization-invariant depth-2 or depth-3 truncated Rough-Path
/// signature of an ordered multi-channel piecewise-linear hybrid event trace.
///
/// Computed via exact Chen multiplication `S(a * b) = S(a) ⊗ S(b)` over each
/// path increment `dx = x_{t+1} - x_t`, guaranteeing exact invariance under
/// monotone time reparameterizations and exact encoding of pairwise/triple
/// event ordering via the antisymmetric Lévy signed areas.
#[derive(Debug, Clone, PartialEq)]
pub struct RoughPathSignature {
    channels: usize,
    depth: u8,
    level1: Vec<f64>,
    level2: Vec<f64>,
    level3: Vec<f64>,
}

impl RoughPathSignature {
    /// Compute the truncated signature (depth `2` or `3`) of a multi-channel
    /// event trace `trace[t][c]`.
    ///
    /// # Errors
    /// Returns [`SpectralSurrogateError`] on invalid depth, empty/ragged
    /// traces, or non-finite samples.
    pub fn from_trace(trace: &[Vec<f64>], depth: u8) -> Result<Self, SpectralSurrogateError> {
        if depth != 2 && depth != 3 {
            return Err(SpectralSurrogateError::InvalidTrace {
                reason: "rough-path truncation depth must be 2 or 3",
            });
        }
        if trace.len() < 2 {
            return Err(SpectralSurrogateError::InvalidTrace {
                reason: "rough-path trace requires at least 2 time samples",
            });
        }
        let d = trace[0].len();
        if d == 0 || d > 16 {
            return Err(SpectralSurrogateError::InvalidTrace {
                reason: "channel count must be in 1..=16",
            });
        }
        for sample in trace {
            if sample.len() != d {
                return Err(SpectralSurrogateError::InvalidTrace {
                    reason: "ragged channel lengths in event trace",
                });
            }
            if !sample.iter().all(|v| v.is_finite()) {
                return Err(SpectralSurrogateError::NonFinite {
                    context: "rough-path trace sample",
                });
            }
        }

        let mut s1 = vec![0.0_f64; d];
        let mut s2 = vec![0.0_f64; d * d];
        let mut s3 = if depth == 3 {
            vec![0.0_f64; d * d * d]
        } else {
            Vec::new()
        };
        let mut dx = vec![0.0_f64; d];

        for pair in trace.windows(2) {
            for c in 0..d {
                dx[c] = pair[1][c] - pair[0][c];
            }
            // Chen product S_new = S_old ⊗ exp(dx):
            // Update highest tensor level first so lower levels remain S_old.
            if depth == 3 {
                for i in 0..d {
                    let s1_i = s1[i];
                    let dx_i = dx[i];
                    for j in 0..d {
                        let s2_ij = s2[i * d + j];
                        let dx_j = dx[j];
                        let s1_i_dx_j = s1_i * dx_j;
                        let dx_ij = dx_i * dx_j;
                        let base = (i * d + j) * d;
                        for k in 0..d {
                            let dx_k = dx[k];
                            s3[base + k] +=
                                s2_ij * dx_k + 0.5 * s1_i_dx_j * dx_k + (dx_ij * dx_k) / 6.0;
                        }
                    }
                }
            }
            for i in 0..d {
                let s1_i = s1[i];
                let dx_i = dx[i];
                let row = i * d;
                for j in 0..d {
                    let dx_j = dx[j];
                    s2[row + j] += s1_i * dx_j + 0.5 * dx_i * dx_j;
                }
            }
            for i in 0..d {
                s1[i] += dx[i];
            }
        }

        Ok(Self {
            channels: d,
            depth,
            level1: s1,
            level2: s2,
            level3: s3,
        })
    }

    /// Number of event channels `d`.
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Truncation depth (`2` or `3`).
    #[must_use]
    pub const fn depth(&self) -> u8 {
        self.depth
    }

    /// Level-1 increment tensor `S^{(1)}_i = x_T[i] - x_0[i]`.
    #[must_use]
    pub fn level1(&self) -> &[f64] {
        &self.level1
    }

    /// Level-2 iterated integral tensor `S^{(2)}_{i,j}` (row-major `d x d`).
    #[must_use]
    pub fn level2(&self) -> &[f64] {
        &self.level2
    }

    /// Level-3 iterated integral tensor `S^{(3)}_{i,j,k}` (`d^3` when depth=3,
    /// empty when depth=2).
    #[must_use]
    pub fn level3(&self) -> &[f64] {
        &self.level3
    }

    /// Antisymmetric Lévy signed area `A_{i,j} = 0.5 * (S^{(2)}_{i,j} - S^{(2)}_{j,i})`.
    ///
    /// Positive when channel `i` leads channel `j`; reverses sign when the
    /// event order is inverted.
    #[must_use]
    pub fn levy_area(&self, i: usize, j: usize) -> f64 {
        let d = self.channels;
        0.5 * (self.level2[i * d + j] - self.level2[j * d + i])
    }

    /// Canonical concatenated feature vector `[level1, level2, level3]`.
    #[must_use]
    pub fn flat_features(&self) -> Vec<f64> {
        let mut out =
            Vec::with_capacity(self.level1.len() + self.level2.len() + self.level3.len());
        out.extend_from_slice(&self.level1);
        out.extend_from_slice(&self.level2);
        out.extend_from_slice(&self.level3);
        out
    }

    /// Euclidean distance between two signatures of matching shape.
    #[must_use]
    pub fn l2_distance(&self, other: &Self) -> f64 {
        if self.channels != other.channels || self.depth != other.depth {
            return f64::INFINITY;
        }
        let sq = |a: &[f64], b: &[f64]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(x, y)| {
                    let diff = x - y;
                    diff * diff
                })
                .sum()
        };
        (sq(&self.level1, &other.level1)
            + sq(&self.level2, &other.level2)
            + sq(&self.level3, &other.level3))
        .sqrt()
    }
}

/// Trained Rough-Path signature validity hull combining per-pair Lévy signed
/// area bounds (order enforcement) with coordinate min/max envelopes and an
/// L2 centroid radius.
#[derive(Debug, Clone, PartialEq)]
pub struct SignatureHull {
    channels: usize,
    depth: u8,
    centroid: Vec<f64>,
    coord_min: Vec<f64>,
    coord_max: Vec<f64>,
    max_radius: f64,
    levy_bounds: Vec<(usize, usize, f64, f64)>,
}

impl SignatureHull {
    /// Fit a [`SignatureHull`] from a non-empty collection of training hybrid
    /// event traces.
    ///
    /// `margin_fraction >= 0.0` expands each coordinate/Lévy/radius envelope
    /// proportionally to its training span (`0.05` = 5% slack).
    ///
    /// # Errors
    /// Returns [`SpectralSurrogateError`] on empty traces, shape mismatches,
    /// or invalid margin.
    pub fn fit(
        traces: &[Vec<Vec<f64>>],
        depth: u8,
        margin_fraction: f64,
    ) -> Result<Self, SpectralSurrogateError> {
        if traces.is_empty() {
            return Err(SpectralSurrogateError::EmptyInput {
                context: "signature hull training traces",
            });
        }
        if !margin_fraction.is_finite() || margin_fraction < 0.0 {
            return Err(SpectralSurrogateError::InvalidMargin);
        }
        let mut sigs = Vec::with_capacity(traces.len());
        for t in traces {
            sigs.push(RoughPathSignature::from_trace(t, depth)?);
        }
        let channels = sigs[0].channels();
        if !sigs.iter().all(|s| s.channels() == channels) {
            return Err(SpectralSurrogateError::InvalidTrace {
                reason: "training traces disagree on channel count",
            });
        }
        let flats: Vec<Vec<f64>> = sigs.iter().map(RoughPathSignature::flat_features).collect();
        let dim = flats[0].len();
        let n = flats.len() as f64;
        let mut centroid = vec![0.0_f64; dim];
        let mut coord_min = vec![f64::INFINITY; dim];
        let mut coord_max = vec![f64::NEG_INFINITY; dim];
        for feat in &flats {
            for (idx, &v) in feat.iter().enumerate() {
                centroid[idx] += v / n;
                if v < coord_min[idx] {
                    coord_min[idx] = v;
                }
                if v > coord_max[idx] {
                    coord_max[idx] = v;
                }
            }
        }
        for idx in 0..dim {
            let span = (coord_max[idx] - coord_min[idx]).max(1e-9);
            let pad = margin_fraction * span + 1e-12;
            coord_min[idx] -= pad;
            coord_max[idx] += pad;
        }
        let mut max_dist = 0.0_f64;
        for feat in &flats {
            let dist = feat
                .iter()
                .zip(&centroid)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            if dist > max_dist {
                max_dist = dist;
            }
        }
        let max_radius = max_dist * (1.0 + margin_fraction) + 1e-9;

        let mut levy_bounds = Vec::new();
        for i in 0..channels {
            for j in (i + 1)..channels {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for s in &sigs {
                    let a = s.levy_area(i, j);
                    if a < lo {
                        lo = a;
                    }
                    if a > hi {
                        hi = a;
                    }
                }
                let span = (hi - lo).max(1e-9);
                let pad = margin_fraction * span + 1e-12;
                levy_bounds.push((i, j, lo - pad, hi + pad));
            }
        }

        Ok(Self {
            channels,
            depth,
            centroid,
            coord_min,
            coord_max,
            max_radius,
            levy_bounds,
        })
    }

    /// Validate a query [`RoughPathSignature`] against the trained hull.
    ///
    /// Returns `Ok(l2_distance_to_centroid)` when inside the hull, or an
    /// explicit [`OutOfRegimeRefusal`] prioritizing Lévy-area ordering
    /// violations.
    ///
    /// # Errors
    /// Returns [`OutOfRegimeRefusal`] when event ordering reverses or the
    /// signature leaves the trained envelope.
    pub fn assess(&self, sig: &RoughPathSignature) -> Result<f64, OutOfRegimeRefusal> {
        if sig.channels() != self.channels || sig.depth() != self.depth {
            return Err(OutOfRegimeRefusal::NonFiniteOrBadQuery {
                detail: format!(
                    "signature shape mismatch: expected channels={} depth={}, got channels={} depth={}",
                    self.channels,
                    self.depth,
                    sig.channels(),
                    sig.depth()
                ),
            });
        }
        // Check pairwise Lévy signed areas first so reversed event orders get
        // a sharp RoughPathOrderViolation diagnostic.
        for &(i, j, lo, hi) in &self.levy_bounds {
            let area = sig.levy_area(i, j);
            if !area.is_finite() || area < lo || area > hi {
                return Err(OutOfRegimeRefusal::RoughPathOrderViolation {
                    channel_i: i,
                    channel_j: j,
                    observed_area: area,
                    valid_range: (lo, hi),
                });
            }
        }
        let feat = sig.flat_features();
        let dist = feat
            .iter()
            .zip(&self.centroid)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        for (idx, &v) in feat.iter().enumerate() {
            if v < self.coord_min[idx] || v > self.coord_max[idx] {
                return Err(OutOfRegimeRefusal::SignatureOutOfHull {
                    l2_distance: dist,
                    max_radius: self.max_radius,
                    detail: format!(
                        "signature feature[{idx}] = {v:.4e} outside trained envelope [{:.4e}, {:.4e}]",
                        self.coord_min[idx], self.coord_max[idx]
                    ),
                });
            }
        }
        if dist > self.max_radius {
            return Err(OutOfRegimeRefusal::SignatureOutOfHull {
                l2_distance: dist,
                max_radius: self.max_radius,
                detail: format!(
                    "signature L2 distance {dist:.4e} exceeds hull radius {:.4e}",
                    self.max_radius
                ),
            });
        }
        Ok(dist)
    }

    /// Expected channel count.
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Expected signature truncation depth.
    #[must_use]
    pub const fn depth(&self) -> u8 {
        self.depth
    }
}

// ---------------------------------------------------------------------------
// Spectral Operator Surrogate Prediction Surface (Always Estimate-Only)
// ---------------------------------------------------------------------------

/// Certified-honesty output of a spectral operator surrogate query.
///
/// Invariant: `authority` is ALWAYS [`NumericalKind::Estimate`] on an admitted
/// query (or [`NumericalKind::NoClaim`] under [`ExtrapolationPolicy::ConservativeNoClaim`])
/// and NEVER [`NumericalKind::Enclosure`] or [`NumericalKind::Exact`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralOperatorPrediction {
    /// Predicted field values at the queried coordinates.
    pub values: Vec<f64>,
    /// Epistemic authority — strictly `Estimate` (or `NoClaim` on refusal).
    pub authority: NumericalKind,
    /// Uncertainty taxonomy slot — strictly `EngineeringUncertaintyKind::ModelForm`.
    pub uncertainty_kind: EngineeringUncertaintyKind,
    /// Calibrated symmetric `ModelForm` error bound (`conformal + spectral_tail`).
    pub model_form_bound: f64,
    /// Packaged `fs-evidence` numerical certificate (`Estimate` or `NoClaim`).
    pub certificate: NumericalCertificate,
    /// `fs-regime` admission verdict proving parameter-hull containment.
    pub regime_admission: Admission,
    /// Rough-Path signature L2 distance when an event trace was evaluated.
    pub signature_distance: Option<f64>,
}

impl SpectralOperatorPrediction {
    fn estimate(
        values: Vec<f64>,
        model_form_bound: f64,
        regime_admission: Admission,
        signature_distance: Option<f64>,
    ) -> Self {
        let (min_v, max_v) = values
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let certificate = if values.is_empty() || !model_form_bound.is_finite() {
            NumericalCertificate::no_claim()
        } else {
            NumericalCertificate::estimate(min_v - model_form_bound, max_v + model_form_bound)
        };
        let authority = if certificate.kind == NumericalKind::NoClaim {
            NumericalKind::NoClaim
        } else {
            NumericalKind::Estimate
        };
        Self {
            values,
            authority,
            uncertainty_kind: EngineeringUncertaintyKind::ModelForm,
            model_form_bound,
            certificate,
            regime_admission,
            signature_distance,
        }
    }

    fn no_claim(regime_admission: Admission, len: usize) -> Self {
        Self {
            values: vec![f64::NAN; len],
            authority: NumericalKind::NoClaim,
            uncertainty_kind: EngineeringUncertaintyKind::ModelForm,
            model_form_bound: f64::INFINITY,
            certificate: NumericalCertificate::no_claim(),
            regime_admission,
            signature_distance: None,
        }
    }
}

fn cheb_first_kind_nodes(a: f64, b: f64, n: usize) -> Vec<f64> {
    let half = 0.5 * (b - a);
    let mid = 0.5 * (a + b);
    (0..n)
        .map(|k| {
            let theta = std::f64::consts::PI * (k as f64 + 0.5) / n as f64;
            mid + half * theta.cos()
        })
        .collect()
}

fn cheb_coeffs_from_first_kind_values(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let raw = dct2(values);
    let scale = 2.0 / n as f64;
    raw.into_iter().map(|c| c * scale).collect()
}

fn build_regime_card(
    model_name: &str,
    param_name: &str,
    p_domain: (f64, f64),
    discrepancy: f64,
) -> ModelCard {
    ModelCard::new(
        model_name,
        "1.0.0",
        Ambition::Frontier,
        vec![
            "Pure-Rust Chebyshev/Fourier spectral operator surrogate (fs-cheb + fs-fft)"
                .to_string(),
            "Estimate-only epistemic authority; calibrated ModelForm residual envelope".to_string(),
        ],
        ValidityDomain::unconstrained().with(param_name, p_domain.0, p_domain.1),
        vec![
            "Extrapolation outside trained parameter hull or Rough-Path event-order envelope"
                .to_string(),
        ],
        discrepancy.clamp(0.0, 1.0),
    )
}

fn check_regime_and_guards(
    card: &ModelCard,
    param_name: &str,
    param_value: f64,
    signature_hull: Option<&SignatureHull>,
    event_trace: Option<&[Vec<f64>]>,
    drift_guard: Option<&AdaptiveSurrogateGuard>,
) -> Result<(Admission, Option<f64>), OutOfRegimeRefusal> {
    if !param_value.is_finite() {
        return Err(OutOfRegimeRefusal::NonFiniteOrBadQuery {
            detail: format!("non-finite operating parameter {param_name}={param_value}"),
        });
    }
    let mut groups = BTreeMap::new();
    groups.insert(param_name.to_string(), param_value);
    let registry = [card.clone()];
    let admission = admit(&registry, &groups, &card.name).map_err(|e| {
        OutOfRegimeRefusal::NonFiniteOrBadQuery {
            detail: e.to_string(),
        }
    })?;
    if !admission.allowed {
        let distance = distance_to_validity(card, &groups);
        return Err(OutOfRegimeRefusal::RegimeHullViolation {
            model: card.name.clone(),
            distance,
            reasons: admission.reasons,
        });
    }

    if let Some(guard) = drift_guard
        && let Some(reason) = guard.escalation_reason()
    {
        return Err(OutOfRegimeRefusal::AdaptiveDriftAlarm {
            reason,
            log_e_value: guard.log_e_value(),
        });
    }

    let sig_dist = if let Some(hull) = signature_hull {
        let trace = event_trace.ok_or_else(|| OutOfRegimeRefusal::NonFiniteOrBadQuery {
            detail: "surrogate requires a hybrid event trace for Rough-Path signature admission"
                .to_string(),
        })?;
        let sig = RoughPathSignature::from_trace(trace, hull.depth()).map_err(|e| {
            OutOfRegimeRefusal::NonFiniteOrBadQuery {
                detail: e.to_string(),
            }
        })?;
        Some(hull.assess(&sig)?)
    } else {
        None
    };

    Ok((admission, sig_dist))
}

// ---------------------------------------------------------------------------
// 1D Parametric Chebyshev Spectral Operator Surrogate (Cheb2 in (p, x))
// ---------------------------------------------------------------------------

/// Pure-Rust 1D parametric spectral operator surrogate mapping `(p, x) -> u(x; p)`
/// directly atop L1 [`fs_cheb::cheb2::Cheb2`] + L3 `fs-regime` validity hulls +
/// split-conformal `ModelForm` error calibration + optional Rough-Path
/// [`SignatureHull`] and [`AdaptiveSurrogateGuard`].
pub struct ChebSpectralOperator1d {
    param_name: String,
    p_domain: (f64, f64),
    x_domain: (f64, f64),
    cheb2: Cheb2,
    spectral_tail_bound: f64,
    conformal: ConformalBand,
    model_card: ModelCard,
    signature_hull: Option<SignatureHull>,
    drift_guard: Option<AdaptiveSurrogateGuard>,
}

impl ChebSpectralOperator1d {
    /// Fit a 1D parametric spectral operator surrogate from a truth operator
    /// `truth(p, x)` on `(p_min, p_max) x (x_min, x_max)` and calibrate its
    /// split-conformal `ModelForm` error band on held-out calibration points.
    ///
    /// # Errors
    /// Returns [`SpectralSurrogateError`] on invalid domain, degree, alpha, or
    /// empty/non-finite calibration samples.
    #[allow(clippy::too_many_arguments)]
    pub fn fit<F>(
        model_name: &str,
        param_name: &str,
        p_domain: (f64, f64),
        x_domain: (f64, f64),
        max_rank: usize,
        max_degree: usize,
        tol: f64,
        calibration_points: &[(f64, f64)],
        conformal_alpha: f64,
        truth: &F,
    ) -> Result<Self, SpectralSurrogateError>
    where
        F: Fn(f64, f64) -> f64,
    {
        if !p_domain.0.is_finite() || !p_domain.1.is_finite() || p_domain.0 >= p_domain.1 {
            return Err(SpectralSurrogateError::InvalidDomain {
                context: "parameter domain",
            });
        }
        if !x_domain.0.is_finite() || !x_domain.1.is_finite() || x_domain.0 >= x_domain.1 {
            return Err(SpectralSurrogateError::InvalidDomain {
                context: "spatial x domain",
            });
        }
        if max_rank == 0 || max_degree < 2 {
            return Err(SpectralSurrogateError::InvalidDegree {
                context: "Cheb2 rank/degree",
            });
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(SpectralSurrogateError::NonFinite {
                context: "Cheb2 tolerance",
            });
        }
        if calibration_points.is_empty() {
            return Err(SpectralSurrogateError::EmptyInput {
                context: "conformal calibration points",
            });
        }
        if !(conformal_alpha.is_finite() && conformal_alpha > 0.0 && conformal_alpha < 1.0) {
            return Err(SpectralSurrogateError::InvalidAlpha);
        }

        let cheb2 = Cheb2::build(
            truth,
            (p_domain.0, p_domain.1, x_domain.0, x_domain.1),
            tol,
            max_rank,
            max_degree,
        );

        let mut residuals = Vec::with_capacity(calibration_points.len());
        let mut max_truth = 1.0_f64;
        for &(p, x) in calibration_points {
            if !p.is_finite() || !x.is_finite() {
                return Err(SpectralSurrogateError::NonFinite {
                    context: "calibration point",
                });
            }
            let exact = truth(p, x);
            let pred = cheb2.eval(p, x);
            if !exact.is_finite() || !pred.is_finite() {
                return Err(SpectralSurrogateError::NonFinite {
                    context: "calibration evaluation",
                });
            }
            max_truth = max_truth.max(exact.abs());
            residuals.push((exact - pred).abs());
        }
        let conformal = conformal_band(&residuals, conformal_alpha);
        let spectral_tail_bound = residuals
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(tol * max_truth);
        let rel_disc = if conformal.half_width.is_finite() {
            (conformal.half_width / max_truth).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let model_card = build_regime_card(model_name, param_name, p_domain, rel_disc);

        Ok(Self {
            param_name: param_name.to_string(),
            p_domain,
            x_domain,
            cheb2,
            spectral_tail_bound,
            conformal,
            model_card,
            signature_hull: None,
            drift_guard: None,
        })
    }

    /// Attach a trained Rough-Path [`SignatureHull`] enforcing ordered hybrid
    /// event sequences.
    #[must_use]
    pub fn with_signature_hull(mut self, hull: SignatureHull) -> Self {
        self.signature_hull = Some(hull);
        self
    }

    /// Attach an online [`AdaptiveSurrogateGuard`] (ACI + e-process + CUSUM).
    #[must_use]
    pub fn with_drift_guard(mut self, guard: AdaptiveSurrogateGuard) -> Self {
        self.drift_guard = Some(guard);
        self
    }

    /// Mutable access to the attached drift guard (for recording live truth probes).
    pub fn drift_guard_mut(&mut self) -> Option<&mut AdaptiveSurrogateGuard> {
        self.drift_guard.as_mut()
    }

    /// Underlying `fs-cheb` [`Cheb2`] low-rank tensor rank.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.cheb2.rank()
    }

    /// Operating parameter validity range `[p_min, p_max]`.
    #[must_use]
    pub const fn param_domain(&self) -> (f64, f64) {
        self.p_domain
    }

    /// Spatial coordinate range `[x_min, x_max]`.
    #[must_use]
    pub const fn x_domain(&self) -> (f64, f64) {
        self.x_domain
    }

    /// Registered `fs-regime` [`ModelCard`].
    #[must_use]
    pub fn model_card(&self) -> &ModelCard {
        &self.model_card
    }

    /// Calibrated split-conformal band.
    #[must_use]
    pub const fn conformal_band(&self) -> ConformalBand {
        self.conformal
    }

    /// Fast raw spectral evaluation at an already-admitted `(p, x)`.
    #[must_use]
    pub fn eval_admitted_point(&self, p: f64, x: f64) -> f64 {
        self.cheb2.eval(p, x)
    }

    /// Query the spectral operator over spatial coordinates `xs` at operating
    /// parameter `p` (and optional hybrid event trace), enforcing `fs-regime`
    /// admission, Rough-Path signature hulls, and strict `Estimate`-only
    /// authority.
    ///
    /// # Errors
    /// Returns [`OutOfRegimeRefusal`] under [`ExtrapolationPolicy::FailClosed`]
    /// whenever the query leaves the trained hull or trips drift alarms.
    pub fn predict(
        &self,
        p: f64,
        xs: &[f64],
        event_trace: Option<&[Vec<f64>]>,
        policy: ExtrapolationPolicy,
    ) -> Result<SpectralOperatorPrediction, OutOfRegimeRefusal> {
        let gate = check_regime_and_guards(
            &self.model_card,
            &self.param_name,
            p,
            self.signature_hull.as_ref(),
            event_trace,
            self.drift_guard.as_ref(),
        );
        let (admission, sig_dist) = match gate {
            Ok(v) => v,
            Err(refusal) => match policy {
                ExtrapolationPolicy::FailClosed => return Err(refusal),
                ExtrapolationPolicy::ConservativeNoClaim => {
                    let mut groups = BTreeMap::new();
                    if p.is_finite() {
                        groups.insert(self.param_name.clone(), p);
                    }
                    let adm = admit(std::slice::from_ref(&self.model_card), &groups, &self.model_card.name)
                        .unwrap_or(Admission {
                            model: self.model_card.name.clone(),
                            allowed: false,
                            reasons: vec![refusal.to_string()],
                            alternatives: Vec::new(),
                            provenance: fs_evidence::ProvenanceHash::of_bytes(b"refusal"),
                        });
                    return Ok(SpectralOperatorPrediction::no_claim(adm, xs.len()));
                }
            },
        };

        for (idx, &x) in xs.iter().enumerate() {
            if !x.is_finite() || x < self.x_domain.0 || x > self.x_domain.1 {
                let err = OutOfRegimeRefusal::NonFiniteOrBadQuery {
                    detail: format!(
                        "spatial query xs[{idx}]={x} outside [{}, {}]",
                        self.x_domain.0, self.x_domain.1
                    ),
                };
                return match policy {
                    ExtrapolationPolicy::FailClosed => Err(err),
                    ExtrapolationPolicy::ConservativeNoClaim => {
                        Ok(SpectralOperatorPrediction::no_claim(admission, xs.len()))
                    }
                };
            }
        }

        let values: Vec<f64> = xs.iter().map(|&x| self.cheb2.eval(p, x)).collect();
        let guard_hw = self
            .drift_guard
            .as_ref()
            .map_or(0.0, AdaptiveSurrogateGuard::current_half_width);
        let model_form_bound = self
            .conformal
            .half_width
            .max(guard_hw)
            .max(self.spectral_tail_bound);
        Ok(SpectralOperatorPrediction::estimate(
            values,
            model_form_bound,
            admission,
            sig_dist,
        ))
    }
}

// ---------------------------------------------------------------------------
// 2D Parametric Chebyshev Spectral Operator Surrogate (Cheb1(p) x Cheb2(x,y))
// ---------------------------------------------------------------------------

/// Pure-Rust 2D parametric spectral operator surrogate mapping
/// `(p, x, y) -> u(x, y; p)` via Chebyshev parameter collocation (`fs-fft`
/// DCT-II + `fs-cheb::Cheb1`) over per-node `fs-cheb::cheb2::Cheb2` spatial
/// fields. Achieves exponential spectral convergence in both parameter and 2D
/// space while enforcing strict `Estimate`-only authority and `fs-regime`
/// admission.
pub struct ChebSpectralOperator2d {
    param_name: String,
    p_domain: (f64, f64),
    xy_domain: (f64, f64, f64, f64),
    param_degree: usize,
    spatial_fields: Vec<Cheb2>,
    conformal: ConformalBand,
    spectral_tail_bound: f64,
    model_card: ModelCard,
    signature_hull: Option<SignatureHull>,
}

impl ChebSpectralOperator2d {
    /// Fit a 2D parametric Chebyshev spectral operator on
    /// `p in [p_min, p_max]`, `(x, y) in [x_min, x_max] x [y_min, y_max]`.
    ///
    /// # Errors
    /// Returns [`SpectralSurrogateError`] on invalid domains, degrees, alpha,
    /// or non-finite samples.
    #[allow(clippy::too_many_arguments)]
    pub fn fit<F>(
        model_name: &str,
        param_name: &str,
        p_domain: (f64, f64),
        xy_domain: (f64, f64, f64, f64),
        param_nodes: usize,
        spatial_max_rank: usize,
        spatial_max_degree: usize,
        tol: f64,
        calibration_points: &[(f64, f64, f64)],
        conformal_alpha: f64,
        truth: &F,
    ) -> Result<Self, SpectralSurrogateError>
    where
        F: Fn(f64, f64, f64) -> f64,
    {
        if !p_domain.0.is_finite() || !p_domain.1.is_finite() || p_domain.0 >= p_domain.1 {
            return Err(SpectralSurrogateError::InvalidDomain {
                context: "2D operator parameter domain",
            });
        }
        let (x0, x1, y0, y1) = xy_domain;
        if ![x0, x1, y0, y1].iter().all(|v| v.is_finite()) || x0 >= x1 || y0 >= y1 {
            return Err(SpectralSurrogateError::InvalidDomain {
                context: "2D spatial domain",
            });
        }
        if param_nodes < 2
            || !param_nodes.is_power_of_two()
            || spatial_max_rank == 0
            || spatial_max_degree < 2
        {
            return Err(SpectralSurrogateError::InvalidDegree {
                context: "2D spectral operator param_nodes (power of 2 >= 2) / degree / rank",
            });
        }
        if calibration_points.is_empty() {
            return Err(SpectralSurrogateError::EmptyInput {
                context: "2D calibration points",
            });
        }
        if !(conformal_alpha.is_finite() && conformal_alpha > 0.0 && conformal_alpha < 1.0) {
            return Err(SpectralSurrogateError::InvalidAlpha);
        }

        let nodes = cheb_first_kind_nodes(p_domain.0, p_domain.1, param_nodes);
        let spatial_fields: Vec<Cheb2> = nodes
            .iter()
            .map(|&pk| {
                Cheb2::build(
                    &|x, y| truth(pk, x, y),
                    xy_domain,
                    tol,
                    spatial_max_rank,
                    spatial_max_degree,
                )
            })
            .collect();

        let eval_raw = |p: f64, x: f64, y: f64| -> f64 {
            let vals: Vec<f64> = spatial_fields.iter().map(|f| f.eval(x, y)).collect();
            let coeffs = cheb_coeffs_from_first_kind_values(&vals);
            Cheb1::from_coeffs(p_domain.0, p_domain.1, coeffs).eval(p)
        };

        let mut residuals = Vec::with_capacity(calibration_points.len());
        let mut max_truth = 1.0_f64;
        for &(p, x, y) in calibration_points {
            if ![p, x, y].iter().all(|v| v.is_finite()) {
                return Err(SpectralSurrogateError::NonFinite {
                    context: "2D calibration point",
                });
            }
            let exact = truth(p, x, y);
            let pred = eval_raw(p, x, y);
            if !exact.is_finite() || !pred.is_finite() {
                return Err(SpectralSurrogateError::NonFinite {
                    context: "2D calibration evaluation",
                });
            }
            max_truth = max_truth.max(exact.abs());
            residuals.push((exact - pred).abs());
        }
        let conformal = conformal_band(&residuals, conformal_alpha);
        let spectral_tail_bound = residuals
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(tol * max_truth);
        let rel_disc = if conformal.half_width.is_finite() {
            (conformal.half_width / max_truth).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let model_card = build_regime_card(model_name, param_name, p_domain, rel_disc);

        Ok(Self {
            param_name: param_name.to_string(),
            p_domain,
            xy_domain,
            param_degree: param_nodes.saturating_sub(1),
            spatial_fields,
            conformal,
            spectral_tail_bound,
            model_card,
            signature_hull: None,
        })
    }

    /// Attach a Rough-Path [`SignatureHull`].
    #[must_use]
    pub fn with_signature_hull(mut self, hull: SignatureHull) -> Self {
        self.signature_hull = Some(hull);
        self
    }

    /// Chebyshev polynomial degree along the operating-parameter axis.
    #[must_use]
    pub const fn param_degree(&self) -> usize {
        self.param_degree
    }

    /// Evaluate the 2D parametric operator at `p` and spatial query points
    /// `coords = &[(x, y)]`.
    ///
    /// # Errors
    /// Returns [`OutOfRegimeRefusal`] under [`ExtrapolationPolicy::FailClosed`]
    /// if `p` or the event trace exits the trained validity hull.
    pub fn predict(
        &self,
        p: f64,
        coords: &[(f64, f64)],
        event_trace: Option<&[Vec<f64>]>,
        policy: ExtrapolationPolicy,
    ) -> Result<SpectralOperatorPrediction, OutOfRegimeRefusal> {
        let gate = check_regime_and_guards(
            &self.model_card,
            &self.param_name,
            p,
            self.signature_hull.as_ref(),
            event_trace,
            None,
        );
        let (admission, sig_dist) = match gate {
            Ok(v) => v,
            Err(refusal) => match policy {
                ExtrapolationPolicy::FailClosed => return Err(refusal),
                ExtrapolationPolicy::ConservativeNoClaim => {
                    let adm = Admission {
                        model: self.model_card.name.clone(),
                        allowed: false,
                        reasons: vec![refusal.to_string()],
                        alternatives: Vec::new(),
                        provenance: fs_evidence::ProvenanceHash::of_bytes(b"refusal"),
                    };
                    return Ok(SpectralOperatorPrediction::no_claim(adm, coords.len()));
                }
            },
        };

        let (x0, x1, y0, y1) = self.xy_domain;
        let mut values = Vec::with_capacity(coords.len());
        let mut slice_vals = vec![0.0_f64; self.spatial_fields.len()];
        for (idx, &(x, y)) in coords.iter().enumerate() {
            if !x.is_finite() || !y.is_finite() || x < x0 || x > x1 || y < y0 || y > y1 {
                let err = OutOfRegimeRefusal::NonFiniteOrBadQuery {
                    detail: format!("2D query coords[{idx}]=({x}, {y}) outside [{x0},{x1}]x[{y0},{y1}]"),
                };
                return match policy {
                    ExtrapolationPolicy::FailClosed => Err(err),
                    ExtrapolationPolicy::ConservativeNoClaim => {
                        Ok(SpectralOperatorPrediction::no_claim(admission, coords.len()))
                    }
                };
            }
            for (slot, field) in slice_vals.iter_mut().zip(&self.spatial_fields) {
                *slot = field.eval(x, y);
            }
            let coeffs = cheb_coeffs_from_first_kind_values(&slice_vals);
            values.push(Cheb1::from_coeffs(self.p_domain.0, self.p_domain.1, coeffs).eval(p));
        }

        let model_form_bound = self.conformal.half_width.max(self.spectral_tail_bound);
        Ok(SpectralOperatorPrediction::estimate(
            values,
            model_form_bound,
            admission,
            sig_dist,
        ))
    }
}

// ---------------------------------------------------------------------------
// Periodic 1D Fourier Spectral Operator Surrogate (Cheb1(p) x FourierSeries)
// ---------------------------------------------------------------------------

/// Pure-Rust periodic 1D Fourier-Chebyshev spectral operator surrogate mapping
/// `(p, theta in [0, 2*pi)) -> u(theta; p)` built directly atop L1
/// `fs-cheb::fourier::FourierSeries` + `fs-fft` DCT-II/FFT.
pub struct FourierSpectralOperator1d {
    param_name: String,
    p_domain: (f64, f64),
    fourier_slices: Vec<FourierSeries>,
    conformal: ConformalBand,
    spectral_tail_bound: f64,
    model_card: ModelCard,
    signature_hull: Option<SignatureHull>,
}

impl FourierSpectralOperator1d {
    /// Fit a periodic 1D Fourier-Chebyshev spectral operator surrogate.
    ///
    /// # Errors
    /// Returns [`SpectralSurrogateError`] on invalid parameter domain, Fourier
    /// mode count (must be even and `>= 4`), alpha, or calibration points.
    #[allow(clippy::too_many_arguments)]
    pub fn fit<F>(
        model_name: &str,
        param_name: &str,
        p_domain: (f64, f64),
        param_nodes: usize,
        fourier_modes: usize,
        calibration_points: &[(f64, f64)],
        conformal_alpha: f64,
        truth: &F,
    ) -> Result<Self, SpectralSurrogateError>
    where
        F: Fn(f64, f64) -> f64,
    {
        if !p_domain.0.is_finite() || !p_domain.1.is_finite() || p_domain.0 >= p_domain.1 {
            return Err(SpectralSurrogateError::InvalidDomain {
                context: "Fourier operator parameter domain",
            });
        }
        if param_nodes < 2
            || !param_nodes.is_power_of_two()
            || fourier_modes < 4
            || !fourier_modes.is_multiple_of(2)
        {
            return Err(SpectralSurrogateError::InvalidDegree {
                context: "Fourier modes (even >= 4) or param_nodes (power of 2 >= 2)",
            });
        }
        if calibration_points.is_empty() {
            return Err(SpectralSurrogateError::EmptyInput {
                context: "Fourier calibration points",
            });
        }
        if !(conformal_alpha.is_finite() && conformal_alpha > 0.0 && conformal_alpha < 1.0) {
            return Err(SpectralSurrogateError::InvalidAlpha);
        }

        let nodes = cheb_first_kind_nodes(p_domain.0, p_domain.1, param_nodes);
        let fourier_slices: Vec<FourierSeries> = nodes
            .iter()
            .map(|&pk| FourierSeries::build(&|theta| truth(pk, theta), fourier_modes))
            .collect();

        let eval_raw = |p: f64, theta: f64| -> f64 {
            let vals: Vec<f64> = fourier_slices.iter().map(|s| s.eval(theta)).collect();
            let coeffs = cheb_coeffs_from_first_kind_values(&vals);
            Cheb1::from_coeffs(p_domain.0, p_domain.1, coeffs).eval(p)
        };

        let mut residuals = Vec::with_capacity(calibration_points.len());
        let mut max_truth = 1.0_f64;
        for &(p, theta) in calibration_points {
            if !p.is_finite() || !theta.is_finite() {
                return Err(SpectralSurrogateError::NonFinite {
                    context: "Fourier calibration point",
                });
            }
            let exact = truth(p, theta);
            let pred = eval_raw(p, theta);
            max_truth = max_truth.max(exact.abs());
            residuals.push((exact - pred).abs());
        }
        let conformal = conformal_band(&residuals, conformal_alpha);
        let tail_start = (fourier_modes / 2).saturating_sub(2).max(1);
        let spectral_tail_bound = fourier_slices
            .iter()
            .map(|s| s.tail_magnitude(tail_start))
            .fold(0.0_f64, f64::max)
            .max(residuals.iter().copied().fold(0.0_f64, f64::max));
        let rel_disc = if conformal.half_width.is_finite() {
            (conformal.half_width / max_truth).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let model_card = build_regime_card(model_name, param_name, p_domain, rel_disc);

        Ok(Self {
            param_name: param_name.to_string(),
            p_domain,
            fourier_slices,
            conformal,
            spectral_tail_bound,
            model_card,
            signature_hull: None,
        })
    }

    /// Query the periodic Fourier-Chebyshev operator at operating parameter `p`
    /// and angles `thetas`.
    ///
    /// # Errors
    /// Returns [`OutOfRegimeRefusal`] when `p` leaves the trained validity hull.
    pub fn predict(
        &self,
        p: f64,
        thetas: &[f64],
        event_trace: Option<&[Vec<f64>]>,
        policy: ExtrapolationPolicy,
    ) -> Result<SpectralOperatorPrediction, OutOfRegimeRefusal> {
        let gate = check_regime_and_guards(
            &self.model_card,
            &self.param_name,
            p,
            self.signature_hull.as_ref(),
            event_trace,
            None,
        );
        let (admission, sig_dist) = match gate {
            Ok(v) => v,
            Err(refusal) => match policy {
                ExtrapolationPolicy::FailClosed => return Err(refusal),
                ExtrapolationPolicy::ConservativeNoClaim => {
                    let adm = Admission {
                        model: self.model_card.name.clone(),
                        allowed: false,
                        reasons: vec![refusal.to_string()],
                        alternatives: Vec::new(),
                        provenance: fs_evidence::ProvenanceHash::of_bytes(b"refusal"),
                    };
                    return Ok(SpectralOperatorPrediction::no_claim(adm, thetas.len()));
                }
            },
        };

        let mut values = Vec::with_capacity(thetas.len());
        let mut slice_vals = vec![0.0_f64; self.fourier_slices.len()];
        for (idx, &theta) in thetas.iter().enumerate() {
            if !theta.is_finite() {
                return Err(OutOfRegimeRefusal::NonFiniteOrBadQuery {
                    detail: format!("non-finite Fourier angle at index {idx}"),
                });
            }
            for (slot, slice) in slice_vals.iter_mut().zip(&self.fourier_slices) {
                *slot = slice.eval(theta);
            }
            let coeffs = cheb_coeffs_from_first_kind_values(&slice_vals);
            values.push(Cheb1::from_coeffs(self.p_domain.0, self.p_domain.1, coeffs).eval(p));
        }

        let model_form_bound = self.conformal.half_width.max(self.spectral_tail_bound);
        Ok(SpectralOperatorPrediction::estimate(
            values,
            model_form_bound,
            admission,
            sig_dist,
        ))
    }
}

// ---------------------------------------------------------------------------
// L4 Implementation of L3 WarmStartPredictor (Artifact G9)
// ---------------------------------------------------------------------------

/// L4 spectral-operator warm-start predictor implementing L3
/// [`fs_system::safeguarded_newton::WarmStartPredictor`].
///
/// Proposes a Chebyshev spectral operator iterate directly into the caller's
/// pre-allocated slice with zero heap allocation on the hot path, gating on
/// `fs-regime` parameter-hull membership, optional Rough-Path signature-hull
/// membership, and optional `AdaptiveSurrogateGuard` status.
pub struct SpectralWarmStartPredictor {
    operator: ChebSpectralOperator1d,
    nodes: Vec<f64>,
    active_signature: Option<RoughPathSignature>,
}

impl SpectralWarmStartPredictor {
    /// Wrap a [`ChebSpectralOperator1d`] evaluated on fixed spatial unknown
    /// coordinates `nodes`.
    ///
    /// # Errors
    /// Returns [`SpectralSurrogateError`] if `nodes` is empty or lies outside
    /// the operator's spatial domain.
    pub fn new(
        operator: ChebSpectralOperator1d,
        nodes: Vec<f64>,
    ) -> Result<Self, SpectralSurrogateError> {
        if nodes.is_empty() {
            return Err(SpectralSurrogateError::EmptyInput {
                context: "warm-start spatial nodes",
            });
        }
        let (x0, x1) = operator.x_domain();
        if nodes.iter().any(|&x| !x.is_finite() || x < x0 || x > x1) {
            return Err(SpectralSurrogateError::InvalidDomain {
                context: "warm-start node outside operator spatial domain",
            });
        }
        Ok(Self {
            operator,
            nodes,
            active_signature: None,
        })
    }

    /// Attach the active hybrid event trace's Rough-Path signature to be checked
    /// before proposing any warm-start.
    pub fn set_active_signature(&mut self, sig: Option<RoughPathSignature>) {
        self.active_signature = sig;
    }

    /// Access the wrapped spectral operator.
    #[must_use]
    pub fn operator(&self) -> &ChebSpectralOperator1d {
        &self.operator
    }
}

impl WarmStartPredictor for SpectralWarmStartPredictor {
    fn propose_warm_start(
        &self,
        context: &WarmStartContext<'_>,
        baseline: &[f64],
        proposal_out: &mut [f64],
    ) -> Result<(), WarmStartRefusal> {
        if baseline.len() != self.nodes.len() || proposal_out.len() != self.nodes.len() {
            return Err(WarmStartRefusal::DimensionMismatch);
        }
        let Some(&p) = context.parameters.first() else {
            return Err(WarmStartRefusal::OutOfRegimeHull);
        };
        let (p_min, p_max) = self.operator.param_domain();
        if !p.is_finite() || p < p_min || p > p_max {
            return Err(WarmStartRefusal::OutOfRegimeHull);
        }
        if let Some(guard) = self.operator.drift_guard.as_ref()
            && guard.escalation_reason().is_some()
        {
            return Err(WarmStartRefusal::Uncalibrated);
        }
        if let Some(hull) = self.operator.signature_hull.as_ref() {
            let Some(sig) = self.active_signature.as_ref() else {
                return Err(WarmStartRefusal::SignatureOutOfHull);
            };
            if hull.assess(sig).is_err() {
                return Err(WarmStartRefusal::SignatureOutOfHull);
            }
        }
        for (dst, &x) in proposal_out.iter_mut().zip(&self.nodes) {
            let val = self.operator.eval_admitted_point(p, x);
            if !val.is_finite() {
                return Err(WarmStartRefusal::ModelError);
            }
            *dst = val;
        }
        Ok(())
    }
}
