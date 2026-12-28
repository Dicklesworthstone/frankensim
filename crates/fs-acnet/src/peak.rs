//! The equivalent-X/R peak factor, `peak_equivalent_xr` (FE §6.3.1;
//! B-W1-ACNET-06 slice 3).
//!
//! A single R–L branch of reactance-to-resistance ratio `ρ`, closed at
//! source angle `α` with zero initial current, carries per unit of its
//! steady peak `√2·I_sym` (with `x = ωt` and `φ = atan ρ`)
//!
//! `i(x) = sin(x + α − φ) − sin(α − φ)·e^(−x/ρ)`.
//!
//! - Its maximum over `α` at a fixed `x` is
//!   `√(1 − 2·cos x·e^(−x/ρ) + e^(−2x/ρ))`, App. B.16's reduction for one
//!   branch.
//! - That is at most `1 + e^(−x/ρ)`, which for `x ≥ π` is at most its value
//!   at `π`. So the maximum over `x > 0` lies in `(0, π]`.
//! - There its derivative has the sign of `ρ·sin x + cos x − e^(−x/ρ)`,
//!   which is positive on `(0, φ]`, negative on `[φ + π/2, π]`, and strictly
//!   concave between. So the maximum is at its one root `x*` in
//!   `(φ, φ + π/2)`, which bisection on `u = x − φ` finds.
//! - The factor is `κ(ρ) = sin(x* − φ) + sin φ·e^(−x*/ρ)`. It lies in
//!   `[1 + e^(−π/ρ), 2)`; `1 + e^(−π/ρ)` is the half-cycle approximation,
//!   and `κ(0) = 1`.
//!
//! [`peak_equivalent_xr`] applies `κ` to each X/R that [`crate::x_over_r`]
//! computes at a driving point, times `√2·I_sym` of a bolted fault there.
//! The result is labelled [`PeakLabel::ExactSingleRl`] only when the network
//! is one R–L model with that initialization, so that every current in it
//! decays with the one time constant from zero:
//! - no line shunt admittance;
//! - no current source;
//! - every impedance entry (each impedance, each Thevenin source's
//!   impedance and each entry of a series matrix, mutual terms included)
//!   has one X/R, within [`SINGLE_RL_RATIO_TOLERANCE`];
//! - zero prefault current in every impedance element, within
//!   [`SINGLE_RL_PREFAULT_TOLERANCE`] of `I_sym`.
//!
//! Otherwise it is [`PeakLabel::EstimateSingleRlEquivalent`], naming the
//! first condition that fails and the first element, in sorted id order,
//! that fails it. [`crate::peak_multimode`] is the peak of such a network
//! itself.

use std::collections::BTreeMap;

use fs_exec::Cx;
use fs_math::c64::C64;
use fs_math::det;

use crate::xr::{driving_point, xr_at};
use crate::{
    AcNetError, DrivingPoint, DrivingPointXr, ElementCurrents, ElementKind, NetworkSpec, factor,
};

/// The domain of [`peak_equivalent_xr`].
pub const PEAK_EQUIVALENT_XR_DOMAIN: &str = "peak_equivalent_xr: the first-peak factor of a single R-L branch with the reported X/R, at the worst closing angle from zero prefault current, times sqrt(2) I_sym of a bolted fault at the driving point; exact(single_rl) only for a network of one R/L ratio with no shunt admittance (line or magnetizing), no current source and zero prefault current, estimate(single_rl_equivalent) otherwise";

/// The relative bound within which two impedance entries share one X/R:
/// `|X_i·R_j − X_j·R_i| ≤ 1e-12·max(|X_i·R_j|, |X_j·R_i|)`.
pub const SINGLE_RL_RATIO_TOLERANCE: f64 = 1e-12;

/// The bound, relative to `I_sym`, under which an element's prefault
/// current counts as zero.
pub const SINGLE_RL_PREFAULT_TOLERANCE: f64 = 1e-12;

/// Why a peak factor is not computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeakFactorUndefined {
    /// The X/R it would use is not computed; the [`DrivingPointXr`] field
    /// says why.
    RatioNotComputed,
    /// The X/R given is not finite.
    NonFiniteRatio,
    /// The X/R is negative: a capacitive driving point, outside the R–L
    /// model.
    NegativeRatio,
    /// The bolted-fault current at the driving point is not finite.
    NoFiniteCurrent,
}

/// The first-peak factor `κ(ρ)` of a single R–L branch with X/R `ρ`, at the
/// worst closing angle from zero initial current (module docs).
///
/// # Errors
/// [`PeakFactorUndefined::NonFiniteRatio`] or
/// [`PeakFactorUndefined::NegativeRatio`].
pub fn single_rl_peak_factor(x_over_r: f64) -> Result<f64, PeakFactorUndefined> {
    let rho = x_over_r;
    if !rho.is_finite() {
        return Err(PeakFactorUndefined::NonFiniteRatio);
    }
    if rho < 0.0 {
        return Err(PeakFactorUndefined::NegativeRatio);
    }
    if rho == 0.0 {
        return Ok(1.0);
    }
    let norm = det::hypot(1.0, rho);
    let (cos_phi, sin_phi) = (1.0 / norm, rho / norm);
    let phi = det::atan(rho);
    let decay = |u: f64| det::exp(-(u + phi) / rho);
    // h(u) = cos u − cos φ·e^(−(u+φ)/ρ): positive at 0, not positive at π/2
    // (to rounding), one root between.
    let (mut lo, mut hi) = (0.0_f64, core::f64::consts::FRAC_PI_2);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if det::sin_cos(mid).1 > cos_phi * decay(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(det::sin_cos(lo).0 + sin_phi * decay(lo))
}

/// How far a factor is exact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeakLabel {
    /// `exact(single_rl)`: the network is one R–L model from zero prefault
    /// current, so the factor is its fault current's first-peak factor.
    ExactSingleRl,
    /// `estimate(single_rl_equivalent)`: a single-branch equivalent of a
    /// network that is not one, with the first reason.
    EstimateSingleRlEquivalent(EstimateReason),
}

impl PeakLabel {
    /// The label as FE reports it.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::ExactSingleRl => "exact(single_rl)",
            Self::EstimateSingleRlEquivalent(_) => "estimate(single_rl_equivalent)",
        }
    }
}

/// Why a factor is an estimate: the first condition that fails, in this
/// order, with the first element in sorted id order that fails it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EstimateReason {
    /// A series branch with line shunt admittance.
    ShuntAdmittance {
        /// The branch.
        element: String,
    },
    /// A current source.
    CurrentSource {
        /// The source.
        element: String,
    },
    /// Two impedance entries whose X/R differ beyond
    /// [`SINGLE_RL_RATIO_TOLERANCE`]; `first` sorts before or equals
    /// `second` (two entries of one series matrix name it twice).
    SeveralRatios {
        /// The first element.
        first: String,
        /// The second element.
        second: String,
    },
    /// An impedance element whose prefault current exceeds
    /// [`SINGLE_RL_PREFAULT_TOLERANCE`] of `I_sym`, or is not determined.
    PrefaultCurrent {
        /// The element.
        element: String,
    },
}

/// One X/R's peak factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakFactor {
    /// The X/R it uses.
    pub x_over_r: f64,
    /// `κ`, peak per `√2·I_sym`.
    pub factor: f64,
    /// `κ·√2·I_sym`, in amperes.
    pub peak_a: f64,
}

/// `peak_equivalent_xr` at a driving point.
#[derive(Debug, Clone, PartialEq)]
pub struct PeakEquivalentXr {
    /// Both X/R values there, equal to [`crate::x_over_r`]'s.
    pub xr: DrivingPointXr,
    /// The symmetrical RMS current of a bolted fault there,
    /// `|V_open| / |Z|`, in amperes; `None` where it is not finite.
    pub i_sym_a: Option<f64>,
    /// How far both factors are exact.
    pub label: PeakLabel,
    /// The factor of the complex Thevenin X/R.
    pub complex_thevenin: Result<PeakFactor, PeakFactorUndefined>,
    /// The factor of the separate-R/X X/R.
    pub separate_rx: Result<PeakFactor, PeakFactorUndefined>,
}

/// `peak_equivalent_xr` of `spec` at `at` (module docs).
///
/// # Errors
/// Any error of [`crate::x_over_r`] or [`crate::FactoredNetwork::solve`] on
/// the declared network, and [`AcNetError::Cancelled`], polled as there and
/// in the ratio check.
pub fn peak_equivalent_xr(
    spec: &NetworkSpec,
    at: &DrivingPoint,
    cx: &Cx<'_>,
) -> Result<PeakEquivalentXr, AcNetError> {
    let declared = factor(spec, cx)?;
    let (v_open, z_ohm) = driving_point(&declared, &at.terminals(), cx)?;
    let xr = xr_at(spec, at, z_ohm, cx)?;
    let i_sym = v_open.abs() / z_ohm.abs();
    let i_sym_a = i_sym.is_finite().then_some(i_sym);
    let mut sorted: Vec<usize> = (0..spec.elements.len()).collect();
    sorted.sort_by(|&a, &b| spec.elements[a].id.cmp(&spec.elements[b].id));
    let reason = if let Some(reason) = structural_reason(spec, &sorted, cx)? {
        Some(reason)
    } else {
        // Zero prefault current, against the declared network's own steady
        // state.
        let report = declared.solve(cx)?;
        let currents: BTreeMap<&str, &ElementCurrents> = report
            .elements
            .iter()
            .map(|e| (e.id.as_str(), &e.currents))
            .collect();
        let bound = SINGLE_RL_PREFAULT_TOLERANCE * i_sym_a.unwrap_or(0.0);
        sorted
            .iter()
            .map(|&i| &spec.elements[i])
            .find(|e| {
                is_impedance(&e.kind)
                    && match currents.get(e.id.as_str()) {
                        Some(ElementCurrents::Computed(c)) => c.iter().any(|i| i.abs() > bound),
                        _ => true,
                    }
            })
            .map(|e| EstimateReason::PrefaultCurrent {
                element: e.id.clone(),
            })
    };
    let label = reason.map_or(
        PeakLabel::ExactSingleRl,
        PeakLabel::EstimateSingleRlEquivalent,
    );
    let factor_of = |ratio: Option<f64>| {
        let rho = ratio.ok_or(PeakFactorUndefined::RatioNotComputed)?;
        let factor = single_rl_peak_factor(rho)?;
        let peak_a = i_sym_a
            .map(|i| factor * core::f64::consts::SQRT_2 * i)
            .filter(|p| p.is_finite())
            .ok_or(PeakFactorUndefined::NoFiniteCurrent)?;
        Ok(PeakFactor {
            x_over_r: rho,
            factor,
            peak_a,
        })
    };
    let complex_thevenin = factor_of(xr.complex_thevenin.ok());
    let separate_rx = factor_of(xr.separate_rx.as_ref().ok().map(|s| s.x_over_r));
    Ok(PeakEquivalentXr {
        xr,
        i_sym_a,
        label,
        complex_thevenin,
        separate_rx,
    })
}

/// Whether an element is an impedance of the R–L model.
fn is_impedance(kind: &ElementKind) -> bool {
    matches!(
        kind,
        ElementKind::Impedance { .. }
            | ElementKind::Series { .. }
            | ElementKind::TheveninSource { .. }
            | ElementKind::CoupledUnit(_)
            | ElementKind::StepRegulator(_)
    )
}

/// The first reason, short of the prefault solve, that `spec` is not one
/// R–L model: shunt admittance, a current source, then two X/R.
fn structural_reason(
    spec: &NetworkSpec,
    sorted: &[usize],
    cx: &Cx<'_>,
) -> Result<Option<EstimateReason>, AcNetError> {
    let in_order = || sorted.iter().map(|&i| &spec.elements[i]);
    if let Some(e) = in_order().find(|e| match &e.kind {
        ElementKind::Series {
            shunt_half: Some(y),
            ..
        } => y.iter().any(|v| v.re != 0.0 || v.im != 0.0),
        ElementKind::CoupledUnit(unit) => unit.magnetizing.is_some(),
        _ => false,
    }) {
        return Ok(Some(EstimateReason::ShuntAdmittance {
            element: e.id.clone(),
        }));
    }
    if let Some(e) = in_order().find(|e| matches!(e.kind, ElementKind::CurrentSource { .. })) {
        return Ok(Some(EstimateReason::CurrentSource {
            element: e.id.clone(),
        }));
    }
    // Every nonzero impedance entry, elements in sorted id order and a
    // matrix's entries in its row-major order.
    let mut entries: Vec<(&str, C64)> = Vec::new();
    for e in in_order() {
        let id = e.id.as_str();
        match &e.kind {
            ElementKind::Impedance { z, .. } | ElementKind::TheveninSource { z, .. } => {
                entries.push((id, *z));
            }
            ElementKind::Series { z, .. } => entries.extend(z.iter().map(|&v| (id, v))),
            ElementKind::StepRegulator(regulator) => entries.push((id, regulator.z_ohm)),
            // Each pair's leakage; the base conversion scales R and X alike,
            // so the declared %Z carries the pair's X/R.
            ElementKind::CoupledUnit(unit) => entries.extend(
                unit.leakage
                    .iter()
                    .map(|p| (id, C64::new(p.r_pct, p.x_pct))),
            ),
            _ => {}
        }
    }
    entries.retain(|(_, z)| z.re != 0.0 || z.im != 0.0);
    for (i, &(first, a)) in entries.iter().enumerate() {
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        for &(second, b) in &entries[i + 1..] {
            let (p, q) = (a.im * b.re, b.im * a.re);
            if (p - q).abs() > SINGLE_RL_RATIO_TOLERANCE * p.abs().max(q.abs()) {
                return Ok(Some(EstimateReason::SeveralRatios {
                    first: first.to_string(),
                    second: second.to_string(),
                }));
            }
        }
    }
    Ok(None)
}
