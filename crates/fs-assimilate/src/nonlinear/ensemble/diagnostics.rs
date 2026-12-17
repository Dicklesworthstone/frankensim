//! Gaspari–Cohn localization cards, receipted inflation, and spread-vs-error
//! consistency diagnostics for ensemble data assimilation
//! (bead `frankensim-extreal-program-f85xj.12.5`).
//!
//! All diagnostics carry [`Color::Estimated`] and are bounded by the caller's
//! [`EnsembleControl`] workspace budget.

use fs_blake3::hash_domain;
use fs_evidence::Color;

use super::{Ensemble, EnsembleControl, EnsembleError};

const LOC_CARD_DOMAIN: &str = "frankensim.fs_assimilate.ensemble.localization_card.v1";
const INFLATION_CARD_DOMAIN: &str = "frankensim.fs_assimilate.ensemble.inflation_card.v1";
const SPREAD_SKILL_DOMAIN: &str = "frankensim.fs_assimilate.ensemble.spread_skill.v1";

/// Compactly supported 5th-order piecewise rational Gaspari–Cohn (1999, eq. 4.10)
/// localization weight on `[0, 1]`.
///
/// `cutoff_radius` (`2 c`) is the distance at and beyond which the weight is
/// identically `0.0` (preserving distant state bits verbatim in
/// [`Ensemble::assimilate_scalar`]).
pub fn gaspari_cohn_weight(distance: f64, cutoff_radius: f64) -> Result<f64, EnsembleError> {
    if !distance.is_finite() || distance < 0.0 {
        return Err(EnsembleError::Invalid(
            "localization distance must be finite and non-negative",
        ));
    }
    if !cutoff_radius.is_finite() || cutoff_radius <= 0.0 {
        return Err(EnsembleError::Invalid(
            "Gaspari-Cohn cutoff radius must be finite and positive",
        ));
    }
    let half_c = 0.5 * cutoff_radius;
    let r = distance / half_c;
    if r >= 2.0 {
        return Ok(0.0);
    }
    if r == 0.0 {
        return Ok(1.0);
    }
    let r2 = r * r;
    let r3 = r2 * r;
    let r4 = r2 * r2;
    let r5 = r4 * r;
    let w = if r <= 1.0 {
        1.0 - 0.25 * r5 + 0.5 * r4 + (5.0 / 8.0) * r3 - (5.0 / 3.0) * r2
    } else {
        (1.0 / 12.0) * r5 - 0.5 * r4 + (5.0 / 8.0) * r3 + (5.0 / 3.0) * r2 - 5.0 * r + 4.0
            - (2.0 / 3.0) / r
    };
    // Guard tiny negative floating-point dust near r = 2.
    Ok(w.clamp(0.0, 1.0))
}

/// Model-card-like declaration of an applied spatial localization taper.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalizationCard {
    /// Always `Color::Estimated`.
    pub authority_color: Color,
    /// Localization kernel name (`"gaspari_cohn_5th_order"`).
    pub kernel_name: &'static str,
    /// Full compact support radius `2 c` in coordinate units.
    pub cutoff_radius: f64,
    /// Number of state components with strictly positive weight (`w > 0`).
    pub active_support_count: usize,
    /// Total state dimension.
    pub state_dimension: usize,
    /// Explicit modeling / validity note.
    pub validity_note: &'static str,
    /// Domain-separated BLAKE3 digest of the localization weights and radius.
    pub digest_hex: String,
}

/// Compute a Gaspari–Cohn localization weight vector and its audited
/// [`LocalizationCard`] from 3-D coordinates of every state component and one
/// sensor location.
pub fn gaspari_cohn_localization_3d(
    state_coords: &[[f64; 3]],
    sensor_coord: [f64; 3],
    cutoff_radius: f64,
) -> Result<(Vec<f64>, LocalizationCard), EnsembleError> {
    if state_coords.is_empty() {
        return Err(EnsembleError::Invalid("state_coords must be non-empty"));
    }
    if sensor_coord.iter().any(|v| !v.is_finite()) {
        return Err(EnsembleError::Invalid("sensor_coord must be finite"));
    }
    if !cutoff_radius.is_finite() || cutoff_radius <= 0.0 {
        return Err(EnsembleError::Invalid(
            "cutoff_radius must be finite and positive",
        ));
    }

    let mut weights = Vec::with_capacity(state_coords.len());
    let mut active_support_count = 0usize;
    let mut hash_buf = Vec::with_capacity(state_coords.len() * 8 + 16);
    hash_buf.extend_from_slice(&canonical_zero(cutoff_radius).to_le_bytes());

    for coord in state_coords {
        if coord.iter().any(|v| !v.is_finite()) {
            return Err(EnsembleError::Invalid("state_coords must be finite"));
        }
        let dx = coord[0] - sensor_coord[0];
        let dy = coord[1] - sensor_coord[1];
        let dz = coord[2] - sensor_coord[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let w = canonical_zero(gaspari_cohn_weight(dist, cutoff_radius)?);
        if w > 0.0 {
            active_support_count += 1;
        }
        hash_buf.extend_from_slice(&w.to_le_bytes());
        weights.push(w);
    }

    let digest_hex = hash_domain(LOC_CARD_DOMAIN, &hash_buf).to_hex();
    let card = LocalizationCard {
        authority_color: Color::Estimated {
            estimator: "fs-assimilate::ensemble::gaspari_cohn_5th_order".to_owned(),
            dispersion: f64::INFINITY,
        },
        kernel_name: "gaspari_cohn_5th_order",
        cutoff_radius: canonical_zero(cutoff_radius),
        active_support_count,
        state_dimension: state_coords.len(),
        validity_note: "Compact-support Gaspari-Cohn covariance tapering; suppresses long-range spurious sample correlations while approximating exact Bayesian cross-covariances.",
        digest_hex,
    };
    Ok((weights, card))
}

/// Receipted multiplicative anomaly inflation record.
#[derive(Debug, Clone, PartialEq)]
pub struct InflationCard {
    /// Always `Color::Estimated`.
    pub authority_color: Color,
    /// Declared variance inflation factor applied (`> 0`).
    pub variance_factor: f64,
    /// RMS ensemble spread across components before inflation.
    pub pre_rms_spread: f64,
    /// RMS ensemble spread across components after inflation.
    pub post_rms_spread: f64,
    /// Explicit modeling note.
    pub validity_note: &'static str,
    /// Domain-separated BLAKE3 digest.
    pub digest_hex: String,
}

/// Apply multiplicative spread inflation via [`Ensemble::rescale_spread`] and
/// emit a receipted [`InflationCard`].
pub fn apply_receipted_inflation<C: FnMut() -> bool>(
    ensemble: &mut Ensemble,
    variance_factor: f64,
    control: &EnsembleControl,
    cancelled: &mut C,
) -> Result<InflationCard, EnsembleError> {
    let pre = ensemble.moments(control, cancelled)?;
    let pre_rms_spread = rms(&pre.std);
    ensemble.rescale_spread(variance_factor, control, cancelled)?;
    let post = ensemble.moments(control, cancelled)?;
    let post_rms_spread = rms(&post.std);
    let payload = format!(
        "v1|dim={}|m={}|factor={:.16e}|pre={:.16e}|post={:.16e}",
        ensemble.dimension(),
        ensemble.member_count(),
        canonical_zero(variance_factor),
        pre_rms_spread,
        post_rms_spread
    );
    Ok(InflationCard {
        authority_color: Color::Estimated {
            estimator: "fs-assimilate::ensemble::multiplicative_inflation".to_owned(),
            dispersion: post_rms_spread,
        },
        variance_factor: canonical_zero(variance_factor),
        pre_rms_spread,
        post_rms_spread,
        validity_note: "Explicit multiplicative anomaly inflation compensating finite-ensemble sampling underdispersion; never auto-reapplied on retry.",
        digest_hex: hash_domain(INFLATION_CARD_DOMAIN, payload.as_bytes()).to_hex(),
    })
}

/// Spread-vs-error consistency classification (an overconfident / collapsed
/// ensemble is explicitly flagged as a coverage failure).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpreadConsistencyVerdict {
    /// Ensemble spread tracks RMSE (`0.60 <= spread/skill <= 1.67`) and 2-sigma coverage >= 0.75.
    Consistent,
    /// Ensemble spread collapsed relative to RMSE (`spread/skill < 0.60` or 2-sigma coverage < 0.75).
    UnderdispersedOverconfident,
    /// Ensemble spread is overly conservative (`spread/skill > 1.67`).
    OverdispersedConservative,
}

/// Audited spread-vs-error consistency diagnostic against a reference state.
#[derive(Debug, Clone, PartialEq)]
pub struct SpreadSkillReceipt {
    /// Always `Color::Estimated`.
    pub authority_color: Color,
    /// Number of evaluated state components.
    pub dimension: usize,
    /// Root-mean-square error of ensemble mean vs reference truth.
    pub rmse: f64,
    /// Maximum absolute component error `||mean - truth||_inf`.
    pub max_abs_error: f64,
    /// Root-mean-square marginal ensemble standard deviation.
    pub rms_spread: f64,
    /// Ratio `rms_spread / rmse` (`1.0` ideal for well-calibrated Gaussian ensemble).
    pub spread_skill_ratio: f64,
    /// Fraction of components with `|mean_i - truth_i| <= 1.0 * std_i`.
    pub coverage_1sigma: f64,
    /// Fraction of components with `|mean_i - truth_i| <= 2.0 * std_i`.
    pub coverage_2sigma: f64,
    /// Classification flagging overconfidence/spread collapse explicitly.
    pub verdict: SpreadConsistencyVerdict,
    /// Domain-separated BLAKE3 digest.
    pub digest_hex: String,
}

/// Evaluate ensemble spread-vs-error consistency against a known reference
/// vector (e.g. twin experiment truth or held-out probe readings).
pub fn evaluate_spread_skill<C: FnMut() -> bool>(
    ensemble: &Ensemble,
    reference: &[f64],
    control: &EnsembleControl,
    cancelled: &mut C,
) -> Result<SpreadSkillReceipt, EnsembleError> {
    if reference.len() != ensemble.dimension() {
        return Err(EnsembleError::Invalid(
            "reference length must match ensemble state dimension",
        ));
    }
    if reference.iter().any(|v| !v.is_finite()) {
        return Err(EnsembleError::NonFinite("reference state"));
    }
    let moments = ensemble.moments(control, cancelled)?;
    let n = reference.len();

    let mut sq_err = 0.0_f64;
    let mut sq_std = 0.0_f64;
    let mut max_abs_error = 0.0_f64;
    let mut in_1s = 0usize;
    let mut in_2s = 0usize;

    for i in 0..n {
        let err = (moments.mean[i] - reference[i]).abs();
        let sd = moments.std[i];
        sq_err += err * err;
        sq_std += sd * sd;
        max_abs_error = max_abs_error.max(err);
        if err <= sd {
            in_1s += 1;
        }
        if err <= 2.0 * sd {
            in_2s += 1;
        }
    }

    let rmse = canonical_zero((sq_err / (n as f64)).sqrt());
    let rms_spread = canonical_zero((sq_std / (n as f64)).sqrt());
    let spread_skill_ratio = if rmse == 0.0 {
        if rms_spread == 0.0 { 1.0 } else { f64::INFINITY }
    } else {
        canonical_zero(rms_spread / rmse)
    };
    let coverage_1sigma = canonical_zero((in_1s as f64) / (n as f64));
    let coverage_2sigma = canonical_zero((in_2s as f64) / (n as f64));

    let verdict = if spread_skill_ratio < 0.60 || coverage_2sigma < 0.75 {
        SpreadConsistencyVerdict::UnderdispersedOverconfident
    } else if spread_skill_ratio > 1.67 {
        SpreadConsistencyVerdict::OverdispersedConservative
    } else {
        SpreadConsistencyVerdict::Consistent
    };

    let payload = format!(
        "v1|n={n}|rmse={:.16e}|spread={:.16e}|ratio={:.16e}|c1={:.16e}|c2={:.16e}|{:?}",
        rmse, rms_spread, spread_skill_ratio, coverage_1sigma, coverage_2sigma, verdict
    );
    Ok(SpreadSkillReceipt {
        authority_color: Color::Estimated {
            estimator: "fs-assimilate::ensemble::spread_skill".to_owned(),
            dispersion: rms_spread,
        },
        dimension: n,
        rmse,
        max_abs_error: canonical_zero(max_abs_error),
        rms_spread,
        spread_skill_ratio,
        coverage_1sigma,
        coverage_2sigma,
        verdict,
        digest_hex: hash_domain(SPREAD_SKILL_DOMAIN, payload.as_bytes()).to_hex(),
    })
}

fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn rms(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = values.iter().map(|&v| v * v).sum();
    canonical_zero((sum_sq / (values.len() as f64)).sqrt())
}
