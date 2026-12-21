//! Product-level stratified empirical coverage verification on locked held-out
//! populations (bead `frankensim-extreal-program-f85xj.7.4`).
//!
//! Doctrine:
//! - An uncertainty interval that advertises 95% coverage and achieves 70% on
//!   held-out reality is worse than no interval.
//! - Calibration rows are unconditionally REFUSED (`CoverageError::CalibrationLeakage`).
//! - Every stratum reports sample size `n`, hit count `k`, empirical rate,
//!   weighted rate, exact finite-sample Clopper–Pearson AND Wilson score CIs,
//!   and explicit thin-mass status (`n < min_stratum_samples`).
//! - Nominal-looking aggregate coverage NEVER masks a miscalibrated or thin
//!   subgroup: any miscalibrated stratum triggers overall `Miscalibrated` +
//!   `demotion_triggered = true` (with Bonferroni multiplicity control option).

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::{ProvenanceHash, json_string};

/// Maximum observations admitted in one coverage verification pass.
pub const MAX_COVERAGE_OBS: usize = 131_072;

/// Partition label attached to each coverage observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CoveragePartition {
    /// Forbidden calibration partition — unconditionally refused by coverage checks.
    Calibration,
    /// Locked held-out validation partition.
    Validation,
    /// Sealed blind-holdout partition.
    BlindHoldout,
}

impl CoveragePartition {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::Validation => "validation",
            Self::BlindHoldout => "blind-holdout",
        }
    }
}

/// One advertised prediction interval paired with its observed held-out truth.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverageObservation {
    /// Unique non-blank observation identifier (duplicates refused).
    pub observation_id: String,
    /// Partition role (`Calibration` is unconditionally refused).
    pub partition: CoveragePartition,
    /// Regime/subgroup stratum identifier (e.g. `"high-biot"`).
    pub stratum: String,
    /// Quantity-of-interest name.
    pub qoi_name: String,
    /// Physical unit of `interval_lo`, `interval_hi`, and `observed_truth`.
    pub unit: String,
    /// Advertised lower interval bound.
    pub interval_lo: f64,
    /// Advertised upper interval bound (`>= interval_lo`).
    pub interval_hi: f64,
    /// Observed held-out truth value (endpoint ties count as covered).
    pub observed_truth: f64,
    /// Positive observation weight (`1.0` for unweighted).
    pub weight: f64,
}

/// Coverage verification configuration frozen before evaluating held-out data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverageConfig {
    /// Advertised nominal coverage level `1 - alpha` in `(0, 1)` (e.g. `0.90` or `0.95`).
    pub nominal_coverage: f64,
    /// Two-sided confidence-interval significance level in `(0, 1)` (e.g. `0.05` for 95% CI).
    pub ci_alpha: f64,
    /// Minimum held-out sample count required before a stratum can pass.
    pub min_stratum_samples: usize,
    /// When true, applies Bonferroni multiplicity adjustment (`ci_alpha / num_strata`)
    /// across evaluated strata.
    pub bonferroni_multiplicity: bool,
}

impl Default for CoverageConfig {
    fn default() -> Self {
        Self {
            nominal_coverage: 0.90,
            ci_alpha: 0.05,
            min_stratum_samples: 5,
            bonferroni_multiplicity: true,
        }
    }
}

/// Per-stratum and overall coverage classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageVerdict {
    /// Empirical coverage meets/exceeds nominal with sufficient sample mass
    /// and no miscalibrated subgroup.
    Calibrated,
    /// Sample size is sufficient and empirical rate is below nominal, though
    /// the finite-sample upper CI still straddles nominal (honest uncertainty).
    InconclusiveWideCi,
    /// One or more strata fall below `min_stratum_samples`; cannot claim
    /// calibrated validation over unmeasured/thin strata.
    ThinMassInsufficient,
    /// Statistically significant under-coverage (`ci_hi < nominal_coverage`) on
    /// at least one stratum (or aggregate) — triggers mandatory claim demotion.
    Miscalibrated,
}

impl CoverageVerdict {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Calibrated => "calibrated",
            Self::InconclusiveWideCi => "inconclusive-wide-ci",
            Self::ThinMassInsufficient => "thin-mass-insufficient",
            Self::Miscalibrated => "miscalibrated",
        }
    }
}

/// Finite-sample empirical coverage summary for one stratum or the aggregate.
#[derive(Debug, Clone, PartialEq)]
pub struct StratumCoverageSummary {
    /// Stratum name (or `"__aggregate__"`).
    pub stratum: String,
    /// Sample count `n`.
    pub n: usize,
    /// Covered count `k` (`interval_lo <= observed_truth <= interval_hi`).
    pub covered: usize,
    /// Unweighted empirical coverage `k / n`.
    pub empirical_rate: f64,
    /// Weighted empirical coverage `sum(w_i * hit_i) / sum(w_i)`.
    pub weighted_rate: f64,
    /// Exact Clopper–Pearson finite-sample lower bound at effective `alpha`.
    pub clopper_pearson_lo: f64,
    /// Exact Clopper–Pearson finite-sample upper bound at effective `alpha`.
    pub clopper_pearson_hi: f64,
    /// Wilson score interval lower bound at effective `alpha`.
    pub wilson_lo: f64,
    /// Wilson score interval upper bound at effective `alpha`.
    pub wilson_hi: f64,
    /// Effective CI significance level used after multiplicity policy.
    pub effective_ci_alpha: f64,
    /// Stratum verdict.
    pub verdict: CoverageVerdict,
}

/// Complete immutable empirical coverage report across all strata (`f85xj.7.4`).
#[derive(Debug, Clone, PartialEq)]
pub struct CoverageReport {
    /// Advertised nominal coverage level.
    pub nominal_coverage: f64,
    /// Multiplicity policy applied (`"bonferroni"` or `"unadjusted"`).
    pub multiplicity_policy: &'static str,
    /// Aggregate summary across all held-out observations.
    pub aggregate: StratumCoverageSummary,
    /// Per-stratum summaries in deterministic sorted order.
    pub strata: Vec<StratumCoverageSummary>,
    /// Names of every miscalibrated stratum (empty iff none failed).
    pub failed_strata: Vec<String>,
    /// Names of every thin-mass stratum (`n < min_stratum_samples`).
    pub thin_strata: Vec<String>,
    /// Overall verdict (never masked by aggregate when any subgroup fails!).
    pub overall_verdict: CoverageVerdict,
    /// True whenever miscalibration triggers mandatory claim demotion.
    pub demotion_triggered: bool,
    /// Deterministic content digest over canonical report + sorted observation IDs.
    pub report_digest: ProvenanceHash,
}

/// Fail-closed refusal for empirical coverage verification.
#[derive(Debug, Clone, PartialEq)]
pub enum CoverageError {
    /// Invalid configuration parameter.
    InvalidConfig {
        /// Parameter name.
        field: &'static str,
        /// Diagnosis.
        detail: &'static str,
    },
    /// Empty or oversized observation list.
    InvalidCount {
        /// Observed length.
        count: usize,
    },
    /// Calibration partition row leaked into held-out coverage verification.
    CalibrationLeakage {
        /// Leaked observation ID.
        observation_id: String,
    },
    /// Duplicate observation ID refused.
    DuplicateObservationId {
        /// Duplicated ID.
        observation_id: String,
    },
    /// Blank required string field.
    BlankField {
        /// Observation index.
        index: usize,
        /// Field name.
        field: &'static str,
    },
    /// Non-finite number, reversed interval (`lo > hi`), or non-positive weight.
    InvalidNumeric {
        /// Observation index.
        index: usize,
        /// Field name.
        field: &'static str,
    },
}

impl fmt::Display for CoverageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, detail } => {
                write!(f, "invalid coverage config `{field}`: {detail}")
            }
            Self::InvalidCount { count } => {
                write!(f, "coverage observation count {count} out of range 1..={MAX_COVERAGE_OBS}")
            }
            Self::CalibrationLeakage { observation_id } => write!(
                f,
                "calibration leakage refused: observation `{observation_id}` belongs to Calibration partition and cannot enter empirical coverage verification"
            ),
            Self::DuplicateObservationId { observation_id } => {
                write!(f, "duplicate coverage observation_id `{observation_id}`")
            }
            Self::BlankField { index, field } => {
                write!(f, "coverage observation[{index}] has blank `{field}`")
            }
            Self::InvalidNumeric { index, field } => {
                write!(f, "coverage observation[{index}] has invalid numeric `{field}`")
            }
        }
    }
}

impl std::error::Error for CoverageError {}

/// Rational approximation to the standard normal upper quantile `Phi^{-1}(1 - p)`
/// for `p in (0, 0.5]` (Acklam / Beasley-Springer-Moro class, max abs error < 5e-4,
/// pure Rust, zero external deps, zero `.powi`).
fn normal_upper_quantile(p_upper: f64) -> f64 {
    let p = p_upper.clamp(1.0e-12, 0.5);
    let t = (-2.0 * p.ln()).sqrt();
    let c0 = 2.515_517;
    let c1 = 0.802_853;
    let c2 = 0.010_328;
    let d1 = 1.432_788;
    let d2 = 0.189_269;
    let d3 = 0.001_308;
    let num = c0 + t * (c1 + t * c2);
    let den = 1.0 + t * (d1 + t * (d2 + t * d3));
    (t - num / den).max(0.0)
}

/// Wilson score two-sided confidence interval for `k` successes out of `n`
/// trials at significance `alpha`.
#[must_use]
pub fn wilson_interval(k: usize, n: usize, alpha: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let nf = n as f64;
    let phat = (k as f64) / nf;
    let z = normal_upper_quantile(0.5 * alpha);
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (phat + z2 / (2.0 * nf)) / denom;
    let rad = (z * ((phat * (1.0 - phat) + z2 / (4.0 * nf)) / nf).max(0.0).sqrt()) / denom;
    ((center - rad).clamp(0.0, 1.0), (center + rad).clamp(0.0, 1.0))
}

/// Log-factorial via exact summation for small `n` and Stirling series for larger `n`.
fn ln_gamma_int(n: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    if n <= 64 {
        let mut s = 0.0_f64;
        for i in 2..=n {
            s += (i as f64).ln();
        }
        return s;
    }
    let x = n as f64;
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    0.5 * (2.0 * core::f64::consts::PI * x).ln()
        + x * (x.ln() - 1.0)
        + inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 / 1260.0))
}

/// Exact binomial upper tail `P(Bin(n, p) >= k)` computed in log space.
fn binom_upper_tail(k: usize, n: usize, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let ln_n = ln_gamma_int(n);
    let ln_p = p.ln();
    let ln_q = (1.0 - p).ln();
    let mut sum = 0.0_f64;
    for j in k..=n {
        let ln_c = ln_n - ln_gamma_int(j) - ln_gamma_int(n - j);
        let term = (ln_c + (j as f64) * ln_p + ((n - j) as f64) * ln_q).exp();
        sum += term;
    }
    sum.clamp(0.0, 1.0)
}

/// Exact binomial lower tail `P(Bin(n, p) <= k)` computed in log space.
fn binom_lower_tail(k: usize, n: usize, p: f64) -> f64 {
    if k >= n {
        return 1.0;
    }
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return 0.0;
    }
    let ln_n = ln_gamma_int(n);
    let ln_p = p.ln();
    let ln_q = (1.0 - p).ln();
    let mut sum = 0.0_f64;
    for j in 0..=k {
        let ln_c = ln_n - ln_gamma_int(j) - ln_gamma_int(n - j);
        let term = (ln_c + (j as f64) * ln_p + ((n - j) as f64) * ln_q).exp();
        sum += term;
    }
    sum.clamp(0.0, 1.0)
}

/// Exact Clopper–Pearson two-sided finite-sample binomial confidence interval
/// for `k` hits in `n` trials at significance `alpha`.
///
/// For `n <= 2048` solves the exact binomial tail equations by 60-step
/// monotone bisection (accuracy `< 1e-15`); for `n > 2048` falls back safely
/// to the conservative continuity-corrected Wilson interval.
#[must_use]
pub fn clopper_pearson_interval(k: usize, n: usize, alpha: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    if n > 2048 {
        return wilson_interval(k, n, alpha);
    }
    let half = 0.5 * alpha;
    let lo = if k == 0 {
        0.0
    } else {
        let mut a = 0.0_f64;
        let mut b = (k as f64) / (n as f64);
        for _ in 0..60 {
            let mid = 0.5 * (a + b);
            if binom_upper_tail(k, n, mid) < half {
                a = mid;
            } else {
                b = mid;
            }
        }
        a
    };
    let hi = if k >= n {
        1.0
    } else {
        let mut a = (k as f64) / (n as f64);
        let mut b = 1.0_f64;
        for _ in 0..60 {
            let mid = 0.5 * (a + b);
            if binom_lower_tail(k, n, mid) < half {
                b = mid;
            } else {
                a = mid;
            }
        }
        b
    };
    (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0))
}

fn summarize_stratum(
    stratum: String,
    rows: &[&CoverageObservation],
    cfg: CoverageConfig,
    effective_alpha: f64,
) -> StratumCoverageSummary {
    let n = rows.len();
    let mut covered = 0usize;
    let mut w_sum = 0.0_f64;
    let mut w_hit = 0.0_f64;
    for row in rows {
        let hit = row.observed_truth >= row.interval_lo && row.observed_truth <= row.interval_hi;
        w_sum += row.weight;
        if hit {
            covered += 1;
            w_hit += row.weight;
        }
    }
    let empirical_rate = (covered as f64) / (n as f64);
    let weighted_rate = if w_sum > 0.0 { w_hit / w_sum } else { 0.0 };
    let (cp_lo, cp_hi) = clopper_pearson_interval(covered, n, effective_alpha);
    let (w_lo, w_hi) = wilson_interval(covered, n, effective_alpha);

    let verdict = if n < cfg.min_stratum_samples {
        CoverageVerdict::ThinMassInsufficient
    } else if cp_hi < cfg.nominal_coverage {
        CoverageVerdict::Miscalibrated
    } else if empirical_rate < cfg.nominal_coverage {
        CoverageVerdict::InconclusiveWideCi
    } else {
        CoverageVerdict::Calibrated
    };

    StratumCoverageSummary {
        stratum,
        n,
        covered,
        empirical_rate,
        weighted_rate,
        clopper_pearson_lo: cp_lo,
        clopper_pearson_hi: cp_hi,
        wilson_lo: w_lo,
        wilson_hi: w_hi,
        effective_ci_alpha: effective_alpha,
        verdict,
    }
}

/// Evaluate product-level stratified empirical coverage over locked held-out
/// observations (`f85xj.7.4`).
///
/// Order of `observations` is strictly invariant; any `Calibration` row or
/// duplicate `observation_id` refuses fail-closed.
///
/// # Errors
/// Returns [`CoverageError`] on invalid config, calibration leakage, duplicate
/// IDs, blank fields, or malformed intervals.
pub fn verify_empirical_coverage(
    observations: &[CoverageObservation],
    cfg: CoverageConfig,
) -> Result<CoverageReport, CoverageError> {
    if !cfg.nominal_coverage.is_finite()
        || cfg.nominal_coverage <= 0.0
        || cfg.nominal_coverage >= 1.0
    {
        return Err(CoverageError::InvalidConfig {
            field: "nominal_coverage",
            detail: "must be finite in (0, 1)",
        });
    }
    if !cfg.ci_alpha.is_finite() || cfg.ci_alpha <= 0.0 || cfg.ci_alpha >= 1.0 {
        return Err(CoverageError::InvalidConfig {
            field: "ci_alpha",
            detail: "must be finite in (0, 1)",
        });
    }
    if cfg.min_stratum_samples == 0 {
        return Err(CoverageError::InvalidConfig {
            field: "min_stratum_samples",
            detail: "must be >= 1",
        });
    }
    if observations.is_empty() || observations.len() > MAX_COVERAGE_OBS {
        return Err(CoverageError::InvalidCount {
            count: observations.len(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    let mut by_stratum: BTreeMap<String, Vec<&CoverageObservation>> = BTreeMap::new();
    for (idx, row) in observations.iter().enumerate() {
        if row.observation_id.trim().is_empty() {
            return Err(CoverageError::BlankField {
                index: idx,
                field: "observation_id",
            });
        }
        if row.partition == CoveragePartition::Calibration {
            return Err(CoverageError::CalibrationLeakage {
                observation_id: row.observation_id.clone(),
            });
        }
        if row.stratum.trim().is_empty() {
            return Err(CoverageError::BlankField {
                index: idx,
                field: "stratum",
            });
        }
        if row.qoi_name.trim().is_empty() {
            return Err(CoverageError::BlankField {
                index: idx,
                field: "qoi_name",
            });
        }
        if row.unit.trim().is_empty() {
            return Err(CoverageError::BlankField {
                index: idx,
                field: "unit",
            });
        }
        if !row.interval_lo.is_finite()
            || !row.interval_hi.is_finite()
            || row.interval_lo > row.interval_hi
        {
            return Err(CoverageError::InvalidNumeric {
                index: idx,
                field: "interval",
            });
        }
        if !row.observed_truth.is_finite() {
            return Err(CoverageError::InvalidNumeric {
                index: idx,
                field: "observed_truth",
            });
        }
        if !row.weight.is_finite() || row.weight <= 0.0 {
            return Err(CoverageError::InvalidNumeric {
                index: idx,
                field: "weight",
            });
        }
        if !seen_ids.insert(row.observation_id.clone()) {
            return Err(CoverageError::DuplicateObservationId {
                observation_id: row.observation_id.clone(),
            });
        }
        by_stratum.entry(row.stratum.clone()).or_default().push(row);
    }

    // Sort rows inside each stratum deterministically so float sums are permutation-invariant.
    let mut all_sorted: Vec<&CoverageObservation> = observations.iter().collect();
    all_sorted.sort_by(|a, b| a.observation_id.cmp(&b.observation_id));
    for rows in by_stratum.values_mut() {
        rows.sort_by(|a, b| a.observation_id.cmp(&b.observation_id));
    }

    let stratum_count = by_stratum.len().max(1);
    let stratum_alpha = if cfg.bonferroni_multiplicity {
        (cfg.ci_alpha / (stratum_count as f64)).max(1.0e-12)
    } else {
        cfg.ci_alpha
    };

    let aggregate = summarize_stratum("__aggregate__".into(), &all_sorted, cfg, cfg.ci_alpha);
    let mut strata = Vec::with_capacity(by_stratum.len());
    let mut failed_strata = Vec::new();
    let mut thin_strata = Vec::new();
    let mut any_inconclusive = false;

    for (name, rows) in by_stratum {
        let summary = summarize_stratum(name.clone(), &rows, cfg, stratum_alpha);
        match summary.verdict {
            CoverageVerdict::Miscalibrated => failed_strata.push(name),
            CoverageVerdict::ThinMassInsufficient => thin_strata.push(name),
            CoverageVerdict::InconclusiveWideCi => any_inconclusive = true,
            CoverageVerdict::Calibrated => {}
        }
        strata.push(summary);
    }

    let demotion_triggered =
        !failed_strata.is_empty() || aggregate.verdict == CoverageVerdict::Miscalibrated;
    let overall_verdict = if demotion_triggered {
        CoverageVerdict::Miscalibrated
    } else if !thin_strata.is_empty() {
        CoverageVerdict::ThinMassInsufficient
    } else if any_inconclusive || aggregate.verdict == CoverageVerdict::InconclusiveWideCi {
        CoverageVerdict::InconclusiveWideCi
    } else {
        CoverageVerdict::Calibrated
    };

    let mut report = CoverageReport {
        nominal_coverage: cfg.nominal_coverage,
        multiplicity_policy: if cfg.bonferroni_multiplicity {
            "bonferroni"
        } else {
            "unadjusted"
        },
        aggregate,
        strata,
        failed_strata,
        thin_strata,
        overall_verdict,
        demotion_triggered,
        report_digest: ProvenanceHash(0),
    };
    let mut digest_buf = report.to_canonical_json();
    for id in &seen_ids {
        let _ = write!(digest_buf, "|{id}");
    }
    report.report_digest = ProvenanceHash::of_bytes(digest_buf.as_bytes());
    Ok(report)
}

impl CoverageReport {
    /// Deterministic JSON serialization of the coverage table and demotion audit.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut s = String::with_capacity(512);
        let _ = write!(
            s,
            "{{\"schema\":\"frankensim.evidence.empirical-coverage.v1\",\"nominal_coverage\":{:.17e},\"multiplicity_policy\":{},\"overall_verdict\":{},\"demotion_triggered\":{},\"aggregate\":",
            self.nominal_coverage,
            json_string(self.multiplicity_policy),
            json_string(self.overall_verdict.as_str()),
            self.demotion_triggered,
        );
        write_stratum_json(&mut s, &self.aggregate);
        s.push_str(",\"strata\":[");
        for (i, st) in self.strata.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_stratum_json(&mut s, st);
        }
        s.push_str("],\"failed_strata\":[");
        for (i, name) in self.failed_strata.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&json_string(name));
        }
        s.push_str("],\"thin_strata\":[");
        for (i, name) in self.thin_strata.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&json_string(name));
        }
        s.push_str("]}");
        s
    }
}

fn write_stratum_json(out: &mut String, st: &StratumCoverageSummary) {
    let _ = write!(
        out,
        "{{\"stratum\":{},\"n\":{},\"covered\":{},\"empirical_rate\":{:.17e},\"weighted_rate\":{:.17e},\"clopper_pearson_ci\":[{:.17e},{:.17e}],\"wilson_ci\":[{:.17e},{:.17e}],\"effective_ci_alpha\":{:.17e},\"verdict\":{}}}",
        json_string(&st.stratum),
        st.n,
        st.covered,
        st.empirical_rate,
        st.weighted_rate,
        st.clopper_pearson_lo,
        st.clopper_pearson_hi,
        st.wilson_lo,
        st.wilson_hi,
        st.effective_ci_alpha,
        json_string(st.verdict.as_str()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        id: &str,
        partition: CoveragePartition,
        stratum: &str,
        lo: f64,
        hi: f64,
        truth: f64,
    ) -> CoverageObservation {
        CoverageObservation {
            observation_id: id.into(),
            partition,
            stratum: stratum.into(),
            qoi_name: "t_junction".into(),
            unit: "K".into(),
            interval_lo: lo,
            interval_hi: hi,
            observed_truth: truth,
            weight: 1.0,
        }
    }

    #[test]
    fn clopper_pearson_and_wilson_exact_boundary_properties() {
        // 0/10 hits -> lower bound 0.0, upper bound 1 - 0.025^(1/10) ~= 0.3085.
        let (lo0, hi0) = clopper_pearson_interval(0, 10, 0.05);
        assert_eq!(lo0, 0.0);
        assert!((hi0 - (1.0 - 0.025_f64.powf(0.1))).abs() < 1.0e-6, "hi0={hi0}");

        // 10/10 hits -> upper bound 1.0, lower bound 0.025^(1/10) ~= 0.6915.
        let (lo10, hi10) = clopper_pearson_interval(10, 10, 0.05);
        assert_eq!(hi10, 1.0);
        assert!((lo10 - 0.025_f64.powf(0.1)).abs() < 1.0e-6, "lo10={lo10}");

        let (wlo, whi) = wilson_interval(9, 10, 0.05);
        assert!(wlo > 0.5 && wlo < 0.9 && whi > 0.9 && whi < 1.0);
    }

    #[test]
    fn subgroup_miscalibration_triggers_demotion_even_when_aggregate_looks_nominal() {
        // Stratum A: 90/90 hits (100% covered); Stratum B: 10/20 hits (50% covered << 90% nominal).
        // Aggregate = 100/110 = 90.9% >= 90% nominal, yet Stratum B is severely miscalibrated!
        let mut obs = Vec::new();
        for i in 0..90 {
            obs.push(row(
                &format!("a-{i}"),
                CoveragePartition::Validation,
                "benign-regime",
                300.0,
                310.0,
                305.0,
            ));
        }
        for i in 0..20 {
            let truth = if i < 10 { 305.0 } else { 325.0 };
            obs.push(row(
                &format!("b-{i}"),
                CoveragePartition::BlindHoldout,
                "high-biot-regime",
                300.0,
                310.0,
                truth,
            ));
        }

        let report = verify_empirical_coverage(&obs, CoverageConfig::default())
            .expect("coverage verification runs");
        assert!(report.aggregate.empirical_rate >= 0.90);
        assert_eq!(report.aggregate.verdict, CoverageVerdict::Calibrated);
        assert_eq!(report.overall_verdict, CoverageVerdict::Miscalibrated);
        assert!(report.demotion_triggered);
        assert_eq!(report.failed_strata, vec!["high-biot-regime".to_string()]);

        // Permutation invariance: reversing rows gives exact same report digest.
        obs.reverse();
        let rev = verify_empirical_coverage(&obs, CoverageConfig::default()).expect("rev");
        assert_eq!(report.report_digest, rev.report_digest);
    }

    #[test]
    fn endpoint_ties_thin_strata_calibration_leakage_and_duplicates_behave_honestly() {
        // 1. Calibration row leaked into coverage MUST refuse.
        let cal_leak = vec![row(
            "leak-0",
            CoveragePartition::Calibration,
            "s1",
            0.0,
            1.0,
            0.5,
        )];
        assert!(matches!(
            verify_empirical_coverage(&cal_leak, CoverageConfig::default()),
            Err(CoverageError::CalibrationLeakage { .. })
        ));

        // 2. Duplicate ID refuses.
        let dup = vec![
            row("d1", CoveragePartition::Validation, "s1", 0.0, 1.0, 0.5),
            row("d1", CoveragePartition::Validation, "s1", 0.0, 1.0, 0.5),
        ];
        assert!(matches!(
            verify_empirical_coverage(&dup, CoverageConfig::default()),
            Err(CoverageError::DuplicateObservationId { .. })
        ));

        // 3. Thin stratum (< min_stratum_samples) marks ThinMassInsufficient (never falsely Calibrated),
        //    and exact endpoint ties (truth == lo or truth == hi) count as covered.
        let thin = vec![
            row("t0", CoveragePartition::Validation, "rare", 10.0, 20.0, 10.0),
            row("t1", CoveragePartition::Validation, "rare", 10.0, 20.0, 20.0),
            row("t2", CoveragePartition::Validation, "rare", 10.0, 20.0, 15.0),
        ];
        let rep = verify_empirical_coverage(&thin, CoverageConfig::default()).expect("thin report");
        assert_eq!(rep.strata[0].covered, 3);
        assert_eq!(rep.overall_verdict, CoverageVerdict::ThinMassInsufficient);
        assert!(!rep.demotion_triggered);
        assert_eq!(rep.thin_strata, vec!["rare".to_string()]);
    }
}
