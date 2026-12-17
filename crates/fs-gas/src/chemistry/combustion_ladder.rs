//! Combustion chemistry fidelity ladder: pinned mechanism provenance,
//! mechanical `CalibrationSplit` anti-validation-laundering for Wiebe burn
//! cards, Livengood-Wu `[F]` autoignition/knock integral with explicit
//! validity domain refusal, and stiff-integrator (`BackwardEuler` vs `Sdirk2`)
//! work-precision auditing over `IsochoricReactor`
//! (`frankensim-ext-gas-chemistry-ladder-paqh`, `e5.chemistry`).
//!
//! # Fidelity & Authority Discipline (D6 / D9)
//! - Calibrated Wiebe burn cards carry `ClosureAuthority::Estimated` until an
//!   independent, disjoint named validation dataset passes within declared error
//!   bounds. Reusing calibration rows as validation is mechanically refused with
//!   [`CombustionLadderError::ValidationLaundering`].
//! - Mechanism provenance MUST be pinned to an explicit source commit and blob
//!   hash — bare `"latest"` or unversioned tags are refused with
//!   [`CombustionLadderError::UnpinnedMechanismProvenance`].
//! - Livengood-Wu autoignition correlations carry explicit `(p, T, ON)`
//!   validity domains and fail closed on any out-of-domain trajectory point
//!   instead of silently extrapolating.

#![warn(missing_docs)]

use std::collections::BTreeSet;

use fs_math::det;
use fs_qty::{Amount, Temperature, Time, Volume};
use fs_thermochem::UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R_UNIVERSAL;
use fs_thermochem::kinetics::IdealGasKineticsV1;
use fs_thermochem::kinetics::hydrogen::{
    HydrogenCalorics, SOURCE_BLOB as H2O2_SOURCE_BLOB, SOURCE_COMMIT as H2O2_SOURCE_COMMIT,
    cantera_h2o2,
};

use crate::chemistry::{
    IsochoricKineticsError, IsochoricKineticsMethod, IsochoricKineticsSolve, IsochoricReactor,
};
use crate::control_volume::{ClosureAuthority, WiebeCombustionCard};

/// Maximum calibration or blind-validation cycle observations admitted in one split audit.
pub const MAX_LADDER_RECORDS: usize = 4_096;
/// Maximum trajectory samples admitted in one Livengood-Wu knock-integral evaluation.
pub const MAX_KNOCK_SAMPLES: usize = 65_536;
/// Maximum tolerance levels admitted in one stiff work-precision sweep.
pub const MAX_WORK_PRECISION_LEVELS: usize = 16;

/// Typed refusal surface for the combustion chemistry ladder.
#[derive(Debug, Clone, PartialEq)]
pub enum CombustionLadderError {
    /// Invalid, empty, or non-finite physical parameter or input array.
    InvalidInput(&'static str),
    /// Declared collection count exceeded its hard resource bound.
    LimitExceeded {
        /// Name of the bounded collection.
        what: &'static str,
        /// Caller-supplied count.
        offered: usize,
        /// Hard maximum admitted by this module.
        limit: usize,
    },
    /// Mechanism provenance was missing or used an unpinned mutable tag (e.g. `"latest"`).
    UnpinnedMechanismProvenance(&'static str),
    /// Validation-laundering refusal: a calibration cycle/specimen ID was reused in validation.
    ValidationLaundering {
        /// Cycle or specimen identifier that appeared in both calibration and validation sets.
        cycle_id: String,
    },
    /// Blind validation error exceeded the caller-declared acceptance bound.
    ValidationAccuracyFailed {
        /// Maximum observed absolute burn-fraction error.
        max_abs_error: f64,
        /// Caller-declared maximum admissible error.
        allowed_abs_error: f64,
    },
    /// Trajectory point or fuel rating fell outside the correlation's validity domain.
    ValidityDomainBreach {
        /// Name of the out-of-domain physical axis (`"pressure_pa"`, `"temperature_k"`, `"octane_number"`).
        axis: &'static str,
        /// Observed value.
        observed: f64,
        /// Admissible minimum.
        min: f64,
        /// Admissible maximum.
        max: f64,
    },
    /// Underlying stiff `IsochoricReactor` refused the kinetic solve.
    Reactor(IsochoricKineticsError),
    /// Cooperative cancellation observed before publication.
    Cancelled,
}

impl core::fmt::Display for CombustionLadderError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "combustion chemistry ladder refused: {self:?}")
    }
}

impl std::error::Error for CombustionLadderError {}

impl From<IsochoricKineticsError> for CombustionLadderError {
    fn from(value: IsochoricKineticsError) -> Self {
        match value {
            IsochoricKineticsError::Cancelled => Self::Cancelled,
            other => Self::Reactor(other),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Pinned Mechanism Provenance Receipt (Never Bare "latest")
// ---------------------------------------------------------------------------

/// Immutable provenance receipt pinning a chemical kinetic mechanism to exact
/// source commit, blob hash, caloric convention, and uncertainty disclosure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MechanismProvenanceReceipt {
    /// Stable mechanism identifier (e.g. `"cantera-3.2.0/h2o2.yaml"`).
    pub mechanism_id: String,
    /// Pinned source repository commit hash.
    pub source_commit: String,
    /// Pinned immutable mechanism file blob hash.
    pub source_blob_sha1: String,
    /// Declared caloric continuity / reference convention.
    pub caloric_convention: String,
    /// Number of chemical species in the mechanism.
    pub species_count: usize,
    /// Number of elementary reactions in the mechanism.
    pub reaction_count: usize,
    /// Explicit disclosure of mechanism applicability / rate-parameter uncertainty.
    pub uncertainty_disclosure: String,
}

fn is_unpinned_tag(value: &str) -> bool {
    let lower = value.trim().to_ascii_lowercase();
    lower.is_empty()
        || lower == "latest"
        || lower == "head"
        || lower == "main"
        || lower == "master"
        || lower == "unpinned"
        || lower == "unknown"
        || lower == "tbd"
        || lower.ends_with(":latest")
        || lower.ends_with("@latest")
        || lower.ends_with("/latest")
        || lower.ends_with(":head")
        || lower.ends_with("@head")
}

impl MechanismProvenanceReceipt {
    /// Validate that all provenance fields are pinned, non-empty, and positive.
    pub fn validate(&self) -> Result<(), CombustionLadderError> {
        if is_unpinned_tag(&self.mechanism_id) {
            return Err(CombustionLadderError::UnpinnedMechanismProvenance(
                "mechanism_id must be a concrete versioned identifier (never 'latest')",
            ));
        }
        if is_unpinned_tag(&self.source_commit)
            || self.source_commit.trim().len() < 8
            || self.source_commit.trim().chars().any(char::is_whitespace)
        {
            return Err(CombustionLadderError::UnpinnedMechanismProvenance(
                "source_commit must be a pinned commit hash (>= 8 non-whitespace chars)",
            ));
        }
        if is_unpinned_tag(&self.source_blob_sha1)
            || self.source_blob_sha1.trim().len() < 8
            || self.source_blob_sha1.trim().chars().any(char::is_whitespace)
        {
            return Err(CombustionLadderError::UnpinnedMechanismProvenance(
                "source_blob_sha1 must be a pinned content hash (>= 8 non-whitespace chars)",
            ));
        }
        if self.caloric_convention.trim().is_empty()
            || self.uncertainty_disclosure.trim().is_empty()
        {
            return Err(CombustionLadderError::UnpinnedMechanismProvenance(
                "caloric_convention and uncertainty_disclosure must be explicit and non-empty",
            ));
        }
        if self.species_count == 0 || self.reaction_count == 0 {
            return Err(CombustionLadderError::InvalidInput(
                "mechanism provenance requires positive species_count and reaction_count",
            ));
        }
        Ok(())
    }

    /// Construct and validate a pinned mechanism provenance receipt, strictly refusing
    /// empty or mutable/unpinned tags (`"latest"`, `"head"`, `"unpinned"`, etc.).
    #[allow(clippy::too_many_arguments)]
    pub fn validated(
        mechanism_id: impl Into<String>,
        source_commit: impl Into<String>,
        source_blob_sha1: impl Into<String>,
        caloric_convention: impl Into<String>,
        species_count: usize,
        reaction_count: usize,
        uncertainty_disclosure: impl Into<String>,
    ) -> Result<Self, CombustionLadderError> {
        let rcpt = Self {
            mechanism_id: mechanism_id.into(),
            source_commit: source_commit.into(),
            source_blob_sha1: source_blob_sha1.into(),
            caloric_convention: caloric_convention.into(),
            species_count,
            reaction_count,
            uncertainty_disclosure: uncertainty_disclosure.into(),
        };
        rcpt.validate()?;
        Ok(rcpt)
    }

    /// Build the exact pinned provenance receipt for FrankenSim's bundled Cantera 3.2.0 `h2o2.yaml`.
    pub fn cantera_h2o2_pinned(
        calorics: HydrogenCalorics,
    ) -> Result<(IdealGasKineticsV1, Self), CombustionLadderError> {
        let mech = cantera_h2o2(calorics)
            .map_err(|_| CombustionLadderError::InvalidInput("failed to build pinned cantera_h2o2"))?;
        let cal_label = match calorics {
            HydrogenCalorics::Original => "cantera-3.2.0-original-nasa7",
            HydrogenCalorics::ContinuousAt300K => "cantera-3.2.0-continuous-at-300K-nasa7",
        };
        let rcpt = Self::validated(
            "cantera-3.2.0/h2o2.yaml",
            H2O2_SOURCE_COMMIT,
            H2O2_SOURCE_BLOB,
            cal_label,
            mech.thermodynamics().models().len(),
            mech.reactions().len(),
            "Detailed H2/O2/N2 homogeneous kinetics (29 reversible channels, T in [300, 3500] K); zero transport/flame/spray claim",
        )?;
        Ok((mech, rcpt))
    }
}

// ---------------------------------------------------------------------------
// 2. Wiebe CalibrationSplit Anti-Validation-Laundering Gate
// ---------------------------------------------------------------------------

/// One observed crank-angle cumulative burn-fraction point in a blind validation dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct WiebeCycleObservation {
    /// Unique cycle / operating-point identifier audited for disjointness against calibration IDs.
    pub cycle_id: String,
    /// Crank angle `theta` [rad].
    pub theta_rad: f64,
    /// Measured cumulative mass fraction burned `x_b in [0, 1]`.
    pub observed_burn_fraction: f64,
}

/// Mechanical calibration/validation split contract preventing calibration-as-validation reuse.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationSplit {
    /// Named calibration dataset identifier.
    pub calibration_dataset_ref: String,
    /// Named independent validation dataset identifier (MUST differ from `calibration_dataset_ref`).
    pub validation_dataset_ref: String,
    /// Cycle / specimen IDs consumed during Wiebe parameter calibration (must be non-empty).
    pub calibration_cycle_ids: Vec<String>,
    /// Disjoint blind validation burn-fraction observations.
    pub validation_observations: Vec<WiebeCycleObservation>,
}

/// Receipt emitted by [`validate_wiebe_calibration_split`].
#[derive(Debug, Clone, PartialEq)]
pub struct WiebeValidationReceipt {
    /// Earned closure authority (`ValidatedPerDataset` only when disjoint blind validation passes).
    pub earned_authority: ClosureAuthority,
    /// Number of blind validation observations scored.
    pub validation_count: usize,
    /// Root-mean-square error of predicted vs observed cumulative burn fraction.
    pub rmse_burn_fraction: f64,
    /// Maximum absolute burn-fraction error across all blind validation observations.
    pub max_abs_error: f64,
    /// Mean signed bias `mean(x_b_pred - x_b_obs)`.
    pub mean_bias: f64,
}

/// Mechanically audit a [`WiebeCombustionCard`] against a [`CalibrationSplit`], refusing
/// any calibration-as-validation reuse (`ValidationLaundering`) and promoting authority to
/// `ValidatedPerDataset` ONLY when disjoint blind validation satisfies `max_acceptable_abs_error`.
pub fn validate_wiebe_calibration_split(
    card: &WiebeCombustionCard,
    split: &CalibrationSplit,
    max_acceptable_abs_error: f64,
    require_validated_promotion: bool,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<WiebeValidationReceipt, CombustionLadderError> {
    if cancelled() {
        return Err(CombustionLadderError::Cancelled);
    }
    card.validate()
        .map_err(|_| CombustionLadderError::InvalidInput("invalid WiebeCombustionCard"))?;
    if !max_acceptable_abs_error.is_finite() || !(0.0..=1.0).contains(&max_acceptable_abs_error) {
        return Err(CombustionLadderError::InvalidInput(
            "max_acceptable_abs_error must be finite in [0, 1]",
        ));
    }
    let cal_ref = split.calibration_dataset_ref.trim();
    let val_ref = split.validation_dataset_ref.trim();
    if cal_ref.is_empty() || val_ref.is_empty() {
        return Err(CombustionLadderError::InvalidInput(
            "calibration_dataset_ref and validation_dataset_ref must be non-empty",
        ));
    }
    if cal_ref == val_ref {
        return Err(CombustionLadderError::ValidationLaundering {
            cycle_id: format!("dataset:{cal_ref}"),
        });
    }
    if split.calibration_cycle_ids.is_empty() || split.validation_observations.is_empty() {
        return Err(CombustionLadderError::InvalidInput(
            "CalibrationSplit requires non-empty calibration_cycle_ids and validation_observations",
        ));
    }
    if split.calibration_cycle_ids.len() > MAX_LADDER_RECORDS {
        return Err(CombustionLadderError::LimitExceeded {
            what: "calibration_cycle_ids",
            offered: split.calibration_cycle_ids.len(),
            limit: MAX_LADDER_RECORDS,
        });
    }
    if split.validation_observations.len() > MAX_LADDER_RECORDS {
        return Err(CombustionLadderError::LimitExceeded {
            what: "validation_observations",
            offered: split.validation_observations.len(),
            limit: MAX_LADDER_RECORDS,
        });
    }

    let mut cal_set = BTreeSet::new();
    for cid in &split.calibration_cycle_ids {
        let trimmed = cid.trim();
        if trimmed.is_empty() {
            return Err(CombustionLadderError::InvalidInput(
                "calibration cycle_id must be non-empty",
            ));
        }
        cal_set.insert(trimmed);
    }

    let mut seen_val = BTreeSet::new();
    let mut sq_sum = 0.0_f64;
    let mut bias_sum = 0.0_f64;
    let mut max_abs = 0.0_f64;

    for (idx, obs) in split.validation_observations.iter().enumerate() {
        if idx % 256 == 0 && cancelled() {
            return Err(CombustionLadderError::Cancelled);
        }
        let vid = obs.cycle_id.trim();
        if vid.is_empty() {
            return Err(CombustionLadderError::InvalidInput(
                "validation cycle_id must be non-empty",
            ));
        }
        if !seen_val.insert(vid) {
            return Err(CombustionLadderError::InvalidInput(
                "duplicate validation cycle_id in CalibrationSplit",
            ));
        }
        if cal_set.contains(vid) {
            return Err(CombustionLadderError::ValidationLaundering {
                cycle_id: obs.cycle_id.clone(),
            });
        }
        if !obs.theta_rad.is_finite()
            || !obs.observed_burn_fraction.is_finite()
            || !(0.0..=1.0).contains(&obs.observed_burn_fraction)
        {
            return Err(CombustionLadderError::InvalidInput(
                "invalid WiebeCycleObservation theta_rad or observed_burn_fraction",
            ));
        }
        let pred = card.burn_fraction(obs.theta_rad);
        let err = pred - obs.observed_burn_fraction;
        sq_sum += err * err;
        bias_sum += err;
        max_abs = max_abs.max(err.abs());
    }

    let n = split.validation_observations.len() as f64;
    let rmse = det::sqrt(sq_sum / n);
    let mean_bias = bias_sum / n;

    if max_abs > max_acceptable_abs_error {
        if require_validated_promotion {
            return Err(CombustionLadderError::ValidationAccuracyFailed {
                max_abs_error: max_abs,
                allowed_abs_error: max_acceptable_abs_error,
            });
        }
        return Ok(WiebeValidationReceipt {
            earned_authority: ClosureAuthority::Estimated,
            validation_count: split.validation_observations.len(),
            rmse_burn_fraction: rmse,
            max_abs_error: max_abs,
            mean_bias,
        });
    }

    Ok(WiebeValidationReceipt {
        earned_authority: ClosureAuthority::ValidatedPerDataset {
            calibration_dataset_ref: cal_ref.to_owned(),
            validation_dataset_ref: val_ref.to_owned(),
        },
        validation_count: split.validation_observations.len(),
        rmse_burn_fraction: rmse,
        max_abs_error: max_abs,
        mean_bias,
    })
}

// ---------------------------------------------------------------------------
// 3. Livengood-Wu Autoignition / Knock Integral [F] with Validity Domain Card
// ---------------------------------------------------------------------------

/// Explicit physical validity domain enforced on every point of a Livengood-Wu knock trajectory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnockValidityDomain {
    /// Admissible end-gas pressure bounds `[p_min, p_max]` [Pa].
    pub pressure_pa: [f64; 2],
    /// Admissible end-gas temperature bounds `[T_min, T_max]` [K].
    pub temperature_k: [f64; 2],
    /// Admissible fuel research/anti-knock octane number bounds `[ON_min, ON_max]`.
    pub octane_number: [f64; 2],
}

impl KnockValidityDomain {
    /// Validate domain interval ordering and positivity.
    pub fn validate(&self) -> Result<(), CombustionLadderError> {
        let ok_pair = |[lo, hi]: [f64; 2]| lo.is_finite() && hi.is_finite() && lo > 0.0 && lo <= hi;
        if !ok_pair(self.pressure_pa)
            || !ok_pair(self.temperature_k)
            || !ok_pair(self.octane_number)
        {
            return Err(CombustionLadderError::InvalidInput(
                "KnockValidityDomain requires positive finite [min, max] intervals with min <= max",
            ));
        }
        Ok(())
    }
}

/// Fitted Arrhenius / Douaud-Eyzat autoignition delay card for the Livengood-Wu knock integral:
/// `tau_id(p, T) = pre_exp_s * (ON / 100)^octane_exponent * (p / p_ref_pa)^(-pressure_exponent) * exp(activation_energy_j_mol / (R_u * T))`.
#[derive(Debug, Clone, PartialEq)]
pub struct LivengoodWuKnockCard {
    /// Literature or test-bench provenance string identifying the correlation source.
    pub correlation_source: String,
    /// Pre-exponential factor `A > 0` [s] at `p = p_ref_pa` and `ON = 100`.
    pub pre_exp_s: f64,
    /// Reference pressure `p_ref > 0` [Pa] (e.g. `101_325.0` Pa = 1 atm).
    pub p_ref_pa: f64,
    /// Pressure sensitivity exponent `n > 0` (e.g. `1.7` in Douaud & Eyzat 1978).
    pub pressure_exponent: f64,
    /// Octane-number exponent `c >= 0` (e.g. `3.4017` in Douaud & Eyzat 1978).
    pub octane_exponent: f64,
    /// Effective activation energy `E_a > 0` [J/mol] (`E_a / R_u = 3800 K` in Douaud & Eyzat 1978).
    pub activation_energy_j_mol: f64,
    /// Explicit `(p, T, ON)` validity envelope (points outside are refused, never extrapolated).
    pub validity: KnockValidityDomain,
    /// Explicit closure authority (`Estimated` unless independently validated).
    pub authority: ClosureAuthority,
}

impl LivengoodWuKnockCard {
    /// Literature Douaud & Eyzat (SAE 780080, 1978) autoignition delay correlation for gasoline
    /// end-gas knock (`tau = 0.01768 * (ON/100)^3.4017 * (p/1atm)^(-1.7) * exp(3800/T)`),
    /// explicitly marked `ClosureAuthority::Estimated` with its published validity window.
    #[must_use]
    pub fn douaud_eyzat_1978_estimate() -> Self {
        Self {
            correlation_source: "Douaud & Eyzat (1978) SAE 780080 fitted end-gas correlation (Estimated)".into(),
            pre_exp_s: 0.017_68,
            p_ref_pa: 101_325.0,
            pressure_exponent: 1.7,
            octane_exponent: 3.4017,
            activation_energy_j_mol: 3_800.0 * R_UNIVERSAL,
            validity: KnockValidityDomain {
                pressure_pa: [1.0e5, 1.5e7],
                temperature_k: [500.0, 1_400.0],
                octane_number: [70.0, 110.0],
            },
            authority: ClosureAuthority::Estimated,
        }
    }

    /// Validate correlation parameters, domain bounds, and authority tag.
    pub fn validate(&self) -> Result<(), CombustionLadderError> {
        self.validity.validate()?;
        self.authority.validate().map_err(|_| {
            CombustionLadderError::InvalidInput("invalid ClosureAuthority on LivengoodWuKnockCard")
        })?;
        if self.correlation_source.trim().is_empty()
            || !self.pre_exp_s.is_finite()
            || self.pre_exp_s <= 0.0
            || !self.p_ref_pa.is_finite()
            || self.p_ref_pa <= 0.0
            || !self.pressure_exponent.is_finite()
            || self.pressure_exponent <= 0.0
            || !self.octane_exponent.is_finite()
            || self.octane_exponent < 0.0
            || !self.activation_energy_j_mol.is_finite()
            || self.activation_energy_j_mol <= 0.0
        {
            return Err(CombustionLadderError::InvalidInput(
                "invalid LivengoodWuKnockCard parameters",
            ));
        }
        Ok(())
    }

    /// Evaluate ignition delay `tau_id(p, T, ON)` [s], refusing any point outside [`Self::validity`].
    pub fn ignition_delay_s(
        &self,
        pressure_pa: f64,
        temperature_k: f64,
        octane_number: f64,
    ) -> Result<f64, CombustionLadderError> {
        self.validate()?;
        if !octane_number.is_finite()
            || octane_number < self.validity.octane_number[0]
            || octane_number > self.validity.octane_number[1]
        {
            return Err(CombustionLadderError::ValidityDomainBreach {
                axis: "octane_number",
                observed: octane_number,
                min: self.validity.octane_number[0],
                max: self.validity.octane_number[1],
            });
        }
        if !pressure_pa.is_finite()
            || pressure_pa < self.validity.pressure_pa[0]
            || pressure_pa > self.validity.pressure_pa[1]
        {
            return Err(CombustionLadderError::ValidityDomainBreach {
                axis: "pressure_pa",
                observed: pressure_pa,
                min: self.validity.pressure_pa[0],
                max: self.validity.pressure_pa[1],
            });
        }
        if !temperature_k.is_finite()
            || temperature_k < self.validity.temperature_k[0]
            || temperature_k > self.validity.temperature_k[1]
        {
            return Err(CombustionLadderError::ValidityDomainBreach {
                axis: "temperature_k",
                observed: temperature_k,
                min: self.validity.temperature_k[0],
                max: self.validity.temperature_k[1],
            });
        }
        let on_term = det::pow(octane_number / 100.0, self.octane_exponent);
        let p_term = det::pow(pressure_pa / self.p_ref_pa, -self.pressure_exponent);
        let t_term = det::exp(self.activation_energy_j_mol / (R_UNIVERSAL * temperature_k));
        let tau = self.pre_exp_s * on_term * p_term * t_term;
        if !tau.is_finite() || tau <= 0.0 {
            return Err(CombustionLadderError::InvalidInput(
                "ignition delay tau_id overflowed finite positive range",
            ));
        }
        Ok(tau)
    }
}

/// One end-gas thermodynamic state sample `(t, p, T)` along an engine compression/burn trajectory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermodynamicTrajectoryPoint {
    /// Physical time `t` [s] (strictly increasing across the trajectory).
    pub time_s: f64,
    /// End-gas pressure `p(t)` [Pa].
    pub pressure_pa: f64,
    /// Unburned end-gas temperature `T(t)` [K].
    pub temperature_k: f64,
}

/// Receipt from evaluating the Livengood-Wu autoignition integral `I(t) = integral dt / tau_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct LivengoodWuReceipt {
    /// Cumulative Livengood-Wu integral `I(t_end)` at end of trajectory (`>= 0`).
    pub final_integral: f64,
    /// True iff `final_integral >= 1.0` (autoignition/knock threshold crossed).
    pub knock_predicted: bool,
    /// Exact interpolated knock-onset time `t_knock` [s] where `I(t_knock) == 1.0`, if crossed.
    pub knock_onset_time_s: Option<f64>,
    /// Minimum observed ignition delay `min_k tau_id` [s] along the trajectory.
    pub min_ignition_delay_s: f64,
    /// Number of trajectory points audited.
    pub sample_count: usize,
    /// Carried closure authority from the knock card.
    pub authority: ClosureAuthority,
}

/// Evaluate the Livengood-Wu autoignition integral `I(t) = integral dt / tau_id(p(t), T(t))`
/// over a time-ordered end-gas trajectory, refusing any out-of-domain point and certifying
/// knock onset `I(t_knock) == 1.0` via exact piecewise-linear rate integration.
pub fn evaluate_livengood_wu_knock(
    card: &LivengoodWuKnockCard,
    octane_number: f64,
    trajectory: &[ThermodynamicTrajectoryPoint],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<LivengoodWuReceipt, CombustionLadderError> {
    if cancelled() {
        return Err(CombustionLadderError::Cancelled);
    }
    card.validate()?;
    if trajectory.len() < 2 {
        return Err(CombustionLadderError::InvalidInput(
            "Livengood-Wu trajectory requires at least 2 time-ordered samples",
        ));
    }
    if trajectory.len() > MAX_KNOCK_SAMPLES {
        return Err(CombustionLadderError::LimitExceeded {
            what: "Livengood-Wu trajectory samples",
            offered: trajectory.len(),
            limit: MAX_KNOCK_SAMPLES,
        });
    }

    let mut prev_t = trajectory[0].time_s;
    if !prev_t.is_finite() {
        return Err(CombustionLadderError::InvalidInput("non-finite time_s"));
    }
    let tau0 = card.ignition_delay_s(
        trajectory[0].pressure_pa,
        trajectory[0].temperature_k,
        octane_number,
    )?;
    let mut prev_rate = 1.0 / tau0;
    if !prev_rate.is_finite() {
        return Err(CombustionLadderError::InvalidInput(
            "ignition delay reciprocal rate overflowed finite range",
        ));
    }
    let mut min_tau = tau0;
    let mut integral = 0.0_f64;
    let mut knock_onset: Option<f64> = None;

    for (idx, pt) in trajectory.iter().enumerate().skip(1) {
        if idx % 256 == 0 && cancelled() {
            return Err(CombustionLadderError::Cancelled);
        }
        if !pt.time_s.is_finite() || pt.time_s <= prev_t {
            return Err(CombustionLadderError::InvalidInput(
                "Livengood-Wu trajectory time_s must be finite and strictly increasing",
            ));
        }
        let tau = card.ignition_delay_s(pt.pressure_pa, pt.temperature_k, octane_number)?;
        let rate = 1.0 / tau;
        min_tau = min_tau.min(tau);
        let dt = pt.time_s - prev_t;
        let d_inc = 0.5 * (prev_rate + rate) * dt;
        let next_integral = integral + d_inc;
        if !rate.is_finite() || !next_integral.is_finite() {
            return Err(CombustionLadderError::InvalidInput(
                "Livengood-Wu knock integral overflowed finite range",
            ));
        }
        if knock_onset.is_none() && next_integral >= 1.0 {
            // Solve integral + prev_rate * h + 0.5 * ((rate - prev_rate) / dt) * h^2 == 1.0
            // for exact h in [0, dt]:
            let rem = (1.0 - integral).max(0.0);
            let slope = (rate - prev_rate) / dt;
            let h = if slope.abs() <= 1.0e-12 * prev_rate.max(rate) / dt {
                let avg_rate = 0.5 * (prev_rate + rate);
                if avg_rate > 0.0 {
                    (rem / avg_rate).clamp(0.0, dt)
                } else {
                    0.0
                }
            } else {
                let disc = (prev_rate * prev_rate + 2.0 * slope * rem).max(0.0);
                let denom = prev_rate + det::sqrt(disc);
                if denom > 0.0 && denom.is_finite() {
                    // Stable Citardauq form avoids catastrophic cancellation when slope * rem << prev_rate^2:
                    (2.0 * rem / denom).clamp(0.0, dt)
                } else if d_inc > 0.0 {
                    ((rem / d_inc) * dt).clamp(0.0, dt)
                } else {
                    0.0
                }
            };
            knock_onset = Some(prev_t + h);
        }
        integral = next_integral;
        prev_t = pt.time_s;
        prev_rate = rate;
    }

    Ok(LivengoodWuReceipt {
        final_integral: integral,
        knock_predicted: integral >= 1.0,
        knock_onset_time_s: knock_onset,
        min_ignition_delay_s: min_tau,
        sample_count: trajectory.len(),
        authority: card.authority.clone(),
    })
}

// ---------------------------------------------------------------------------
// 4. Stiff-Integrator Work-Precision Audit (BackwardEuler vs Sdirk2)
// ---------------------------------------------------------------------------

/// One work-precision point from advancing the production `IsochoricReactor`.
#[derive(Debug, Clone, PartialEq)]
pub struct StiffWorkPrecisionPoint {
    /// Selected stiff implicit method (`BackwardEuler` or `Sdirk2`).
    pub method: IsochoricKineticsMethod,
    /// Declared local relative species/temperature tolerance.
    pub relative_tolerance: f64,
    /// Endpoint temperature [K].
    pub final_temperature_k: f64,
    /// Absolute temperature discrepancy against the reference solution [K].
    pub temperature_abs_err_k: f64,
    /// Accepted adaptive macrosteps.
    pub accepted_steps: usize,
    /// Rejected adaptive macrosteps.
    pub rejected_steps: usize,
    /// Total constrained Newton iterations across all stages.
    pub nonlinear_iterations: usize,
    /// Total caloric temperature evaluations across all stages.
    pub temperature_evaluations: usize,
    /// Maximum relative elemental conservation residual.
    pub max_relative_element_residual: f64,
    /// First-Law internal energy conservation residual [J].
    pub energy_residual_j: f64,
    /// Total parcel entropy production `Delta S >= 0` [J/K].
    pub entropy_production_j_k: f64,
    /// Smallest accepted step entropy increment [J/K].
    pub minimum_step_entropy_production_j_k: f64,
}

/// Complete work-precision audit across `BackwardEuler` and `Sdirk2` with pinned provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct StiffWorkPrecisionReceipt {
    /// Pinned mechanism provenance receipt.
    pub provenance: MechanismProvenanceReceipt,
    /// Reference endpoint temperature used for error measurement [K].
    pub reference_temperature_k: f64,
    /// Work-precision records for damped `BackwardEuler`.
    pub backward_euler_points: Vec<StiffWorkPrecisionPoint>,
    /// Work-precision records for 2-stage L-stable `Sdirk2`.
    pub sdirk2_points: Vec<StiffWorkPrecisionPoint>,
}

/// Run a deterministic stiff-integrator work-precision comparison over the production
/// [`IsochoricReactor`] comparing `BackwardEuler` and `Sdirk2` across `relative_tolerances`.
#[allow(clippy::too_many_arguments)]
pub fn audit_stiff_work_precision(
    mechanism: &IdealGasKineticsV1,
    provenance: MechanismProvenanceReceipt,
    initial_amounts: &[Amount],
    volume: Volume,
    initial_temperature: Temperature,
    duration: Time,
    base_controls: IsochoricKineticsSolve,
    relative_tolerances: &[f64],
    reference_temperature_k: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<StiffWorkPrecisionReceipt, CombustionLadderError> {
    if cancelled() {
        return Err(CombustionLadderError::Cancelled);
    }
    provenance.validate()?;
    if provenance.species_count != mechanism.thermodynamics().models().len()
        || provenance.reaction_count != mechanism.reactions().len()
    {
        return Err(CombustionLadderError::InvalidInput(
            "provenance species/reaction counts disagree with supplied mechanism",
        ));
    }
    if relative_tolerances.is_empty() {
        return Err(CombustionLadderError::InvalidInput(
            "relative_tolerances must be non-empty",
        ));
    }
    if relative_tolerances.len() > MAX_WORK_PRECISION_LEVELS {
        return Err(CombustionLadderError::LimitExceeded {
            what: "work-precision tolerance levels",
            offered: relative_tolerances.len(),
            limit: MAX_WORK_PRECISION_LEVELS,
        });
    }
    if !reference_temperature_k.is_finite() || reference_temperature_k <= 0.0 {
        return Err(CombustionLadderError::InvalidInput(
            "reference_temperature_k must be positive finite",
        ));
    }
    if relative_tolerances
        .iter()
        .any(|&rtol| !rtol.is_finite() || rtol <= 0.0)
    {
        return Err(CombustionLadderError::InvalidInput(
            "relative_tolerances entries must be positive finite",
        ));
    }

    let run_method = |method: IsochoricKineticsMethod,
                      cancelled: &mut dyn FnMut() -> bool|
     -> Result<Vec<StiffWorkPrecisionPoint>, CombustionLadderError> {
        let mut pts = Vec::with_capacity(relative_tolerances.len());
        for &rtol in relative_tolerances {
            if cancelled() {
                return Err(CombustionLadderError::Cancelled);
            }
            let ctrl = IsochoricKineticsSolve {
                method,
                relative_tolerance: rtol,
                ..base_controls
            };
            let mut reactor = IsochoricReactor::new(mechanism.clone(), ctrl, &mut || cancelled())?;
            let view = reactor.advance_adiabatic(
                initial_amounts,
                volume,
                initial_temperature,
                duration,
                &mut || cancelled(),
            )?;
            let b = view.balance();
            let t_end = view.temperature().value();
            pts.push(StiffWorkPrecisionPoint {
                method,
                relative_tolerance: rtol,
                final_temperature_k: t_end,
                temperature_abs_err_k: (t_end - reference_temperature_k).abs(),
                accepted_steps: b.accepted_steps,
                rejected_steps: b.rejected_steps,
                nonlinear_iterations: b.nonlinear_iterations,
                temperature_evaluations: b.temperature_evaluations,
                max_relative_element_residual: b.maximum_relative_element_residual,
                energy_residual_j: b.energy_residual_j,
                entropy_production_j_k: b.entropy_production_j_k,
                minimum_step_entropy_production_j_k: b.minimum_step_entropy_production_j_k,
            });
        }
        Ok(pts)
    };

    let backward_euler_points = run_method(IsochoricKineticsMethod::BackwardEuler, cancelled)?;
    let sdirk2_points = run_method(IsochoricKineticsMethod::Sdirk2, cancelled)?;

    Ok(StiffWorkPrecisionReceipt {
        provenance,
        reference_temperature_k,
        backward_euler_points,
        sdirk2_points,
    })
}
