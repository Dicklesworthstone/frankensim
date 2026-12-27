//! Commercial-kitchen closed-loop nightly assimilation (`KM7.2`).
//!
//! Solves the two proven calibration failure modes (`MOR-AUDIT-01`) for aging
//! commercial-kitchen equipment while enforcing non-waivable provenance and
//! evidence-color boundaries:
//!
//! 1. **Hard Input Quarantine (`TrustTier::Authoritative` ONLY):** Admits ONLY
//!    primary physical observations (walk-in temperature probes, door reed
//!    switches, compressor CT clamps, carrier T/RH loggers, USB pass-scale weigh
//!    receipts, KDS timestamps, and airlocked texture/temperature flags). Any
//!    [`TrustTier::Derived`] or [`TrustTier::Simulated`] row is hard-refused with
//!    [`AssimilationError::DerivedInputForbidden`]. Observations timestamped
//!    strictly after `calibration_end_epoch_s` are hard-refused with
//!    [`AssimilationError::HoldoutBoundaryViolated`] so blind held-out data never
//!    leaks into calibration.
//! 2. **Mandatory Positive Process-Noise Floor (`Q > 0`):** Every sequential
//!    parameter update adds strictly positive `Q_k * dt_hours` prior to Huber-weighted
//!    Joseph Kalman assimilation through [`crate::assimilate`], preventing
//!    covariance collapse (`Sigma -> 0`) so aging equipment drift remains tracked.
//! 3. **Hierarchical Studentized Dish-Family Conformal Pooling (`P3-C05`):**
//!    Pools studentized residuals `|r_i| / sigma_hat_family` across physically
//!    homogeneous dish families over a 28-day rolling adaptive window, solving
//!    cold-start starvation (`4 dishes x 3 observations = 12 >= 9` for finite 90%
//!    bands) while honestly returning unbounded bands (`finite = false`,
//!    `half_width = +inf`) whenever `ceil((1 - alpha) * (N + 1)) > N`.
//! 4. **Drift Detection & Automatic Demotion (`M3 -> M2`):** Emits structured
//!    maintenance alerts and demotes site calibration maturity from
//!    [`CalibrationMaturity::M3SiteCalibrated`] to
//!    [`CalibrationMaturity::M2DemotedNeedsMaintenance`] whenever 14-day rolling
//!    empirical coverage falls below `(1 - alpha - 0.05)` or rolling innovation
//!    residuals shift beyond `2.5 sigma` (detecting a planted `+25%` condenser
//!    fouling ramp within `< 72 h` with zero false positives on un-fouled steady
//!    baselines).
//! 5. **Non-Promotion & Law V-L16 Discipline:** Every assimilated posterior carries
//!    [`Color::Estimated`] (never `Verified` or `Validated`), explicit
//!    `calibration_window_utc` + `calibration_expiry_utc`, and passes whole-token
//!    OEM brand screening.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::hash_domain;
use fs_evidence::Color;
use fs_exec::Cx;

use crate::{AssimError, Belief, Observation, assimilate};

/// Explicit engineering-screen authority tag for nightly kitchen assimilation.
pub const KITCHEN_ASSIMILATION_AUTHORITY: &str = "PreOperationalDesignScreen";

/// Explicit regulatory no-claim boundary notice for nightly kitchen assimilation.
pub const KITCHEN_ASSIMILATION_NO_CLAIM: &str = "NoRegulatoryCertification: PreOperationalDesignScreen nightly kitchen assimilation only; outputs remain Color::Estimated and NEVER promote to Validated color status or certify HACCP, UL, NSF, or ASHRAE compliance.";

/// Canonical evidence color label emitted on wire JSON (always `"Estimated"`).
pub const KITCHEN_ASSIMILATION_COLOR_LABEL: &str = "Estimated";

/// Number of canonical commercial-kitchen physical equipment parameters tracked.
pub const KITCHEN_PARAM_COUNT: usize = 9;

/// Default 28-day rolling adaptive conformal pooling window [s].
pub const CONFORMAL_POOL_WINDOW_S: u64 = 28 * 86_400;

/// Default 14-day rolling drift-coverage audit window [s].
pub const DRIFT_COVERAGE_WINDOW_S: u64 = 14 * 86_400;

/// Default innovation residual shift threshold in standard deviations (`2.5 sigma`).
pub const DEFAULT_INNOVATION_SIGMA_THRESHOLD: f64 = 2.5;

/// Default coverage margin below `(1 - alpha)` triggering `M3 -> M2` demotion (`0.05`).
pub const DEFAULT_COVERAGE_DROP_MARGIN: f64 = 0.05;

/// Default rolling innovation sample count (`6` consecutive sensor readings).
pub const DEFAULT_INNOVATION_ROLLING_WINDOW: usize = 6;

const KITCHEN_POSTERIOR_HASH_DOMAIN: &str = "org.frankensim.fs-assimilate.kitchen-nightly.v1";

/// Former Law V-L16 OEM brand denylist, now empty: the owner lifted V-L16 on
/// 2026-11-28 so equipment can be named by make and model.
const FORBIDDEN_OEM_TOKENS: &[&str] = &[];

/// Provenance trust tier enforced at the assimilation quarantine boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrustTier {
    /// Primary physical sensor / weigh-in / KDS / airlocked observation (ADMITTED).
    Authoritative,
    /// Post-processed, surrogate-derived, or interpolated value (HARD-REFUSED).
    Derived,
    /// Simulated or synthetic model output (HARD-REFUSED).
    Simulated,
}

impl TrustTier {
    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Authoritative => "authoritative",
            Self::Derived => "derived",
            Self::Simulated => "simulated",
        }
    }
}

/// Primary physical commercial-kitchen sensor or operator-measurement source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysicalSensorKind {
    /// Walk-in cooler/freezer air or evaporator temperature probe.
    WalkInTempProbe,
    /// Walk-in door magnetic reed open/close contact sensor.
    DoorReedSwitch,
    /// Walk-in compressor current-transformer (CT) clamp meter.
    CompressorCtClamp,
    /// Insulated transit carrier temperature and relative-humidity logger.
    CarrierTempRhLogger,
    /// USB pass-scale calibrated portion/pan weigh-in receipt.
    UsbPassScaleWeighReceipt,
    /// Kitchen Display System (KDS) ticket bump / cook-time timestamp.
    KdsTimestamp,
    /// Airlocked pass/expo texture and internal-temperature confirmation flag.
    AirlockedTextureTempFlag,
    /// Probe thermometer and stopwatch readings of an appliance heat-up (a stopwatch checkup),
    /// reduced to fitted appliance parameters.
    ApplianceProbeThermometer,
}

impl PhysicalSensorKind {
    /// Valid `fs-evidence` leaf instrument identifier for [`Observation::new`].
    #[must_use]
    pub const fn leaf_id(self) -> &'static str {
        match self {
            Self::WalkInTempProbe => "kitchen-walkin-temp-probe",
            Self::DoorReedSwitch => "kitchen-door-reed-switch",
            Self::CompressorCtClamp => "kitchen-compressor-ct-clamp",
            Self::CarrierTempRhLogger => "kitchen-carrier-trh-logger",
            Self::UsbPassScaleWeighReceipt => "kitchen-usb-pass-scale",
            Self::KdsTimestamp => "kitchen-kds-timestamp",
            Self::AirlockedTextureTempFlag => "kitchen-airlocked-texture-temp",
            Self::ApplianceProbeThermometer => "kitchen-appliance-probe-thermometer",
        }
    }
}

/// Physical commercial-kitchen equipment state parameters updated nightly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EquipmentParameterKind {
    /// Walk-in condenser coil fouling multiplier (`1.0` clean, `1.25` = `+25%` fouled).
    CondenserFoulingFactor = 0,
    /// Walk-in envelope thermal conductance `UA` [W/K].
    WalkInUaWPerK = 1,
    /// Walk-in doorway gasket infiltration discharge coefficient `C_d` (dimensionless).
    GasketInfiltrationCd = 2,
    /// Commercial gas burner firing-rate derating factor (`1.0` nominal).
    BurnerDeratingFactor = 3,
    /// Combi-oven chamber relative-humidity sensor/steam bias (RH fraction offset).
    CombiHumidityBias = 4,
    /// Electric appliance delivered input over nameplate (`1.0` nominal; supply voltage and
    /// open elements pull it down).
    ElectricInputFraction = 5,
    /// Multiplier on an appliance's modelled heat loss to the room (`1.0` as graded).
    ApplianceLossMultiplier = 6,
    /// Appliance thermostat offset: the temperature it holds minus the one it is set to [K]
    /// (`0.0` nominal).
    ThermostatOffsetK = 7,
    /// Heat a cold room's refrigeration removes over what its model says it can at the hour's
    /// condenser ambient (`1.0` nominal; an iced coil, a failed fan or a low charge pull it down).
    EvaporatorCapacityFraction = 8,
}

impl EquipmentParameterKind {
    /// All 9 tracked equipment parameters in canonical state-vector index order.
    pub const ALL: [Self; KITCHEN_PARAM_COUNT] = [
        Self::CondenserFoulingFactor,
        Self::WalkInUaWPerK,
        Self::GasketInfiltrationCd,
        Self::BurnerDeratingFactor,
        Self::CombiHumidityBias,
        Self::ElectricInputFraction,
        Self::ApplianceLossMultiplier,
        Self::ThermostatOffsetK,
        Self::EvaporatorCapacityFraction,
    ];

    /// State-vector index in `0..9`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Stable machine-readable parameter name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CondenserFoulingFactor => "condenser_fouling_factor",
            Self::WalkInUaWPerK => "walkin_ua_w_per_k",
            Self::GasketInfiltrationCd => "gasket_infiltration_cd",
            Self::BurnerDeratingFactor => "burner_derating_factor",
            Self::CombiHumidityBias => "combi_humidity_bias",
            Self::ElectricInputFraction => "electric_input_fraction",
            Self::ApplianceLossMultiplier => "appliance_loss_multiplier",
            Self::ThermostatOffsetK => "thermostat_offset_k",
            Self::EvaporatorCapacityFraction => "evaporator_capacity_fraction",
        }
    }
}

/// Strictly positive process-noise floor `Q > 0` per hour for all 9 equipment parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProcessNoiseFloor {
    /// Per-parameter diagonal process-noise variance rate `Q_k > 0` [unit² / hour].
    pub q_per_hour: [f64; KITCHEN_PARAM_COUNT],
}

impl ProcessNoiseFloor {
    /// Default physically grounded commercial-kitchen process-noise floor (`Q > 0`).
    #[must_use]
    pub const fn kitchen_default() -> Self {
        Self {
            q_per_hour: [
                2.0e-5, // condenser_fouling_factor (tracks +25% ramp without collapsing gain)
                1.0e-2, // walkin_ua_w_per_k [W^2 / (K^2 hr)]
                1.0e-5, // gasket_infiltration_cd
                1.0e-5, // burner_derating_factor
                5.0e-6, // combi_humidity_bias
                1.0e-5, // electric_input_fraction (as the burner derating)
                1.0e-5, // appliance_loss_multiplier
                1.0e-3, // thermostat_offset_k [K^2 / hr]
                1.0e-5, // evaporator_capacity_fraction (as the other fractions)
            ],
        }
    }

    /// The standard deviation of `parameter` `hours` after it was `std`, with no reading in between: the variance
    /// grows by `Q_k` per hour, as it does between two readings.
    #[must_use]
    pub fn std_after(&self, parameter: EquipmentParameterKind, std: f64, hours: f64) -> f64 {
        det_sqrt(self.q_per_hour[parameter.index()].mul_add(hours.max(0.0), std * std))
    }

    /// Validate that every parameter carries a strictly positive finite floor `Q_k > 0`.
    ///
    /// # Errors
    /// Returns [`AssimilationError::NonPositiveProcessNoiseFloor`] if any `Q_k <= 0` or non-finite.
    pub fn validate(&self) -> Result<(), AssimilationError> {
        for param in EquipmentParameterKind::ALL {
            let q = self.q_per_hour[param.index()];
            if !q.is_finite() || q <= 0.0 {
                return Err(AssimilationError::NonPositiveProcessNoiseFloor {
                    parameter: param,
                    q_per_hour: q,
                });
            }
        }
        Ok(())
    }
}

/// One time-stamped commercial-kitchen observation submitted to nightly assimilation.
#[derive(Clone, Debug, PartialEq)]
pub struct KitchenObservationRecord {
    /// Unique observation record identifier.
    pub observation_id: String,
    /// UTC Unix timestamp [s]. Must satisfy `timestamp_epoch_s <= calibration_end_epoch_s`.
    pub timestamp_epoch_s: u64,
    /// Provenance trust tier — ONLY [`TrustTier::Authoritative`] is admitted.
    pub trust_tier: TrustTier,
    /// Primary physical sensor or crew-measurement instrument kind.
    pub sensor_kind: PhysicalSensorKind,
    /// Equipment parameter observed by this reading.
    pub parameter_target: EquipmentParameterKind,
    /// Physical measured value.
    pub measured_value: f64,
    /// Baseline factory/prior predicted reading at `baseline_parameter_mean`.
    pub predicted_baseline_value: f64,
    /// Linearized sensitivity `d(reading) / d(parameter)` (must be finite and non-zero).
    pub sensitivity_dh_dtheta: f64,
    /// Physical measurement noise standard deviation `sigma > 0`.
    pub measurement_noise_std: f64,
    /// Optional homogeneous dish family identifier for hierarchical conformal pooling
    /// (e.g., `"braised_proteins"`, `"fried_breaded"`, `"roasted_starch"`, `"chilled_salads"`).
    pub dish_family: Option<String>,
    /// Optional specific dish identifier within `dish_family`.
    pub dish_id: Option<String>,
    /// Optional physical dish residual `measured - predicted` for conformal pooling.
    pub dish_residual: Option<f64>,
}

/// Configuration for [`run_nightly_kitchen_assimilation`].
#[derive(Clone, Debug, PartialEq)]
pub struct KitchenAssimilationConfig {
    /// Site identifier (Law V-L16 OEM-clean).
    pub site_id: String,
    /// Equipment archetype identifier (Law V-L16 OEM-clean).
    pub archetype_id: String,
    /// ISO-8601 UTC start/label of calibration window (`YYYY-MM-DDTHH:MM:SSZ`).
    pub calibration_window_utc: String,
    /// ISO-8601 UTC expiry timestamp (`YYYY-MM-DDTHH:MM:SSZ`, strictly after window). `None` when the operator
    /// stated none: only they know when the kitchen changes, so none is assumed.
    pub calibration_expiry_utc: Option<String>,
    /// The time the result is wanted for (same form). After the stated expiry the result is demoted to `M2`.
    /// `None` does not judge the expiry.
    pub as_of_utc: Option<String>,
    /// Hard blind-holdout cutoff timestamp [Unix seconds]; records with `t > calibration_end_epoch_s`
    /// are hard-refused so held-out validation data never leaks into calibration.
    pub calibration_end_epoch_s: u64,
    /// Factory/prior reference parameter vector `[fouling, UA, C_d, burner_derate, combi_rh_bias]`.
    pub baseline_mean: [f64; KITCHEN_PARAM_COUNT],
    /// Prior parameter variances (strictly positive).
    pub prior_variance: [f64; KITCHEN_PARAM_COUNT],
    /// Mandatory strictly positive process-noise floor `Q > 0`.
    pub process_noise_floor: ProcessNoiseFloor,
    /// Huber robustification threshold in innovation sigma units (default `2.5`).
    pub huber_delta_sigma: f64,
    /// Target conformal miscoverage rate `alpha in (0, 0.5)` (default `0.10` for 90% bands).
    pub alpha: f64,
    /// Rolling adaptive conformal pooling window length [s] (default 28 days).
    pub conformal_window_s: u64,
    /// Rolling empirical coverage audit window length [s] (default 14 days).
    pub drift_coverage_window_s: u64,
    /// Minimum rolling innovation shift in sigma triggering `M3 -> M2` demotion (default `2.5`).
    pub innovation_sigma_threshold: f64,
    /// Rolling innovation averaging window count (default `6`).
    pub innovation_rolling_window: usize,
    /// Coverage drop margin below `(1 - alpha)` triggering `M3 -> M2` demotion (default `0.05`).
    pub coverage_drop_margin: f64,
    /// Relative parameter shift from [`Self::surrogate_mean`] requiring surrogate pack recompilation (default
    /// `0.05`).
    pub surrogate_recompile_shift_threshold: f64,
    /// The value of each parameter the surrogate in use was compiled with; `None` for one it does not take, which
    /// can never make it stale. Defaults to the baseline.
    pub surrogate_mean: [Option<f64>; KITCHEN_PARAM_COUNT],
}

impl KitchenAssimilationConfig {
    /// Construct a standard commercial-kitchen nightly assimilation configuration.
    #[must_use]
    pub fn standard_kitchen(
        site_id: impl Into<String>,
        archetype_id: impl Into<String>,
        calibration_window_utc: impl Into<String>,
        calibration_expiry_utc: impl Into<String>,
        calibration_end_epoch_s: u64,
    ) -> Self {
        let baseline_mean = [1.0, 28.0, 0.663, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        Self {
            site_id: site_id.into(),
            archetype_id: archetype_id.into(),
            calibration_window_utc: calibration_window_utc.into(),
            calibration_expiry_utc: Some(calibration_expiry_utc.into()),
            as_of_utc: None,
            calibration_end_epoch_s,
            baseline_mean,
            prior_variance: [
                1.0e-4, 4.0, 1.0e-3, 1.0e-3, 4.0e-4, 1.0e-3, 1.0e-2, 4.0, 1.0e-2,
            ],
            process_noise_floor: ProcessNoiseFloor::kitchen_default(),
            huber_delta_sigma: 2.5,
            alpha: 0.10,
            conformal_window_s: CONFORMAL_POOL_WINDOW_S,
            drift_coverage_window_s: DRIFT_COVERAGE_WINDOW_S,
            innovation_sigma_threshold: DEFAULT_INNOVATION_SIGMA_THRESHOLD,
            innovation_rolling_window: DEFAULT_INNOVATION_ROLLING_WINDOW,
            coverage_drop_margin: DEFAULT_COVERAGE_DROP_MARGIN,
            surrogate_recompile_shift_threshold: 0.05,
            surrogate_mean: baseline_mean.map(Some),
        }
    }

    /// Validate all configuration invariants before admitting any observation.
    fn validate(&self) -> Result<(), AssimilationError> {
        if self.site_id.trim().is_empty() {
            return Err(AssimilationError::InvalidInput("site_id must be non-empty"));
        }
        if self.archetype_id.trim().is_empty() {
            return Err(AssimilationError::InvalidInput(
                "archetype_id must be non-empty",
            ));
        }
        assert_oem_clean("site_id", &self.site_id)?;
        assert_oem_clean("archetype_id", &self.archetype_id)?;
        validate_utc_timestamp("calibration_window_utc", &self.calibration_window_utc)?;
        if let Some(expiry) = &self.calibration_expiry_utc {
            validate_utc_timestamp("calibration_expiry_utc", expiry)?;
            if *expiry <= self.calibration_window_utc {
                return Err(AssimilationError::InvalidTimestamp(
                    "calibration_expiry_utc must be strictly later than calibration_window_utc",
                ));
            }
        }
        if let Some(as_of) = &self.as_of_utc {
            validate_utc_timestamp("as_of_utc", as_of)?;
        }
        for i in 0..KITCHEN_PARAM_COUNT {
            if !self.baseline_mean[i].is_finite() {
                return Err(AssimilationError::InvalidInput(
                    "baseline_mean entries must be finite",
                ));
            }
            if !self.prior_variance[i].is_finite() || self.prior_variance[i] <= 0.0 {
                return Err(AssimilationError::InvalidInput(
                    "prior_variance entries must be finite and positive",
                ));
            }
            if self.surrogate_mean[i].is_some_and(|v| !v.is_finite()) {
                return Err(AssimilationError::InvalidInput(
                    "surrogate_mean entries must be finite",
                ));
            }
        }
        self.process_noise_floor.validate()?;
        if !self.huber_delta_sigma.is_finite() || self.huber_delta_sigma <= 0.0 {
            return Err(AssimilationError::InvalidInput(
                "huber_delta_sigma must be finite and positive",
            ));
        }
        if !self.alpha.is_finite() || !(1.0e-4..0.5).contains(&self.alpha) {
            return Err(AssimilationError::InvalidInput(
                "alpha must lie in [1e-4, 0.5)",
            ));
        }
        if self.conformal_window_s == 0 || self.drift_coverage_window_s == 0 {
            return Err(AssimilationError::InvalidInput(
                "conformal and drift windows must be positive",
            ));
        }
        if !self.innovation_sigma_threshold.is_finite() || self.innovation_sigma_threshold <= 0.0 {
            return Err(AssimilationError::InvalidInput(
                "innovation_sigma_threshold must be finite and positive",
            ));
        }
        if self.innovation_rolling_window == 0 {
            return Err(AssimilationError::InvalidInput(
                "innovation_rolling_window must be at least 1",
            ));
        }
        if !self.coverage_drop_margin.is_finite()
            || !(0.0..0.5).contains(&self.coverage_drop_margin)
        {
            return Err(AssimilationError::InvalidInput(
                "coverage_drop_margin must lie in [0, 0.5)",
            ));
        }
        if !self.surrogate_recompile_shift_threshold.is_finite()
            || self.surrogate_recompile_shift_threshold <= 0.0
        {
            return Err(AssimilationError::InvalidInput(
                "surrogate_recompile_shift_threshold must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// How far a measured parameter lies from the value a surrogate was compiled with, relative to that value (to 1
/// for a value below 1, so that an offset of 0 has a scale).
#[must_use]
pub fn surrogate_shift(measured: f64, compiled: f64) -> f64 {
    (measured - compiled).abs() / compiled.abs().max(1.0)
}

/// Site calibration maturity state (`M3` active vs `M2` demoted on drift/fouling).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationMaturity {
    /// Site calibration healthy and inside drift/coverage bounds.
    M3SiteCalibrated,
    /// Automatically demoted due to drift, fouling, or rolling coverage collapse.
    M2DemotedNeedsMaintenance,
}

impl CalibrationMaturity {
    /// Stable wire code (`"M3"` or `"M2"`).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::M3SiteCalibrated => "M3",
            Self::M2DemotedNeedsMaintenance => "M2",
        }
    }
}

/// Structured maintenance / drift alert category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriftAlertKind {
    /// 14-day rolling empirical dish-family coverage dropped below `(1 - alpha - margin)`.
    RollingCoverageCollapse,
    /// Equipment innovation residuals shifted beyond the sigma threshold.
    InnovationResidualShift,
    /// Walk-in condenser fouling drift detected from physical compressor/temp telemetry.
    CondenserFoulingDrift,
    /// Parameter posterior shifted sufficiently to require surrogate pack recompilation.
    ParameterShiftSurrogateRecompileRequired,
    /// The result is wanted for a time after the stated expiry of its calibration.
    CalibrationExpired,
}

impl DriftAlertKind {
    /// Stable snake_case wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RollingCoverageCollapse => "rolling_coverage_collapse",
            Self::InnovationResidualShift => "innovation_residual_shift",
            Self::CondenserFoulingDrift => "condenser_fouling_drift",
            Self::ParameterShiftSurrogateRecompileRequired => {
                "parameter_shift_surrogate_recompile_required"
            }
            Self::CalibrationExpired => "calibration_expired",
        }
    }
}

/// One structured drift or maintenance alert emitted by nightly assimilation.
#[derive(Clone, Debug, PartialEq)]
pub struct DriftAlert {
    /// Alert classification.
    pub kind: DriftAlertKind,
    /// Associated equipment parameter or dish family.
    pub subject: String,
    /// Measured metric magnitude (sigma shift, coverage fraction, or relative shift).
    pub measured_metric: f64,
    /// Trigger threshold violated.
    pub threshold: f64,
    /// Elapsed hours from first observation timestamp when this alert first tripped.
    pub detected_at_elapsed_hours: f64,
    /// Human-readable maintenance action guidance (OEM-free).
    pub message: String,
}

/// Per-dish-family hierarchical studentized conformal band over the 28-day rolling window.
#[derive(Clone, Debug, PartialEq)]
pub struct FamilyConformalBand {
    /// Homogeneous dish family name.
    pub dish_family: String,
    /// Number of pooled authoritative residuals in the 28-day rolling window.
    pub pooled_sample_count: usize,
    /// Distinct dish IDs contributing to this family pool.
    pub distinct_dish_count: usize,
    /// Robust pooled studentization scale `sigma_hat_family > 0`.
    pub studentized_scale: f64,
    /// Finite-sample studentized conformal quantile `q_{1-alpha}`, or `+inf` if insufficient samples.
    pub studentized_quantile: f64,
    /// Conformal prediction half-width `q_{1-alpha} * sigma_hat_family`, or `+inf` if unbounded.
    pub half_width: f64,
    /// True iff `ceil((1 - alpha) * (N + 1)) <= N` and `half_width.is_finite()`.
    pub finite: bool,
    /// 14-day rolling empirical coverage fraction on this family (`None` if no 14-day samples).
    pub rolling_14d_coverage: Option<f64>,
    /// Number of samples in the 14-day rolling coverage window.
    pub rolling_14d_count: usize,
}

/// Per-parameter summary of posterior estimate, Kalman gain health, and innovation drift.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParameterPosteriorSummary {
    /// Equipment parameter identity.
    pub parameter: EquipmentParameterKind,
    /// Factory/prior baseline value.
    pub baseline_mean: f64,
    /// Updated posterior mean.
    pub posterior_mean: f64,
    /// Updated posterior standard deviation `sqrt(P_kk)`.
    pub posterior_std: f64,
    /// Minimum Kalman gain observed across updates (proves `Q > 0` prevents gain collapse).
    pub min_kalman_gain: f64,
    /// Final Kalman gain at end of window.
    pub final_kalman_gain: f64,
    /// Count of authoritative observations targeting this parameter.
    pub observation_count: usize,
    /// Peak absolute rolling mean standardized innovation observed.
    pub max_abs_rolling_z: f64,
    /// Elapsed hours when innovation first crossed threshold (`None` if never tripped).
    pub first_alert_elapsed_hours: Option<f64>,
}

/// Complete deterministic result of [`run_nightly_kitchen_assimilation`].
#[derive(Clone, Debug, PartialEq)]
pub struct KitchenAssimilationResult {
    /// Site identifier.
    pub site_id: String,
    /// Equipment archetype identifier.
    pub archetype_id: String,
    /// Updated Gaussian belief over every equipment parameter.
    pub posterior_belief: Belief,
    /// Honest evidence color — ALWAYS [`Color::Estimated`] (never promoted).
    pub color: Color,
    /// Resulting calibration maturity (`M3` healthy or `M2` demoted).
    pub maturity: CalibrationMaturity,
    /// Calibration window UTC stamp.
    pub calibration_window_utc: String,
    /// Calibration expiry UTC stamp, when one was stated.
    pub calibration_expiry_utc: Option<String>,
    /// Number of authoritative observations ingested.
    pub ingested_observations: usize,
    /// Per-parameter posterior and Kalman-gain diagnostics.
    pub parameters: [ParameterPosteriorSummary; KITCHEN_PARAM_COUNT],
    /// Per-dish-family hierarchical studentized conformal bands (sorted by family name).
    pub family_bands: Vec<FamilyConformalBand>,
    /// Structured maintenance & drift alerts emitted.
    pub alerts: Vec<DriftAlert>,
    /// True when any parameter posterior shifted beyond threshold, requesting
    /// `fldt.physics.surrogate_pack.v1` recompilation.
    pub recompile_surrogate_pack_required: bool,
    /// Content-addressed BLAKE3 hex digest of the assimilated posterior state.
    pub posterior_digest_hex: String,
}

/// Structured refusal reasons for nightly kitchen assimilation.
#[derive(Clone, Debug, PartialEq)]
pub enum AssimilationError {
    /// Hard quarantine refusal: a `Derived` or `Simulated` observation attempted entry.
    DerivedInputForbidden {
        /// Identifier of the offending record.
        observation_id: String,
        /// Forbidden provenance trust tier detected.
        tier: TrustTier,
    },
    /// Blind holdout boundary violation: observation timestamp exceeds `calibration_end_epoch_s`.
    HoldoutBoundaryViolated {
        /// Identifier of the offending record.
        observation_id: String,
        /// Observation timestamp [Unix s].
        timestamp_epoch_s: u64,
        /// Calibration end cutoff [Unix s].
        calibration_end_epoch_s: u64,
    },
    /// Mandatory process-noise floor violated (`Q_k <= 0` or non-finite).
    NonPositiveProcessNoiseFloor {
        /// Offending parameter.
        parameter: EquipmentParameterKind,
        /// Supplied invalid `Q_k`.
        q_per_hour: f64,
    },
    /// Malformed or inverted ISO-8601 UTC timestamp.
    InvalidTimestamp(&'static str),
    /// Invalid numeric or structural input.
    InvalidInput(&'static str),
    /// Law V-L16 violation: forbidden OEM brand token detected.
    OemBrandTokenDetected {
        /// Field containing the forbidden brand token.
        field: &'static str,
        /// Matched lowercase brand token.
        token: String,
    },
    /// Cooperative cancellation via [`Cx`].
    Cancelled,
    /// Refusal propagated from [`crate::assimilate`].
    Core(AssimError),
}

impl fmt::Display for AssimilationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DerivedInputForbidden {
                observation_id,
                tier,
            } => write!(
                f,
                "derived/simulated input forbidden at authoritative quarantine: observation `{observation_id}` has trust_tier={}",
                tier.as_str()
            ),
            Self::HoldoutBoundaryViolated {
                observation_id,
                timestamp_epoch_s,
                calibration_end_epoch_s,
            } => write!(
                f,
                "blind holdout boundary violated: observation `{observation_id}` at {timestamp_epoch_s}s exceeds calibration_end_epoch_s={calibration_end_epoch_s}s"
            ),
            Self::NonPositiveProcessNoiseFloor {
                parameter,
                q_per_hour,
            } => write!(
                f,
                "process-noise floor Q must be strictly positive for {}: got {q_per_hour}",
                parameter.as_str()
            ),
            Self::InvalidTimestamp(msg) => write!(f, "invalid UTC timestamp: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid kitchen assimilation input: {msg}"),
            Self::OemBrandTokenDetected { field, token } => write!(
                f,
                "Law V-L16 OEM brand token `{token}` forbidden in field `{field}`"
            ),
            Self::Cancelled => write!(f, "kitchen assimilation cancelled"),
            Self::Core(err) => write!(f, "core fs-assimilate error: {err}"),
        }
    }
}

impl std::error::Error for AssimilationError {}

impl From<AssimError> for AssimilationError {
    fn from(value: AssimError) -> Self {
        match value {
            AssimError::Cancelled { .. } => Self::Cancelled,
            other => Self::Core(other),
        }
    }
}

/// Deterministic IEEE-754 square root via Newton-Raphson (zero platform `libm` dependency).
#[must_use]
pub fn det_sqrt(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return if x == 0.0 { 0.0 } else { f64::NAN };
    }
    let mut g = f64::from_bits((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1));
    for _ in 0..7 {
        g = 0.5 * (g + x / g);
    }
    g
}

/// Verify a string contains zero whole-token OEM brand names (Law V-L16).
///
/// # Errors
/// Returns [`AssimilationError::OemBrandTokenDetected`] if any forbidden token matches.
pub fn assert_oem_clean(field: &'static str, text: &str) -> Result<(), AssimilationError> {
    for raw_token in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw_token.is_empty() {
            continue;
        }
        let lower = raw_token.to_ascii_lowercase();
        if FORBIDDEN_OEM_TOKENS.iter().any(|&oem| oem == lower) {
            return Err(AssimilationError::OemBrandTokenDetected {
                field,
                token: lower,
            });
        }
    }
    Ok(())
}

/// Validate strict `YYYY-MM-DDTHH:MM:SSZ` UTC timestamp syntax.
///
/// # Errors
/// Returns [`AssimilationError::InvalidTimestamp`] on malformed strings.
pub fn validate_utc_timestamp(field: &'static str, ts: &str) -> Result<(), AssimilationError> {
    let b = ts.as_bytes();
    if b.len() != 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
        || b[19] != b'Z'
    {
        return Err(AssimilationError::InvalidTimestamp(field));
    }
    for &idx in &[0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18] {
        if !b[idx].is_ascii_digit() {
            return Err(AssimilationError::InvalidTimestamp(field));
        }
    }
    let month: u32 = ts[5..7]
        .parse()
        .map_err(|_| AssimilationError::InvalidTimestamp(field))?;
    let day: u32 = ts[8..10]
        .parse()
        .map_err(|_| AssimilationError::InvalidTimestamp(field))?;
    let hour: u32 = ts[11..13]
        .parse()
        .map_err(|_| AssimilationError::InvalidTimestamp(field))?;
    let minute: u32 = ts[14..16]
        .parse()
        .map_err(|_| AssimilationError::InvalidTimestamp(field))?;
    let second: u32 = ts[17..19]
        .parse()
        .map_err(|_| AssimilationError::InvalidTimestamp(field))?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return Err(AssimilationError::InvalidTimestamp(field));
    }
    Ok(())
}

/// Compute exact finite-sample split-conformal quantile index `ceil((1 - alpha) * (n + 1))`
/// without floating-point rounding drift.
#[must_use]
fn conformal_rank_index(n: usize, alpha: f64) -> Option<usize> {
    if n == 0 {
        return None;
    }
    let target = (1.0 - alpha) * ((n + 1) as f64);
    let ceil_val = target.ceil();
    if !ceil_val.is_finite() || ceil_val < 1.0 {
        return None;
    }
    let k = ceil_val as usize;
    if k > n { None } else { Some(k) }
}

/// Compute robust scale `sigma_hat_family = max(1.4826 * MAD(|r|), 0.5 * RMS(r), 1e-6)`.
#[must_use]
fn robust_family_scale(residuals: &[f64]) -> f64 {
    if residuals.is_empty() {
        return 1.0;
    }
    let mut abs_sorted: Vec<f64> = residuals.iter().map(|r| r.abs()).collect();
    abs_sorted.sort_by(f64::total_cmp);
    let n = abs_sorted.len();
    let median_abs = if n % 2 == 1 {
        abs_sorted[n / 2]
    } else {
        0.5 * (abs_sorted[n / 2 - 1] + abs_sorted[n / 2])
    };
    let mean_sq = residuals.iter().map(|r| r * r).sum::<f64>() / (n as f64);
    let rms = det_sqrt(mean_sq);
    (1.4826 * median_abs).max(0.5 * rms).max(1.0e-6)
}

/// Compute a hierarchical studentized conformal band for a slice of physical
/// residuals pooled across a homogeneous dish family (`P3-C05`).
///
/// Returns `finite = false` and `half_width = f64::INFINITY` whenever
/// `ceil((1 - alpha) * (N + 1)) > N` (honest cold-start refusal when under-sampled).
#[must_use]
pub fn compute_studentized_family_band(
    dish_family: impl Into<String>,
    pooled_residuals: &[f64],
    distinct_dish_count: usize,
    recent_14d_residuals: &[f64],
    alpha: f64,
) -> FamilyConformalBand {
    let family_name = dish_family.into();
    let n = pooled_residuals.len();
    let sigma = robust_family_scale(pooled_residuals);
    let Some(k) = conformal_rank_index(n, alpha) else {
        return FamilyConformalBand {
            dish_family: family_name,
            pooled_sample_count: n,
            distinct_dish_count,
            studentized_scale: sigma,
            studentized_quantile: f64::INFINITY,
            half_width: f64::INFINITY,
            finite: false,
            rolling_14d_coverage: None,
            rolling_14d_count: recent_14d_residuals.len(),
        };
    };

    let mut scores: Vec<f64> = pooled_residuals.iter().map(|r| r.abs() / sigma).collect();
    scores.sort_by(f64::total_cmp);
    let q_studentized = scores[k - 1];
    let half_width = q_studentized * sigma;

    let (rolling_14d_coverage, rolling_14d_count) = if recent_14d_residuals.is_empty() {
        (None, 0)
    } else {
        let covered = recent_14d_residuals
            .iter()
            .filter(|&&r| r.abs() <= half_width)
            .count();
        (
            Some((covered as f64) / (recent_14d_residuals.len() as f64)),
            recent_14d_residuals.len(),
        )
    };

    FamilyConformalBand {
        dish_family: family_name,
        pooled_sample_count: n,
        distinct_dish_count,
        studentized_scale: sigma,
        studentized_quantile: q_studentized,
        half_width,
        finite: half_width.is_finite(),
        rolling_14d_coverage,
        rolling_14d_count,
    }
}

/// Run the closed-loop nightly commercial-kitchen assimilation pipeline.
///
/// Enforces:
/// 1. Hard quarantine refusing any non-[`TrustTier::Authoritative`] record;
/// 2. Hard blind-holdout cutoff refusing any record with `timestamp_epoch_s > calibration_end_epoch_s`;
/// 3. Strictly positive process-noise floor `Q > 0` before every Huber-robust
///    Joseph Kalman update through [`crate::assimilate`];
/// 4. 28-day rolling hierarchical studentized dish-family conformal pooling;
/// 5. 14-day rolling coverage & `> 2.5 sigma` innovation drift detection with automatic
///    `M3 -> M2` demotion and surrogate pack recompile trigger;
/// 6. Strictly [`Color::Estimated`] non-promoted output with BLAKE3 digest.
///
/// # Errors
/// Returns [`AssimilationError`] on quarantine violation, holdout leakage,
/// non-positive `Q`, OEM brand token detection, malformed input, cancellation,
/// or core Kalman failure.
#[allow(clippy::too_many_lines)]
pub fn run_nightly_kitchen_assimilation(
    config: &KitchenAssimilationConfig,
    observations: &[KitchenObservationRecord],
    cx: &Cx<'_>,
) -> Result<KitchenAssimilationResult, AssimilationError> {
    cx.checkpoint().map_err(|_| AssimilationError::Cancelled)?;
    config.validate()?;
    if observations.is_empty() {
        return Err(AssimilationError::InvalidInput(
            "at least one authoritative observation is required",
        ));
    }

    // 1. Hard quarantine + holdout boundary + Law V-L16 validation on EVERY row before any update.
    for obs in observations {
        cx.checkpoint().map_err(|_| AssimilationError::Cancelled)?;
        if obs.observation_id.trim().is_empty() {
            return Err(AssimilationError::InvalidInput(
                "observation_id must be non-empty",
            ));
        }
        assert_oem_clean("observation_id", &obs.observation_id)?;
        if obs.trust_tier != TrustTier::Authoritative {
            return Err(AssimilationError::DerivedInputForbidden {
                observation_id: obs.observation_id.clone(),
                tier: obs.trust_tier,
            });
        }
        if obs.timestamp_epoch_s > config.calibration_end_epoch_s {
            return Err(AssimilationError::HoldoutBoundaryViolated {
                observation_id: obs.observation_id.clone(),
                timestamp_epoch_s: obs.timestamp_epoch_s,
                calibration_end_epoch_s: config.calibration_end_epoch_s,
            });
        }
        if !obs.measured_value.is_finite() || !obs.predicted_baseline_value.is_finite() {
            return Err(AssimilationError::InvalidInput(
                "measured_value and predicted_baseline_value must be finite",
            ));
        }
        if !obs.sensitivity_dh_dtheta.is_finite() || obs.sensitivity_dh_dtheta == 0.0 {
            return Err(AssimilationError::InvalidInput(
                "sensitivity_dh_dtheta must be finite and non-zero",
            ));
        }
        if !obs.measurement_noise_std.is_finite() || obs.measurement_noise_std <= 0.0 {
            return Err(AssimilationError::InvalidInput(
                "measurement_noise_std must be finite and positive",
            ));
        }
        if let Some(ref fam) = obs.dish_family {
            assert_oem_clean("dish_family", fam)?;
        }
        if let Some(ref dish) = obs.dish_id {
            assert_oem_clean("dish_id", dish)?;
        }
        if let Some(res) = obs.dish_residual
            && !res.is_finite()
        {
            return Err(AssimilationError::InvalidInput(
                "dish_residual must be finite when supplied",
            ));
        }
    }

    // 2. Deterministic chronological sort (ties broken by observation_id).
    let mut order: Vec<usize> = (0..observations.len()).collect();
    order.sort_by(|&a, &b| {
        observations[a]
            .timestamp_epoch_s
            .cmp(&observations[b].timestamp_epoch_s)
            .then_with(|| {
                observations[a]
                    .observation_id
                    .cmp(&observations[b].observation_id)
            })
    });

    let t_start = observations[order[0]].timestamp_epoch_s;
    let mut belief = Belief::diagonal(config.baseline_mean.to_vec(), &config.prior_variance, cx)?;

    let mut last_param_ts: [Option<u64>; KITCHEN_PARAM_COUNT] = [None; KITCHEN_PARAM_COUNT];
    let mut min_gain = [1.0_f64; KITCHEN_PARAM_COUNT];
    let mut final_gain = [0.0_f64; KITCHEN_PARAM_COUNT];
    let mut obs_counts = [0_usize; KITCHEN_PARAM_COUNT];
    let mut max_abs_rolling_z = [0.0_f64; KITCHEN_PARAM_COUNT];
    let mut first_alert_hr: [Option<f64>; KITCHEN_PARAM_COUNT] = [None; KITCHEN_PARAM_COUNT];
    let mut rolling_z_innov: [Vec<f64>; KITCHEN_PARAM_COUNT] =
        core::array::from_fn(|_| Vec::with_capacity(config.innovation_rolling_window + 1));
    let mut rolling_z_base: [Vec<f64>; KITCHEN_PARAM_COUNT] =
        core::array::from_fn(|_| Vec::with_capacity(config.innovation_rolling_window + 1));

    // 3. Sequential Huber-robust Kalman updates with mandatory Q > 0 process-noise floor.
    for &idx in &order {
        cx.checkpoint().map_err(|_| AssimilationError::Cancelled)?;
        let obs = &observations[idx];
        let k = obs.parameter_target.index();
        let h = obs.sensitivity_dh_dtheta;
        let sigma_meas = obs.measurement_noise_std;
        let r_base = sigma_meas * sigma_meas;

        let dt_hours = match last_param_ts[k] {
            Some(prev) => ((obs.timestamp_epoch_s.saturating_sub(prev)) as f64 / 3_600.0).max(0.25),
            None => 1.0,
        };
        last_param_ts[k] = Some(obs.timestamp_epoch_s);

        // Time-update: inject strictly positive process-noise floor Q_k * dt_hours.
        let q_inject = config.process_noise_floor.q_per_hour[k] * dt_hours;
        let mut pred_cov = belief.covariance().to_vec();
        pred_cov[k][k] += q_inject;
        let pred_belief = Belief::new(belief.mean().to_vec(), pred_cov, cx)?;

        // Linearized observation y_eff = H * theta_k + eps.
        let theta_curr = pred_belief.component_mean(k)?;
        let p_pred_kk = pred_belief.variance(k)?;
        let y_pred_curr = obs.predicted_baseline_value + h * (theta_curr - config.baseline_mean[k]);
        let innov = obs.measured_value - y_pred_curr;
        let s_innov = h * h * p_pred_kk + r_base;
        let z_innov = innov / det_sqrt(s_innov);
        let z_base = (obs.measured_value - obs.predicted_baseline_value) / sigma_meas;

        // Huber IRLS effective measurement variance inflation for isolated sensor spikes.
        let abs_z = z_innov.abs();
        let r_eff = if abs_z > config.huber_delta_sigma {
            r_base * (abs_z / config.huber_delta_sigma)
        } else {
            r_base
        };
        let s_eff = h * h * p_pred_kk + r_eff;
        let scalar_gain = (p_pred_kk * h.abs()) / s_eff;

        if obs_counts[k] == 0 || scalar_gain < min_gain[k] {
            min_gain[k] = scalar_gain;
        }
        final_gain[k] = scalar_gain;
        obs_counts[k] += 1;

        let mut op = vec![0.0_f64; KITCHEN_PARAM_COUNT];
        op[k] = h;
        let y_eff = obs.measured_value - obs.predicted_baseline_value + h * config.baseline_mean[k];
        let core_obs = Observation::new(op, y_eff, r_eff, obs.sensor_kind.leaf_id())?;
        belief = assimilate(&pred_belief, &core_obs, cx)?;

        // Track rolling standardized innovation window for drift & fouling detection.
        rolling_z_innov[k].push(z_innov);
        rolling_z_base[k].push(z_base);
        if rolling_z_innov[k].len() > config.innovation_rolling_window {
            rolling_z_innov[k].remove(0);
            rolling_z_base[k].remove(0);
        }
        if rolling_z_innov[k].len() == config.innovation_rolling_window {
            let win_f = config.innovation_rolling_window as f64;
            let mean_zi = rolling_z_innov[k].iter().sum::<f64>() / win_f;
            let mean_zb = rolling_z_base[k].iter().sum::<f64>() / win_f;
            let peak_z = mean_zi.abs().max(mean_zb.abs());
            if peak_z > max_abs_rolling_z[k] {
                max_abs_rolling_z[k] = peak_z;
            }
            if first_alert_hr[k].is_none() && peak_z > config.innovation_sigma_threshold {
                let elapsed_hr = (obs.timestamp_epoch_s.saturating_sub(t_start)) as f64 / 3_600.0;
                first_alert_hr[k] = Some(elapsed_hr);
            }
        }
    }

    // 4. Hierarchical studentized dish-family conformal pooling over 28-day rolling window.
    let conformal_cutoff = config
        .calibration_end_epoch_s
        .saturating_sub(config.conformal_window_s);
    let drift_cov_cutoff = config
        .calibration_end_epoch_s
        .saturating_sub(config.drift_coverage_window_s);

    // BTreeMap/BTreeSet guarantee deterministic family iteration order (zero HashMap!).
    let mut family_pool: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut family_recent: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut family_dishes: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for &idx in &order {
        let obs = &observations[idx];
        if let (Some(fam), Some(res)) = (&obs.dish_family, obs.dish_residual) {
            if obs.timestamp_epoch_s >= conformal_cutoff {
                family_pool.entry(fam.clone()).or_default().push(res);
                if let Some(ref dish) = obs.dish_id {
                    family_dishes
                        .entry(fam.clone())
                        .or_default()
                        .insert(dish.clone());
                }
            }
            if obs.timestamp_epoch_s >= drift_cov_cutoff {
                family_recent.entry(fam.clone()).or_default().push(res);
            }
        }
    }

    let mut family_bands = Vec::with_capacity(family_pool.len());
    for (family_name, pooled_res) in &family_pool {
        let recent_res = family_recent
            .get(family_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let distinct_dishes = family_dishes.get(family_name).map_or(0, BTreeSet::len);
        family_bands.push(compute_studentized_family_band(
            family_name.clone(),
            pooled_res,
            distinct_dishes,
            recent_res,
            config.alpha,
        ));
    }

    // 5. Evaluate drift alerts, automatic M3 -> M2 demotion, and surrogate recompile trigger.
    let mut alerts = Vec::new();
    let mut demote_to_m2 = false;
    let mut recompile_surrogate_pack_required = false;
    let mut param_summaries = Vec::with_capacity(KITCHEN_PARAM_COUNT);

    for param in EquipmentParameterKind::ALL {
        let k = param.index();
        let post_mean = belief.component_mean(k)?;
        let post_std = det_sqrt(belief.variance(k)?.max(0.0));
        let base_mean = config.baseline_mean[k];

        if let Some(detected_hr) = first_alert_hr[k] {
            demote_to_m2 = true;
            let alert_kind = if param == EquipmentParameterKind::CondenserFoulingFactor {
                DriftAlertKind::CondenserFoulingDrift
            } else {
                DriftAlertKind::InnovationResidualShift
            };
            alerts.push(DriftAlert {
                kind: alert_kind,
                subject: param.as_str().to_string(),
                measured_metric: max_abs_rolling_z[k],
                threshold: config.innovation_sigma_threshold,
                detected_at_elapsed_hours: detected_hr,
                message: format!(
                    "{} rolling innovation shifted {:.2} sigma (> {:.2} sigma) at {:.1} h; demoted M3->M2 for physical maintenance check",
                    param.as_str(),
                    max_abs_rolling_z[k],
                    config.innovation_sigma_threshold,
                    detected_hr
                ),
            });
        }

        if obs_counts[k] > 0
            && let Some(compiled) = config.surrogate_mean[k]
            && let rel_shift = surrogate_shift(post_mean, compiled)
            && rel_shift > config.surrogate_recompile_shift_threshold
        {
            recompile_surrogate_pack_required = true;
            let elapsed_total_hr =
                (config.calibration_end_epoch_s.saturating_sub(t_start)) as f64 / 3_600.0;
            alerts.push(DriftAlert {
                kind: DriftAlertKind::ParameterShiftSurrogateRecompileRequired,
                subject: param.as_str().to_string(),
                measured_metric: rel_shift,
                threshold: config.surrogate_recompile_shift_threshold,
                detected_at_elapsed_hours: elapsed_total_hr,
                message: format!(
                    "{} is {post_mean:.4} by the readings, {:.1}% from the {compiled:.4} the surrogate was compiled with (> {:.1}%); compile it again",
                    param.as_str(),
                    100.0 * rel_shift,
                    100.0 * config.surrogate_recompile_shift_threshold
                ),
            });
        }

        param_summaries.push(ParameterPosteriorSummary {
            parameter: param,
            baseline_mean: base_mean,
            posterior_mean: post_mean,
            posterior_std: post_std,
            min_kalman_gain: if obs_counts[k] > 0 { min_gain[k] } else { 0.0 },
            final_kalman_gain: final_gain[k],
            observation_count: obs_counts[k],
            max_abs_rolling_z: max_abs_rolling_z[k],
            first_alert_elapsed_hours: first_alert_hr[k],
        });
    }

    let min_allowed_coverage = (1.0 - config.alpha - config.coverage_drop_margin).max(0.0);
    for band in &family_bands {
        if band.finite
            && band.rolling_14d_count >= 5
            && let Some(cov_14d) = band.rolling_14d_coverage
            && cov_14d < min_allowed_coverage
        {
            demote_to_m2 = true;
            let elapsed_total_hr =
                (config.calibration_end_epoch_s.saturating_sub(t_start)) as f64 / 3_600.0;
            alerts.push(DriftAlert {
                kind: DriftAlertKind::RollingCoverageCollapse,
                subject: band.dish_family.clone(),
                measured_metric: cov_14d,
                threshold: min_allowed_coverage,
                detected_at_elapsed_hours: elapsed_total_hr,
                message: format!(
                    "dish family `{}` 14-day empirical coverage {:.3} fell below {:.3}; demoted M3->M2",
                    band.dish_family, cov_14d, min_allowed_coverage
                ),
            });
        }
    }

    if let (Some(expiry), Some(as_of)) = (&config.calibration_expiry_utc, &config.as_of_utc)
        && as_of > expiry
    {
        demote_to_m2 = true;
        let elapsed_total_hr =
            (config.calibration_end_epoch_s.saturating_sub(t_start)) as f64 / 3_600.0;
        alerts.push(DriftAlert {
            kind: DriftAlertKind::CalibrationExpired,
            subject: config.site_id.clone(),
            measured_metric: 1.0,
            threshold: 0.0,
            detected_at_elapsed_hours: elapsed_total_hr,
            message: format!(
                "the calibration expired on {expiry} and the result is for {as_of}; demoted M3->M2 until the kitchen is measured again"
            ),
        });
    }

    let maturity = if demote_to_m2 {
        CalibrationMaturity::M2DemotedNeedsMaintenance
    } else {
        CalibrationMaturity::M3SiteCalibrated
    };

    // 6. Content-addressed BLAKE3 digest & non-promoted Color::Estimated tag.
    let mut payload = Vec::with_capacity(256);
    payload.extend_from_slice(config.site_id.as_bytes());
    payload.push(0);
    payload.extend_from_slice(config.archetype_id.as_bytes());
    payload.push(0);
    payload.extend_from_slice(config.calibration_window_utc.as_bytes());
    payload.push(0);
    // A stated expiry is never empty, so an empty field means that none was stated.
    payload.extend_from_slice(
        config
            .calibration_expiry_utc
            .as_deref()
            .unwrap_or_default()
            .as_bytes(),
    );
    payload.push(0);
    payload.extend_from_slice(&config.calibration_end_epoch_s.to_le_bytes());
    payload.extend_from_slice(maturity.code().as_bytes());
    for s in &param_summaries {
        payload.extend_from_slice(&s.posterior_mean.to_bits().to_le_bytes());
        payload.extend_from_slice(&s.posterior_std.to_bits().to_le_bytes());
    }
    let digest_hex = hash_domain(KITCHEN_POSTERIOR_HASH_DOMAIN, &payload).to_hex();
    let max_std = param_summaries
        .iter()
        .map(|s| s.posterior_std)
        .fold(0.0_f64, f64::max);
    let color = Color::Estimated {
        estimator: format!("frankensim-kitchen-assimilate:v1:{digest_hex}"),
        dispersion: max_std,
    };

    let parameters: [ParameterPosteriorSummary; KITCHEN_PARAM_COUNT] =
        std::array::from_fn(|k| param_summaries[k]);

    Ok(KitchenAssimilationResult {
        site_id: config.site_id.clone(),
        archetype_id: config.archetype_id.clone(),
        posterior_belief: belief,
        color,
        maturity,
        calibration_window_utc: config.calibration_window_utc.clone(),
        calibration_expiry_utc: config.calibration_expiry_utc.clone(),
        ingested_observations: observations.len(),
        parameters,
        family_bands,
        alerts,
        recompile_surrogate_pack_required,
        posterior_digest_hex: digest_hex,
    })
}
