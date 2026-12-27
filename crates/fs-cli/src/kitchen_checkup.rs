//! The stopwatch equipment checkup (beads `frankensim-hzfis.6.1`, the estimator, and
//! `frankensim-hzfis.6.2`, the command): a few probe-thermometer readings of a cold start, timed on
//! a phone, run backwards through the graded appliance model. They give the input the appliance
//! actually delivers, with an interval, the likely causes of a shortfall for a technician to
//! check, and what the shortfall costs.
//!
//! `frankensim [--json] kitchen-checkup <spec.json> <readings.json> <out_dir>`
//!
//! - **Spec** ([`CHECKUP_SPEC_SCHEMA`]): `appliance_id`, the site's `elevation_m`, and the
//!   appliance as a `kitchen-run` schedule model (`model`): a fryer (nameplate, element and supply
//!   voltage, oil, vat, thermostat), or a gas or induction hob with the pot of water it heats.
//!   Optional: `elements` (the fryer's heating-element count), `standard_load` (a fryer load:
//!   `food`, `mass_kg`, `t0_k`, `duration_s`, the oil-side coefficient computed by the fryer;
//!   food cards are found by walking up from the spec's directory) and `operation` (`tariff` in
//!   the `kitchen-run` format,
//!   `preheats_per_year`, and for a time-of-use tariff `day_type` and `preheat_at_s`).
//! - **Readings** ([`CHECKUP_READINGS_SCHEMA`]): the `test` (`cold-oil-preheat` for a fryer,
//!   `water-heat-up` for a hob; griddles and ovens wait for a graded model), `started_utc`, the
//!   temperature `unit` (`F` or `C`), the `room` temperature, the probe's and the clock's
//!   uncertainty (`probe_sigma` in the unit, `clock_sigma_s`), `switched_off_min` when the
//!   appliance was switched off during the readings, and the readings (`min`, `temp`).
//!
//! **The fit** ([`fit`]) is weighted least squares by Levenberg-Marquardt, with sensitivities by
//! finite differences of the engine itself: the fryer's oil vat, or the burner or coil under its
//! pot. It estimates only what the readings separate, and says why it held the rest:
//! - the delivered fraction of nameplate input and the start temperature, from the readings taken
//!   while the appliance heats at full input (two readings determine both, losses held);
//! - the loss multiplier, when readings follow a switch-off (the cool-down measures the loss);
//! - a fryer's thermostat offset, when readings follow the thermostat's first opening.
//!
//! When the loss or the offset is free, the search starts from the best point of a coarse grid
//! over them: the band a thermostat holds moves in small jumps with them, and a search from the
//! nominal point can stop on one of those ledges.
//!
//! A reading's own uncertainty is the probe's combined with the clock's times the rate of rise.
//! Once a fryer's thermostat cycles, a reading is compared with the band the model cycles in, and
//! the band's spread joins its uncertainty: the model switches on whole steps, so it predicts the
//! band, not the phase of the cycle a reading catches. The model's error, its miss on a published
//! test of such an appliance ([`GRADED`]), stays out of the fit and of the readings' interval. The
//! causes and the card count it ([`model_sd`]): a difference from the nameplate that the model
//! could have made itself is no sign of a fault. The fit refuses, with the reason, when every reading falls within the
//! first minute, when readings fall while the appliance heats at full input, or when the
//! delivered fraction's 95 % interval reaches zero.
//!
//! **The report** (`kitchen_checkup.json`, and its card in `report.html`): the delivered fraction
//! and power with their 95 % intervals, from the readings alone and with the model's error; the
//! causes, ranked by how well each explains the fitted
//! fraction (a resistive element's `(V/Vr)^2` computed from the spec's voltages, `k` of `n`
//! elements open, gas under-firing) and, when measured, the thermostat offset and excess loss,
//! all listed for a technician to check, never asserted; the consequences (extra preheat
//! minutes, extra recovery seconds per standard load, and the cost a year when a tariff is
//! given); and the reading plan: the whole minutes to read, for as many readings as were taken,
//! that give the tightest interval (D-optimal over the engine's sensitivities).
//! `observations.json` carries the readings as `assimilate` observations
//! ([`observation_records`]), so repeated checkups of one appliance go through the nightly robust
//! filter and its drift detection.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use fs_assimilate::kitchen::{
    EquipmentParameterKind, KitchenObservationRecord, PhysicalSensorKind, TrustTier,
};
use fs_assimilate::nonlinear::iterated::{
    CorrelatedMeasurements, IteratedOutcome, IteratedSettings, ModelEvaluation,
    assimilate_correlated_iterated,
};
use fs_assimilate::{AssimError, Belief};
use fs_blake3::hash_bytes;
use fs_scenario::kitchen::{
    JsonValue, barometric_pressure_pa, parse_canonical_json, write_canonical_json,
};
use fs_uq::experimental_design::{
    ExperimentDesignConfig, ExperimentDesignReport, ExperimentGroup, select_experiments,
};

use crate::kitchen_appliance::{
    DayAppliance, DayEvent, EnvelopePoint, FoodLoad, FryerRun, FryerSpec, GRADED, GasHob,
    HEAT_UP_STEP_S, HobBurner, InductionHob, LoadEnd, PanBase, PotLoad, PotSpec, THERM_J, basis_at,
    f_to_k, fryer_envelope_point, gas_hob_envelope_point, heat_up, induction_config,
    induction_envelope_point, k_to_f, lid_loss_w, pot_trace, side_loss_w, with_cx,
};
use crate::kitchen_food::FoodCard;
use crate::kitchen_ops::{
    DAY_S, Tariff, parse_appliance, parse_food, parse_tariff, refuse_fry_h, req, str_in,
};
use crate::kitchen_run::{
    KITCHEN_RUN_AUTHORITY, field, num, num_in, obj_of, object, only_fields, read_bounded_utf8,
    strings, text,
};
use crate::kitchen_uq::GradeResidual;
use crate::kitchen_whatif::{CSS, html_escape};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};

/// Schema of `spec.json`.
pub const CHECKUP_SPEC_SCHEMA: &str = "frankensim-kitchen-checkup-spec-v1";
/// Schema of `readings.json`.
pub const CHECKUP_READINGS_SCHEMA: &str = "frankensim-kitchen-checkup-readings-v1";
/// Schema of the report.
pub const KITCHEN_CHECKUP_SCHEMA: &str = "frankensim-kitchen-checkup-v1";
/// Schema of `observations.json`.
pub const CHECKUP_OBSERVATIONS_SCHEMA: &str = "frankensim-kitchen-checkup-observations-v1";
/// The report written into the output directory.
pub const KITCHEN_CHECKUP_FILE: &str = "kitchen_checkup.json";
/// The plain-language card written into the output directory.
pub const KITCHEN_CHECKUP_HTML: &str = "report.html";
/// The readings as `assimilate` observations, written into the output directory.
pub const KITCHEN_CHECKUP_OBSERVATIONS: &str = "observations.json";
const KITCHEN_CHECKUP_USAGE: &str =
    "frankensim [--json] kitchen-checkup <spec.json> <readings.json> <out_dir>";
/// Forward-model step [s]: the step the graded preheat and heat-up models ran at.
pub const STEP_S: f64 = HEAT_UP_STEP_S;
/// Longest stretch a checkup reads or simulates [s].
const MAX_S: f64 = 6.0 * 3_600.0;
/// Two-sided 95 % normal quantile.
pub const Z95: f64 = 1.959_963_984_540_054;
/// Readings that all fall within the first minute of switch-on cannot separate the input from the
/// start temperature: the elements and the pot are still warming.
const FIRST_MINUTE_S: f64 = 60.0;
/// Half-width of the window a reading taken while a fryer's thermostat cycles is compared over
/// [s]: two minutes either side spans several of a fryer thermostat's on-off cycles.
pub const CYCLE_WINDOW_S: f64 = 120.0;
const MAX_ITERATIONS: usize = 20;
const SEED: u64 = 1_361;

// ---------------------------------------------------------------------------------------------
// The appliance and its forward model
// ---------------------------------------------------------------------------------------------

/// The appliance a checkup reads.
#[derive(Debug, Clone, PartialEq)]
pub enum Appliance {
    /// An electric open fryer, read in the fry-zone oil.
    Fryer {
        /// The fryer as the vat model needs it; `rated_w` is the nameplate.
        spec: FryerSpec,
        /// Its heating-element count, when known.
        elements: Option<usize>,
    },
    /// A gas burner under a lidded pot of water, read in the water.
    GasHob {
        /// Nameplate input, higher heating value [W].
        input_hhv_w: f64,
        /// The pot.
        pot: PotSpec,
        /// Burner head and fuel.
        burner: HobBurner,
    },
    /// An induction hob under a lidded pot of water, read in the water.
    InductionHob {
        /// Rated input [W].
        input_w: f64,
        /// Supply voltage [V].
        supply_v: f64,
        /// The pot.
        pot: PotSpec,
        /// The pot's base over the coil.
        pan: PanBase,
    },
}

impl Appliance {
    /// The appliance of a `kitchen-run` model.
    ///
    /// # Errors
    /// Any other appliance: a checkup reads a fryer's oil or a pot's water, and has no reading
    /// plan for the rest.
    pub fn from_day(a: DayAppliance, elements: Option<usize>) -> Result<Self, String> {
        Ok(match a {
            DayAppliance::Fryer(spec) => Self::Fryer { spec, elements },
            DayAppliance::GasHob {
                input_hhv_w,
                pot,
                burner,
                ..
            } => Self::GasHob {
                input_hhv_w,
                pot,
                burner,
            },
            DayAppliance::InductionHob {
                input_w,
                supply_v,
                pot,
                pan,
                ..
            } => Self::InductionHob {
                input_w,
                supply_v,
                pot,
                pan,
            },
            DayAppliance::Oven { .. } => {
                return Err(
                    "a checkup reads a fryer, a gas hob or an induction hob; it has no oven \
                     reading plan"
                        .to_owned(),
                );
            }
            DayAppliance::Griddle { .. } => {
                return Err(
                    "a checkup reads a fryer, a gas hob or an induction hob; it has no griddle \
                     reading plan"
                        .to_owned(),
                );
            }
            DayAppliance::Cabinet { .. } => {
                return Err(
                    "a checkup reads a fryer, a gas hob or an induction hob; it has no holding \
                     cabinet reading plan"
                        .to_owned(),
                );
            }
            DayAppliance::Kettle { .. }
            | DayAppliance::Booster { .. }
            | DayAppliance::HeatLamp { .. }
            | DayAppliance::WaterBath { .. }
            | DayAppliance::Toaster { .. }
            | DayAppliance::AirFryer { .. }
            | DayAppliance::Microwave { .. } => {
                return Err(
                    "a checkup reads a fryer, a gas hob or an induction hob; it has no reading \
                     plan for a kettle, a dish booster, a heat lamp, a water bath, a toaster, an \
                     air fryer or a microwave oven"
                        .to_owned(),
                );
            }
        })
    }

    /// Kitchen family id.
    #[must_use]
    pub const fn family(&self) -> &'static str {
        match self {
            Self::Fryer { .. } => "commercial-deep-fryers",
            Self::GasHob { .. } => "gas-ranges-and-woks",
            Self::InductionHob { .. } => "electric-and-induction-ranges",
        }
    }

    /// The family whose committed grade may label this checkup: none (`""`) for a gas burner
    /// other than the graded open top on natural gas or an induction pan other than the graded
    /// tri-ply, so `basis_at` gives `ungraded`. The fit's model error is the family's either way
    /// ([`Appliance::model_error_k`]).
    #[must_use]
    pub fn grade_family(&self) -> &'static str {
        match self {
            Self::GasHob { burner, .. } if !burner.is_reference() => "",
            Self::InductionHob { pan, .. } if !pan.is_reference() => "",
            _ => self.family(),
        }
    }

    /// Where this appliance sits for the grade-envelope label (frankensim-jm0o9.2.5): its
    /// nameplate, not what a checkup infers it delivers.
    #[must_use]
    pub fn envelope_point(&self) -> EnvelopePoint {
        match self {
            Self::Fryer { spec, .. } => fryer_envelope_point(spec),
            Self::GasHob {
                input_hhv_w,
                pot,
                burner,
            } => gas_hob_envelope_point(*burner, *input_hhv_w, pot),
            Self::InductionHob {
                input_w, pot, pan, ..
            } => induction_envelope_point(*input_w, pot, *pan),
        }
    }

    /// The test a checkup of this appliance reads.
    #[must_use]
    pub const fn test(&self) -> &'static str {
        match self {
            Self::Fryer { .. } => "cold-oil-preheat",
            _ => "water-heat-up",
        }
    }

    const fn graded_metric(&self) -> &'static str {
        match self {
            Self::Fryer { .. } => "astm-f1361-preheat",
            _ => "astm-f1521-water-heat-up",
        }
    }

    const fn medium(&self) -> &'static str {
        match self {
            Self::Fryer { .. } => "oil",
            _ => "water",
        }
    }

    /// Nameplate input [W]: a fryer's elements at their rating voltage, a gas burner's rating at
    /// the higher heating value, an induction hob's rated input.
    #[must_use]
    pub const fn nameplate_w(&self) -> f64 {
        match self {
            Self::Fryer { spec, .. } => spec.rated_w,
            Self::GasHob { input_hhv_w, .. } => *input_hhv_w,
            Self::InductionHob { input_w, .. } => *input_w,
        }
    }

    /// The family's committed grade error for this appliance's test [K], when the family has
    /// one: for every appliance of the family, the graded configuration and any other alike. A
    /// burner, pan or size no grade measured is no better known than the graded one, so it takes
    /// the graded error as a floor rather than none (which would give it a tighter interval than
    /// the measured configuration); its label still says `ungraded`.
    #[must_use]
    pub fn model_error_k(&self) -> Option<f64> {
        GRADED
            .iter()
            .find(|g| {
                g.family == self.family() && g.metric == self.graded_metric() && g.error_unit == "K"
            })
            .map(|g| g.error)
    }

    /// Where a full-input heat-up tops out [K]: the thermostat's opening point (at no offset), or
    /// the boil at the site pressure.
    ///
    /// # Errors
    /// IF97 refuses the saturation state.
    pub fn top_k(&self, p_pa: f64) -> Result<f64, String> {
        match self {
            Self::Fryer { spec, .. } => Ok(spec.setpoint_k - 0.5 * spec.thermostat_differential_k),
            Self::GasHob { pot, .. } | Self::InductionHob { pot, .. } => {
                Ok(
                    PotLoad::new(p_pa, pot.water_kg, pot.vessel_kg, pot.vessel_cp, 293.15)?
                        .t_boil_k,
                )
            }
        }
    }
}

/// Where the checkup ran.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Conditions {
    /// Room air [K].
    pub room_k: f64,
    /// Site pressure [Pa].
    pub p_pa: f64,
    /// When the appliance was switched off, from switch-on [s].
    pub off_s: Option<f64>,
}

/// One timed reading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading {
    /// Time from switch-on [s].
    pub t_s: f64,
    /// The medium's temperature [K].
    pub temp_k: f64,
}

/// The uncertainties a fit weighs readings by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Noise {
    /// Probe thermometer, one standard deviation [K].
    pub probe_k: f64,
    /// Reading the clock, one standard deviation [s].
    pub clock_s: f64,
    /// Optional systematic rise uncertainty [K] for legacy callers of [`fit`].
    ///
    /// CLI checkups (`parse_checkup` / `checkup_report`) and [`fit_correlated`] keep this at
    /// `0.0` and never feed `GRADED.error` into any fit, prior, covariance, or operational
    /// interval (AF-704).
    pub model_k: f64,
}

/// Non-holdout correlated measurement uncertainty for [`fit_correlated`].
///
/// Off-diagonal measurement correlation comes strictly from:
/// - `shared_start_probe_k`: independently stated probe tolerance shared across readings
///   (shared start temperature / zero-point offset), and
/// - `calibration_source_k`: an optional declared calibration-partition source effect (never a
///   locked holdout grade residual).
///
/// This type intentionally does not accept [`GradeResidual`]:
/// ```compile_fail
/// use fs_cli::kitchen_checkup::CorrelatedCheckupNoise;
/// use fs_cli::kitchen_uq::GradeResidual;
/// let residual = GradeResidual::from_graded_row(
///     "f1361-electric-fryer-17kw-50lb",
///     "commercial-deep-fryers",
///     "astm-f1361-preheat",
///     "verified-inside",
///     1.6,
///     "K",
/// ).unwrap();
/// // Compile error: GradeResidual cannot enter covariance or checkup noise.
/// let _noise = CorrelatedCheckupNoise::from_probe_tolerance(0.5, 2.0, residual);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct CorrelatedCheckupNoise {
    /// Independent per-reading probe standard deviation [K].
    pub probe_k: f64,
    /// Independent per-reading clock standard deviation [s].
    pub clock_s: f64,
    /// Shared start-temperature / zero-point probe tolerance standard deviation [K].
    pub shared_start_probe_k: f64,
    /// Optional non-holdout calibration-source rise-scale standard deviation [K].
    pub calibration_source_k: f64,
    /// Non-empty provenance label required whenever `calibration_source_k > 0.0`.
    pub calibration_source: Option<String>,
}

impl CorrelatedCheckupNoise {
    /// Build correlated checkup noise from independently stated probe and clock tolerances.
    ///
    /// # Errors
    /// Non-positive probe sigma, negative clock sigma, or negative/non-finite shared probe sigma.
    pub fn from_probe_tolerance(
        probe_k: f64,
        clock_s: f64,
        shared_start_probe_k: f64,
    ) -> Result<Self, String> {
        if !(probe_k.is_finite() && probe_k > 0.0) {
            return Err("the probe's uncertainty must be finite and positive".to_owned());
        }
        if !(clock_s.is_finite() && clock_s >= 0.0) {
            return Err("the clock's uncertainty must be finite and non-negative".to_owned());
        }
        if !(shared_start_probe_k.is_finite() && shared_start_probe_k >= 0.0) {
            return Err(
                "the shared start-temperature probe tolerance must be finite and non-negative"
                    .to_owned(),
            );
        }
        Ok(Self {
            probe_k,
            clock_s,
            shared_start_probe_k,
            calibration_source_k: 0.0,
            calibration_source: None,
        })
    }

    /// Add an independently declared non-holdout calibration-source covariance component.
    ///
    /// # Errors
    /// Empty source, non-finite/negative sigma, or any source string naming a locked holdout
    /// grade residual.
    pub fn with_calibration_source(
        mut self,
        source: impl Into<String>,
        sigma_k: f64,
    ) -> Result<Self, String> {
        let source = source.into();
        let lower = source.to_ascii_lowercase();
        if source.trim().is_empty() {
            return Err("calibration source description must be non-empty".to_owned());
        }
        if lower.contains("graded") || lower.contains("holdout") {
            return Err(format!(
                "holdout grade residual cannot enter checkup covariance ({source:?})"
            ));
        }
        if !(sigma_k.is_finite() && sigma_k >= 0.0) {
            return Err(format!(
                "calibration source sigma must be finite and non-negative, got {sigma_k}"
            ));
        }
        self.calibration_source_k = sigma_k;
        self.calibration_source = Some(source);
        Ok(self)
    }

    /// Declared covariance-source label for structured audit logs.
    #[must_use]
    pub fn cov_source_label(&self) -> &'static str {
        match (
            self.shared_start_probe_k > 0.0,
            self.calibration_source_k > 0.0,
        ) {
            (true, true) => "probe tolerance + calibration source",
            (true, false) => "probe tolerance",
            (false, true) => "calibration source",
            (false, false) => "probe tolerance",
        }
    }

    fn as_reading_noise(&self) -> Noise {
        Noise {
            probe_k: self.probe_k,
            clock_s: self.clock_s,
            model_k: 0.0,
        }
    }
}

/// Constructed full SPD measurement covariance matrix and its audit log line.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrelatedCovariance {
    /// Symmetric positive-definite `N x N` covariance matrix [K^2].
    pub matrix: Vec<Vec<f64>>,
    /// Declared non-holdout covariance source (`probe tolerance`, `calibration source`, or both).
    pub source: String,
    /// Mean off-diagonal correlation coefficient `rho` across all pairs `i < j`.
    pub mean_off_diag_rho: f64,
    /// Required audit line: `cov_source=<...> rho=<x>`.
    pub log_line: String,
}

/// Result of [`fit_correlated`] powered by [`assimilate_correlated_iterated`].
#[derive(Debug, Clone, PartialEq)]
pub struct CorrelatedFit {
    /// Fitted parameters, intervals, sensitivities, and residuals (`model_k == 0.0`).
    pub fit: Fit,
    /// Stopping outcome of [`assimilate_correlated_iterated`].
    pub outcome: IteratedOutcome,
    /// Local Gaussian posterior belief from [`assimilate_correlated_iterated`].
    pub posterior: Belief,
    /// Audit line `cov_source=<...> rho=<x>`.
    pub covariance_log: String,
    /// Declared covariance source.
    pub covariance_source: String,
    /// Mean off-diagonal correlation coefficient.
    pub covariance_rho: f64,
    /// Content-addressed receipt identity from `fs-assimilate`.
    pub receipt_id: String,
    /// Report-only holdout grade residuals attached solely for display/reporting; never consumed
    /// by the fit, prior, covariance, or operational interval.
    pub grade_residuals: Vec<GradeResidual>,
}

impl CorrelatedFit {
    /// Attach report-only [`GradeResidual`] rows without touching any numerical field.
    pub fn attach_report_only_grade_residuals(&mut self, residuals: Vec<GradeResidual>) {
        self.grade_residuals = residuals;
    }

    /// Canonical deterministic bytes of all operational fit/covariance/interval fields,
    /// excluding report-only `grade_residuals`.
    #[must_use]
    pub fn operational_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(self.covariance_log.as_bytes());
        out.push(0);
        out.extend_from_slice(self.receipt_id.as_bytes());
        out.push(0);
        for e in &self.fit.estimates {
            out.extend_from_slice(&e.value.to_bits().to_le_bytes());
            out.extend_from_slice(&e.sd.to_bits().to_le_bytes());
            out.extend_from_slice(&e.sd_readings.to_bits().to_le_bytes());
            out.extend_from_slice(&e.lo95().to_bits().to_le_bytes());
            out.extend_from_slice(&e.hi95().to_bits().to_le_bytes());
        }
        for row in &self.fit.covariance {
            for v in row {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        out
    }
}

/// Every parameter of the forward model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Delivered input over nameplate.
    pub fraction: f64,
    /// The medium's temperature at switch-on [K].
    pub start_k: f64,
    /// Multiplier on the modelled heat loss to the room.
    pub loss_scale: f64,
    /// Thermostat offset: where it holds less where it is set [K] (fryers).
    pub offset_k: f64,
}

impl Params {
    /// Nameplate input, the graded losses and no offset, from `start_k`.
    #[must_use]
    pub const fn nominal(start_k: f64) -> Self {
        Self {
            fraction: 1.0,
            start_k,
            loss_scale: 1.0,
            offset_k: 0.0,
        }
    }
}

/// A parameter a fit may estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Param {
    /// [`Params::fraction`].
    Fraction,
    /// [`Params::start_k`].
    StartK,
    /// [`Params::loss_scale`].
    LossScale,
    /// [`Params::offset_k`].
    OffsetK,
}

impl Param {
    /// Report name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fraction => "delivered_fraction",
            Self::StartK => "start_k",
            Self::LossScale => "loss_multiplier",
            Self::OffsetK => "thermostat_offset_k",
        }
    }

    /// The parameter's value in `p`.
    #[must_use]
    pub const fn get(self, p: &Params) -> f64 {
        match self {
            Self::Fraction => p.fraction,
            Self::StartK => p.start_k,
            Self::LossScale => p.loss_scale,
            Self::OffsetK => p.offset_k,
        }
    }

    fn set(self, p: &mut Params, v: f64) {
        match self {
            Self::Fraction => p.fraction = v,
            Self::StartK => p.start_k = v,
            Self::LossScale => p.loss_scale = v,
            Self::OffsetK => p.offset_k = v,
        }
    }

    /// Finite-difference step, in the parameter's units.
    const fn fd_step(self) -> f64 {
        match self {
            Self::Fraction => 1.0e-3,
            Self::StartK => 0.05,
            Self::LossScale => 5.0e-2,
            Self::OffsetK => 0.25,
        }
    }

    /// The span a fit searches.
    const fn bounds(self) -> (f64, f64) {
        match self {
            Self::Fraction => (0.02, 2.0),
            Self::StartK => (200.0, 600.0),
            Self::LossScale => (0.05, 20.0),
            Self::OffsetK => (-40.0, 40.0),
        }
    }

    fn clamp(self, v: f64) -> f64 {
        let (lo, hi) = self.bounds();
        v.clamp(lo, hi)
    }

    /// The nightly filter's parameter, when it tracks this one, for `app`.
    #[must_use]
    pub const fn tracked(self, app: &Appliance) -> Option<EquipmentParameterKind> {
        match (self, app) {
            (Self::Fraction, Appliance::GasHob { .. }) => {
                Some(EquipmentParameterKind::BurnerDeratingFactor)
            }
            (Self::Fraction, _) => Some(EquipmentParameterKind::ElectricInputFraction),
            (Self::LossScale, _) => Some(EquipmentParameterKind::ApplianceLossMultiplier),
            (Self::OffsetK, _) => Some(EquipmentParameterKind::ThermostatOffsetK),
            (Self::StartK, _) => None,
        }
    }

    /// The nightly filter's baseline for this parameter.
    const fn baseline(self) -> f64 {
        match self {
            Self::Fraction | Self::LossScale => 1.0,
            Self::StartK | Self::OffsetK => 0.0,
        }
    }
}

/// One forward run of the appliance model.
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    /// The heated medium (fry-zone oil, pot water) at every whole step from switch-on [K].
    pub temps_k: Vec<f64>,
    /// Input (electric, or gas at its higher heating value) over each step [W].
    pub input_w: Vec<f64>,
    /// When a fryer's thermostat first opened, from switch-on [s].
    pub first_open_s: Option<f64>,
}

impl Trace {
    /// The medium at `t_s` [K], linear within its step, and its rate of change over that step
    /// [K/s]; past the end, the last value and the last step's rate.
    #[must_use]
    pub fn at(&self, t_s: f64) -> (f64, f64) {
        let n = self.temps_k.len();
        if n < 2 {
            return (self.temps_k.first().copied().unwrap_or(f64::NAN), 0.0);
        }
        let x = (t_s / STEP_S).max(0.0);
        let k = (x.floor() as usize).min(n - 2);
        let (a, b) = (self.temps_k[k], self.temps_k[k + 1]);
        (a + (b - a) * (x - k as f64).min(1.0), (b - a) / STEP_S)
    }

    /// Mean and standard deviation of the medium over the whole steps in `[a_s, b_s]` [K].
    fn band(&self, a_s: f64, b_s: f64) -> (f64, f64) {
        let last = self.temps_k.len().saturating_sub(1);
        let lo = ((a_s / STEP_S).ceil().max(0.0) as usize).min(last);
        let hi = ((b_s / STEP_S).floor().max(0.0) as usize).min(last);
        if hi <= lo {
            return (self.at(a_s).0, 0.0);
        }
        let s = &self.temps_k[lo..=hi];
        let mean = s.iter().sum::<f64>() / s.len() as f64;
        let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / s.len() as f64;
        (mean, var.sqrt())
    }

    /// What a probe read at `t_s` should show by this run [K], and that reading's own uncertainty
    /// [K], for an appliance switched off at `off_s`. Before a thermostat first opens: the
    /// medium at `t_s`, and the probe's uncertainty combined with the clock's times the rate.
    /// While the thermostat cycles, the model predicts the band the medium cycles in, not the phase
    /// a reading catches (its switching falls on whole steps): the band's mean over the
    /// [`CYCLE_WINDOW_S`] either side, and the probe combined with the band's spread. After the
    /// switch-off: the cool-down from the band the cycling left the medium in, with that band's
    /// spread added.
    #[must_use]
    pub fn reading(&self, t_s: f64, off_s: f64, noise: &Noise) -> (f64, f64) {
        let (y, slope) = self.at(t_s);
        let timing = noise.probe_k.hypot(slope * noise.clock_s);
        let Some(open) = self.first_open_s.filter(|&o| o <= t_s) else {
            return (y, timing);
        };
        if t_s < off_s {
            let (mean, sd) = self.band(
                (t_s - CYCLE_WINDOW_S).max(open),
                (t_s + CYCLE_WINDOW_S).min(off_s),
            );
            (mean, noise.probe_k.hypot(sd))
        } else {
            let (mean, sd) = self.band((off_s - 2.0 * CYCLE_WINDOW_S).max(open), off_s);
            (y - self.at(off_s).0 + mean, timing.hypot(sd))
        }
    }
}

/// The fryer of `spec` delivering `fraction` of its nameplate.
fn delivered_spec(spec: &FryerSpec, fraction: f64) -> FryerSpec {
    let mut s = spec.clone();
    s.rated_w = fraction * spec.rated_w;
    s.supply_v = s.element_rated_v;
    s
}

/// Run the model of `app` at `p` from switch-on to `until_s`: full input until `cond.off_s` (a
/// fryer's thermostat holding its set point plus the offset), then off.
///
/// # Errors
/// `until_s` is outside six hours, or the engine refuses a state or a step.
pub fn trace(
    app: &Appliance,
    cond: &Conditions,
    p: &Params,
    until_s: f64,
) -> Result<Trace, String> {
    if !(until_s.is_finite() && (0.0..=MAX_S).contains(&until_s)) {
        return Err(format!(
            "a checkup runs from switch-on to at most six hours, got {until_s} s"
        ));
    }
    let n = (until_s / STEP_S).ceil() as usize;
    let off = cond.off_s.unwrap_or(f64::INFINITY);
    let mut input = Vec::with_capacity(n);
    match app {
        Appliance::Fryer { spec, .. } => {
            let setpoint = spec.setpoint_k + p.offset_k;
            let mut run = FryerRun::new_at(
                &delivered_spec(spec, p.fraction),
                cond.room_k,
                p.start_k,
                cond.p_pa,
            )?;
            run.set_loss_scale(p.loss_scale);
            run.switch(true);
            let mut temps = Vec::with_capacity(n + 1);
            temps.push(run.oil_k());
            let mut first_open = None;
            with_cx(SEED, |cx| {
                for k in 0..n {
                    let t = k as f64 * STEP_S;
                    let on = t < off;
                    if !on && t - STEP_S < off {
                        run.switch(false);
                    }
                    run.step(STEP_S, setpoint, cx)?;
                    let w = run.trace().electric_w.last().copied().unwrap_or(0.0);
                    if on && w == 0.0 && first_open.is_none() {
                        first_open = Some(t);
                    }
                    input.push(w);
                    temps.push(run.oil_k());
                }
                Ok::<(), String>(())
            })?;
            Ok(Trace {
                temps_k: temps,
                input_w: input,
                first_open_s: first_open,
            })
        }
        Appliance::GasHob {
            input_hhv_w,
            pot,
            burner,
        } => {
            let load = PotLoad::new(
                cond.p_pa,
                pot.water_kg,
                pot.vessel_kg,
                pot.vessel_cp,
                p.start_k,
            )?;
            let wetted_m = load.wetted_wall_m(pot.diameter_m, pot.height_m)?;
            let hob = GasHob::new(
                *burner,
                pot.diameter_m,
                p.fraction * input_hhv_w,
                cond.room_k,
                cond.p_pa,
            )?
            .with_wetted_wall(wetted_m)?;
            // As the F1521 gas grade: the burner's exhaust rises along the wetted pot side wall
            // (heating it via the exhaust film); the lid loses to the room.
            let temps = pot_trace(
                &load,
                until_s,
                |t, temp| {
                    if t >= off {
                        input.push(0.0);
                        return Ok(0.0);
                    }
                    let op = hob.operating_point(temp, 1.0, cond.p_pa)?;
                    input.push(op.firing_rate_lhv_w * hob.hhv_over_lhv);
                    Ok(op.pan_heat_w)
                },
                |temp| {
                    Ok(p.loss_scale
                        * lid_loss_w(
                            temp,
                            cond.room_k,
                            pot.diameter_m,
                            pot.emissivity,
                            cond.p_pa,
                            &mut 0,
                        )?)
                },
            )?;
            Ok(Trace {
                temps_k: temps,
                input_w: input,
                first_open_s: None,
            })
        }
        Appliance::InductionHob {
            input_w,
            supply_v,
            pot,
            pan,
        } => {
            // A pan the coil cannot drive (pure aluminium, too small a base) trips the inverter's
            // cutout: the checkup is refused, naming the pan, as a day is.
            let mut hob = InductionHob::new(
                induction_config(*pan, pot.diameter_m),
                cond.room_k,
                *supply_v,
            )
            .map_err(|e| format!("{}: {e}", pan.describe()))?;
            let load = PotLoad::new(
                cond.p_pa,
                pot.water_kg,
                pot.vessel_kg,
                pot.vessel_cp,
                p.start_k,
            )?;
            let commanded = p.fraction * input_w;
            let temps = with_cx(SEED, |cx| {
                pot_trace(
                    &load,
                    until_s,
                    |t, temp| {
                        if t >= off {
                            input.push(0.0);
                            return Ok(0.0);
                        }
                        let st = hob
                            .step(STEP_S, temp, commanded, cond.room_k, cx)
                            .map_err(|e| format!("{}: {e}", pan.describe()))?;
                        input.push(st.elec_w);
                        Ok(st.pan_w)
                    },
                    |temp| pot_loss_w(pot, temp, cond, p.loss_scale),
                )
            })?;
            Ok(Trace {
                temps_k: temps,
                input_w: input,
                first_open_s: None,
            })
        }
    }
}

/// A lidded pot's side wall and lid to the room, scaled by `scale` [W].
fn pot_loss_w(pot: &PotSpec, temp: f64, cond: &Conditions, scale: f64) -> Result<f64, String> {
    let (mut side, mut lid) = (0usize, 0usize);
    Ok(scale
        * (side_loss_w(
            temp,
            cond.room_k,
            pot.diameter_m,
            pot.height_m,
            pot.emissivity,
            cond.p_pa,
            &mut side,
        )? + lid_loss_w(
            temp,
            cond.room_k,
            pot.diameter_m,
            pot.emissivity,
            cond.p_pa,
            &mut lid,
        )?))
}

// ---------------------------------------------------------------------------------------------
// The fit
// ---------------------------------------------------------------------------------------------

/// One estimated parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// Which.
    pub param: Param,
    /// Its value.
    pub value: f64,
    /// Its standard deviation, the model's error included.
    pub sd: f64,
    /// Its standard deviation from the readings' own uncertainty alone.
    pub sd_readings: f64,
}

impl Estimate {
    /// Lower end of the 95 % interval.
    #[must_use]
    pub fn lo95(&self) -> f64 {
        self.value - Z95 * self.sd
    }

    /// Upper end of the 95 % interval.
    #[must_use]
    pub fn hi95(&self) -> f64 {
        self.value + Z95 * self.sd
    }
}

/// A parameter the readings cannot separate, held at its nominal value.
#[derive(Debug, Clone, PartialEq)]
pub struct Held {
    /// Which.
    pub param: Param,
    /// The value it is held at.
    pub value: f64,
    /// Why, and what reading would measure it.
    pub why: String,
}

/// A checkup fit.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    /// Every parameter: the estimated ones at their estimates, the held ones at their values.
    pub params: Params,
    /// The estimates, in fit order (the delivered fraction first).
    pub estimates: Vec<Estimate>,
    /// Their covariance, the model's error included.
    pub covariance: Vec<Vec<f64>>,
    /// The parameters held, and why.
    pub held: Vec<Held>,
    /// The model at each reading [K] (see [`Trace::reading`]).
    pub predicted_k: Vec<f64>,
    /// Each reading's own uncertainty [K] (see [`Trace::reading`]).
    pub sigma_k: Vec<f64>,
    /// Each reading's sensitivity to each estimate (`d T / d theta`), in estimate order.
    pub sensitivity: Vec<Vec<f64>>,
    /// Weighted sum of squared residuals.
    pub chi2: f64,
    /// Readings less estimates.
    pub dof: usize,
    /// The model error the interval carries [K].
    pub model_k: f64,
    /// Levenberg-Marquardt iterations, over both stages.
    pub iterations: usize,
    /// Forward runs of the engine.
    pub forward_runs: usize,
}

impl Fit {
    /// The estimate of `param`, if it was estimated.
    #[must_use]
    pub fn estimate(&self, param: Param) -> Option<&Estimate> {
        self.estimates.iter().find(|e| e.param == param)
    }

    /// The delivered fraction (always estimated).
    #[must_use]
    pub fn fraction(&self) -> &Estimate {
        &self.estimates[0]
    }
}

fn check_inputs(cond: &Conditions, readings: &[Reading], noise: &Noise) -> Result<(), String> {
    if readings.len() < 2 {
        return Err(format!(
            "a checkup needs at least two readings, got {}",
            readings.len()
        ));
    }
    for (i, r) in readings.iter().enumerate() {
        if !(r.t_s.is_finite() && (0.0..=MAX_S).contains(&r.t_s)) {
            return Err(format!(
                "reading {} is at {} min: readings run from switch-on to at most six hours",
                i + 1,
                r.t_s / 60.0
            ));
        }
        if !(r.temp_k.is_finite() && (200.0..=700.0).contains(&r.temp_k)) {
            return Err(format!(
                "reading {} is {} K, outside what a kitchen probe reads",
                i + 1,
                r.temp_k
            ));
        }
    }
    if readings.windows(2).any(|w| w[1].t_s <= w[0].t_s) {
        return Err("readings must be in time order, each later than the one before".to_owned());
    }
    if readings.iter().all(|r| r.t_s <= FIRST_MINUTE_S) {
        return Err(
            "every reading is within the first minute of switch-on: the elements and the vessel \
             are still warming and the medium has barely moved, so the input cannot be told from \
             the start temperature; read again a few minutes in"
                .to_owned(),
        );
    }
    if !(noise.probe_k.is_finite() && noise.probe_k > 0.0) {
        return Err("the probe's uncertainty must be finite and positive".to_owned());
    }
    if !(noise.clock_s.is_finite() && noise.clock_s >= 0.0) {
        return Err("the clock's uncertainty must be finite and non-negative".to_owned());
    }
    if !(noise.model_k.is_finite() && noise.model_k >= 0.0) {
        return Err("the model error must be finite and non-negative".to_owned());
    }
    if !(cond.room_k.is_finite() && (250.0..=330.0).contains(&cond.room_k)) {
        return Err(format!("the room at {} K is not a kitchen's", cond.room_k));
    }
    if !(cond.p_pa.is_finite() && cond.p_pa > 0.0) {
        return Err("the site pressure must be finite and positive".to_owned());
    }
    if let Some(off) = cond.off_s {
        if !(off.is_finite() && off > 0.0 && off <= MAX_S) {
            return Err("the switch-off must fall within six hours of switch-on".to_owned());
        }
        if readings.iter().all(|r| r.t_s >= off) {
            return Err("every reading follows the switch-off: none sees the heat-up".to_owned());
        }
    }
    Ok(())
}

/// The readings taken while the appliance heats at full input, and the temperature they stay
/// below [K]: the readings before the switch-off up to the first that reaches the ready band (a
/// fryer) or the boil (a hob), less twice the probe's uncertainty.
fn heating_readings(
    app: &Appliance,
    cond: &Conditions,
    readings: &[Reading],
    noise: &Noise,
) -> Result<(Vec<Reading>, f64), String> {
    let top = app.top_k(cond.p_pa)? - 2.0 * noise.probe_k;
    let off = cond.off_s.unwrap_or(f64::INFINITY);
    let heating = readings
        .iter()
        .copied()
        .take_while(|r| r.t_s < off && r.temp_k < top)
        .collect();
    Ok((heating, top))
}

const ASSIM_GRAD_TOL: f64 = 5.0e-2;
const ASSIM_STEP_TOL: f64 = 1.0e-5;

/// Wide, weakly informative physical prior standard deviation per parameter so
/// `assimilate_correlated_iterated` stays well-conditioned without biasing well-identified fits
/// or shrinking empirical coverage.
const fn prior_sd_for(prm: Param) -> f64 {
    match prm {
        Param::Fraction => 2.0,
        Param::StartK => 20.0,
        Param::LossScale => 5.0,
        Param::OffsetK => 25.0,
    }
}

/// Build the full symmetric positive-definite `N x N` measurement covariance matrix `R` from
/// per-reading independent sigmas and declared non-holdout shared sources (probe tolerance and
/// optional calibration-source rise correlation).
///
/// # Errors
/// Empty/mismatched slices or non-positive per-reading sigma.
pub fn build_correlated_covariance(
    ind_sigma: &[f64],
    predicted_k: &[f64],
    start_k: f64,
    noise: &CorrelatedCheckupNoise,
) -> Result<CorrelatedCovariance, String> {
    let n = ind_sigma.len();
    if n == 0 || predicted_k.len() != n {
        return Err(
            "correlated covariance requires non-empty matching sigma and prediction arrays"
                .to_owned(),
        );
    }
    if ind_sigma.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err("each reading's independent sigma must be finite and positive".to_owned());
    }
    if noise.calibration_source_k > 0.0 && noise.calibration_source.is_none() {
        return Err("calibration_source_k > 0 requires a declared calibration_source".to_owned());
    }
    let top_rise = predicted_k
        .iter()
        .map(|y| y - start_k)
        .fold(0.0_f64, f64::max);
    let rise_weight: Vec<f64> = predicted_k
        .iter()
        .map(|y| {
            if top_rise > 0.0 {
                ((y - start_k) / top_rise).clamp(0.0, 1.0)
            } else {
                1.0
            }
        })
        .collect();
    let s_start2 = noise.shared_start_probe_k * noise.shared_start_probe_k;
    let s_cal2 = noise.calibration_source_k * noise.calibration_source_k;
    let mut matrix = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in i..n {
            let shared = s_start2 + s_cal2 * (rise_weight[i] * rise_weight[j]);
            let val = if i == j {
                ind_sigma[i] * ind_sigma[i] + shared
            } else {
                shared
            };
            matrix[i][j] = val;
            matrix[j][i] = val;
        }
    }
    let mut rho_sum = 0.0_f64;
    let mut pair_count = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let denom = (matrix[i][i] * matrix[j][j]).sqrt();
            if denom > 0.0 {
                rho_sum += matrix[i][j] / denom;
                pair_count += 1;
            }
        }
    }
    let mean_off_diag_rho = if pair_count > 0 {
        rho_sum / pair_count as f64
    } else {
        0.0
    };
    let source = noise.cov_source_label().to_owned();
    let log_line = format!("cov_source={source} rho={mean_off_diag_rho:.4}");
    Ok(CorrelatedCovariance {
        matrix,
        source,
        mean_off_diag_rho,
        log_line,
    })
}

fn solve_assimilated(
    app: &Appliance,
    cond: &Conditions,
    readings: &[Reading],
    noise: &Noise,
    cov_matrix: Vec<Vec<f64>>,
    start: Params,
    free: &[Param],
    runs: &mut usize,
) -> Result<(Solved, IteratedOutcome, Belief, String), String> {
    let n = readings.len();
    let y_obs: Vec<f64> = readings.iter().map(|r| r.temp_k).collect();
    let instruments: Vec<String> = (0..n).map(|i| format!("checkup-reading-{i}")).collect();
    let prior_mean: Vec<f64> = free.iter().map(|prm| prm.get(&start)).collect();
    let prior_vars: Vec<f64> = free
        .iter()
        .map(|&prm| {
            let s = prior_sd_for(prm);
            s * s
        })
        .collect();
    let settings = IteratedSettings {
        max_iterations: MAX_ITERATIONS,
        max_model_evaluations: 48,
        max_backtracks: 6,
        gradient_tolerance: ASSIM_GRAD_TOL,
        step_tolerance: ASSIM_STEP_TOL,
    };
    let cov_for_chi2 = cov_matrix.clone();
    let mut local_runs = 0usize;
    let mut cached: Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<Vec<f64>>)> = None;
    let asym = with_cx(SEED, |cx| {
        let prior =
            Belief::diagonal(prior_mean, &prior_vars, cx).map_err(|e| format!("prior: {e}"))?;
        let measurements = CorrelatedMeasurements::new(
            y_obs.clone(),
            cov_matrix,
            instruments,
            "kitchen-checkup-correlated-v1",
            cx,
        )
        .map_err(|e| format!("correlated measurements: {e}"))?;
        assimilate_correlated_iterated(
            &prior,
            &measurements,
            settings,
            |state, _cx| -> Result<ModelEvaluation, AssimError> {
                let mut theta = start;
                for (&prm, &val) in free.iter().zip(state) {
                    let (lo, hi) = prm.bounds();
                    if !(val.is_finite() && val >= lo && val <= hi) {
                        return Ok(ModelEvaluation::OutsideDomain);
                    }
                    prm.set(&mut theta, val);
                }
                let Ok((pred, sigma)) =
                    predict(app, cond, readings, noise, &theta, &mut local_runs)
                else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                let Ok(jac) = jacobian(
                    app,
                    cond,
                    readings,
                    noise,
                    &theta,
                    &pred,
                    free,
                    &mut local_runs,
                ) else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                cached = Some((state.to_vec(), pred.clone(), sigma, jac.clone()));
                Ok(ModelEvaluation::Value {
                    predictions: pred,
                    jacobian: jac,
                })
            },
            cx,
        )
        .map_err(|e| format!("correlated assimilation failed: {e}"))
    })?;
    *runs += local_runs;

    let mut theta = start;
    for (&prm, &val) in free.iter().zip(asym.state()) {
        prm.set(&mut theta, prm.clamp(val));
    }
    let (pred, sigma, jac) = if let Some((st, p, s, j)) = cached
        && st == asym.state()
    {
        (p, s, j)
    } else {
        let (p, s) = predict(app, cond, readings, noise, &theta, runs)?;
        let j = jacobian(app, cond, readings, noise, &theta, &p, free, runs)?;
        (p, s, j)
    };
    let resid: Vec<f64> = readings
        .iter()
        .zip(&pred)
        .map(|(r, y)| r.temp_k - y)
        .collect();
    let chi2_val = if let Some(r_inv) = invert(&cov_for_chi2) {
        let mut q = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                q += resid[i] * r_inv[i][j] * resid[j];
            }
        }
        q.max(0.0)
    } else {
        chi2(readings, &pred, &sigma)
    };

    // Prefer the published stationary posterior belief; if a discrete thermostat-switching ledge
    // stopped early on StepStalled/LineSearchStalled, form the exact correlated Gauss-Newton
    // curvature belief `(P_0^-1 + J^T R^-1 J)^-1` at the last accepted state.
    let posterior = if let Some(b) = asym.posterior() {
        b.clone()
    } else {
        let p = free.len();
        let r_inv = invert(&cov_for_chi2)
            .ok_or_else(|| "correlated measurement covariance is singular".to_owned())?;
        let mut info = vec![vec![0.0_f64; p]; p];
        for (k, &v) in prior_vars.iter().enumerate() {
            info[k][k] = 1.0 / v;
        }
        for i in 0..n {
            for j in 0..n {
                let wij = r_inv[i][j];
                for k in 0..p {
                    for l in 0..p {
                        info[k][l] += jac[i][k] * wij * jac[j][l];
                    }
                }
            }
        }
        let mut cov_p = invert(&info).ok_or_else(|| {
            format!(
                "the readings cannot separate {}: read at more distinct points of the heat-up",
                free.iter().map(|f| f.name()).collect::<Vec<_>>().join(", ")
            )
        })?;
        for k in 0..p {
            for l in (k + 1)..p {
                let sym = 0.5 * (cov_p[k][l] + cov_p[l][k]);
                cov_p[k][l] = sym;
                cov_p[l][k] = sym;
            }
        }
        let state_vec: Vec<f64> = free.iter().map(|prm| prm.get(&theta)).collect();
        with_cx(SEED + 1, |cx| {
            Belief::new(state_vec, cov_p, cx).map_err(|e| format!("posterior belief: {e}"))
        })?
    };

    let solved = Solved {
        params: theta,
        pred,
        sigma,
        resid,
        jac,
        chi2: chi2_val,
        iterations: asym.trace().len().saturating_sub(1),
    };
    Ok((
        solved,
        asym.outcome(),
        posterior,
        asym.receipt_id().to_owned(),
    ))
}

/// Fit `app` to correlated `readings` using [`assimilate_correlated_iterated`] and a full
/// non-holdout measurement covariance built strictly from [`CorrelatedCheckupNoise`].
///
/// Locked holdout residuals (`GRADED.error`) never enter this fit, its prior, its covariance,
/// or its intervals; report-only [`GradeResidual`] rows are attached separately on
/// [`CorrelatedFit::grade_residuals`].
///
/// # Errors
/// Refusal with its reason: invalid inputs, non-monotonic heating readings, singular covariance,
/// or an unpinned delivered input.
pub fn fit_correlated(
    app: &Appliance,
    cond: &Conditions,
    readings: &[Reading],
    corr_noise: &CorrelatedCheckupNoise,
) -> Result<CorrelatedFit, String> {
    let reading_noise = corr_noise.as_reading_noise();
    check_inputs(cond, readings, &reading_noise)?;
    let (heating, top) = heating_readings(app, cond, readings, &reading_noise)?;
    let off = cond.off_s.unwrap_or(f64::INFINITY);
    if heating.len() < 2 {
        return Err(format!(
            "two readings are needed while the {} heats at full input, before it first reaches \
             {:.1} F; got {}",
            app.medium(),
            k_to_f(top),
            heating.len()
        ));
    }
    if let Some(w) = heating.windows(2).find(|w| w[1].temp_k < w[0].temp_k) {
        return Err(format!(
            "the readings fall while the appliance heats at full input ({:.1} F at {:.2} min, \
             then {:.1} F at {:.2} min): a probe moved, the clock or the order is wrong, or the \
             appliance was not on",
            k_to_f(w[0].temp_k),
            w[0].t_s / 60.0,
            k_to_f(w[1].temp_k),
            w[1].t_s / 60.0
        ));
    }
    let mut runs = 0usize;
    let (a, b) = (heating[0], heating[heating.len() - 1]);
    let rate = (heating[1].temp_k - a.temp_k) / (heating[1].t_s - a.t_s);
    let start_k = Param::StartK.clamp((a.temp_k - rate * a.t_s).min(a.temp_k));
    let mut theta = Params::nominal(start_k);
    let nominal = trace(app, cond, &theta, b.t_s)?;
    runs += 1;
    let model_rise = nominal.at(b.t_s).0 - nominal.at(a.t_s).0;
    if model_rise > 0.0 {
        theta.fraction = Param::Fraction.clamp((b.temp_k - a.temp_k) / model_rise);
    }

    let mut free = vec![Param::Fraction, Param::StartK];
    let (heat_pred0, heat_sig0) = predict(app, cond, &heating, &reading_noise, &theta, &mut runs)?;
    let heat_cov = build_correlated_covariance(&heat_sig0, &heat_pred0, theta.start_k, corr_noise)?;
    let (stage_a, outcome_a, post_a, receipt_a) = solve_assimilated(
        app,
        cond,
        &heating,
        &reading_noise,
        heat_cov.matrix.clone(),
        theta,
        &free,
        &mut runs,
    )?;

    let mut held = Vec::new();
    if readings.iter().any(|r| r.t_s > off) {
        free.push(Param::LossScale);
    } else {
        held.push(Held {
            param: Param::LossScale,
            value: 1.0,
            why: "no reading follows a switch-off, so the heat lost to the room is held at the \
                  graded model; switch off once hot and read the temperature as it cools to \
                  measure it"
                .to_owned(),
        });
    }
    if matches!(app, Appliance::Fryer { .. }) {
        let last_on = readings
            .iter()
            .filter(|r| r.t_s < off)
            .map(|r| r.t_s)
            .fold(0.0, f64::max);
        let tr = trace(app, cond, &stage_a.params, last_on)?;
        runs += 1;
        let opened = tr
            .first_open_s
            .is_some_and(|o| readings.iter().any(|r| r.t_s >= o && r.t_s < off));
        if opened {
            free.push(Param::OffsetK);
        } else {
            held.push(Held {
                param: Param::OffsetK,
                value: 0.0,
                why: "no reading follows the thermostat's first opening, so its offset is held at \
                      zero; read the oil twice once the ready light is on to measure it"
                    .to_owned(),
            });
        }
    }

    let (solved, outcome, posterior, receipt_id, final_cov) =
        if free.len() == 2 && heating.len() == readings.len() {
            (stage_a, outcome_a, post_a, receipt_a, heat_cov)
        } else {
            let seed = grid_seed(
                app,
                cond,
                readings,
                &reading_noise,
                stage_a.params,
                &free,
                &mut runs,
            );
            let (full_pred0, full_sig0) =
                predict(app, cond, readings, &reading_noise, &seed, &mut runs)?;
            let full_cov =
                build_correlated_covariance(&full_sig0, &full_pred0, seed.start_k, corr_noise)?;
            let (mut s, out, post, rec) = solve_assimilated(
                app,
                cond,
                readings,
                &reading_noise,
                full_cov.matrix.clone(),
                seed,
                &free,
                &mut runs,
            )?;
            s.iterations += stage_a.iterations;
            (s, out, post, rec, full_cov)
        };

    let cov_p = posterior.covariance().to_vec();
    let p = free.len();
    let (ind_info, _) = normal(&solved.jac, &solved.sigma, &solved.resid, p);
    let ind_cov = invert(&ind_info).unwrap_or_else(|| cov_p.clone());
    let estimates: Vec<Estimate> = free
        .iter()
        .enumerate()
        .map(|(k, &param)| Estimate {
            param,
            value: param.get(&solved.params),
            sd: cov_p[k][k].max(0.0).sqrt(),
            sd_readings: ind_cov[k][k].max(0.0).sqrt(),
        })
        .collect();
    let f = &estimates[0];
    if !(f.sd.is_finite() && Z95 * f.sd < f.value) {
        return Err(format!(
            "the readings cannot pin the delivered input: its 95 % interval, {:.0} % +/- {:.0} %, \
             reaches zero; read later into the heat-up",
            100.0 * f.value,
            100.0 * Z95 * f.sd
        ));
    }
    let fit_out = Fit {
        params: solved.params,
        estimates,
        covariance: cov_p,
        held,
        predicted_k: solved.pred,
        sigma_k: solved.sigma,
        sensitivity: solved.jac,
        chi2: solved.chi2,
        dof: readings.len().saturating_sub(p),
        model_k: 0.0,
        iterations: solved.iterations,
        forward_runs: runs,
    };
    let grade_residuals = GradeResidual::for_family_metric(app.family(), app.graded_metric());
    Ok(CorrelatedFit {
        fit: fit_out,
        outcome,
        posterior,
        covariance_log: final_cov.log_line,
        covariance_source: final_cov.source,
        covariance_rho: final_cov.mean_off_diag_rho,
        receipt_id,
        grade_residuals,
    })
}

/// Fit the delivered fraction and the start temperature, and whatever else the readings
/// separate, of `app` to `readings` taken in `cond`. See the module documentation.
///
/// Backed by [`assimilate_correlated_iterated`] (via [`CorrelatedMeasurements`]). New callers
/// wanting explicit non-holdout off-diagonal correlation and report-only [`GradeResidual`]
/// separation should call [`fit_correlated`].
///
/// # Errors
/// A refusal with its reason: too few readings, all in the first minute, out of order, falling
/// during a full-input heat-up, a fit that does not settle, or a delivered fraction the readings
/// cannot pin.
pub fn fit(
    app: &Appliance,
    cond: &Conditions,
    readings: &[Reading],
    noise: &Noise,
) -> Result<Fit, String> {
    check_inputs(cond, readings, noise)?;
    let (heating, top) = heating_readings(app, cond, readings, noise)?;
    let off = cond.off_s.unwrap_or(f64::INFINITY);
    if heating.len() < 2 {
        return Err(format!(
            "two readings are needed while the {} heats at full input, before it first reaches \
             {:.1} F; got {}",
            app.medium(),
            k_to_f(top),
            heating.len()
        ));
    }
    if let Some(w) = heating.windows(2).find(|w| w[1].temp_k < w[0].temp_k) {
        return Err(format!(
            "the readings fall while the appliance heats at full input ({:.1} F at {:.2} min, \
             then {:.1} F at {:.2} min): a probe moved, the clock or the order is wrong, or the \
             appliance was not on",
            k_to_f(w[0].temp_k),
            w[0].t_s / 60.0,
            k_to_f(w[1].temp_k),
            w[1].t_s / 60.0
        ));
    }
    let mut runs = 0usize;
    let (a, b) = (heating[0], heating[heating.len() - 1]);
    let rate = (heating[1].temp_k - a.temp_k) / (heating[1].t_s - a.t_s);
    let start_k = Param::StartK.clamp((a.temp_k - rate * a.t_s).min(a.temp_k));
    let mut theta = Params::nominal(start_k);
    let nominal = trace(app, cond, &theta, b.t_s)?;
    runs += 1;
    let model_rise = nominal.at(b.t_s).0 - nominal.at(a.t_s).0;
    if model_rise > 0.0 {
        theta.fraction = Param::Fraction.clamp((b.temp_k - a.temp_k) / model_rise);
    }
    let mut free = vec![Param::Fraction, Param::StartK];
    let diag_cov = |sigmas: &[f64]| -> Vec<Vec<f64>> {
        let n = sigmas.len();
        let mut m = vec![vec![0.0_f64; n]; n];
        for (i, &s) in sigmas.iter().enumerate() {
            m[i][i] = s * s;
        }
        m
    };
    let (_, heat_sig0) = predict(app, cond, &heating, noise, &theta, &mut runs)?;
    let (stage_a, _, _, _) = solve_assimilated(
        app,
        cond,
        &heating,
        noise,
        diag_cov(&heat_sig0),
        theta,
        &free,
        &mut runs,
    )?;
    let mut held = Vec::new();
    if readings.iter().any(|r| r.t_s > off) {
        free.push(Param::LossScale);
    } else {
        held.push(Held {
            param: Param::LossScale,
            value: 1.0,
            why: "no reading follows a switch-off, so the heat lost to the room is held at the \
                  graded model; switch off once hot and read the temperature as it cools to \
                  measure it"
                .to_owned(),
        });
    }
    if matches!(app, Appliance::Fryer { .. }) {
        let last_on = readings
            .iter()
            .filter(|r| r.t_s < off)
            .map(|r| r.t_s)
            .fold(0.0, f64::max);
        let tr = trace(app, cond, &stage_a.params, last_on)?;
        runs += 1;
        let opened = tr
            .first_open_s
            .is_some_and(|o| readings.iter().any(|r| r.t_s >= o && r.t_s < off));
        if opened {
            free.push(Param::OffsetK);
        } else {
            held.push(Held {
                param: Param::OffsetK,
                value: 0.0,
                why: "no reading follows the thermostat's first opening, so its offset is held at \
                      zero; read the oil twice once the ready light is on to measure it"
                    .to_owned(),
            });
        }
    }
    let iterations_a = stage_a.iterations;
    let solved = if free.len() == 2 && heating.len() == readings.len() {
        stage_a
    } else {
        let seed = grid_seed(app, cond, readings, noise, stage_a.params, &free, &mut runs);
        let (_, full_sig0) = predict(app, cond, readings, noise, &seed, &mut runs)?;
        let (mut s, _, _, _) = solve_assimilated(
            app,
            cond,
            readings,
            noise,
            diag_cov(&full_sig0),
            seed,
            &free,
            &mut runs,
        )?;
        s.iterations += iterations_a;
        s
    };
    finish(&free, held, &solved, noise, runs)
}

/// Where the full fit starts: `start`, or the best point by chi-square of a coarse grid over the
/// loss multiplier (factors of the square root of two from 0.5 to 4) and the thermostat offset
/// (2 K steps to 8 K either side), whichever of them the fit frees, the rest of `start` held.
/// A thermostat switches on whole steps, so the readings it holds and the cool-down after it move
/// in small jumps as the loss and the offset shift the cycle's phase; a local search started at
/// the nominal loss and no offset can stop on one of those ledges far from the readings' best.
fn grid_seed(
    app: &Appliance,
    cond: &Conditions,
    readings: &[Reading],
    noise: &Noise,
    start: Params,
    free: &[Param],
    runs: &mut usize,
) -> Params {
    const LOSS: [f64; 7] = [0.5, 0.707, 1.0, 1.414, 2.0, 2.828, 4.0];
    const OFFSET_K: [f64; 9] = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0];
    let (loss_free, offset_free) = (
        free.contains(&Param::LossScale),
        free.contains(&Param::OffsetK),
    );
    if !(loss_free || offset_free) {
        return start;
    }
    let losses: &[f64] = if loss_free {
        &LOSS
    } else {
        &[start.loss_scale]
    };
    let offsets: &[f64] = if offset_free {
        &OFFSET_K
    } else {
        &[start.offset_k]
    };
    let cost = |p: &Params, runs: &mut usize| {
        predict(app, cond, readings, noise, p, runs)
            .map_or(f64::INFINITY, |(y, s)| chi2(readings, &y, &s))
    };
    let mut best = (start, cost(&start, runs));
    for &loss_scale in losses {
        for &offset_k in offsets {
            let p = Params {
                loss_scale,
                offset_k,
                ..start
            };
            let c = cost(&p, runs);
            if c < best.1 {
                best = (p, c);
            }
        }
    }
    best.0
}

struct Solved {
    params: Params,
    pred: Vec<f64>,
    sigma: Vec<f64>,
    resid: Vec<f64>,
    jac: Vec<Vec<f64>>,
    chi2: f64,
    iterations: usize,
}

/// The model at each reading [K] and each reading's own uncertainty [K].
fn predict(
    app: &Appliance,
    cond: &Conditions,
    readings: &[Reading],
    noise: &Noise,
    p: &Params,
    runs: &mut usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let pad = if matches!(app, Appliance::Fryer { .. }) {
        CYCLE_WINDOW_S
    } else {
        0.0
    };
    let last = readings.iter().map(|r| r.t_s).fold(0.0, f64::max);
    let tr = trace(app, cond, p, (last + pad).min(MAX_S))?;
    *runs += 1;
    let off = cond.off_s.unwrap_or(f64::INFINITY);
    Ok(readings
        .iter()
        .map(|r| tr.reading(r.t_s, off, noise))
        .unzip())
}

fn chi2(readings: &[Reading], pred: &[f64], sigma: &[f64]) -> f64 {
    readings
        .iter()
        .zip(pred)
        .zip(sigma)
        .map(|((r, y), s)| ((r.temp_k - y) / s).powi(2))
        .sum()
}

/// Forward differences of the engine, backward at a bound or where the forward run fails.
#[allow(clippy::too_many_arguments)]
fn jacobian(
    app: &Appliance,
    cond: &Conditions,
    readings: &[Reading],
    noise: &Noise,
    theta: &Params,
    pred: &[f64],
    free: &[Param],
    runs: &mut usize,
) -> Result<Vec<Vec<f64>>, String> {
    let mut jac = vec![vec![0.0; free.len()]; readings.len()];
    for (k, &prm) in free.iter().enumerate() {
        let (x, h, (lo, hi)) = (prm.get(theta), prm.fd_step(), prm.bounds());
        let attempt = |d: f64, runs: &mut usize| {
            let mut t = *theta;
            prm.set(&mut t, x + d);
            predict(app, cond, readings, noise, &t, runs)
                .ok()
                .map(|(y, _)| (y, d))
        };
        let forward = if x + h <= hi { attempt(h, runs) } else { None };
        let (shifted, d) = match forward {
            Some(f) => f,
            None => (if x - h >= lo { attempt(-h, runs) } else { None })
                .ok_or_else(|| format!("the model refuses {} on either side of {x}", prm.name()))?,
        };
        for (row, (ys, y0)) in jac.iter_mut().zip(shifted.iter().zip(pred)) {
            row[k] = (ys - y0) / d;
        }
    }
    Ok(jac)
}

/// The weighted normal matrix and gradient: `J^T W J` and `J^T W r`.
fn normal(jac: &[Vec<f64>], sigma: &[f64], resid: &[f64], p: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut a = vec![vec![0.0; p]; p];
    let mut g = vec![0.0; p];
    for ((row, s), r) in jac.iter().zip(sigma).zip(resid) {
        let w = 1.0 / (s * s);
        for k in 0..p {
            g[k] += row[k] * w * r;
            for l in 0..p {
                a[k][l] += row[k] * w * row[l];
            }
        }
    }
    (a, g)
}

/// The inverse of a small symmetric matrix (Gauss-Jordan with partial pivoting), or `None` when
/// it is singular to working precision.
fn invert(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let scale = (0..n).map(|i| a[i][i].abs()).fold(0.0, f64::max);
    if !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    let mut m: Vec<Vec<f64>> = a
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            r
        })
        .collect();
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if !(m[piv][c].abs() > 1.0e-13 * scale) {
            return None;
        }
        m.swap(c, piv);
        let d = m[c][c];
        for v in &mut m[c] {
            *v /= d;
        }
        let pivot_row = m[c].clone();
        for (r, row) in m.iter_mut().enumerate() {
            let f = row[c];
            if r != c && f != 0.0 {
                for (v, pv) in row.iter_mut().zip(&pivot_row) {
                    *v -= f * pv;
                }
            }
        }
    }
    Some(m.into_iter().map(|r| r[n..].to_vec()).collect())
}

fn finish(
    free: &[Param],
    held: Vec<Held>,
    s: &Solved,
    noise: &Noise,
    runs: usize,
) -> Result<Fit, String> {
    let p = free.len();
    let (info, _) = normal(&s.jac, &s.sigma, &s.resid, p);
    let names = || free.iter().map(|f| f.name()).collect::<Vec<_>>().join(", ");
    let Some(cov_r) = invert(&info) else {
        return Err(format!(
            "the readings cannot separate {}: read at more distinct points of the heat-up",
            names()
        ));
    };
    // The model's error: one systematic error on the rise, the graded error at the largest rise
    // the fit predicts and in proportion below it. Through the fit it moves the estimates by
    // `g = C J^T W rho`, once for every reading together.
    let t0 = s.params.start_k;
    let top_rise = s.pred.iter().map(|y| y - t0).fold(0.0, f64::max);
    let mut b = vec![0.0; p];
    if top_rise > 0.0 {
        for ((row, y), sig) in s.jac.iter().zip(&s.pred).zip(&s.sigma) {
            let rho = ((y - t0) / top_rise).clamp(0.0, 1.0);
            for (bk, jk) in b.iter_mut().zip(row) {
                *bk += jk * rho / (sig * sig);
            }
        }
    }
    let g: Vec<f64> = cov_r
        .iter()
        .map(|row| row.iter().zip(&b).map(|(c, bl)| c * bl).sum::<f64>())
        .collect();
    let m2 = noise.model_k * noise.model_k;
    let covariance: Vec<Vec<f64>> = (0..p)
        .map(|k| (0..p).map(|l| cov_r[k][l] + m2 * g[k] * g[l]).collect())
        .collect();
    let estimates: Vec<Estimate> = free
        .iter()
        .enumerate()
        .map(|(k, &param)| Estimate {
            param,
            value: param.get(&s.params),
            sd: covariance[k][k].max(0.0).sqrt(),
            sd_readings: cov_r[k][k].max(0.0).sqrt(),
        })
        .collect();
    let f = &estimates[0];
    if !(f.sd.is_finite() && Z95 * f.sd < f.value) {
        return Err(format!(
            "the readings cannot pin the delivered input: its 95 % interval, {:.0} % +/- {:.0} %, \
             reaches zero; read later into the heat-up",
            100.0 * f.value,
            100.0 * Z95 * f.sd
        ));
    }
    Ok(Fit {
        params: s.params,
        estimates,
        covariance,
        held,
        predicted_k: s.pred.clone(),
        sigma_k: s.sigma.clone(),
        sensitivity: s.jac.clone(),
        chi2: s.chi2,
        dof: s.pred.len().saturating_sub(p),
        model_k: noise.model_k,
        iterations: s.iterations,
        forward_runs: runs,
    })
}

// ---------------------------------------------------------------------------------------------
// Observations for the nightly filter
// ---------------------------------------------------------------------------------------------

/// The readings of `fit` as nightly-filter observations: each reading goes to the estimated
/// parameter it moves most (its sensitivity times that parameter's standard deviation), and a
/// reading that moves the start temperature most, which the filter does not track, is left out.
/// Each carries the model's prediction and sensitivity, its baseline prediction taken along the
/// fit's tangent (so the filter's linear model is exact at the checkup's estimate), and its own
/// uncertainty widened, for all the readings of one parameter alike, until together they tell the
/// filter no more than the checkup's interval does: the readings share the start temperature and
/// the model's error, which separate observations would count again.
#[must_use]
pub fn observation_records(
    app: &Appliance,
    fit: &Fit,
    readings: &[Reading],
    appliance_id: &str,
    started_epoch_s: u64,
) -> Vec<KitchenObservationRecord> {
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, row) in fit.sensitivity.iter().enumerate() {
        let mut best = 0;
        for k in 1..fit.estimates.len() {
            if (row[k] * fit.estimates[k].sd).abs() > (row[best] * fit.estimates[best].sd).abs() {
                best = k;
            }
        }
        if fit.estimates[best].param.tracked(app).is_some() && row[best] != 0.0 {
            groups.entry(best).or_default().push(i);
        }
    }
    let mut out = Vec::new();
    for (k, idx) in groups {
        let e = &fit.estimates[k];
        let Some(kind) = e.param.tracked(app) else {
            continue;
        };
        let info: f64 = idx
            .iter()
            .map(|&i| (fit.sensitivity[i][k] / fit.sigma_k[i]).powi(2))
            .sum();
        let widen = (fit.covariance[k][k] * info).sqrt().max(1.0);
        for i in idx {
            let h = fit.sensitivity[i][k];
            out.push(KitchenObservationRecord {
                observation_id: format!("{appliance_id}-{started_epoch_s}-r{:02}", i + 1),
                timestamp_epoch_s: started_epoch_s + readings[i].t_s.round() as u64,
                trust_tier: TrustTier::Authoritative,
                sensor_kind: PhysicalSensorKind::ApplianceProbeThermometer,
                parameter_target: kind,
                measured_value: readings[i].temp_k,
                predicted_baseline_value: fit.predicted_k[i] - h * (e.value - e.param.baseline()),
                sensitivity_dh_dtheta: h,
                measurement_noise_std: fit.sigma_k[i] * widen,
                dish_family: None,
                dish_id: None,
                dish_residual: None,
            });
        }
    }
    out.sort_by(|a, b| {
        (a.timestamp_epoch_s, &a.observation_id).cmp(&(b.timestamp_epoch_s, &b.observation_id))
    });
    out
}

// ---------------------------------------------------------------------------------------------
// Synthetic readings
// ---------------------------------------------------------------------------------------------

/// Deterministic SplitMix64, with Box-Muller normals.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1].
    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// Readings of the model of `app` at `truth`, at the nominal `times_s`: each read at a time off
/// by the clock's error and a temperature off by the probe's, both normal and seeded by `seed`.
///
/// # Errors
/// The engine refuses the truth, or the times run past six hours.
pub fn synthetic_readings(
    app: &Appliance,
    cond: &Conditions,
    truth: &Params,
    times_s: &[f64],
    probe_k: f64,
    clock_s: f64,
    seed: u64,
) -> Result<Vec<Reading>, String> {
    let until = times_s.iter().copied().fold(0.0, f64::max) + 8.0 * clock_s + STEP_S;
    let tr = trace(app, cond, truth, until.min(MAX_S))?;
    let mut rng = Rng(seed);
    Ok(times_s
        .iter()
        .map(|&t| {
            let tau = (t + clock_s * rng.normal()).max(0.0);
            Reading {
                t_s: t,
                temp_k: tr.at(tau).0 + probe_k * rng.normal(),
            }
        })
        .collect())
}

// ---------------------------------------------------------------------------------------------
// Consequences, causes and the reading plan
// ---------------------------------------------------------------------------------------------

/// A heat-up from a cold start to `target_k`.
struct HeatUpRun {
    time_s: f64,
    /// Input over each whole step up to the crossing [W].
    input_w: Vec<f64>,
}

impl HeatUpRun {
    fn input_j(&self) -> f64 {
        self.input_w.iter().sum::<f64>() * STEP_S
    }
}

/// The model of `app` at `p` heated from the room to `target_k`.
fn heat_to(
    app: &Appliance,
    cond: &Conditions,
    p: &Params,
    target_k: f64,
) -> Result<HeatUpRun, String> {
    let mut input = Vec::new();
    match app {
        Appliance::Fryer { spec, .. } => {
            let setpoint = spec.setpoint_k + p.offset_k;
            let mut run = FryerRun::new_at(
                &delivered_spec(spec, p.fraction),
                cond.room_k,
                cond.room_k,
                cond.p_pa,
            )?;
            run.set_loss_scale(p.loss_scale);
            run.switch(true);
            with_cx(SEED, |cx| {
                let mut before = run.oil_k();
                while run.t_s() < MAX_S {
                    run.step(STEP_S, setpoint, cx)?;
                    input.push(run.trace().electric_w.last().copied().unwrap_or(0.0));
                    let after = run.oil_k();
                    if after >= target_k {
                        let frac = ((target_k - before) / (after - before)).clamp(0.0, 1.0);
                        return Ok(HeatUpRun {
                            time_s: run.t_s() - STEP_S * (1.0 - frac),
                            input_w: input,
                        });
                    }
                    before = after;
                }
                Err(format!(
                    "the oil does not reach {:.0} F within six hours",
                    k_to_f(target_k)
                ))
            })
        }
        Appliance::GasHob {
            input_hhv_w,
            pot,
            burner,
        } => {
            let load = PotLoad::new(
                cond.p_pa,
                pot.water_kg,
                pot.vessel_kg,
                pot.vessel_cp,
                cond.room_k,
            )?;
            let wetted_m = load.wetted_wall_m(pot.diameter_m, pot.height_m)?;
            let hob = GasHob::new(
                *burner,
                pot.diameter_m,
                p.fraction * input_hhv_w,
                cond.room_k,
                cond.p_pa,
            )?
            .with_wetted_wall(wetted_m)?;
            let h = heat_up(
                &load,
                target_k,
                0.0,
                |temp| {
                    let op = hob.operating_point(temp, 1.0, cond.p_pa)?;
                    input.push(op.firing_rate_lhv_w * hob.hhv_over_lhv);
                    Ok(op.pan_heat_w)
                },
                |temp| {
                    Ok(p.loss_scale
                        * lid_loss_w(
                            temp,
                            cond.room_k,
                            pot.diameter_m,
                            pot.emissivity,
                            cond.p_pa,
                            &mut 0,
                        )?)
                },
            )?;
            Ok(HeatUpRun {
                time_s: h.time_to_target_s,
                input_w: input,
            })
        }
        Appliance::InductionHob {
            input_w,
            supply_v,
            pot,
            pan,
        } => {
            let mut hob = InductionHob::new(
                induction_config(*pan, pot.diameter_m),
                cond.room_k,
                *supply_v,
            )
            .map_err(|e| format!("{}: {e}", pan.describe()))?;
            let load = PotLoad::new(
                cond.p_pa,
                pot.water_kg,
                pot.vessel_kg,
                pot.vessel_cp,
                cond.room_k,
            )?;
            let commanded = p.fraction * input_w;
            let h = with_cx(SEED, |cx| {
                heat_up(
                    &load,
                    target_k,
                    0.0,
                    |temp| {
                        let st = hob
                            .step(STEP_S, temp, commanded, cond.room_k, cx)
                            .map_err(|e| format!("{}: {e}", pan.describe()))?;
                        input.push(st.elec_w);
                        Ok(st.pan_w)
                    },
                    |temp| pot_loss_w(pot, temp, cond, p.loss_scale),
                )
            })?;
            Ok(HeatUpRun {
                time_s: h.time_to_target_s,
                input_w: input,
            })
        }
    }
}

/// Seconds of the fryer's delivered input, above what its vat loses at the set point, that put
/// back the heat `load` draws from the oil: the recovery a fryer's spec sheet quotes. The load is
/// fried for its duration in the fryer of `spec` at `p`, preheated from cold and dropped as the
/// oil reaches its ready band, and the heat it draws is what the food solver puts into it.
///
/// Not the time the thermostat takes to see its band again. A light load sags the oil only a few
/// kelvin, and a frozen one draws little heat until it steams (its first seconds in still oil,
/// frankensim-jm0o9.2.8), so where the thermostat is in its cycle when the load starts to draw
/// decides that return more than the input does: with an element open, the fryer of the checkup
/// tests "recovered" 13 s sooner than the healthy one.
///
/// # Errors
/// The engine refuses a state or a step, the load does not come out within six hours, or the
/// delivered input does not cover the vat's loss at its set point.
fn recovery_s(
    spec: &FryerSpec,
    cond: &Conditions,
    p: &Params,
    load: &FoodLoad,
) -> Result<f64, String> {
    let setpoint = spec.setpoint_k + p.offset_k;
    let delivered = delivered_spec(spec, p.fraction);
    let mut run = FryerRun::new_at(&delivered, cond.room_k, cond.room_k, cond.p_pa)?;
    run.set_loss_scale(p.loss_scale);
    run.switch(true);
    let heat_j = with_cx(SEED, |cx| {
        // The food's heat when the load went in [kWh].
        let mut dropped: Option<f64> = None;
        while run.t_s() < MAX_S {
            if dropped.is_none()
                && run
                    .trace()
                    .events
                    .iter()
                    .any(|e| matches!(e, DayEvent::Ready { .. }))
            {
                run.drop_in(0, load, LoadEnd::At(run.t_s() + load.duration_s))?;
                dropped = Some(run.trace().totals.food_kwh);
            }
            let out = run.step(STEP_S, setpoint, cx)?;
            if let Some(kwh0) = dropped
                && !out.is_empty()
            {
                return Ok((run.trace().totals.food_kwh - kwh0) * 3.6e6);
            }
        }
        Err("the standard load does not come out within six hours".to_owned())
    })?;
    let loss_w = run
        .vat()
        .loss_w(setpoint, cond.room_k, cond.p_pa, &mut 0usize)?;
    let net_w = delivered.full_input_w() - loss_w;
    if net_w.is_nan() || net_w <= 0.0 {
        return Err(format!(
            "the delivered {:.0} W does not cover the vat's {loss_w:.0} W loss at its set point",
            delivered.full_input_w()
        ));
    }
    Ok(heat_j / net_w)
}

/// What the model's own error makes of the delivered fraction (one standard deviation): its miss
/// on the published test ([`Appliance::model_error_k`]) over the change of the most telling
/// reading per unit of delivered fraction. `None` when no published test in kelvins grades this
/// appliance's heat-up.
///
/// It enters neither the fit, its covariance nor the interval of the readings: it says how small a
/// difference from the nameplate the checkup can tell from the model's own miss.
#[must_use]
pub fn model_sd(app: &Appliance, fit: &Fit) -> Option<f64> {
    let per_unit = fit
        .sensitivity
        .iter()
        .filter_map(|row| row.first())
        .fold(0.0, |most: f64, k| most.max(k.abs()));
    app.model_error_k()
        .filter(|_| per_unit > 0.0)
        .map(|error_k| error_k.abs() / per_unit)
}

/// A possible cause of the fitted delivered fraction.
#[derive(Debug, Clone, PartialEq)]
pub struct Cause {
    /// What it is.
    pub cause: String,
    /// The fraction it would deliver, when it predicts one.
    pub fraction: Option<f64>,
    /// `(fitted - predicted) / sd`, when it predicts a fraction; `sd` counts the model's error.
    pub z: Option<f64>,
    /// Whether the fitted fraction's 95 % interval, the model's error counted, is consistent with
    /// it.
    pub fits: bool,
    /// What a technician checks.
    pub check: String,
}

/// The causes of the delivered fraction in `fit` for `app`, the ones the interval is consistent
/// with first (closest first), then the rest. `model_sd` is the model's own error in the delivered
/// fraction ([`model_sd`]). Listed for a technician to check, never asserted.
#[must_use]
pub fn causes(app: &Appliance, fit: &Fit, model_sd: f64) -> Vec<Cause> {
    let f = Estimate {
        sd: fit.fraction().sd.hypot(model_sd),
        ..*fit.fraction()
    };
    let predicted = |cause: String, fraction: f64, check: &str| {
        let z = (f.value - fraction) / f.sd;
        Cause {
            cause,
            fraction: Some(fraction),
            z: Some(z),
            fits: z.abs() <= Z95,
            check: check.to_owned(),
        }
    };
    let mut rows = Vec::new();
    match app {
        Appliance::Fryer { spec, elements } => {
            let s = (spec.supply_v / spec.element_rated_v).powi(2);
            rows.push(if spec.supply_v == spec.element_rated_v {
                predicted(
                    "Delivering its nameplate input".to_owned(),
                    1.0,
                    "nothing: the input is what the nameplate says",
                )
            } else {
                predicted(
                    format!(
                        "Elements rated {:.0} V on a {:.0} V supply: (V/Vr)^2 = {:.1} % of nameplate",
                        spec.element_rated_v,
                        spec.supply_v,
                        100.0 * s
                    ),
                    s,
                    "measure the voltage at the terminal block with the elements on, and fit \
                     elements rated for the supply",
                )
            });
            if let Some(n) = *elements {
                for k in 1..n {
                    rows.push(predicted(
                        format!("{k} of {n} elements open"),
                        s * (n - k) as f64 / n as f64,
                        "check each element's resistance, its wiring and its contactor",
                    ));
                }
            }
            let any = rows.iter().any(|c| c.fits);
            // The supply that would give the fitted input by itself, elements as rated.
            let volts = spec.element_rated_v * f.value.max(0.0).sqrt();
            rows.push(if f.value > s {
                Cause {
                    cause: format!(
                        "Something else raises the input: a supply above {:.0} V ({volts:.0} V \
                         would explain it) or elements of a higher rating",
                        spec.supply_v
                    ),
                    fraction: None,
                    z: None,
                    fits: !any,
                    check: "measure the voltage at the terminal block with the elements on, and \
                            read the elements' rating"
                        .to_owned(),
                }
            } else {
                Cause {
                    cause: format!(
                        "Something else lowers the input: a supply below {:.0} V ({volts:.0} V \
                         would explain it), a weak contactor, a loose connection or a mis-wired \
                         element",
                        spec.supply_v
                    ),
                    fraction: None,
                    z: None,
                    fits: !any,
                    check: "measure the voltage at the terminal block and each element's current, \
                            with the elements on"
                        .to_owned(),
                }
            });
        }
        Appliance::GasHob { .. } => {
            rows.push(predicted(
                "Firing at its nameplate input".to_owned(),
                1.0,
                "nothing: the burner fires at its rating",
            ));
            rows.push(Cause {
                cause: "Under-firing: low manifold pressure, a mis-set regulator, or a clogged \
                        orifice or burner ports"
                    .to_owned(),
                fraction: None,
                z: None,
                fits: f.hi95() < 1.0,
                check: "measure the manifold pressure with every burner on, and clean the orifice \
                        and ports"
                    .to_owned(),
            });
            rows.push(Cause {
                cause: "Over-firing: manifold pressure above the rating or the wrong orifice"
                    .to_owned(),
                fraction: None,
                z: None,
                fits: f.lo95() > 1.0,
                check: "measure the manifold pressure and the orifice size against the rating"
                    .to_owned(),
            });
        }
        Appliance::InductionHob { .. } => {
            rows.push(predicted(
                "Delivering its rated input".to_owned(),
                1.0,
                "nothing: the hob delivers its rating",
            ));
            rows.push(Cause {
                cause: "Delivering less than its rating: the inverter's power limit, the supply, \
                        or a pan base the coil couples poorly with"
                    .to_owned(),
                fraction: None,
                z: None,
                fits: f.hi95() < 1.0,
                check: "measure the supply voltage at full power, and repeat with an \
                        induction-rated pan"
                    .to_owned(),
            });
        }
    }
    rows.sort_by(|a, b| {
        let key = |c: &Cause| (!c.fits, c.z.is_none(), c.z.map_or(0.0, f64::abs));
        let (ka, kb) = (key(a), key(b));
        (ka.0, ka.1).cmp(&(kb.0, kb.1)).then(ka.2.total_cmp(&kb.2))
    });
    rows
}

/// Thermostat offset and excess loss, when the fit measured them.
fn findings(fit: &Fit) -> Vec<Cause> {
    let mut out = Vec::new();
    if let Some(e) = fit.estimate(Param::OffsetK) {
        let z = e.value / e.sd;
        out.push(Cause {
            cause: format!(
                "Thermostat holds {:.1} F {} its setting",
                (e.value * 1.8).abs(),
                if e.value >= 0.0 { "above" } else { "below" }
            ),
            fraction: None,
            z: Some(z),
            fits: z.abs() > Z95,
            check: "calibrate the thermostat against a reference probe".to_owned(),
        });
    }
    if let Some(e) = fit.estimate(Param::LossScale) {
        let z = (e.value - 1.0) / e.sd;
        out.push(Cause {
            cause: format!("Heat loss {:.2} times the graded model", e.value),
            fraction: None,
            z: Some(z),
            fits: z > Z95,
            check: "check the lid or cover, the insulation and any open drain or vent".to_owned(),
        });
    }
    out
}

/// Whole minutes to read, as many as `count`, for the tightest delivered-fraction interval,
/// selected via [`fs_uq::experimental_design::select_experiments`] over every whole minute of the
/// fitted full-input heat-up.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Whole reading minutes selected in ascending order.
    pub minutes: Vec<f64>,
    /// Expected standard deviation of `delivered_fraction` from the selected readings.
    pub sd_fraction: f64,
    /// Total reading span [s] (`last_minute * 60.0`).
    pub total_time_s: f64,
}

/// Side-by-side comparison of candidate heat-up reading plans at identical total reading time
/// and reading count.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanComparison {
    /// Shared total reading duration [s].
    pub total_time_s: f64,
    /// Shared reading count.
    pub reading_count: usize,
    /// `fs-uq::select_experiments` D-optimal plan.
    pub oed_plan: Plan,
    /// Uniformly spaced baseline over the same `[0, total_time_s]` span.
    pub uniform_plan: Plan,
    /// Legacy greedy pair+addition baseline over the same `[0, total_time_s]` span.
    pub legacy_greedy_plan: Plan,
}

/// Multi-reading protocol designed with [`fs_uq::experimental_design::select_experiments`] using
/// indivisible [`ExperimentGroup`]s (`heating-heatup`, `post-thermostat-cycle`,
/// `switch-off-cooldown`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProtocolPlan {
    /// Selected indivisible protocol group names in greedy selection order.
    pub selected_groups: Vec<String>,
    /// Chronological reading minutes across all selected groups.
    pub minutes: Vec<f64>,
    /// Total protocol duration [s].
    pub total_time_s: f64,
    /// Parameters rendered identifiable by the selected groups.
    pub freed_params: Vec<Param>,
    /// Regularized log-determinant gain reported by `select_experiments`.
    pub log_determinant_gain: f64,
    /// Expected marginal standard deviation for each identifiable parameter.
    pub sd_by_param: Vec<(Param, f64)>,
    /// Underlying `fs-uq` experiment-design report.
    pub design_report: ExperimentDesignReport,
}

fn eval_heatup_plan_sd(
    rows: &[([f64; 2], f64, f64)],
    chosen: &[usize],
    model_k: f64,
    t_start: f64,
) -> Option<f64> {
    let mut a = [[0.0_f64; 2]; 2];
    for &i in chosen {
        let (j, s, _) = rows[i];
        for k in 0..2 {
            for l in 0..2 {
                a[k][l] += j[k] * j[l] / (s * s);
            }
        }
    }
    let d = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    if !(d > 0.0 && d.is_finite()) {
        return None;
    }
    let cov = [[a[1][1] / d, -a[0][1] / d], [-a[1][0] / d, a[0][0] / d]];
    let top_rise = chosen
        .iter()
        .map(|&i| rows[i].2 - t_start)
        .fold(0.0, f64::max);
    let mut b = [0.0_f64; 2];
    if top_rise > 0.0 && model_k > 0.0 {
        for &i in chosen {
            let (j, s, y) = rows[i];
            let rho = ((y - t_start) / top_rise).clamp(0.0, 1.0);
            for k in 0..2 {
                b[k] += j[k] * rho / (s * s);
            }
        }
    }
    let g0 = cov[0][0] * b[0] + cov[0][1] * b[1];
    Some((cov[0][0] + model_k * model_k * g0 * g0).sqrt())
}

fn heatup_candidates_and_rows(
    app: &Appliance,
    cond: &Conditions,
    noise: &Noise,
    theta: Params,
    span_cap_s: f64,
) -> Result<(Vec<f64>, Vec<([f64; 2], f64, f64)>), String> {
    let top = app.top_k(cond.p_pa)? - 2.0 * noise.probe_k;
    let span = span_cap_s.clamp(2.0 * FIRST_MINUTE_S, MAX_S);
    let base = trace(app, cond, &theta, span)?;
    let end = (0..base.temps_k.len())
        .find(|&k| base.temps_k[k] >= top)
        .map_or(span, |k| k as f64 * STEP_S)
        .min(span);
    let candidates: Vec<f64> = (0..=(end / 60.0).floor() as usize)
        .map(|m| m as f64 * 60.0)
        .collect();
    if candidates.len() < 2 {
        return Err("the heat-up is over within a minute: no reading plan".to_owned());
    }
    let shifted = |prm: Param| -> Result<Trace, String> {
        let mut t = theta;
        prm.set(&mut t, prm.get(&theta) + prm.fd_step());
        trace(app, cond, &t, end)
    };
    let (tf, t0) = (shifted(Param::Fraction)?, shifted(Param::StartK)?);
    let rows: Vec<([f64; 2], f64, f64)> = candidates
        .iter()
        .map(|&t| {
            let (y, slope) = base.at(t);
            (
                [
                    (tf.at(t).0 - y) / Param::Fraction.fd_step(),
                    (t0.at(t).0 - y) / Param::StartK.fd_step(),
                ],
                noise.probe_k.hypot(slope * noise.clock_s),
                y,
            )
        })
        .collect();
    Ok((candidates, rows))
}

fn select_heatup_via_fs_uq(
    candidates: &[f64],
    rows: &[([f64; 2], f64, f64)],
    count: usize,
) -> Result<Vec<usize>, String> {
    // Limit to 64 groups (fs-uq ExperimentDesignConfig cap) by evenly subsampling if ever longer.
    let stride = (candidates.len() / 64).max(1);
    let mut index_map = Vec::new();
    let mut groups = Vec::new();
    for (idx, (&t_s, &(j, s, _))) in candidates.iter().zip(rows).enumerate().step_by(stride) {
        if groups.len() == 64 {
            break;
        }
        let minute = (t_s / 60.0).round() as usize;
        index_map.push(idx);
        groups.push(ExperimentGroup {
            name: format!("heat-up-min-{minute}"),
            rows: vec![vec![j[0] / s, j[1] / s]],
        });
    }
    let want = count.min(groups.len()).max(2.min(groups.len()));
    let config = ExperimentDesignConfig {
        parameters: 2,
        maximum_selected: want,
        ridge_precision: 1.0e-6,
        maximum_factorizations: 4096,
    };
    let report = select_experiments(&groups, config, || false)
        .map_err(|e| format!("reading plan OED: {e}"))?;
    let mut chosen: Vec<usize> = report.selected.into_iter().map(|g| index_map[g]).collect();
    chosen.sort_unstable();
    Ok(chosen)
}

fn reading_plan(
    app: &Appliance,
    cond: &Conditions,
    noise: &Noise,
    fit: &Fit,
    count: usize,
    last_heating_s: f64,
) -> Result<Plan, String> {
    let theta = fit.params;
    let span = (2.0 * last_heating_s).clamp(2.0 * FIRST_MINUTE_S, MAX_S);
    let (candidates, rows) = heatup_candidates_and_rows(app, cond, noise, theta, span)?;
    let chosen = select_heatup_via_fs_uq(&candidates, &rows, count)?;
    let sd_fraction = eval_heatup_plan_sd(&rows, &chosen, noise.model_k, theta.start_k)
        .ok_or_else(|| "no reading plan separates the input from the start".to_owned())?;
    let minutes: Vec<f64> = chosen.iter().map(|&i| candidates[i] / 60.0).collect();
    let total_time_s = minutes.last().copied().unwrap_or(0.0) * 60.0;
    Ok(Plan {
        minutes,
        sd_fraction,
        total_time_s,
    })
}

/// Compare the `fs-uq::select_experiments` heat-up reading plan against both uniform spacing and
/// the legacy greedy D-optimal baseline at **equal total reading time** and reading count.
///
/// # Errors
/// Heat-up shorter than one minute or singular candidate sensitivity matrix.
pub fn compare_heatup_plans_at_equal_time(
    app: &Appliance,
    cond: &Conditions,
    noise: &Noise,
    fit: &Fit,
    count: usize,
    total_time_s: f64,
) -> Result<PlanComparison, String> {
    let theta = fit.params;
    let (candidates, rows) = heatup_candidates_and_rows(app, cond, noise, theta, total_time_s)?;
    let n_cand = candidates.len();
    let want = count.min(n_cand).max(2);

    // 1. fs-uq::select_experiments OED plan
    let oed_idx = select_heatup_via_fs_uq(&candidates, &rows, want)?;
    let oed_sd = eval_heatup_plan_sd(&rows, &oed_idx, 0.0, theta.start_k)
        .ok_or_else(|| "OED plan singular".to_owned())?;
    let oed_minutes: Vec<f64> = oed_idx.iter().map(|&i| candidates[i] / 60.0).collect();
    let actual_total_s = candidates[n_cand - 1];

    // 2. Uniformly spaced baseline spanning [0, actual_total_s]
    let mut uniform_idx: Vec<usize> = (0..want)
        .map(|k| ((k * (n_cand - 1)) as f64 / (want - 1) as f64).round() as usize)
        .collect();
    uniform_idx.sort_unstable();
    uniform_idx.dedup();
    for i in 0..n_cand {
        if uniform_idx.len() >= want {
            break;
        }
        if !uniform_idx.contains(&i) {
            uniform_idx.push(i);
        }
    }
    uniform_idx.sort_unstable();
    let uniform_sd = eval_heatup_plan_sd(&rows, &uniform_idx, 0.0, theta.start_k)
        .ok_or_else(|| "uniform plan singular".to_owned())?;

    // 3. Legacy greedy pair+addition baseline over the same candidates
    let info2 = |set: &[usize]| {
        let mut a = [[0.0_f64; 2]; 2];
        for &i in set {
            let (j, s, _) = rows[i];
            for k in 0..2 {
                for l in 0..2 {
                    a[k][l] += j[k] * j[l] / (s * s);
                }
            }
        }
        a
    };
    let det2 = |a: [[f64; 2]; 2]| a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let mut best = (0usize, 1usize, f64::NEG_INFINITY);
    for i in 0..n_cand {
        for j in (i + 1)..n_cand {
            let d = det2(info2(&[i, j]));
            if d > best.2 {
                best = (i, j, d);
            }
        }
    }
    let mut legacy_idx = vec![best.0, best.1];
    while legacy_idx.len() < want {
        let mut pick = (usize::MAX, f64::NEG_INFINITY);
        for i in (0..n_cand).filter(|i| !legacy_idx.contains(i)) {
            let mut s = legacy_idx.clone();
            s.push(i);
            let d = det2(info2(&s));
            if d > pick.1 {
                pick = (i, d);
            }
        }
        legacy_idx.push(pick.0);
    }
    legacy_idx.sort_unstable();
    let legacy_sd = eval_heatup_plan_sd(&rows, &legacy_idx, 0.0, theta.start_k)
        .ok_or_else(|| "legacy greedy plan singular".to_owned())?;

    Ok(PlanComparison {
        total_time_s: actual_total_s,
        reading_count: want,
        oed_plan: Plan {
            minutes: oed_minutes,
            sd_fraction: oed_sd,
            total_time_s: actual_total_s,
        },
        uniform_plan: Plan {
            minutes: uniform_idx.iter().map(|&i| candidates[i] / 60.0).collect(),
            sd_fraction: uniform_sd,
            total_time_s: actual_total_s,
        },
        legacy_greedy_plan: Plan {
            minutes: legacy_idx.iter().map(|&i| candidates[i] / 60.0).collect(),
            sd_fraction: legacy_sd,
            total_time_s: actual_total_s,
        },
    })
}

/// Design a multi-reading checkup protocol using [`select_experiments`] over indivisible
/// [`ExperimentGroup`]s:
/// - `heating-heatup`: full-input readings pinning `(Fraction, StartK)`,
/// - `post-thermostat-cycle`: two readings after first thermostat opening freeing `OffsetK`
///   (fryers),
/// - `switch-off-cooldown`: switch-off plus two cool-down readings freeing `LossScale`.
///
/// # Errors
/// Invalid duration, missing switch-off/thermostat phase when requested, or model/OED refusal.
pub fn protocol_reading_plan(
    app: &Appliance,
    cond: &Conditions,
    noise: &CorrelatedCheckupNoise,
    theta: Params,
    total_time_s: f64,
    max_groups: usize,
) -> Result<ProtocolPlan, String> {
    if !(total_time_s.is_finite() && total_time_s >= 2.0 * FIRST_MINUTE_S && total_time_s <= MAX_S)
    {
        return Err(format!(
            "protocol total_time_s {total_time_s} must lie in [120, {MAX_S}]"
        ));
    }
    let is_fryer = matches!(app, Appliance::Fryer { .. });
    let params = if is_fryer {
        vec![
            Param::Fraction,
            Param::StartK,
            Param::LossScale,
            Param::OffsetK,
        ]
    } else {
        vec![Param::Fraction, Param::StartK, Param::LossScale]
    };
    let n_p = params.len();
    let pad = if is_fryer { CYCLE_WINDOW_S } else { 0.0 };
    let base = trace(app, cond, &theta, (total_time_s + pad).min(MAX_S))?;
    let reading_noise = noise.as_reading_noise();
    let off = cond.off_s.unwrap_or(f64::INFINITY);

    let shifted: Vec<Trace> = params
        .iter()
        .map(|&prm| {
            let mut t = theta;
            prm.set(&mut t, prm.get(&theta) + prm.fd_step());
            trace(app, cond, &t, (total_time_s + pad).min(MAX_S))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let row_at = |t_s: f64| -> Vec<f64> {
        let (y0, sig) = base.reading(t_s, off, &reading_noise);
        params
            .iter()
            .zip(&shifted)
            .map(|(&prm, tr)| {
                let (y1, _) = tr.reading(t_s, off, &reading_noise);
                (y1 - y0) / (prm.fd_step() * sig)
            })
            .collect()
    };

    // Build indivisible multi-reading ExperimentGroups within total_time_s.
    let top_k = app.top_k(cond.p_pa)? - 2.0 * noise.probe_k;
    let heat_end = (0..base.temps_k.len())
        .find(|&k| base.temps_k[k] >= top_k)
        .map_or(total_time_s.min(off), |k| (k as f64 * STEP_S).min(off))
        .min(total_time_s);
    let heat_end_min = (heat_end / 60.0).floor().max(2.0);
    let heat_times = vec![
        0.0,
        (0.5 * heat_end_min).round() * 60.0,
        heat_end_min * 60.0,
    ];

    let mut group_times: Vec<(String, Vec<f64>)> = vec![("heating-heatup".to_owned(), heat_times)];

    if is_fryer
        && let Some(open_s) = base.first_open_s
        && open_s + 120.0 < off.min(total_time_s)
    {
        let t1 = ((open_s + 60.0) / 60.0).ceil() * 60.0;
        let t2 = (t1 + 120.0).min(off - 60.0).min(total_time_s);
        if t2 > t1 {
            group_times.push(("post-thermostat-cycle".to_owned(), vec![t1, t2]));
        }
    }

    if off < total_time_s - 120.0 {
        let c1 = ((off + 0.5 * (total_time_s - off)) / 60.0).round() * 60.0;
        let c2 = (total_time_s / 60.0).floor() * 60.0;
        if c1 > off && c2 > c1 {
            group_times.push(("switch-off-cooldown".to_owned(), vec![c1, c2]));
        }
    }

    let groups: Vec<ExperimentGroup> = group_times
        .iter()
        .map(|(name, times)| ExperimentGroup {
            name: name.clone(),
            rows: times.iter().map(|&t| row_at(t)).collect(),
        })
        .collect();
    let config = ExperimentDesignConfig {
        parameters: n_p,
        maximum_selected: max_groups.clamp(1, groups.len()),
        ridge_precision: 1.0e-4,
        maximum_factorizations: 4096,
    };
    let design_report =
        select_experiments(&groups, config, || false).map_err(|e| format!("protocol OED: {e}"))?;

    let mut selected_groups = Vec::new();
    let mut minutes = Vec::new();
    let mut info = vec![vec![0.0_f64; n_p]; n_p];
    for &gi in &design_report.selected {
        selected_groups.push(group_times[gi].0.clone());
        for &t in &group_times[gi].1 {
            minutes.push(t / 60.0);
        }
        for row in &groups[gi].rows {
            for k in 0..n_p {
                for l in 0..n_p {
                    info[k][l] += row[k] * row[l];
                }
            }
        }
    }
    minutes.sort_by(f64::total_cmp);
    minutes.dedup();

    // Parameters with non-trivial Fisher information are freed by the selected protocol.
    let mut freed_idx = Vec::new();
    for k in 0..n_p {
        if info[k][k] > 1.0e-8 {
            freed_idx.push(k);
        }
    }
    let freed_params: Vec<Param> = freed_idx.iter().map(|&k| params[k]).collect();
    let mut sub = vec![vec![0.0_f64; freed_idx.len()]; freed_idx.len()];
    for (r, &kr) in freed_idx.iter().enumerate() {
        for (c, &kc) in freed_idx.iter().enumerate() {
            sub[r][c] = info[kr][kc];
        }
    }
    let sd_by_param = if let Some(cov) = invert(&sub) {
        freed_idx
            .iter()
            .enumerate()
            .map(|(i, &k)| (params[k], cov[i][i].max(0.0).sqrt()))
            .collect()
    } else {
        freed_idx
            .iter()
            .map(|&k| (params[k], f64::INFINITY))
            .collect()
    };

    Ok(ProtocolPlan {
        selected_groups,
        minutes,
        total_time_s,
        freed_params,
        log_determinant_gain: design_report.log_determinant_gain,
        sd_by_param,
        design_report,
    })
}

// ---------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------

/// The operator's numbers a cost a year needs.
#[derive(Debug, Clone, PartialEq)]
struct Operation {
    tariff: Option<Tariff>,
    preheats_per_year: Option<f64>,
    day_type: Option<String>,
    preheat_at_s: Option<f64>,
}

/// A parsed checkup: the spec and the readings.
#[derive(Debug, Clone, PartialEq)]
pub struct Checkup {
    /// The appliance's id.
    pub appliance_id: String,
    /// The appliance.
    pub appliance: Appliance,
    /// Room, pressure and switch-off.
    pub conditions: Conditions,
    /// The readings, in time order.
    pub readings: Vec<Reading>,
    /// Their uncertainties (probe and clock; `model_k == 0.0` so locked holdout residuals never
    /// enter the operational fit or interval).
    pub noise: Noise,
    /// Report-only holdout grade residuals attached solely for reporting.
    pub grade_residuals: Vec<GradeResidual>,
    /// When the appliance was switched on, as written.
    pub started_utc: String,
    /// The same, in seconds since 1970.
    pub started_epoch_s: u64,
    /// Whether the readings are in Fahrenheit.
    pub fahrenheit: bool,
    standard_load: Option<FoodLoad>,
    operation: Option<Operation>,
}

fn opt_f64(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    p: &str,
    lo: f64,
    hi: f64,
) -> Result<Option<f64>, String> {
    match field(m, key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(_) => num_in(m, key, p, lo, hi).map(Some),
    }
}

/// Seconds since 1970 of a `YYYY-MM-DDTHH:MM:SSZ` time.
fn epoch_s(utc: &str) -> Result<u64, String> {
    let bad = || format!("started_utc {utc:?} must read YYYY-MM-DDTHH:MM:SSZ");
    let b = utc.as_bytes();
    if !(b.len() == 20
        && b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b'T'
        && b[13] == b':'
        && b[16] == b':'
        && b[19] == b'Z')
    {
        return Err(bad());
    }
    let n = |a: usize, z: usize| -> Result<i64, String> {
        utc.get(a..z)
            .filter(|s| s.bytes().all(|c| c.is_ascii_digit()))
            .and_then(|s| s.parse().ok())
            .ok_or_else(bad)
    };
    let (y, mo, d, h, mi, s) = (
        n(0, 4)?,
        n(5, 7)?,
        n(8, 10)?,
        n(11, 13)?,
        n(14, 16)?,
        n(17, 19)?,
    );
    if !(y >= 1970
        && (1..=12).contains(&mo)
        && (1..=31).contains(&d)
        && h < 24
        && mi < 60
        && s < 60)
    {
        return Err(bad());
    }
    // Days from civil (proleptic Gregorian).
    let yy = if mo <= 2 { y - 1 } else { y };
    let era = yy.div_euclid(400);
    let yoe = yy - era * 400;
    let mp = (mo + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    u64::try_from(days * 86_400 + h * 3_600 + mi * 60 + s).map_err(|_| bad())
}

/// Parse a checkup's spec and readings; food cards are found by walking up from `card_dir`.
///
/// # Errors
/// A refusal naming the field at fault.
pub fn parse_checkup(
    spec_text: &str,
    readings_text: &str,
    card_dir: &Path,
) -> Result<Checkup, String> {
    let spec = parse_canonical_json(spec_text).map_err(|e| format!("spec JSON: {e}"))?;
    let sm = obj_of(&spec, "spec")?;
    if str_in(sm, "schema", "spec")? != CHECKUP_SPEC_SCHEMA {
        return Err(format!("spec.schema must be {CHECKUP_SPEC_SCHEMA}"));
    }
    only_fields(
        sm,
        "spec",
        &[
            "schema",
            "appliance_id",
            "elevation_m",
            "elements",
            "model",
            "standard_load",
            "operation",
        ],
    )?;
    let appliance_id = str_in(sm, "appliance_id", "spec")?.to_owned();
    if appliance_id.is_empty()
        || !appliance_id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
    {
        return Err("spec.appliance_id must be letters, digits, '-' and '_'".to_owned());
    }
    let elevation_m = num_in(sm, "elevation_m", "spec", -500.0, 6_000.0)?;
    let p_pa = barometric_pressure_pa(elevation_m).map_err(|e| format!("spec.elevation_m: {e}"))?;
    let elements = opt_f64(sm, "elements", "spec", 1.0, 64.0)?;
    if elements.is_some_and(|e| e.fract() != 0.0) {
        return Err("spec.elements must be a whole number".to_owned());
    }
    let day = parse_appliance("spec.model", req(sm, "model", "spec")?)?;
    let appliance = Appliance::from_day(day, elements.map(|e| e as usize))
        .map_err(|e| format!("spec.model: {e}"))?;
    if elements.is_some() && !matches!(appliance, Appliance::Fryer { .. }) {
        return Err("spec.elements is for a fryer's heating elements".to_owned());
    }
    let standard_load = match field(sm, "standard_load") {
        None | Some(JsonValue::Null) => None,
        Some(v) => {
            let p = "spec.standard_load";
            if !matches!(appliance, Appliance::Fryer { .. }) {
                return Err(format!("{p} is a fryer's load"));
            }
            let m = obj_of(v, p)?;
            refuse_fry_h(m, p)?;
            only_fields(m, p, &["food", "mass_kg", "t0_k", "duration_s"])?;
            let mut cards: crate::json_read::SmallMap<String, FoodCard> =
                crate::json_read::SmallMap::new();
            Some(FoodLoad {
                at_s: 0.0,
                duration_s: num_in(m, "duration_s", p, 1.0, 3_600.0)?,
                basket: 0,
                food: parse_food(
                    req(m, "food", p)?,
                    &format!("{p}.food"),
                    &mut cards,
                    card_dir,
                )?,
                mass_kg: num_in(m, "mass_kg", p, 1.0e-3, 50.0)?,
                t0_k: num_in(m, "t0_k", p, 200.0, 400.0)?,
            })
        }
    };
    let operation = match field(sm, "operation") {
        None | Some(JsonValue::Null) => None,
        Some(v) => {
            let p = "spec.operation";
            let m = obj_of(v, p)?;
            only_fields(
                m,
                p,
                &["tariff", "preheats_per_year", "day_type", "preheat_at_s"],
            )?;
            Some(Operation {
                tariff: match field(m, "tariff") {
                    None | Some(JsonValue::Null) => None,
                    Some(t) => Some(parse_tariff(t)?),
                },
                preheats_per_year: opt_f64(m, "preheats_per_year", p, 0.0, 10_000.0)?,
                day_type: match field(m, "day_type") {
                    None | Some(JsonValue::Null) => None,
                    Some(_) => Some(str_in(m, "day_type", p)?.to_owned()),
                },
                preheat_at_s: opt_f64(m, "preheat_at_s", p, 0.0, DAY_S)?,
            })
        }
    };

    let rd = parse_canonical_json(readings_text).map_err(|e| format!("readings JSON: {e}"))?;
    let p = "readings";
    let rm = obj_of(&rd, p)?;
    if str_in(rm, "schema", p)? != CHECKUP_READINGS_SCHEMA {
        return Err(format!("readings.schema must be {CHECKUP_READINGS_SCHEMA}"));
    }
    only_fields(
        rm,
        p,
        &[
            "schema",
            "test",
            "started_utc",
            "unit",
            "room",
            "probe_sigma",
            "clock_sigma_s",
            "switched_off_min",
            "readings",
        ],
    )?;
    match str_in(rm, "test", p)? {
        t if t == appliance.test() => {}
        "cold-oil-preheat" | "water-heat-up" => {
            return Err(format!(
                "readings.test must be {} for a {} model",
                appliance.test(),
                appliance.family()
            ));
        }
        other => {
            return Err(format!(
                "readings.test {other:?} has no graded model to run backwards yet (cold-oil-preheat \
                 for a fryer, water-heat-up for a hob)"
            ));
        }
    }
    let started_utc = str_in(rm, "started_utc", p)?.to_owned();
    let started_epoch_s = epoch_s(&started_utc)?;
    let fahrenheit = match str_in(rm, "unit", p)? {
        "F" => true,
        "C" => false,
        other => return Err(format!("readings.unit {other:?} is not F or C")),
    };
    let to_k = |v: f64| if fahrenheit { f_to_k(v) } else { v + 273.15 };
    let per_k = if fahrenheit { 1.0 / 1.8 } else { 1.0 };
    let room_k = to_k(num_in(rm, "room", p, -40.0, 140.0)?);
    let probe_k = num_in(rm, "probe_sigma", p, 1.0e-3, 50.0)? * per_k;
    let clock_s = num_in(rm, "clock_sigma_s", p, 0.0, 600.0)?;
    let off_s = opt_f64(rm, "switched_off_min", p, 0.0, MAX_S / 60.0)?.map(|m| m * 60.0);
    let JsonValue::Array(items) = req(rm, "readings", p)? else {
        return Err("readings.readings must be an array".to_owned());
    };
    let readings = items
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let ip = format!("readings.readings[{i}]");
            let m = obj_of(v, &ip)?;
            only_fields(m, &ip, &["min", "temp"])?;
            Ok(Reading {
                t_s: num_in(m, "min", &ip, 0.0, MAX_S / 60.0)? * 60.0,
                temp_k: to_k(num_in(m, "temp", &ip, -100.0, 800.0)?),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let grade_residuals =
        GradeResidual::for_family_metric(appliance.family(), appliance.graded_metric());
    Ok(Checkup {
        appliance_id,
        appliance,
        conditions: Conditions {
            room_k,
            p_pa,
            off_s,
        },
        readings,
        noise: Noise {
            probe_k,
            clock_s,
            model_k: 0.0,
        },
        grade_residuals,
        started_utc,
        started_epoch_s,
        fahrenheit,
        standard_load,
        operation,
    })
}

// ---------------------------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------------------------

fn estimate_json(e: &Estimate, scale: f64, offset: f64) -> JsonValue {
    object(vec![
        ("value", num(e.value * scale + offset)),
        ("sd", num(e.sd * scale.abs())),
        ("sd_readings", num(e.sd_readings * scale.abs())),
        ("lo95", num(e.lo95() * scale + offset)),
        ("hi95", num(e.hi95() * scale + offset)),
    ])
}

fn cause_json(c: &Cause) -> JsonValue {
    object(vec![
        ("cause", text(&c.cause)),
        ("fraction", c.fraction.map_or(JsonValue::Null, num)),
        ("z", c.z.map_or(JsonValue::Null, num)),
        ("fits", JsonValue::Bool(c.fits)),
        ("check", text(&c.check)),
    ])
}

/// The cost of one preheat's input under `op`'s tariff, when it has what the cost needs.
fn preheat_cost(app: &Appliance, op: &Operation, run: &HeatUpRun) -> Option<f64> {
    let tariff = op.tariff.as_ref()?;
    match app {
        Appliance::GasHob { .. } => Some(run.input_j() / THERM_J * tariff.gas_per_therm),
        _ if tariff.tou.is_empty() => Some(run.input_j() / 3.6e6 * tariff.energy_per_kwh),
        _ => {
            let (day_type, at) = (op.day_type.as_deref()?, op.preheat_at_s?);
            let steps = (DAY_S / STEP_S) as usize;
            let mut kw = vec![0.0; steps];
            let first = (at / STEP_S) as usize;
            for (k, w) in run.input_w.iter().enumerate() {
                if let Some(slot) = kw.get_mut((first + k) % steps) {
                    *slot += w / 1_000.0;
                }
            }
            Some(tariff.energy_cost(day_type, &kw, STEP_S))
        }
    }
}

struct Outcome {
    report: JsonValue,
    html: String,
    observations: JsonValue,
    fraction: Estimate,
    with_model: Estimate,
    top_cause: String,
}

#[allow(clippy::too_many_lines)]
fn checkup_report(c: &Checkup, digests: [String; 2]) -> Result<Outcome, String> {
    let app = &c.appliance;
    let cond = &c.conditions;
    // Shared start-temperature / zero-point probe tolerance (0.25 * probe_sigma) enters the
    // correlated measurement covariance; locked holdout grade residuals never enter.
    let corr_noise = CorrelatedCheckupNoise::from_probe_tolerance(
        c.noise.probe_k,
        c.noise.clock_s,
        0.25 * c.noise.probe_k,
    )?;
    let correlated = fit_correlated(app, cond, &c.readings, &corr_noise)?;
    let fit = correlated.fit;
    let f = *fit.fraction();
    let nameplate = app.nameplate_w();
    let (tf, unit) = if c.fahrenheit {
        (k_to_f as fn(f64) -> f64, "F")
    } else {
        ((|k: f64| k - 273.15) as fn(f64) -> f64, "C")
    };
    let per_k = if c.fahrenheit { 1.8 } else { 1.0 };
    let model_sd = model_sd(app, &fit);
    let with_model = Estimate {
        sd: f.sd.hypot(model_sd.unwrap_or(0.0)),
        ..f
    };
    let causes = causes(app, &fit, model_sd.unwrap_or(0.0));
    let findings = findings(&fit);
    let mut not_computed: Vec<String> = Vec::new();
    if model_sd.is_none() {
        not_computed.push(
            "the model's own error in the delivered fraction: no published test grades this heat-up"
                .to_owned(),
        );
    }
    if matches!(app, Appliance::Fryer { elements: None, .. }) {
        not_computed.push("open elements as a cause: needs spec.elements".to_owned());
    }

    // Consequences: a cold start in this room to the ready band (fryer) or to the last reading
    // taken at full input (hob), at the fit and at nameplate.
    let (heating, _) = heating_readings(app, cond, &c.readings, &c.noise)?;
    let heating_top = heating.last().map_or(cond.room_k, |r| r.temp_k);
    let nominal = Params::nominal(cond.room_k);
    let fitted = Params {
        start_k: cond.room_k,
        ..fit.params
    };
    let target = |p: &Params| match app {
        Appliance::Fryer { spec, .. } => {
            spec.setpoint_k + p.offset_k - 0.5 * spec.thermostat_differential_k
        }
        _ => heating_top.min(app.top_k(cond.p_pa).unwrap_or(heating_top) - 0.01),
    };
    let mut consequences = Vec::new();
    let mut extra_min = None;
    match (
        heat_to(app, cond, &nominal, target(&nominal)),
        heat_to(app, cond, &fitted, target(&fitted)),
    ) {
        (Ok(nom), Ok(fit_run)) => {
            let bumped = Params {
                fraction: fitted.fraction + f.sd,
                ..fitted
            };
            let slope = heat_to(app, cond, &bumped, target(&bumped))
                .map(|b| (b.time_s - fit_run.time_s) / f.sd)
                .ok();
            let extra = (fit_run.time_s - nom.time_s) / 60.0;
            extra_min = Some(extra);
            let mut fields = vec![
                ("to", text(&format!("{:.1} {unit}", tf(target(&fitted))))),
                ("nameplate_min", num(nom.time_s / 60.0)),
                ("fitted_min", num(fit_run.time_s / 60.0)),
                ("extra_min", num(extra)),
            ];
            if let Some(s) = slope {
                let half = Z95 * (s * f.sd).abs() / 60.0;
                fields.push(("extra_lo95_min", num(extra - half)));
                fields.push(("extra_hi95_min", num(extra + half)));
            }
            consequences.push(("preheat", object(fields)));
            match &c.operation {
                Some(op) => {
                    let per_year = op.preheats_per_year;
                    let costs = (preheat_cost(app, op, &nom), preheat_cost(app, op, &fit_run));
                    let mut fields = Vec::new();
                    if let Some(n) = per_year {
                        fields.push(("preheats", num(n)));
                        fields.push(("extra_hours", num(n * extra / 60.0)));
                    } else {
                        not_computed
                            .push("time a year: needs spec.operation.preheats_per_year".to_owned());
                    }
                    match (per_year, costs, op.tariff.as_ref()) {
                        (Some(n), (Some(a), Some(b)), Some(t)) => {
                            fields.push(("preheat_energy_cost_delta", num(n * (b - a))));
                            fields.push(("currency", text(&t.currency)));
                        }
                        (_, _, None) => {
                            not_computed.push("cost a year: needs spec.operation.tariff".to_owned())
                        }
                        _ => not_computed.push(
                            "cost a year: needs spec.operation.preheats_per_year, and for a \
                             time-of-use tariff day_type and preheat_at_s"
                                .to_owned(),
                        ),
                    }
                    if !fields.is_empty() {
                        consequences.push(("per_year", object(fields)));
                    }
                }
                None => not_computed.push(
                    "time and cost a year: needs spec.operation (preheats_per_year, tariff)"
                        .to_owned(),
                ),
            }
        }
        (Err(e), _) | (_, Err(e)) => not_computed.push(format!("preheat minutes: {e}")),
    }
    if let Appliance::Fryer { spec, .. } = app {
        match &c.standard_load {
            Some(load) => match (
                recovery_s(spec, cond, &nominal, load),
                recovery_s(spec, cond, &fitted, load),
            ) {
                (Ok(a), Ok(b)) => consequences.push((
                    "recovery",
                    object(vec![
                        ("nameplate_s", num(a)),
                        ("fitted_s", num(b)),
                        ("extra_s", num(b - a)),
                    ]),
                )),
                (Err(e), _) | (_, Err(e)) => not_computed.push(format!("recovery seconds: {e}")),
            },
            None => not_computed
                .push("recovery seconds per standard load: needs spec.standard_load".to_owned()),
        }
    }

    let last_heating = heating.last().map_or(0.0, |r| r.t_s);
    let plan = reading_plan(
        app,
        cond,
        &c.noise,
        &fit,
        heating.len().max(2),
        last_heating,
    );
    if let Err(e) = &plan {
        not_computed.push(format!("reading plan: {e}"));
    }

    let records = observation_records(app, &fit, &c.readings, &c.appliance_id, c.started_epoch_s);
    let observations = object(vec![
        ("schema", text(CHECKUP_OBSERVATIONS_SCHEMA)),
        ("appliance_id", text(&c.appliance_id)),
        (
            "observations",
            JsonValue::Array(
                records
                    .iter()
                    .map(|r| {
                        object(vec![
                            ("observation_id", text(&r.observation_id)),
                            ("timestamp_epoch_s", num(r.timestamp_epoch_s as f64)),
                            ("trust_tier", text(r.trust_tier.as_str())),
                            ("sensor_kind", text("appliance_probe_thermometer")),
                            ("parameter_target", text(r.parameter_target.as_str())),
                            ("measured_value", num(r.measured_value)),
                            ("predicted_baseline_value", num(r.predicted_baseline_value)),
                            ("sensitivity_dh_dtheta", num(r.sensitivity_dh_dtheta)),
                            ("measurement_noise_std", num(r.measurement_noise_std)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ]);

    let basis = basis_at("checkup", app.grade_family(), &app.envelope_point());
    let mut fit_fields = vec![
        ("delivered_fraction", estimate_json(&f, 1.0, 0.0)),
        ("delivered_w", estimate_json(&f, nameplate, 0.0)),
    ];
    for e in &fit.estimates[1..] {
        let (name, json) = match e.param {
            Param::StartK => ("start_k", estimate_json(e, 1.0, 0.0)),
            Param::LossScale => ("loss_multiplier", estimate_json(e, 1.0, 0.0)),
            Param::OffsetK => ("thermostat_offset_k", estimate_json(e, 1.0, 0.0)),
            Param::Fraction => continue,
        };
        fit_fields.push((name, json));
    }
    fit_fields.extend([
        (
            "held",
            JsonValue::Array(
                fit.held
                    .iter()
                    .map(|h| {
                        object(vec![
                            ("parameter", text(h.param.name())),
                            ("value", num(h.value)),
                            ("why", text(&h.why)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "readings",
            JsonValue::Array(
                c.readings
                    .iter()
                    .enumerate()
                    .map(|(i, r)| {
                        object(vec![
                            ("min", num(r.t_s / 60.0)),
                            ("temp_k", num(r.temp_k)),
                            ("predicted_k", num(fit.predicted_k[i])),
                            ("residual_k", num(r.temp_k - fit.predicted_k[i])),
                            ("sigma_k", num(fit.sigma_k[i])),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("chi2", num(fit.chi2)),
        ("dof", num(fit.dof as f64)),
        ("model_error_k", num(fit.model_k)),
        (
            "delivered_fraction_with_model_error",
            object(vec![
                ("sd", num(with_model.sd)),
                ("lo95", num(with_model.lo95())),
                ("hi95", num(with_model.hi95())),
                ("model_sd", model_sd.map_or(JsonValue::Null, num)),
            ]),
        ),
        ("covariance_log", text(&correlated.covariance_log)),
        ("covariance_source", text(&correlated.covariance_source)),
        ("covariance_rho", num(correlated.covariance_rho)),
        ("assimilation_receipt", text(&correlated.receipt_id)),
        (
            "grade_residuals_report_only",
            strings(
                c.grade_residuals
                    .iter()
                    .map(GradeResidual::format_report_line)
                    .collect::<Vec<_>>()
                    .iter()
                    .map(String::as_str),
            ),
        ),
        ("iterations", num(fit.iterations as f64)),
        ("forward_runs", num(fit.forward_runs as f64)),
        ("basis", text(&basis)),
    ]);
    let mut fields = vec![
        ("schema", text(KITCHEN_CHECKUP_SCHEMA)),
        ("authority", text(KITCHEN_RUN_AUTHORITY)),
        ("evidence_color", text("Estimated")),
        (
            "inputs",
            object(vec![
                ("spec_blake3", text(&digests[0])),
                ("readings_blake3", text(&digests[1])),
            ]),
        ),
        (
            "appliance",
            object(vec![
                ("id", text(&c.appliance_id)),
                ("family", text(app.family())),
                ("test", text(app.test())),
                ("nameplate_w", num(nameplate)),
                ("started_utc", text(&c.started_utc)),
            ]),
        ),
        ("fit", object(fit_fields)),
        (
            "causes",
            JsonValue::Array(causes.iter().map(cause_json).collect()),
        ),
        (
            "findings",
            JsonValue::Array(findings.iter().map(cause_json).collect()),
        ),
        ("consequences", object(consequences)),
    ];
    if let Ok(pl) = &plan {
        fields.push((
            "reading_plan",
            object(vec![
                (
                    "minutes",
                    JsonValue::Array(pl.minutes.iter().map(|&m| num(m)).collect()),
                ),
                ("sd_fraction", num(pl.sd_fraction)),
                ("sd_fraction_now", num(f.sd)),
            ]),
        ));
    }
    fields.push(("observations", num(records.len() as f64)));
    fields.push((
        "not_computed",
        strings(not_computed.iter().map(String::as_str)),
    ));
    let report = object(fields);

    // The card.
    let mut h = String::with_capacity(8 * 1024);
    let id = html_escape(&c.appliance_id);
    h.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    h.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    let _ = writeln!(h, "<title>Checkup: {id}</title>");
    let _ = writeln!(h, "<style>{CSS}</style>\n</head>\n<body>\n<main>");
    let _ = writeln!(h, "<header>\n<h1>Checkup: {id}</h1>");
    let _ = writeln!(
        h,
        "<p class=\"authority\">{} &middot; Estimated &middot; {}</p>\n</header>\n<section>",
        html_escape(KITCHEN_RUN_AUTHORITY),
        html_escape(&basis)
    );
    let power = |w: f64| {
        if matches!(app, Appliance::GasHob { .. }) {
            format!("{:.0} Btu/h", w * 3_600.0 / crate::kitchen_appliance::BTU_J)
        } else {
            format!("{:.1} kW", w / 1_000.0)
        }
    };
    let _ = writeln!(
        h,
        "<h2>Delivers {:.0} % of its nameplate</h2>\n<p>{} of {} (95 % interval {:.0}&ndash;{:.0} %), \
         from {} readings of the {} started {}.</p>",
        100.0 * f.value,
        power(f.value * nameplate),
        power(nameplate),
        100.0 * with_model.lo95(),
        100.0 * with_model.hi95(),
        c.readings.len(),
        app.medium(),
        html_escape(&c.started_utc)
    );
    h.push_str(&if model_sd.is_some() {
        format!(
            "<p class=\"meta\">Your readings alone give {:.0}&ndash;{:.0} %. The rest of the interval is the \
             model's own miss on a published test of such an appliance.</p>\n",
            100.0 * f.lo95(),
            100.0 * f.hi95()
        )
    } else {
        "<p class=\"meta\">The interval counts your readings only: no published test says how far the model \
         itself is off.</p>\n"
            .to_owned()
    });
    let top_cause = causes.first().map_or_else(String::new, |c| c.cause.clone());
    if let Some(first) = causes.first() {
        let _ = writeln!(
            h,
            "<h3>Most likely</h3>\n<p>{}. Check: {}.</p>",
            html_escape(&first.cause),
            html_escape(&first.check)
        );
    }
    let others: Vec<String> = causes
        .iter()
        .skip(1)
        .map(|c| {
            format!(
                "{}{}",
                html_escape(&c.cause),
                if c.fits { " (also consistent)" } else { "" }
            )
        })
        .collect();
    if !others.is_empty() {
        h.push_str("<h3>Also checked</h3>\n<ul>\n");
        for o in &others {
            let _ = writeln!(h, "<li>{o}</li>");
        }
        h.push_str("</ul>\n");
    }
    for fd in findings.iter().filter(|x| x.fits) {
        let _ = writeln!(
            h,
            "<p>{}. Check: {}.</p>",
            html_escape(&fd.cause),
            html_escape(&fd.check)
        );
    }
    h.push_str("<h3>What it costs</h3>\n<ul>\n");
    if let Some(extra) = extra_min {
        let _ = writeln!(
            h,
            "<li>Each preheat takes {:.1} min {} than at nameplate.</li>",
            extra.abs(),
            if extra >= 0.0 { "longer" } else { "less" }
        );
    }
    if let Some((_, JsonValue::Object(r))) = consequences_get(&report, "recovery") {
        if let Some(JsonValue::Number(x)) = r.get("extra_s") {
            let _ = writeln!(
                h,
                "<li>Each standard load takes {:.0} s {} to recover.</li>",
                x.abs(),
                if *x >= 0.0 { "longer" } else { "less" }
            );
        }
    }
    if let Some((_, JsonValue::Object(r))) = consequences_get(&report, "per_year") {
        if let Some(JsonValue::Number(x)) = r.get("extra_hours") {
            let _ = writeln!(h, "<li>{x:.0} hours of preheating a year.</li>");
        }
        if let (Some(JsonValue::Number(x)), Some(JsonValue::String(cur))) =
            (r.get("preheat_energy_cost_delta"), r.get("currency"))
        {
            let _ = writeln!(
                h,
                "<li>{x:.0} {} a year in preheat energy.</li>",
                html_escape(cur)
            );
        }
    }
    h.push_str("</ul>\n");
    if !fit.held.is_empty() {
        h.push_str("<h3>Held, not measured</h3>\n<ul>\n");
        for held in &fit.held {
            let _ = writeln!(h, "<li>{}.</li>", html_escape(&held.why));
        }
        h.push_str("</ul>\n");
    }
    if let Ok(pl) = &plan {
        let mins: Vec<String> = pl.minutes.iter().map(|m| format!("{m:.0}")).collect();
        let _ = writeln!(
            h,
            "<h3>Next time</h3>\n<p>Read at minutes {} for &plusmn;{:.1} % instead of &plusmn;{:.1} %.</p>",
            mins.join(", "),
            100.0 * Z95 * pl.sd_fraction,
            100.0 * Z95 * f.sd
        );
    }
    h.push_str("<h3>Readings</h3>\n<div class=\"scroll\"><table>\n");
    let _ = writeln!(
        h,
        "<thead><tr><th>min</th><th>read ({unit})</th><th>model ({unit})</th><th>&plusmn; ({unit})</th></tr></thead>\n<tbody>"
    );
    for (i, r) in c.readings.iter().enumerate() {
        let _ = writeln!(
            h,
            "<tr><td class=\"n\">{:.2}</td><td class=\"n\">{:.1}</td><td class=\"n\">{:.1}</td><td class=\"n\">{:.1}</td></tr>",
            r.t_s / 60.0,
            tf(r.temp_k),
            tf(fit.predicted_k[i]),
            fit.sigma_k[i] * per_k
        );
    }
    h.push_str("</tbody>\n</table></div>\n</section>\n</main>\n</body>\n</html>\n");
    Ok(Outcome {
        report,
        html: h,
        observations,
        fraction: f,
        with_model,
        top_cause,
    })
}

/// The `consequences.<key>` entry of a report.
fn consequences_get<'a>(report: &'a JsonValue, key: &str) -> Option<(&'a str, &'a JsonValue)> {
    let JsonValue::Object(m) = report else {
        return None;
    };
    let Some(JsonValue::Object(c)) = m.get("consequences") else {
        return None;
    };
    c.get_key_value(key).map(|(k, v)| (k.as_str(), v))
}

/// Run the checkup of `spec_text` and `readings_text`; food cards are found by walking up from
/// `card_dir`. Returns the report, the card and the observations.
///
/// # Errors
/// A refusal naming the field or the reason.
pub fn checkup_in(
    spec_text: &str,
    readings_text: &str,
    card_dir: &Path,
) -> Result<(JsonValue, String, JsonValue), String> {
    let digests = [spec_text, readings_text].map(|s| hash_bytes(s.as_bytes()).to_string());
    let c = parse_checkup(spec_text, readings_text, card_dir)?;
    let o = checkup_report(&c, digests)?;
    Ok((o.report, o.html, o.observations))
}

/// Run the CLI `frankensim kitchen-checkup ...` subcommand.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: format!(
                "Usage:\n  {KITCHEN_CHECKUP_USAGE}\n\nFits the input an appliance delivers to timed probe readings of a cold start, names the likely causes of a shortfall and what it costs, and writes {KITCHEN_CHECKUP_FILE}, {KITCHEN_CHECKUP_HTML} and {KITCHEN_CHECKUP_OBSERVATIONS}.\n"
            ),
            stderr: String::new(),
        };
    }
    let [spec_path, readings_path, out_dir] = args else {
        let diag = Diagnostic::new(
            "kitchen-checkup",
            "cli-kitchen-checkup-usage",
            "arguments do not match `kitchen-checkup <spec.json> <readings.json> <out_dir>`",
            KITCHEN_CHECKUP_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };
    let read = |p: &OsString| read_bounded_utf8(Path::new(p));
    let (spec, readings) = match (read(spec_path), read(readings_path)) {
        (Ok(s), Ok(r)) => (s, r),
        (Err(e), _) | (_, Err(e)) => {
            let diag = Diagnostic::new(
                "kitchen-checkup",
                "cli-kitchen-checkup-input",
                e,
                "pass readable UTF-8 files",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let card_dir = Path::new(spec_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let digests = [&spec, &readings].map(|s| hash_bytes(s.as_bytes()).to_string());
    let outcome =
        match parse_checkup(&spec, &readings, card_dir).and_then(|c| checkup_report(&c, digests)) {
            Ok(o) => o,
            Err(e) => {
                let diag = Diagnostic::new(
                    "kitchen-checkup",
                    "kitchen-checkup-refused",
                    e,
                    "fix the named field, or take the readings the reason asks for",
                );
                return refusal(
                    mode,
                    exit::REFUSED,
                    &diag,
                    Some(("kitchen-checkup", "refused", "inputs", None, 1)),
                );
            }
        };
    let (payload, observations) = match (
        write_canonical_json(&outcome.report),
        write_canonical_json(&outcome.observations),
    ) {
        (Ok(p), Ok(o)) => (p, o),
        (Err(e), _) | (_, Err(e)) => {
            let diag = Diagnostic::new(
                "kitchen-checkup",
                "kitchen-checkup-encode",
                e.to_string(),
                "report a bug",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let out_dir = Path::new(out_dir);
    let out_file = out_dir.join(KITCHEN_CHECKUP_FILE);
    let write = |name: &str, bytes: &[u8]| {
        let part = out_dir.join(format!("{name}.part"));
        fs::write(&part, bytes).and_then(|()| fs::rename(&part, out_dir.join(name)))
    };
    let written = fs::create_dir_all(out_dir)
        .and_then(|()| write(KITCHEN_CHECKUP_OBSERVATIONS, observations.as_bytes()))
        .and_then(|()| write(KITCHEN_CHECKUP_HTML, outcome.html.as_bytes()))
        .and_then(|()| write(KITCHEN_CHECKUP_FILE, payload.as_bytes()));
    if let Err(e) = written {
        let diag = Diagnostic::new(
            "kitchen-checkup",
            "cli-kitchen-checkup-io",
            format!("cannot write into `{}`: {e}", out_dir.display()),
            "check output directory permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let digest = hash_bytes(payload.as_bytes()).to_string();
    let f = outcome.fraction;
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(payload.len() + 256);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-checkup\",\"status\":\"ok\",\"authority\":");
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &out_file.to_string_lossy());
            s.push_str(",\"checkup_blake3\":");
            push_json_string(&mut s, &digest);
            s.push_str(",\"checkup\":");
            s.push_str(&payload);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => format!(
            "status=ok\ncommand=kitchen-checkup\nauthority={KITCHEN_RUN_AUTHORITY}\nartifact={}\ncheckup_blake3={digest}\ndelivered_fraction={:.4}\nlo95={:.4}\nhi95={:.4}\nreadings_lo95={:.4}\nreadings_hi95={:.4}\ntop_cause={}\n",
            escape_text(&out_file.to_string_lossy()),
            f.value,
            outcome.with_model.lo95(),
            outcome.with_model.hi95(),
            f.lo95(),
            f.hi95(),
            escape_text(&outcome.top_cause)
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kitchen_appliance::{FRYPOT_SHEET_14GA_M, INCH_M};
    use fs_assimilate::kitchen::{KitchenAssimilationConfig, run_nightly_kitchen_assimilation};
    use fs_multiphase::OilCardV1;

    /// A 17 kW, 50 lb electric fryer on its rated 208 V, as the rush fixtures model one vat.
    fn fryer(element_v: f64, elements: Option<usize>) -> Appliance {
        Appliance::Fryer {
            spec: FryerSpec {
                rated_w: 17_000.0,
                element_rated_v: element_v,
                supply_v: 208.0,
                active_oil_kg: 17.9,
                coldzone_oil_kg: 4.78,
                vat_width_m: 14.0 * INCH_M,
                vat_depth_m: 18.0 * INCH_M,
                vat_height_m: 7.5 * INCH_M,
                setpoint_k: f_to_k(350.0),
                frypot_sheet_m: FRYPOT_SHEET_14GA_M,
                thermostat_differential_k: 4.0 / 1.8,
                sensor_tau_s: 20.0,
                oil: OilCardV1::canola_refined(),
            },
            elements,
        }
    }

    fn room() -> Conditions {
        Conditions {
            room_k: f_to_k(72.0),
            p_pa: 101_325.0,
            off_s: None,
        }
    }

    const TIMES: [f64; 4] = [0.0, 90.0, 180.0, 270.0];

    #[test]
    fn preheat_intervals_cover_the_planted_derate() {
        // 200 seeds over derates of 100, 75 and 67 %: readings at 0, 1.5, 3 and 4.5 min with a
        // 1 F probe and a 3 s clock; the model is the truth, so the interval carries no model
        // error.
        let app = fryer(208.0, None);
        let cond = room();
        let (probe_k, clock_s) = (1.0 / 1.8, 3.0);
        let noise = Noise {
            probe_k,
            clock_s,
            model_k: 0.0,
        };
        let (mut covered, mut total) = (0usize, 0usize);
        for (derate, seeds) in [(1.0, 67u64), (0.75, 67), (0.67, 66)] {
            let truth = Params {
                fraction: derate,
                ..Params::nominal(cond.room_k)
            };
            let mut hits = 0;
            for seed in 0..seeds {
                let readings =
                    synthetic_readings(&app, &cond, &truth, &TIMES, probe_k, clock_s, 9_000 + seed)
                        .expect("synthetic readings");
                let fit = fit(&app, &cond, &readings, &noise).expect("fit");
                let f = fit.fraction();
                if (f.lo95()..=f.hi95()).contains(&derate) {
                    hits += 1;
                }
            }
            eprintln!("case=checkup-coverage derate={derate} seeds={seeds} covered={hits}");
            covered += hits;
            total += seeds as usize;
        }
        eprintln!("case=checkup-coverage-all covered={covered} of={total}");
        assert_eq!(total, 200);
        assert!(
            covered * 10 >= total * 9,
            "{covered} of {total} 95 % intervals cover the planted derate; at least 90 % must"
        );
    }

    #[test]
    fn a_fit_is_deterministic_and_two_readings_hold_the_losses() {
        let app = fryer(208.0, None);
        let cond = room();
        let truth = Params {
            fraction: 0.75,
            ..Params::nominal(cond.room_k)
        };
        let readings =
            synthetic_readings(&app, &cond, &truth, &[0.0, 300.0], 0.3, 2.0, 7).expect("readings");
        let noise = Noise {
            probe_k: 0.3,
            clock_s: 2.0,
            model_k: 1.6,
        };
        let a = fit(&app, &cond, &readings, &noise).expect("fit");
        let b = fit(&app, &cond, &readings, &noise).expect("fit again");
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "same readings, same fit"
        );
        assert_eq!(
            a.estimates.len(),
            2,
            "two readings give the fraction and the start"
        );
        assert_eq!(a.dof, 0);
        let held: Vec<Param> = a.held.iter().map(|h| h.param).collect();
        assert_eq!(held, vec![Param::LossScale, Param::OffsetK]);
        assert!(
            a.fraction().sd > a.fraction().sd_readings,
            "the model error widens the interval"
        );
        eprintln!(
            "case=checkup-two-readings fraction={:.4} sd={:.4} sd_readings={:.4} runs={}",
            a.fraction().value,
            a.fraction().sd,
            a.fraction().sd_readings,
            a.forward_runs
        );
    }

    #[test]
    fn hold_and_cool_down_readings_measure_the_offset_and_the_loss() {
        let app = fryer(208.0, Some(3));
        let mut cond = room();
        cond.off_s = Some(16.0 * 60.0);
        let truth = Params {
            fraction: 0.9,
            loss_scale: 2.0,
            offset_k: 5.0,
            ..Params::nominal(cond.room_k)
        };
        let times = [0.0, 120.0, 240.0, 360.0, 600.0, 780.0, 1_200.0, 1_500.0];
        let readings =
            synthetic_readings(&app, &cond, &truth, &times, 0.3, 1.0, 11).expect("readings");
        let noise = Noise {
            probe_k: 0.3,
            clock_s: 1.0,
            model_k: 0.0,
        };
        let fit = fit(&app, &cond, &readings, &noise).expect("fit");
        assert!(fit.held.is_empty(), "held {:?}", fit.held);
        for (param, value) in [
            (Param::Fraction, 0.9),
            (Param::LossScale, 2.0),
            (Param::OffsetK, 5.0),
        ] {
            let e = fit.estimate(param).expect("estimated");
            eprintln!(
                "case=checkup-hold-cool param={} value={:.4} sd={:.4}",
                param.name(),
                e.value,
                e.sd
            );
            assert!(
                (e.value - value).abs() <= 4.0 * e.sd.max(1.0e-3),
                "{} {} against {value}",
                param.name(),
                e.value
            );
        }
        let found = findings(&fit);
        assert!(
            found.iter().all(|f| f.fits),
            "both faults stand out: {found:?}"
        );
    }

    #[test]
    fn planted_refusals_name_their_reason() {
        let app = fryer(208.0, None);
        let cond = room();
        let noise = Noise {
            probe_k: 0.5,
            clock_s: 2.0,
            model_k: 0.0,
        };
        let r = |pairs: &[(f64, f64)]| -> Vec<Reading> {
            pairs
                .iter()
                .map(|&(m, f)| Reading {
                    t_s: m * 60.0,
                    temp_k: f_to_k(f),
                })
                .collect()
        };
        let cases: [(&str, Vec<Reading>, Noise, &str); 4] = [
            (
                "one-reading",
                r(&[(3.0, 200.0)]),
                noise,
                "at least two readings",
            ),
            (
                "first-minute",
                r(&[(0.0, 72.0), (0.5, 80.0), (1.0, 95.0)]),
                noise,
                "first minute",
            ),
            (
                "falling",
                r(&[(0.0, 72.0), (2.0, 160.0), (4.0, 150.0)]),
                noise,
                "fall while the appliance heats",
            ),
            (
                "unpinned",
                r(&[(0.0, 72.0), (1.5, 120.0)]),
                Noise {
                    probe_k: 30.0,
                    ..noise
                },
                "cannot",
            ),
        ];
        for (case, readings, n, want) in cases {
            let err = fit(&app, &cond, &readings, &n).expect_err(case);
            eprintln!("case=checkup-refusal-{case} reason={err}");
            assert!(err.contains(want), "{case}: {err}");
        }
    }

    /// An induction checkup on a pan the coil cannot drive is refused naming the pan, on the
    /// trace and on the heat-up path alike, as an induction day is.
    #[test]
    fn an_induction_checkup_on_a_pan_the_coil_cannot_drive_names_the_pan() {
        use crate::kitchen_appliance::PanMaterial;
        let app = Appliance::InductionHob {
            input_w: 3_500.0,
            supply_v: 240.0,
            pot: PotSpec {
                water_kg: 4.0,
                vessel_kg: 1.5,
                vessel_cp: 500.0,
                diameter_m: 0.25,
                height_m: 0.15,
                emissivity: 0.3,
            },
            pan: PanBase {
                material: PanMaterial::PureAluminum,
                diameter_m: None,
            },
        };
        let cond = room();
        let p = Params::nominal(cond.room_k);
        let traced = trace(&app, &cond, &p, 600.0).expect_err("aluminium trace");
        let Err(heated) = heat_to(&app, &cond, &p, f_to_k(200.0)) else {
            panic!("an aluminium pan heated up");
        };
        for err in [&traced, &heated] {
            eprintln!("case=checkup-aluminium-pan reason={err}");
            assert!(err.starts_with("pure aluminium pan: "), "{err}");
        }
    }

    /// A burner or pan no grade measured borrows its family's graded model error as a floor,
    /// never none: the infrared head on propane and a cast-iron pan carry the errors of the open
    /// top on natural gas and of the tri-ply pan, while their labels stay ungraded.
    #[test]
    fn an_unmeasured_burner_or_pan_borrows_its_familys_model_error() {
        use crate::kitchen_appliance::{BurnerFuel, BurnerStyle, PanMaterial};
        let pot = PotSpec {
            water_kg: 4.0,
            vessel_kg: 1.5,
            vessel_cp: 500.0,
            diameter_m: 0.25,
            height_m: 0.15,
            emissivity: 0.3,
        };
        let gas = Appliance::GasHob {
            input_hhv_w: 8_206.0,
            pot: pot.clone(),
            burner: HobBurner {
                style: BurnerStyle::Infrared,
                fuel: BurnerFuel::Propane,
            },
        };
        let induction = Appliance::InductionHob {
            input_w: 3_500.0,
            supply_v: 240.0,
            pot,
            pan: PanBase {
                material: PanMaterial::CastIron,
                diameter_m: None,
            },
        };
        for (app, family) in [
            (&gas, "gas-ranges-and-woks"),
            (&induction, "electric-and-induction-ranges"),
        ] {
            let graded = GRADED
                .iter()
                .find(|g| g.family == family && g.metric == "astm-f1521-water-heat-up")
                .map(|g| g.error);
            let borrowed = app.model_error_k();
            eprintln!("case=checkup-borrowed-error family={family} model_error_k={borrowed:?}");
            assert_eq!(app.grade_family(), "", "{family}");
            assert!(borrowed.is_some_and(|k| k > 0.0), "{family}: {borrowed:?}");
            assert_eq!(borrowed, graded, "{family}");
        }
    }

    #[test]
    fn records_carry_the_checkup_into_the_nightly_filter() {
        let app = fryer(208.0, None);
        let cond = room();
        let noise = Noise {
            probe_k: 0.3,
            clock_s: 2.0,
            model_k: 1.6,
        };
        let day0 = epoch_s("2026-11-02T06:00:00Z").expect("epoch");
        let mut records = Vec::new();
        for (k, derate) in [1.0, 0.75].into_iter().enumerate() {
            let truth = Params {
                fraction: derate,
                ..Params::nominal(cond.room_k)
            };
            let readings = synthetic_readings(&app, &cond, &truth, &TIMES, 0.3, 2.0, 40 + k as u64)
                .expect("readings");
            let fit = fit(&app, &cond, &readings, &noise).expect("fit");
            let started = day0 + k as u64 * 7 * 86_400;
            let recs = observation_records(&app, &fit, &readings, "fryer-1", started);
            assert!(!recs.is_empty(), "a preheat gives the filter observations");
            for rec in &recs {
                assert_eq!(
                    rec.parameter_target,
                    EquipmentParameterKind::ElectricInputFraction
                );
                let i = readings
                    .iter()
                    .position(|r| started + r.t_s.round() as u64 == rec.timestamp_epoch_s)
                    .expect("each record is one of the readings");
                let at_fit = rec.predicted_baseline_value
                    + rec.sensitivity_dh_dtheta * (fit.fraction().value - 1.0);
                assert!(
                    (at_fit - fit.predicted_k[i]).abs() < 1.0e-9,
                    "the record's linear model is exact at the fit"
                );
            }
            records.extend(recs);
        }
        let end = records
            .iter()
            .map(|r| r.timestamp_epoch_s)
            .max()
            .expect("records");
        let config = KitchenAssimilationConfig::standard_kitchen(
            "site-1",
            "fryer-1",
            "2026-11-01T00:00:00Z",
            "2026-12-31T00:00:00Z",
            end,
        );
        let res = with_cx(5, |cx| {
            run_nightly_kitchen_assimilation(&config, &records, cx)
        })
        .expect("the filter admits checkup observations");
        let s = res.parameters[EquipmentParameterKind::ElectricInputFraction.index()];
        eprintln!(
            "case=checkup-nightly observations={} posterior={:.4} sd={:.4} alerts={}",
            s.observation_count,
            s.posterior_mean,
            s.posterior_std,
            res.alerts.len()
        );
        assert_eq!(s.observation_count, records.len());
        assert!(
            s.posterior_mean < 0.9,
            "the derated checkup pulls the filter down"
        );
        assert!(
            res.alerts
                .iter()
                .any(|a| a.subject == "electric_input_fraction"),
            "the shift raises an alert on the input fraction: {:?}",
            res.alerts
        );
    }

    #[test]
    fn epoch_seconds_and_causes() {
        assert_eq!(epoch_s("1970-01-01T00:00:00Z"), Ok(0));
        assert_eq!(epoch_s("2026-12-01T00:00:00Z"), Ok(1_796_083_200));
        assert!(epoch_s("2026-13-01T00:00:00Z").is_err());
        let est = |value: f64, sd: f64| Fit {
            params: Params::nominal(295.0),
            estimates: vec![Estimate {
                param: Param::Fraction,
                value,
                sd,
                sd_readings: sd,
            }],
            covariance: vec![vec![sd * sd]],
            held: Vec::new(),
            predicted_k: Vec::new(),
            sigma_k: Vec::new(),
            sensitivity: Vec::new(),
            chi2: 0.0,
            dof: 0,
            model_k: 0.0,
            iterations: 0,
            forward_runs: 0,
        };
        let top = |app: &Appliance, f: &Fit| causes(app, f, 0.0)[0].cause.clone();
        assert!(top(&fryer(240.0, Some(3)), &est(0.751, 0.01)).starts_with("Elements rated 240 V"));
        assert_eq!(
            top(&fryer(208.0, Some(3)), &est(0.667, 0.01)),
            "1 of 3 elements open"
        );
        assert_eq!(
            top(&fryer(208.0, Some(3)), &est(1.0, 0.01)),
            "Delivering its nameplate input"
        );
        assert!(top(&fryer(208.0, Some(3)), &est(0.5, 0.01)).starts_with("Something else"));
        // A shortfall the model could have made itself is no fault; the same one with a better
        // model is, and the supply that would explain it is 208 V * sqrt(0.97) = 205 V.
        let short = est(0.97, 0.004);
        assert_eq!(
            causes(&fryer(208.0, Some(3)), &short, 0.02)[0].cause,
            "Delivering its nameplate input"
        );
        assert!(top(&fryer(208.0, Some(3)), &short).contains("(205 V would explain it)"));
        assert!(top(&fryer(208.0, Some(3)), &est(1.1, 0.004)).starts_with("Something else raises"));
        let gas = Appliance::GasHob {
            input_hhv_w: 8_000.0,
            pot: PotSpec {
                water_kg: 9.0,
                vessel_kg: 2.9,
                vessel_cp: 921.0,
                diameter_m: 0.33,
                height_m: 0.23,
                emissivity: 0.07,
            },
            burner: HobBurner::default(),
        };
        assert!(top(&gas, &est(0.6, 0.05)).starts_with("Under-firing"));
        assert!(top(&gas, &est(1.0, 0.05)).starts_with("Firing at its nameplate"));
    }

    /// Winkler interval score at level `alpha` (`0.05` for 95% intervals): penalizes BOTH wide
    /// intervals and undercoverage simultaneously (AF-713).
    fn winkler_interval_score(lo: f64, hi: f64, truth: f64, alpha: f64) -> f64 {
        let width = hi - lo;
        let penalty = if truth < lo {
            (2.0 / alpha) * (lo - truth)
        } else if truth > hi {
            (2.0 / alpha) * (truth - hi)
        } else {
            0.0
        };
        width + penalty
    }

    /// AF-713 benchmark over 200 seeds (including no-derate 1.0 plus 0.75 and 0.67 derates) via
    /// `fit_correlated` (`assimilate_correlated_iterated`), verifying pre-declared coverage,
    /// point-error, interval-width, and Winkler interval-score gates.
    #[test]
    fn correlated_checkup_200_seeds_meets_af713_coverage_point_error_width_and_interval_score() {
        // Pre-declared AF-713 gates (recorded on frankensim-jm0o9.3.4 before execution).
        const MIN_COVERAGE_FRAC: f64 = 0.90;
        const MAX_MEAN_ABS_ERROR: f64 = 0.015;
        const MAX_MEAN_WIDTH95: f64 = 0.060;
        const MAX_MEAN_INTERVAL_SCORE: f64 = 0.085;

        let app = fryer(208.0, None);
        let cond = room();
        let (probe_k, clock_s) = (1.0 / 1.8, 3.0);
        let shared_start_probe_k = 0.25 / 1.8;
        let corr_noise =
            CorrelatedCheckupNoise::from_probe_tolerance(probe_k, clock_s, shared_start_probe_k)
                .expect("probe tolerance noise");

        let (mut covered, mut stationary, mut total) = (0usize, 0usize, 0usize);
        let (mut sum_abs_err, mut sum_width, mut sum_score) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut logged_once = false;
        let mut dummy_abs_err = 0.0_f64;
        let mut dummy_width = 0.0_f64;
        let mut dummy_score = 0.0_f64;

        for (derate, seeds) in [(1.0, 67u64), (0.75, 67), (0.67, 66)] {
            let truth = Params {
                fraction: derate,
                ..Params::nominal(cond.room_k)
            };
            for seed in 0..seeds {
                let readings = synthetic_readings(
                    &app,
                    &cond,
                    &truth,
                    &TIMES,
                    probe_k,
                    clock_s,
                    19_000 + seed,
                )
                .expect("synthetic readings");
                let cf =
                    fit_correlated(&app, &cond, &readings, &corr_noise).expect("correlated fit");
                assert!(
                    matches!(
                        cf.outcome,
                        IteratedOutcome::Stationary
                            | IteratedOutcome::LineSearchStalled
                            | IteratedOutcome::StepStalled
                    ),
                    "derate={derate} seed={seed} unexpected outcome {:?} frac={} sd={} chi2={}",
                    cf.outcome,
                    cf.fit.fraction().value,
                    cf.fit.fraction().sd,
                    cf.fit.chi2
                );
                if cf.outcome == IteratedOutcome::Stationary {
                    stationary += 1;
                }
                assert_eq!(cf.fit.model_k, 0.0);
                assert!(
                    cf.covariance_log
                        .starts_with("cov_source=probe tolerance rho="),
                    "cov log format: {}",
                    cf.covariance_log
                );
                assert!(cf.covariance_rho > 0.0 && cf.covariance_rho < 1.0);
                if !logged_once {
                    eprintln!("case=checkup-correlated-200 {}", cf.covariance_log);
                    logged_once = true;
                }
                let f = cf.fit.fraction();
                let (lo, hi) = (f.lo95(), f.hi95());
                if (lo..=hi).contains(&derate) {
                    covered += 1;
                }
                sum_abs_err += (f.value - derate).abs();
                sum_width += hi - lo;
                sum_score += winkler_interval_score(lo, hi, derate, 0.05);

                // Dummy prior-mean-wide-interval estimator must fail the AF-713 gates.
                dummy_abs_err += (1.0 - derate).abs();
                dummy_width += 2.0 * Z95 * 0.5;
                dummy_score +=
                    winkler_interval_score(1.0 - Z95 * 0.5, 1.0 + Z95 * 0.5, derate, 0.05);
                total += 1;
            }
        }
        assert_eq!(total, 200);
        let cov_frac = covered as f64 / total as f64;
        let mae = sum_abs_err / total as f64;
        let mean_w = sum_width / total as f64;
        let mean_is = sum_score / total as f64;
        eprintln!(
            "case=checkup-correlated-af713 seeds={total} stationary={stationary} covered={covered} \
             cov={cov_frac:.3} mae={mae:.5} mean_width95={mean_w:.5} \
             mean_interval_score={mean_is:.5}"
        );
        assert!(
            stationary * 2 >= total,
            "at least 50% of seeds must reach Stationary directly (got {stationary}/{total})"
        );
        assert!(
            cov_frac >= MIN_COVERAGE_FRAC,
            "coverage {cov_frac:.3} < {MIN_COVERAGE_FRAC}"
        );
        assert!(
            mae <= MAX_MEAN_ABS_ERROR,
            "mae {mae:.5} > {MAX_MEAN_ABS_ERROR}"
        );
        assert!(
            mean_w <= MAX_MEAN_WIDTH95,
            "mean width {mean_w:.5} > {MAX_MEAN_WIDTH95}"
        );
        assert!(
            mean_is <= MAX_MEAN_INTERVAL_SCORE,
            "mean interval score {mean_is:.5} > {MAX_MEAN_INTERVAL_SCORE}"
        );
        // Confirm the AF-713 guard actually rejects a wide prior-mean-only estimator.
        assert!(dummy_abs_err / total as f64 > MAX_MEAN_ABS_ERROR);
        assert!(dummy_width / total as f64 > MAX_MEAN_WIDTH95);
        assert!(dummy_score / total as f64 > MAX_MEAN_INTERVAL_SCORE);
    }

    /// Weakly identified configurations (short heat-up window, and brief cool-down that cannot
    /// cleanly separate loss from offset) and a no-derate case report honest widths, and declared
    /// calibration-source covariance is logged explicitly while holdout strings are refused.
    #[test]
    fn correlated_checkup_weakly_identified_and_no_derate_report_honest_widths() {
        let app = fryer(208.0, Some(3));
        let cond = room();
        let probe_k = 0.3;
        let clock_s = 1.0;
        let corr_probe =
            CorrelatedCheckupNoise::from_probe_tolerance(probe_k, clock_s, 0.15).expect("probe");
        let corr_cal = corr_probe
            .clone()
            .with_calibration_source("ASTM F1361 calibration thermocouple drift", 0.4)
            .expect("cal source");
        // Refuses any holdout/graded label in covariance source.
        assert!(
            corr_probe
                .clone()
                .with_calibration_source("GRADED.error holdout residual", 1.6)
                .is_err()
        );

        // No-derate case (fraction = 1.0) on full 4.5-min heat-up vs weakly identified 2-min heat-up.
        let truth_no_derate = Params::nominal(cond.room_k);
        let full_readings = synthetic_readings(
            &app,
            &cond,
            &truth_no_derate,
            &[0.0, 90.0, 180.0, 270.0],
            probe_k,
            clock_s,
            301,
        )
        .expect("full readings");
        let weak_readings = synthetic_readings(
            &app,
            &cond,
            &truth_no_derate,
            &[0.0, 90.0, 120.0],
            probe_k,
            clock_s,
            301,
        )
        .expect("weak readings");

        let fit_full = fit_correlated(&app, &cond, &full_readings, &corr_probe).expect("full");
        let fit_weak = fit_correlated(&app, &cond, &weak_readings, &corr_probe).expect("weak");
        let fit_cal = fit_correlated(&app, &cond, &full_readings, &corr_cal).expect("cal");
        eprintln!(
            "case=checkup-honest-widths full_sd={:.5} weak_sd={:.5} cal_sd={:.5} log_probe=({}) log_cal=({})",
            fit_full.fit.fraction().sd,
            fit_weak.fit.fraction().sd,
            fit_cal.fit.fraction().sd,
            fit_full.covariance_log,
            fit_cal.covariance_log
        );
        assert!(
            fit_weak.fit.fraction().sd > fit_full.fit.fraction().sd,
            "weakly identified shorter heat-up must report strictly wider sd ({} vs {})",
            fit_weak.fit.fraction().sd,
            fit_full.fit.fraction().sd
        );
        assert!(
            fit_cal.fit.fraction().sd > fit_full.fit.fraction().sd,
            "adding non-holdout calibration-source rise correlation must widen fraction sd ({} vs {})",
            fit_cal.fit.fraction().sd,
            fit_full.fit.fraction().sd
        );
        assert!(
            fit_cal
                .covariance_log
                .starts_with("cov_source=probe tolerance + calibration source rho="),
            "{}",
            fit_cal.covariance_log
        );

        // Weakly identified loss+offset (brief 2-min cool-down) vs well-identified (10-min cool-down).
        let mut cond_hold = room();
        cond_hold.off_s = Some(16.0 * 60.0);
        let truth_hc = Params {
            fraction: 0.9,
            loss_scale: 1.8,
            offset_k: 4.0,
            ..Params::nominal(cond.room_k)
        };
        let well_hc = synthetic_readings(
            &app,
            &cond_hold,
            &truth_hc,
            &[0.0, 120.0, 240.0, 360.0, 600.0, 780.0, 1_200.0, 1_560.0],
            probe_k,
            clock_s,
            302,
        )
        .expect("well hold+cool");
        let weak_hc = synthetic_readings(
            &app,
            &cond_hold,
            &truth_hc,
            &[0.0, 120.0, 240.0, 360.0, 600.0, 780.0, 1_020.0, 1_080.0],
            probe_k,
            clock_s,
            302,
        )
        .expect("weak hold+cool");
        let fit_well_hc =
            fit_correlated(&app, &cond_hold, &well_hc, &corr_probe).expect("well hold+cool fit");
        let fit_weak_hc =
            fit_correlated(&app, &cond_hold, &weak_hc, &corr_probe).expect("weak hold+cool fit");
        let sd_loss_well = fit_well_hc.fit.estimate(Param::LossScale).expect("loss").sd;
        let sd_loss_weak = fit_weak_hc.fit.estimate(Param::LossScale).expect("loss").sd;
        assert!(
            sd_loss_weak > sd_loss_well,
            "brief cool-down must report strictly wider loss_multiplier sd ({sd_loss_weak} vs {sd_loss_well})"
        );
    }

    /// Reading plan OED via `fs_uq::experimental_design::select_experiments`:
    /// 1) compared at equal total reading time against uniform spacing and legacy greedy baseline,
    /// 2) multi-reading ExperimentGroups free `LossScale` (switch-off + 2 cool-down readings) and
    ///    `OffsetK` (readings after first thermostat opening).
    #[test]
    fn oed_select_experiments_protocol_groups_and_equal_time_comparison() {
        let app = fryer(208.0, Some(3));
        let cond = room();
        let noise = Noise {
            probe_k: 0.5,
            clock_s: 2.0,
            model_k: 0.0,
        };
        let truth = Params {
            fraction: 0.85,
            ..Params::nominal(cond.room_k)
        };
        let readings =
            synthetic_readings(&app, &cond, &truth, &TIMES, 0.5, 2.0, 401).expect("readings");
        let base_fit = fit(&app, &cond, &readings, &noise).expect("base fit");

        // Equal total reading time comparison (6 min, 4 readings).
        let cmp = compare_heatup_plans_at_equal_time(&app, &cond, &noise, &base_fit, 4, 360.0)
            .expect("equal-time comparison");
        assert_eq!(cmp.oed_plan.total_time_s, cmp.uniform_plan.total_time_s);
        assert_eq!(
            cmp.oed_plan.total_time_s,
            cmp.legacy_greedy_plan.total_time_s
        );
        assert_eq!(cmp.oed_plan.minutes.len(), cmp.uniform_plan.minutes.len());
        assert!(
            cmp.oed_plan.sd_fraction <= cmp.uniform_plan.sd_fraction + 1.0e-12,
            "OED sd {} must beat or match uniform sd {} at equal total time",
            cmp.oed_plan.sd_fraction,
            cmp.uniform_plan.sd_fraction
        );
        assert!(
            cmp.oed_plan.sd_fraction <= cmp.legacy_greedy_plan.sd_fraction + 1.0e-12,
            "fs-uq select_experiments sd {} must match or beat legacy greedy sd {} at equal time",
            cmp.oed_plan.sd_fraction,
            cmp.legacy_greedy_plan.sd_fraction
        );

        // Multi-reading protocol ExperimentGroups with switch-off + cool-down + thermostat cycle.
        let mut cond_proto = room();
        cond_proto.off_s = Some(16.0 * 60.0);
        let corr_noise =
            CorrelatedCheckupNoise::from_probe_tolerance(0.3, 1.0, 0.1).expect("noise");
        let plan_1 = protocol_reading_plan(&app, &cond_proto, &corr_noise, truth, 25.0 * 60.0, 1)
            .expect("1-group plan");
        let plan_all = protocol_reading_plan(&app, &cond_proto, &corr_noise, truth, 25.0 * 60.0, 3)
            .expect("3-group plan");
        assert_eq!(plan_all.selected_groups.len(), 3);
        assert!(
            plan_all
                .selected_groups
                .iter()
                .any(|g| g == "heating-heatup")
        );
        assert!(
            plan_all
                .selected_groups
                .iter()
                .any(|g| g == "post-thermostat-cycle")
        );
        assert!(
            plan_all
                .selected_groups
                .iter()
                .any(|g| g == "switch-off-cooldown")
        );
        assert!(plan_all.log_determinant_gain > plan_1.log_determinant_gain);
        assert!(plan_all.freed_params.contains(&Param::Fraction));
        assert!(plan_all.freed_params.contains(&Param::StartK));
        assert!(plan_all.freed_params.contains(&Param::LossScale));
        assert!(plan_all.freed_params.contains(&Param::OffsetK));
        assert!(
            plan_all
                .sd_by_param
                .iter()
                .all(|(_, sd)| sd.is_finite() && *sd > 0.0)
        );
    }

    /// Perturbing a report-only `GradeResidual` leaves every covariance entry, estimate, receipt,
    /// and 95% operational interval byte-identical (AF-704).
    #[test]
    fn grade_residual_perturbation_leaves_correlated_fit_covariance_and_interval_byte_identical() {
        let app = fryer(208.0, None);
        let cond = room();
        let truth = Params {
            fraction: 0.8,
            ..Params::nominal(cond.room_k)
        };
        let readings =
            synthetic_readings(&app, &cond, &truth, &TIMES, 0.4, 2.0, 501).expect("readings");
        let corr_noise =
            CorrelatedCheckupNoise::from_probe_tolerance(0.4, 2.0, 0.15).expect("noise");
        let mut a = fit_correlated(&app, &cond, &readings, &corr_noise).expect("fit a");
        let mut b = a.clone();

        let r_small = GradeResidual::from_graded_row(
            "f1361-electric-fryer-17kw-50lb",
            "commercial-deep-fryers",
            "astm-f1361-preheat",
            "verified-inside",
            0.2,
            "K",
        )
        .expect("small residual");
        let r_huge = GradeResidual::from_graded_row(
            "f1361-electric-fryer-17kw-50lb",
            "commercial-deep-fryers",
            "astm-f1361-preheat",
            "outside",
            999.0,
            "K",
        )
        .expect("huge residual");

        a.attach_report_only_grade_residuals(vec![r_small]);
        b.attach_report_only_grade_residuals(vec![r_huge]);
        assert_eq!(a.operational_bytes(), b.operational_bytes());
        assert_eq!(a.fit.covariance, b.fit.covariance);
        assert_eq!(a.fit.estimates, b.fit.estimates);
        assert_eq!(a.covariance_log, b.covariance_log);
    }
}
