//! Regime-bounded electromagnetic core-loss maps (Steinmetz / Bertotti) and
//! non-double-counting loss-ownership accounting (`LossOwnershipReceipt`, PO-2).
//!
//! # Authority & Non-Double-Counting Doctrine
//!
//! 1. **Core-loss maps (`SteinmetzModelCard`, `BertottiModelCard`)** are
//!    regime-bounded **post-processing** models (`CoreLossAuthority::ValidatedPostProcessing`)
//!    valid ONLY inside their declared material/frequency/flux/temperature/waveform
//!    envelope. Evaluation outside the envelope refuses rather than extrapolating.
//! 2. **No double counting (PO-2):** [`LossOwnershipLedger`] enforces that:
//!    - Steinmetz total core-loss maps are EXCLUDED on any region where field physics
//!      already resolves hysteresis (`CoreHysteresis`) or eddy currents (`CoreEddy`).
//!    - Bertotti split maps may fill ONLY unresolved mechanisms (for example,
//!      hysteresis + excess loss when classical eddy loss is field-resolved and
//!      explicitly excluded).
//!    - Lumped winding resistance (`I^2 R`) and field-resolved copper Ohmic loss
//!      cannot both claim the same region; [`LossOwnershipLedger::reconcile_winding_copper_loss`]
//!      splits active-slot field-resolved loss and end-winding lumped loss cleanly.
//!    - Every thermal credit matches its upstream electromagnetic debit within the
//!      declared accounting tolerance so downstream `fs-thermal` consumers receive
//!      only the exact, non-duplicated physical dissipation.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

/// Typed refusal surface for core-loss evaluation and loss-ownership accounting.
#[derive(Debug, Clone, PartialEq)]
pub enum LossError {
    /// Invalid or non-finite model parameters, volumes, or accounting tolerances.
    InvalidInput(&'static str),
    /// Operating point left the declared material/frequency/flux/temperature validity envelope.
    OutOfValidityEnvelope {
        /// Which validity axis failed (`"frequency_hz"`, `"peak_flux_density_t"`, or `"temperature_k"`).
        parameter: &'static str,
        /// Observed operating value.
        observed: f64,
        /// Declared admissible inclusive interval `[min, max]`.
        allowed_range: [f64; 2],
    },
    /// Excitation waveform class does not match the model card's calibrated waveform class.
    WaveformMismatch {
        /// Waveform class declared on the model card.
        expected: WaveformClass,
        /// Waveform class supplied at evaluation time.
        observed: WaveformClass,
    },
    /// Attempted to record two receipts with the same `loss_id`.
    DuplicateLossId(String),
    /// Attempted to double-count an electromagnetic loss mechanism on the same region.
    DoubleCountedLoss {
        /// Region identifier where overlap occurred.
        region_id: String,
        /// Conflicting mechanism.
        mechanism: LossMechanism,
        /// Already recorded receipt ID claiming this mechanism/region.
        existing_loss_id: String,
        /// Rejected receipt ID attempting to claim overlapping loss.
        conflicting_loss_id: String,
    },
    /// Upstream electromagnetic debit and downstream thermal credit disagree beyond tolerance.
    ThermalBalanceMismatch {
        /// Receipt ID (or `"ledger_total"` for aggregate audit).
        loss_id: String,
        /// Electromagnetic power debited upstream [W].
        upstream_debit_w: f64,
        /// Thermal power credited to heat owners [W].
        thermal_credit_w: f64,
        /// Absolute discrepancy `|upstream - thermal|` [W].
        discrepancy_w: f64,
        /// Configured accounting tolerance [W].
        tolerance_w: f64,
    },
    /// Cooperative cancellation observed before completion; zero partial receipts published.
    Cancelled,
}

impl fmt::Display for LossError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "electromagnetic loss error: {self:?}")
    }
}

impl std::error::Error for LossError {}

/// Excitation waveform class bound to a core-loss model card (Doctrine D6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaveformClass {
    /// Pure single-frequency sinusoidal flux density waveform.
    Sinusoidal,
    /// Pulse-width-modulated converter waveform with named harmonic carrier content.
    PwmWithHarmonics,
    /// General piecewise-linear / non-sinusoidal flux waveform calibrated for iGSE.
    NonSinusoidalIgse,
}

/// Authority class for empirical core-loss post-processing maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreLossAuthority {
    /// Validated post-processing map bounded to its named data envelope (never `Verified`).
    ValidatedPostProcessing,
}

/// Declared validity envelope for a Steinmetz or Bertotti core-loss model card.
#[derive(Debug, Clone, PartialEq)]
pub struct CoreLossValidityEnvelope {
    /// Named material / electrical-steel grade identifier (e.g., `"M19-29ga-NOES"`).
    pub material_id: String,
    /// Source provenance / Epstein or single-sheet dataset reference.
    pub source_provenance: String,
    /// Admissible fundamental frequency interval `[f_min, f_max]` [Hz].
    pub frequency_range_hz: [f64; 2],
    /// Admissible peak flux-density interval `[B_min, B_max]` [T].
    pub peak_flux_density_range_t: [f64; 2],
    /// Admissible core temperature interval `[T_min, T_max]` [K].
    pub temperature_range_k: [f64; 2],
    /// Admitted excitation waveform class.
    pub waveform: WaveformClass,
}

impl CoreLossValidityEnvelope {
    /// Validate that the envelope metadata and intervals are finite, ordered, and physical.
    pub fn validate(&self) -> Result<(), LossError> {
        if self.material_id.trim().is_empty() || self.source_provenance.trim().is_empty() {
            return Err(LossError::InvalidInput(
                "core-loss envelope requires non-empty material_id and source_provenance",
            ));
        }
        let check_range = |r: [f64; 2], min_allowed: f64| -> bool {
            r[0].is_finite() && r[1].is_finite() && r[0] >= min_allowed && r[0] <= r[1]
        };
        if !check_range(self.frequency_range_hz, 0.0) || self.frequency_range_hz[1] <= 0.0 {
            return Err(LossError::InvalidInput(
                "core-loss frequency range must be finite, non-negative, and ordered",
            ));
        }
        if !check_range(self.peak_flux_density_range_t, 0.0)
            || self.peak_flux_density_range_t[1] <= 0.0
        {
            return Err(LossError::InvalidInput(
                "core-loss flux-density range must be finite, non-negative, and ordered",
            ));
        }
        if !check_range(self.temperature_range_k, 1.0) {
            return Err(LossError::InvalidInput(
                "core-loss temperature range must be finite, positive Kelvin, and ordered",
            ));
        }
        Ok(())
    }

    /// Admit an operating point strictly inside the declared frequency, flux, temperature,
    /// and waveform envelope.
    pub fn admit_operating_point(
        &self,
        frequency_hz: f64,
        peak_flux_density_t: f64,
        temperature_k: f64,
        waveform: WaveformClass,
    ) -> Result<(), LossError> {
        self.validate()?;
        if waveform != self.waveform {
            return Err(LossError::WaveformMismatch {
                expected: self.waveform,
                observed: waveform,
            });
        }
        if !frequency_hz.is_finite()
            || frequency_hz < self.frequency_range_hz[0]
            || frequency_hz > self.frequency_range_hz[1]
        {
            return Err(LossError::OutOfValidityEnvelope {
                parameter: "frequency_hz",
                observed: frequency_hz,
                allowed_range: self.frequency_range_hz,
            });
        }
        if !peak_flux_density_t.is_finite()
            || peak_flux_density_t < self.peak_flux_density_range_t[0]
            || peak_flux_density_t > self.peak_flux_density_range_t[1]
        {
            return Err(LossError::OutOfValidityEnvelope {
                parameter: "peak_flux_density_t",
                observed: peak_flux_density_t,
                allowed_range: self.peak_flux_density_range_t,
            });
        }
        if !temperature_k.is_finite()
            || temperature_k < self.temperature_range_k[0]
            || temperature_k > self.temperature_range_k[1]
        {
            return Err(LossError::OutOfValidityEnvelope {
                parameter: "temperature_k",
                observed: temperature_k,
                allowed_range: self.temperature_range_k,
            });
        }
        Ok(())
    }
}

/// Empirical Steinmetz core-loss model card `p_v = k * f^alpha * B_pk^beta` [W/m^3].
#[derive(Debug, Clone, PartialEq)]
pub struct SteinmetzModelCard {
    /// Steinmetz volumetric prefactor `k` [W / (m^3 * Hz^alpha * T^beta)].
    pub k_w_m3: f64,
    /// Frequency exponent `alpha` (> 0).
    pub alpha: f64,
    /// Peak flux-density exponent `beta` (> 0).
    pub beta: f64,
    /// Named calibration data validity envelope.
    pub envelope: CoreLossValidityEnvelope,
}

impl SteinmetzModelCard {
    /// Validate coefficients and validity envelope.
    pub fn validate(&self) -> Result<(), LossError> {
        if !self.k_w_m3.is_finite()
            || self.k_w_m3 <= 0.0
            || !self.alpha.is_finite()
            || self.alpha <= 0.0
            || !self.beta.is_finite()
            || self.beta <= 0.0
        {
            return Err(LossError::InvalidInput(
                "Steinmetz coefficients k, alpha, beta must be finite strictly positive",
            ));
        }
        self.envelope.validate()
    }

    /// Evaluate per-cell volumetric and total Steinmetz core loss within the declared envelope.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_cells(
        &self,
        cell_peak_b_t: &[f64],
        cell_volumes_m3: &[f64],
        frequency_hz: f64,
        temperature_k: f64,
        waveform: WaveformClass,
        region_id: &str,
        loss_id: &str,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<CoreLossReceipt, LossError> {
        if cancelled() {
            return Err(LossError::Cancelled);
        }
        self.validate()?;
        if cell_peak_b_t.is_empty()
            || cell_peak_b_t.len() != cell_volumes_m3.len()
            || region_id.trim().is_empty()
            || loss_id.trim().is_empty()
        {
            return Err(LossError::InvalidInput(
                "non-empty matching cell_peak_b_t, cell_volumes_m3, region_id, and loss_id required",
            ));
        }
        let f_term = fs_math::det::pow(frequency_hz, self.alpha);
        if !f_term.is_finite() {
            return Err(LossError::InvalidInput("Steinmetz frequency factor overflow"));
        }
        let mut cell_loss_w = Vec::with_capacity(cell_peak_b_t.len());
        let mut total_loss_w = 0.0_f64;
        let mut max_b_t = 0.0_f64;
        for (&b_pk, &vol) in cell_peak_b_t.iter().zip(cell_volumes_m3) {
            if cancelled() {
                return Err(LossError::Cancelled);
            }
            if !vol.is_finite() || vol <= 0.0 {
                return Err(LossError::InvalidInput("cell volumes must be finite positive"));
            }
            self.envelope
                .admit_operating_point(frequency_hz, b_pk, temperature_k, waveform)?;
            max_b_t = max_b_t.max(b_pk);
            let p_v = self.k_w_m3 * f_term * fs_math::det::pow(b_pk, self.beta);
            let p_cell = p_v * vol;
            if !p_cell.is_finite() || p_cell < 0.0 {
                return Err(LossError::InvalidInput("unrepresentable Steinmetz cell loss"));
            }
            total_loss_w += p_cell;
            cell_loss_w.push(p_cell);
        }
        let ownership = LossOwnershipReceipt {
            loss_id: loss_id.to_string(),
            region_id: region_id.to_string(),
            mechanism: LossMechanism::CoreSteinmetzTotal,
            resolved_or_modelled: LossResolution::ModelledPostProcessing,
            upstream_debit_w: total_loss_w,
            thermal_credit_w: total_loss_w,
            exclusions: vec![
                "excluded_if_resolved_core_hysteresis_or_eddy_present".to_string(),
            ],
        };
        Ok(CoreLossReceipt {
            model_name: "steinmetz",
            authority: CoreLossAuthority::ValidatedPostProcessing,
            envelope: self.envelope.clone(),
            frequency_hz,
            temperature_k,
            waveform,
            max_peak_flux_density_t: max_b_t,
            cell_loss_w,
            total_loss_w,
            hysteresis_loss_w: None,
            classical_eddy_loss_w: None,
            excess_loss_w: None,
            ownership,
        })
    }
}

/// Three-term Bertotti loss-separation model card:
/// `p_v = k_h * f * B_pk^alpha_h + k_c * f^2 * B_pk^2 + k_e * f^1.5 * B_pk^1.5` [W/m^3].
#[derive(Debug, Clone, PartialEq)]
pub struct BertottiModelCard {
    /// Hysteresis loss coefficient `k_h` [W / (m^3 * Hz * T^alpha_h)].
    pub k_h: f64,
    /// Classical eddy-current loss coefficient `k_c` [W / (m^3 * Hz^2 * T^2)].
    pub k_c: f64,
    /// Excess (anomalous) loss coefficient `k_e` [W / (m^3 * Hz^1.5 * T^1.5)].
    pub k_e: f64,
    /// Steinmetz hysteresis flux exponent `alpha_h` (> 0, typically `1.6..=2.0`).
    pub alpha_h: f64,
    /// Named calibration data validity envelope.
    pub envelope: CoreLossValidityEnvelope,
}

impl BertottiModelCard {
    /// Validate coefficients and validity envelope.
    pub fn validate(&self) -> Result<(), LossError> {
        if !self.k_h.is_finite()
            || self.k_h < 0.0
            || !self.k_c.is_finite()
            || self.k_c < 0.0
            || !self.k_e.is_finite()
            || self.k_e < 0.0
            || (self.k_h == 0.0 && self.k_c == 0.0 && self.k_e == 0.0)
            || !self.alpha_h.is_finite()
            || self.alpha_h <= 0.0
        {
            return Err(LossError::InvalidInput(
                "Bertotti coefficients must be finite non-negative (at least one positive) with alpha_h > 0",
            ));
        }
        self.envelope.validate()
    }

    /// Evaluate per-cell separated Bertotti core losses within the declared envelope.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_cells(
        &self,
        cell_peak_b_t: &[f64],
        cell_volumes_m3: &[f64],
        frequency_hz: f64,
        temperature_k: f64,
        waveform: WaveformClass,
        region_id: &str,
        loss_id: &str,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<CoreLossReceipt, LossError> {
        if cancelled() {
            return Err(LossError::Cancelled);
        }
        self.validate()?;
        if cell_peak_b_t.is_empty()
            || cell_peak_b_t.len() != cell_volumes_m3.len()
            || region_id.trim().is_empty()
            || loss_id.trim().is_empty()
        {
            return Err(LossError::InvalidInput(
                "non-empty matching cell_peak_b_t, cell_volumes_m3, region_id, and loss_id required",
            ));
        }
        let f2 = frequency_hz * frequency_hz;
        let f15 = fs_math::det::pow(frequency_hz, 1.5);
        let mut cell_loss_w = Vec::with_capacity(cell_peak_b_t.len());
        let mut hyst_total = 0.0_f64;
        let mut eddy_total = 0.0_f64;
        let mut excess_total = 0.0_f64;
        let mut max_b_t = 0.0_f64;
        for (&b_pk, &vol) in cell_peak_b_t.iter().zip(cell_volumes_m3) {
            if cancelled() {
                return Err(LossError::Cancelled);
            }
            if !vol.is_finite() || vol <= 0.0 {
                return Err(LossError::InvalidInput("cell volumes must be finite positive"));
            }
            self.envelope
                .admit_operating_point(frequency_hz, b_pk, temperature_k, waveform)?;
            max_b_t = max_b_t.max(b_pk);
            let p_h = self.k_h * frequency_hz * fs_math::det::pow(b_pk, self.alpha_h) * vol;
            let p_c = self.k_c * f2 * b_pk * b_pk * vol;
            let p_e = self.k_e * f15 * fs_math::det::pow(b_pk, 1.5) * vol;
            let p_cell = p_h + p_c + p_e;
            if !p_cell.is_finite() || p_cell < 0.0 {
                return Err(LossError::InvalidInput("unrepresentable Bertotti cell loss"));
            }
            hyst_total += p_h;
            eddy_total += p_c;
            excess_total += p_e;
            cell_loss_w.push(p_cell);
        }
        let total_loss_w = hyst_total + eddy_total + excess_total;
        let ownership = LossOwnershipReceipt {
            loss_id: loss_id.to_string(),
            region_id: region_id.to_string(),
            mechanism: LossMechanism::CoreSteinmetzTotal,
            resolved_or_modelled: LossResolution::ModelledPostProcessing,
            upstream_debit_w: total_loss_w,
            thermal_credit_w: total_loss_w,
            exclusions: vec![
                "excluded_if_resolved_core_hysteresis_or_eddy_present".to_string(),
            ],
        };
        Ok(CoreLossReceipt {
            model_name: "bertotti",
            authority: CoreLossAuthority::ValidatedPostProcessing,
            envelope: self.envelope.clone(),
            frequency_hz,
            temperature_k,
            waveform,
            max_peak_flux_density_t: max_b_t,
            cell_loss_w,
            total_loss_w,
            hysteresis_loss_w: Some(hyst_total),
            classical_eddy_loss_w: Some(eddy_total),
            excess_loss_w: Some(excess_total),
            ownership,
        })
    }
}

/// Core-loss post-processing evaluation receipt with bounded validity metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct CoreLossReceipt {
    /// Empirical model family (`"steinmetz"` or `"bertotti"`).
    pub model_name: &'static str,
    /// Explicitly bounded authority (`ValidatedPostProcessing`, never `Verified`).
    pub authority: CoreLossAuthority,
    /// Validity envelope checked at every evaluated element.
    pub envelope: CoreLossValidityEnvelope,
    /// Fundamental frequency evaluated [Hz].
    pub frequency_hz: f64,
    /// Core temperature evaluated [K].
    pub temperature_k: f64,
    /// Waveform class evaluated.
    pub waveform: WaveformClass,
    /// Maximum peak flux density encountered across cells [T].
    pub max_peak_flux_density_t: f64,
    /// Per-cell core loss [W].
    pub cell_loss_w: Vec<f64>,
    /// Total integrated core loss [W].
    pub total_loss_w: f64,
    /// Separated hysteresis component [W] (populated for Bertotti).
    pub hysteresis_loss_w: Option<f64>,
    /// Separated classical eddy component [W] (populated for Bertotti).
    pub classical_eddy_loss_w: Option<f64>,
    /// Separated excess loss component [W] (populated for Bertotti).
    pub excess_loss_w: Option<f64>,
    /// Default total-core ownership receipt for posting into [`LossOwnershipLedger`].
    pub ownership: LossOwnershipReceipt,
}

impl CoreLossReceipt {
    /// Emit split mechanism ownership receipts for Bertotti models so already-resolved
    /// field mechanisms (e.g., field-resolved eddy currents) can be explicitly excluded
    /// without double counting.
    pub fn split_bertotti_ownership(
        &self,
        include_hysteresis: bool,
        include_classical_eddy: bool,
        include_excess: bool,
    ) -> Result<Vec<LossOwnershipReceipt>, LossError> {
        let (Some(h), Some(c), Some(e)) = (
            self.hysteresis_loss_w,
            self.classical_eddy_loss_w,
            self.excess_loss_w,
        ) else {
            return Err(LossError::InvalidInput(
                "split_bertotti_ownership requires a Bertotti core-loss receipt",
            ));
        };
        let mut exclusions = Vec::new();
        if !include_hysteresis {
            exclusions.push("core_hysteresis_excluded_owned_elsewhere".to_string());
        }
        if !include_classical_eddy {
            exclusions.push("core_eddy_excluded_owned_by_resolved_field".to_string());
        }
        if !include_excess {
            exclusions.push("core_excess_excluded".to_string());
        }
        let mut out = Vec::new();
        if include_hysteresis {
            out.push(LossOwnershipReceipt {
                loss_id: format!("{}.hysteresis", self.ownership.loss_id),
                region_id: self.ownership.region_id.clone(),
                mechanism: LossMechanism::CoreHysteresis,
                resolved_or_modelled: LossResolution::ModelledPostProcessing,
                upstream_debit_w: h,
                thermal_credit_w: h,
                exclusions: exclusions.clone(),
            });
        }
        if include_classical_eddy {
            out.push(LossOwnershipReceipt {
                loss_id: format!("{}.classical_eddy", self.ownership.loss_id),
                region_id: self.ownership.region_id.clone(),
                mechanism: LossMechanism::CoreEddy,
                resolved_or_modelled: LossResolution::ModelledPostProcessing,
                upstream_debit_w: c,
                thermal_credit_w: c,
                exclusions: exclusions.clone(),
            });
        }
        if include_excess {
            out.push(LossOwnershipReceipt {
                loss_id: format!("{}.excess", self.ownership.loss_id),
                region_id: self.ownership.region_id.clone(),
                mechanism: LossMechanism::CoreExcess,
                resolved_or_modelled: LossResolution::ModelledPostProcessing,
                upstream_debit_w: e,
                thermal_credit_w: e,
                exclusions,
            });
        }
        Ok(out)
    }
}

/// Physical electromagnetic dissipation mechanism classified for ownership exclusion checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LossMechanism {
    /// Winding or busbar Ohmic copper conduction loss `I^2 R` / `J · E`.
    CopperOhmic,
    /// Core ferromagnetic hysteresis dissipation.
    CoreHysteresis,
    /// Core classical lamination/bulk eddy-current dissipation.
    CoreEddy,
    /// Core excess/anomalous domain-wall eddy dissipation.
    CoreExcess,
    /// Aggregated core loss covering hysteresis + eddy + excess (e.g. Steinmetz map).
    CoreSteinmetzTotal,
    /// Permanent-magnet eddy-current dissipation.
    MagnetEddy,
    /// Explicitly accounted stray / harmonic load loss outside resolved regions.
    StrayLoad,
}

impl LossMechanism {
    /// Whether two mechanisms on the SAME `region_id` overlap physically and would double-count.
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        use LossMechanism::*;
        match (self, other) {
            (a, b) if a as u8 == b as u8 => true,
            (CoreSteinmetzTotal, CoreHysteresis | CoreEddy | CoreExcess)
            | (CoreHysteresis | CoreEddy | CoreExcess, CoreSteinmetzTotal) => true,
            _ => false,
        }
    }
}

/// How an electromagnetic loss channel was produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LossResolution {
    /// Directly integrated from resolved spatial EM field physics (`J·E`, pinning heat, etc.).
    ResolvedFieldPhysics,
    /// Empirical post-processing model map (Steinmetz, Bertotti).
    ModelledPostProcessing,
    /// Lumped circuit element (`I^2 R_end`, external resistor).
    LumpedCircuitElement,
}

/// Auditable per-channel loss ownership receipt (PO-2 non-double-counting contract).
#[derive(Debug, Clone, PartialEq)]
pub struct LossOwnershipReceipt {
    /// Stable unique identifier of this loss channel.
    pub loss_id: String,
    /// Named physical region / component owning this loss (e.g., `"stator_core"`, `"active_slot_winding"`).
    pub region_id: String,
    /// Physical dissipation mechanism.
    pub mechanism: LossMechanism,
    /// Whether this loss came from resolved field physics, empirical post-processing, or lumped circuit.
    pub resolved_or_modelled: LossResolution,
    /// Power debited from the upstream electromagnetic source/field ledger [W].
    pub upstream_debit_w: f64,
    /// Power credited to the downstream thermal sink/heat owner [W].
    pub thermal_credit_w: f64,
    /// Explicit exclusions documenting what overlapping models are barred from this region.
    pub exclusions: Vec<String>,
}

/// Closed audit summary of a [`LossOwnershipLedger`].
#[derive(Debug, Clone, PartialEq)]
pub struct LossOwnershipAudit {
    /// Number of admitted non-overlapping loss channels.
    pub channel_count: usize,
    /// Total upstream electromagnetic debit [W].
    pub total_upstream_debit_w: f64,
    /// Total downstream thermal credit [W].
    pub total_thermal_credit_w: f64,
    /// Absolute balance discrepancy `|total_upstream_debit_w - total_thermal_credit_w|` [W].
    pub accounting_discrepancy_w: f64,
    /// Subtotal from `ResolvedFieldPhysics` channels [W].
    pub resolved_physics_w: f64,
    /// Subtotal from `ModelledPostProcessing` channels [W].
    pub modelled_postproc_w: f64,
    /// Subtotal from `LumpedCircuitElement` channels [W].
    pub lumped_circuit_w: f64,
}

/// Non-double-counting electromagnetic-to-thermal loss ledger (PO-2).
#[derive(Debug, Clone)]
pub struct LossOwnershipLedger {
    accounting_tolerance_w: f64,
    receipts: Vec<LossOwnershipReceipt>,
    seen_ids: BTreeSet<String>,
    by_region: BTreeMap<String, Vec<(LossMechanism, String)>>,
}

impl LossOwnershipLedger {
    /// Create an empty loss-ownership ledger with a strictly positive finite accounting tolerance [W].
    pub fn new(accounting_tolerance_w: f64) -> Result<Self, LossError> {
        if !accounting_tolerance_w.is_finite() || accounting_tolerance_w <= 0.0 {
            return Err(LossError::InvalidInput(
                "accounting_tolerance_w must be finite and strictly positive",
            ));
        }
        Ok(Self {
            accounting_tolerance_w,
            receipts: Vec::new(),
            seen_ids: BTreeSet::new(),
            by_region: BTreeMap::new(),
        })
    }

    /// Record a loss channel after verifying unique identity, non-overlapping mechanism/region
    /// ownership (no Steinmetz-over-resolved-eddy or lumped-over-field-copper double counting),
    /// and upstream-debit == thermal-credit closure within tolerance.
    pub fn record(&mut self, receipt: LossOwnershipReceipt) -> Result<(), LossError> {
        if receipt.loss_id.trim().is_empty() || receipt.region_id.trim().is_empty() {
            return Err(LossError::InvalidInput(
                "loss_id and region_id must be non-empty",
            ));
        }
        if !receipt.upstream_debit_w.is_finite()
            || receipt.upstream_debit_w < 0.0
            || !receipt.thermal_credit_w.is_finite()
            || receipt.thermal_credit_w < 0.0
        {
            return Err(LossError::InvalidInput(
                "upstream_debit_w and thermal_credit_w must be finite and non-negative",
            ));
        }
        let discrepancy_w = (receipt.upstream_debit_w - receipt.thermal_credit_w).abs();
        if discrepancy_w > self.accounting_tolerance_w {
            return Err(LossError::ThermalBalanceMismatch {
                loss_id: receipt.loss_id,
                upstream_debit_w: receipt.upstream_debit_w,
                thermal_credit_w: receipt.thermal_credit_w,
                discrepancy_w,
                tolerance_w: self.accounting_tolerance_w,
            });
        }
        if self.seen_ids.contains(&receipt.loss_id) {
            return Err(LossError::DuplicateLossId(receipt.loss_id));
        }
        if let Some(existing) = self.by_region.get(&receipt.region_id) {
            for (existing_mech, existing_id) in existing {
                if existing_mech.overlaps(receipt.mechanism) {
                    return Err(LossError::DoubleCountedLoss {
                        region_id: receipt.region_id,
                        mechanism: receipt.mechanism,
                        existing_loss_id: existing_id.clone(),
                        conflicting_loss_id: receipt.loss_id,
                    });
                }
            }
        }
        self.seen_ids.insert(receipt.loss_id.clone());
        self.by_region
            .entry(receipt.region_id.clone())
            .or_default()
            .push((receipt.mechanism, receipt.loss_id.clone()));
        self.receipts.push(receipt);
        Ok(())
    }

    /// Reconcile field-resolved active-slot copper loss with lumped end-winding resistance loss
    /// on distinct non-overlapping regions so active-length `I^2 R` is never counted twice.
    pub fn reconcile_winding_copper_loss(
        &mut self,
        active_region_id: &str,
        end_winding_region_id: &str,
        field_resolved_active_w: f64,
        end_winding_lumped_w: f64,
    ) -> Result<(LossOwnershipReceipt, LossOwnershipReceipt), LossError> {
        if active_region_id.trim().is_empty()
            || end_winding_region_id.trim().is_empty()
            || active_region_id.trim() == end_winding_region_id.trim()
        {
            return Err(LossError::InvalidInput(
                "winding copper reconciliation requires distinct non-empty active and end-winding region IDs",
            ));
        }
        let active_rcpt = LossOwnershipReceipt {
            loss_id: format!("{active_region_id}.copper_field_resolved"),
            region_id: active_region_id.to_string(),
            mechanism: LossMechanism::CopperOhmic,
            resolved_or_modelled: LossResolution::ResolvedFieldPhysics,
            upstream_debit_w: field_resolved_active_w,
            thermal_credit_w: field_resolved_active_w,
            exclusions: vec![format!("lumped_i2r_excluded_on_{active_region_id}")],
        };
        let end_rcpt = LossOwnershipReceipt {
            loss_id: format!("{end_winding_region_id}.copper_end_winding_lumped"),
            region_id: end_winding_region_id.to_string(),
            mechanism: LossMechanism::CopperOhmic,
            resolved_or_modelled: LossResolution::LumpedCircuitElement,
            upstream_debit_w: end_winding_lumped_w,
            thermal_credit_w: end_winding_lumped_w,
            exclusions: vec![format!("active_slot_field_copper_owned_by_{active_region_id}")],
        };
        // Validate both against existing state before mutating ledger (transactional: zero partial publication).
        let mut staged = self.clone();
        staged.record(active_rcpt.clone())?;
        staged.record(end_rcpt.clone())?;
        *self = staged;
        Ok((active_rcpt, end_rcpt))
    }

    /// Recorded receipts in deterministic insertion order.
    #[must_use]
    pub fn receipts(&self) -> &[LossOwnershipReceipt] {
        &self.receipts
    }

    /// Close and verify aggregate electromagnetic-debit vs thermal-credit balance across all receipts.
    pub fn audit(&self) -> Result<LossOwnershipAudit, LossError> {
        let mut total_upstream = 0.0_f64;
        let mut total_thermal = 0.0_f64;
        let mut resolved_w = 0.0_f64;
        let mut modelled_w = 0.0_f64;
        let mut lumped_w = 0.0_f64;
        for r in &self.receipts {
            total_upstream += r.upstream_debit_w;
            total_thermal += r.thermal_credit_w;
            match r.resolved_or_modelled {
                LossResolution::ResolvedFieldPhysics => resolved_w += r.thermal_credit_w,
                LossResolution::ModelledPostProcessing => modelled_w += r.thermal_credit_w,
                LossResolution::LumpedCircuitElement => lumped_w += r.thermal_credit_w,
            }
        }
        let disc = (total_upstream - total_thermal).abs();
        if !disc.is_finite() || disc > self.accounting_tolerance_w {
            return Err(LossError::ThermalBalanceMismatch {
                loss_id: "ledger_total".to_string(),
                upstream_debit_w: total_upstream,
                thermal_credit_w: total_thermal,
                discrepancy_w: disc,
                tolerance_w: self.accounting_tolerance_w,
            });
        }
        Ok(LossOwnershipAudit {
            channel_count: self.receipts.len(),
            total_upstream_debit_w: total_upstream,
            total_thermal_credit_w: total_thermal,
            accounting_discrepancy_w: disc,
            resolved_physics_w: resolved_w,
            modelled_postproc_w: modelled_w,
            lumped_circuit_w: lumped_w,
        })
    }
}
