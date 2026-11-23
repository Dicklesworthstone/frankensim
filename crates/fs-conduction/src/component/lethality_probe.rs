//! Wave-1 purely observational thermal-lethality, FDA danger-zone, and surface
//! Maillard browning kinetics probe (`[S-W1]`, KM4.1).
//!
//! Reads core and surface temperatures (and optional dynamic surface water
//! activity `a_w`) through `SignalIn` ports from thermal owners such as
//! [`super::EnthalpyBody`] or [`super::ConductionBody`], integrates:
//!
//! 1. **USDA FSIS Appendix A pasteurization integral**
//!    `P_{T_ref}^z = integral 10^((T_core - T_ref) / z) dt` (explicitly
//!    distinguished from commercial-sterility *C. botulinum* `121.1 C` retort `F_0`),
//! 2. **FDA Food Code danger-zone residence time** (`41–135 F` = `278.15–330.3722 K`),
//! 3. **Surface Arrhenius–`a_w` Maillard browning index** aligned with KM0.4
//!    `data/matdb/kitchen-v1/kinetics/maillard-browning`.
//!
//! **Zero energy injection:** `stored_energy_j` is identically `0.0`, all ports
//! are signals (`Carrier::Signal`), and receipts are strictly lossless with zero
//! stored-energy change. Every output carries explicit
//! `PreOperationalDesignScreen / NoRegulatoryCertification` authority metadata.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::LN_10;
use core::num::NonZeroUsize;

use fs_blake3::DomainHasher;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_matdb::ConstitutiveModelCard;
use fs_math::det;
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortSpec, Proposal, Receipt};
use fs_qty::Dims;

use super::identity_of;
use crate::ConductionError;

/// Authority classification attached to every lethality/kinetics probe output.
pub const PROBE_AUTHORITY_CLASS: &str = "PreOperationalDesignScreen";
/// Explicit non-certification regulatory disclaimer carried on every probe output.
pub const PROBE_REGULATORY_DISCLAIMER: &str = "NoRegulatoryCertification";

/// KM0.4 `fs-matdb` law identifier for USDA FSIS Appendix A `D`/`z` pasteurization cards.
pub const PASTEURIZATION_LAW_ID: &str = "kitchen-pasteurization-dz-v1";
/// KM0.4 `fs-matdb` law identifier for Arrhenius–`a_w` Maillard browning cards.
pub const MAILLARD_LAW_ID: &str = "kitchen-maillard-arrhenius-aw";

/// FDA Food Code danger-zone lower temperature bound (`41 F` = `5.0 C`) [K].
pub const FDA_DANGER_ZONE_LOW_K: f64 = 278.15;
/// FDA Food Code danger-zone upper temperature bound (`135 F` = `57.2222... C`) [K].
pub const FDA_DANGER_ZONE_HIGH_K: f64 = 273.15 + (135.0 - 32.0) * 5.0 / 9.0;

/// Exact SI molar gas constant `R` [J/(mol K)].
const MOLAR_GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_618_153_24;
/// Guarded upper exponent ceiling for `det::exp` to prevent `f64` overflow.
const MAX_EXP_ARG: f64 = 700.0;

const DIMS_TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
const DIMS_TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const DIMS_INV_TIME: Dims = Dims([0, 0, -1, 0, 0, 0]);
const DIMS_MOLAR_ENERGY: Dims = Dims([2, 1, -2, 0, 0, -1]);

/// Explicit thermal-lethality reference basis preventing conflation of
/// low-temperature vegetative pasteurization with `121.1 C` retort sterilization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LethalityBasis {
    /// USDA FSIS Appendix A vegetative-pathogen pasteurization (`P_{T_ref}^z`,
    /// e.g. *Salmonella* at `60 C` or *Listeria* at `70 C`). Distinct from
    /// *C. botulinum* retort `F_0`.
    UsdaFsisAppendixAPasteurization,
    /// Commercial-sterility *C. botulinum* retort basis (`F_0` at `121.1 C`, `z = 10 K`).
    RetortBotulinumF0,
}

impl LethalityBasis {
    /// Stable machine-readable tag for receipts, logs, and snapshot identities.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UsdaFsisAppendixAPasteurization => "usda-fsis-appendix-a-pasteurization",
            Self::RetortBotulinumF0 => "retort-c-botulinum-f0",
        }
    }
}

/// Authority and regulatory-boundary metadata carried on every probe readout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeAuthorityMetadata {
    /// Always [`PROBE_AUTHORITY_CLASS`] (`"PreOperationalDesignScreen"`).
    pub authority_class: &'static str,
    /// Always [`PROBE_REGULATORY_DISCLAIMER`] (`"NoRegulatoryCertification"`).
    pub regulatory_disclaimer: &'static str,
    /// Declared thermal-lethality reference basis.
    pub lethality_basis: LethalityBasis,
}

/// Thermal-lethality `D`/`z` specification for [`ThermalLethalityAndSurfaceKineticsProbe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PasteurizationSpec {
    /// Reference temperature `T_ref` [K] (`> 0`, e.g., `333.15 K` for *Salmonella*).
    pub t_ref_k: f64,
    /// Decimal reduction time `D_ref` at `T_ref` [s] (`> 0`).
    pub d_ref_s: f64,
    /// Thermal resistance constant `z` [K] (`> 0`, temperature rise per 10x speedup).
    pub z_k: f64,
    /// Target log10 pathogen reduction (e.g., `6.5` beef, `7.0` poultry, `6.0` RTE).
    pub target_log_reduction: f64,
    /// Minimum active lethality temperature `T_min` [K] below which rate is zero.
    pub t_min_lethality_k: f64,
    /// Explicit lethality basis separating USDA Appendix A `P_{T_ref}^z` from retort `F_0`.
    pub basis: LethalityBasis,
}

impl PasteurizationSpec {
    /// USDA FSIS Appendix A *Salmonella* specification for cooked beef (`6.5-log10`,
    /// `T_ref = 60 C`, `D_ref = 110.77 s`, `z = 5.56 K`, `T_min = 54.44 C`).
    #[must_use]
    pub const fn usda_fsis_beef_salmonella() -> Self {
        Self {
            t_ref_k: 333.15,
            d_ref_s: 110.77,
            z_k: 5.56,
            target_log_reduction: 6.5,
            t_min_lethality_k: 327.59,
            basis: LethalityBasis::UsdaFsisAppendixAPasteurization,
        }
    }

    /// USDA FSIS Appendix A *Salmonella* specification for 5%-fat poultry (`7.0-log10`,
    /// `T_ref = 60 C`, `D_ref = 235.71 s`, `z = 6.39 K`, `T_min = 58.0 C`).
    #[must_use]
    pub const fn usda_fsis_poultry_salmonella() -> Self {
        Self {
            t_ref_k: 333.15,
            d_ref_s: 235.71,
            z_k: 6.39,
            target_log_reduction: 7.0,
            t_min_lethality_k: 331.15,
            basis: LethalityBasis::UsdaFsisAppendixAPasteurization,
        }
    }

    /// USDA FSIS *Listeria monocytogenes* specification for ready-to-eat meats
    /// (`6.0-log10`, `T_ref = 70 C`, `D_ref = 16.2 s`, `z = 7.5 K`, `T_min = 55.0 C`).
    #[must_use]
    pub const fn usda_fsis_listeria_rte() -> Self {
        Self {
            t_ref_k: 343.15,
            d_ref_s: 16.2,
            z_k: 7.5,
            target_log_reduction: 6.0,
            t_min_lethality_k: 328.15,
            basis: LethalityBasis::UsdaFsisAppendixAPasteurization,
        }
    }

    /// Load a validated pasteurization spec from a KM0.4 `kitchen-pasteurization-dz-v1`
    /// [`ConstitutiveModelCard`].
    ///
    /// # Errors
    /// Refuses mismatched law IDs, missing/wrongly dimensioned parameters, ambiguous
    /// `is_c_botulinum_retort_f0` flags, or physically invalid bounds.
    pub fn from_matdb_card(card: &ConstitutiveModelCard) -> Result<Self, ConductionError> {
        if card.law.0 != PASTEURIZATION_LAW_ID {
            return Err(config_err(format!(
                "expected pasteurization law `{PASTEURIZATION_LAW_ID}`, found `{}`",
                card.law.0
            )));
        }
        let flag = card_param(card, "is_c_botulinum_retort_f0", Dims::NONE)?;
        let basis = if flag.abs() <= 1e-12 {
            LethalityBasis::UsdaFsisAppendixAPasteurization
        } else if (flag - 1.0).abs() <= 1e-12 {
            LethalityBasis::RetortBotulinumF0
        } else {
            return Err(config_err(format!(
                "is_c_botulinum_retort_f0 must be 0 or 1, got {flag}"
            )));
        };
        let spec = Self {
            t_ref_k: card_param(card, "t_ref_k", DIMS_TEMPERATURE)?,
            d_ref_s: card_param(card, "d_ref_s", DIMS_TIME)?,
            z_k: card_param(card, "z_k", DIMS_TEMPERATURE)?,
            target_log_reduction: card_param(card, "target_log_reduction", Dims::NONE)?,
            t_min_lethality_k: card_param(card, "t_min_lethality_k", DIMS_TEMPERATURE)?,
            basis,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validate positivity and basis consistency (`RetortBotulinumF0` requires `T_ref >= 383.15 K`,
    /// while `UsdaFsisAppendixAPasteurization` refuses `T_ref >= 383.15 K` so retort `F_0`
    /// is never silently conflated with Appendix A pasteurization).
    pub fn validate(&self) -> Result<(), ConductionError> {
        require_pos("t_ref_k", self.t_ref_k)?;
        require_pos("d_ref_s", self.d_ref_s)?;
        require_pos("z_k", self.z_k)?;
        require_pos("target_log_reduction", self.target_log_reduction)?;
        require_pos("t_min_lethality_k", self.t_min_lethality_k)?;
        if self.t_min_lethality_k > self.t_ref_k {
            return Err(config_err(format!(
                "t_min_lethality_k ({}) cannot exceed t_ref_k ({})",
                self.t_min_lethality_k, self.t_ref_k
            )));
        }
        match self.basis {
            LethalityBasis::UsdaFsisAppendixAPasteurization if self.t_ref_k >= 383.15 => {
                Err(config_err(format!(
                    "USDA FSIS Appendix A pasteurization refuses retort-level T_ref={} K (>= 110 C); \
                     declare LethalityBasis::RetortBotulinumF0 explicitly for C. botulinum F0",
                    self.t_ref_k
                )))
            }
            LethalityBasis::RetortBotulinumF0 if self.t_ref_k < 383.15 => Err(config_err(format!(
                "RetortBotulinumF0 requires commercial-sterility T_ref >= 383.15 K (110 C), got {} K",
                self.t_ref_k
            ))),
            _ => Ok(()),
        }
    }

    /// Instantaneous lethal rate `10^((T - T_ref) / z)` [dimensionless equivalent-seconds per second].
    /// Returns `0.0` strictly below `t_min_lethality_k`.
    pub fn lethal_rate(&self, temperature_k: f64) -> Result<f64, ConductionError> {
        require_pos("core_temp_k", temperature_k)?;
        if temperature_k < self.t_min_lethality_k {
            return Ok(0.0);
        }
        let arg = LN_10 * (temperature_k - self.t_ref_k) / self.z_k;
        if !arg.is_finite() || arg > MAX_EXP_ARG {
            return Err(ConductionError::NonFinite {
                field: "pasteurization lethal rate exponent",
                bits: arg.to_bits(),
            });
        }
        Ok(det::exp(arg))
    }

    /// Required equivalent holding time `P_target = target_log_reduction * D_ref` [s].
    #[must_use]
    pub fn target_equivalent_time_s(&self) -> f64 {
        self.target_log_reduction * self.d_ref_s
    }
}

/// Surface Arrhenius–`a_w` Maillard browning specification matching KM0.4
/// `data/matdb/kitchen-v1/kinetics/maillard-browning`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaillardKineticsSpec {
    /// Pre-exponential frequency factor `A` [s^-1] (`> 0`).
    pub pre_exponential_a_inv_s: f64,
    /// Activation energy `E_a` [J/mol] (`> 0`).
    pub activation_energy_ea_j_mol: f64,
    /// Water-activity peak `a_w,peak` in `(0, 1]` where Maillard rate peaks (typically `0.70`).
    pub aw_peak: f64,
    /// Gaussian water-activity width `sigma_aw` (`> 0`, typically `0.18`).
    pub aw_sigma: f64,
    /// Asymptotic CIELAB color shift `Delta_E_max` (`> 0`, typically `58.0`).
    pub delta_e_max: f64,
    /// Characteristic extent scale for saturating `Delta_E` (`> 0`, typically `1.35`).
    pub delta_e_scale: f64,
    /// Characteristic visible browning onset temperature `T_onset` [K] (typically `393.15 K` = `120 C`).
    pub t_onset_k: f64,
    /// Minimum active kinetic integration temperature [K] below which rate is gated to zero (`333.15 K`).
    pub t_min_active_k: f64,
}

impl MaillardKineticsSpec {
    /// Default KM0.4 Maillard browning parameters (`A = 1.8e12 s^-1`, `E_a = 118 kJ/mol`,
    /// `a_w_peak = 0.70`, `a_w_sigma = 0.18`, `Delta_E_max = 58`, `Delta_E_scale = 1.35`).
    #[must_use]
    pub const fn kitchen_default() -> Self {
        Self {
            pre_exponential_a_inv_s: 1.8e12,
            activation_energy_ea_j_mol: 118_000.0,
            aw_peak: 0.70,
            aw_sigma: 0.18,
            delta_e_max: 58.0,
            delta_e_scale: 1.35,
            t_onset_k: 393.15,
            t_min_active_k: 333.15,
        }
    }

    /// Load a validated Maillard spec from a KM0.4 `kitchen-maillard-arrhenius-aw`
    /// [`ConstitutiveModelCard`].
    pub fn from_matdb_card(card: &ConstitutiveModelCard) -> Result<Self, ConductionError> {
        if card.law.0 != MAILLARD_LAW_ID {
            return Err(config_err(format!(
                "expected Maillard law `{MAILLARD_LAW_ID}`, found `{}`",
                card.law.0
            )));
        }
        let t_min_active_k = card.validity.bound("T").map_or(333.15, |(lo, _)| lo);
        let spec = Self {
            pre_exponential_a_inv_s: card_param(card, "pre_exponential_a", DIMS_INV_TIME)?,
            activation_energy_ea_j_mol: card_param(
                card,
                "activation_energy_ea",
                DIMS_MOLAR_ENERGY,
            )?,
            aw_peak: card_param(card, "aw_peak", Dims::NONE)?,
            aw_sigma: card_param(card, "aw_sigma", Dims::NONE)?,
            delta_e_max: card_param(card, "delta_e_max", Dims::NONE)?,
            delta_e_scale: card_param(card, "delta_e_scale", Dims::NONE)?,
            t_onset_k: card_param(card, "t_onset_k", DIMS_TEMPERATURE)?,
            t_min_active_k,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validate positivity and physical bounds of Maillard parameters.
    pub fn validate(&self) -> Result<(), ConductionError> {
        require_pos("pre_exponential_a_inv_s", self.pre_exponential_a_inv_s)?;
        require_pos(
            "activation_energy_ea_j_mol",
            self.activation_energy_ea_j_mol,
        )?;
        if !(self.aw_peak.is_finite() && self.aw_peak > 0.0 && self.aw_peak <= 1.0) {
            return Err(config_err(format!(
                "aw_peak must lie in (0, 1], got {}",
                self.aw_peak
            )));
        }
        require_pos("aw_sigma", self.aw_sigma)?;
        require_pos("delta_e_max", self.delta_e_max)?;
        require_pos("delta_e_scale", self.delta_e_scale)?;
        require_pos("t_onset_k", self.t_onset_k)?;
        require_pos("t_min_active_k", self.t_min_active_k)?;
        Ok(())
    }

    /// Instantaneous Arrhenius–`a_w` Maillard rate `k_M(T_s, a_w)` [s^-1].
    pub fn rate_inv_s(&self, surface_temp_k: f64, surface_aw: f64) -> Result<f64, ConductionError> {
        require_pos("surface_temp_k", surface_temp_k)?;
        require_unit_interval("surface_aw", surface_aw)?;
        if surface_temp_k < self.t_min_active_k {
            return Ok(0.0);
        }
        let arrhenius_arg =
            -self.activation_energy_ea_j_mol / (MOLAR_GAS_CONSTANT_J_MOL_K * surface_temp_k);
        let aw_delta = (surface_aw - self.aw_peak) / self.aw_sigma;
        let aw_arg = -0.5 * aw_delta * aw_delta;
        let rate = self.pre_exponential_a_inv_s * det::exp(arrhenius_arg + aw_arg);
        if !rate.is_finite() || rate < 0.0 {
            return Err(ConductionError::NonFinite {
                field: "maillard browning rate",
                bits: rate.to_bits(),
            });
        }
        Ok(rate)
    }

    /// Saturating CIELAB color-difference index `Delta_E = Delta_E_max * (1 - exp(-extent / scale))`.
    #[must_use]
    pub fn delta_e(&self, extent: f64) -> f64 {
        if extent <= 0.0 {
            return 0.0;
        }
        self.delta_e_max * (1.0 - det::exp(-extent / self.delta_e_scale))
    }
}

/// Integrated state of [`ThermalLethalityAndSurfaceKineticsProbe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LethalityProbeState {
    /// Accumulated equivalent pasteurization time `P_{T_ref}^z` [s].
    pub pasteurization_p_s: f64,
    /// Accumulated FDA Food Code danger-zone (`41–135 F`) residence time [s].
    pub danger_zone_residence_s: f64,
    /// Accumulated dimensionless Maillard browning reaction extent `integral k_M dt`.
    pub maillard_extent: f64,
    /// Total elapsed probe integration time [s].
    pub elapsed_s: f64,
    /// Peak observed core temperature [K] (`0.0` before first step).
    pub peak_core_temp_k: f64,
    /// Peak observed surface temperature [K] (`0.0` before first step).
    pub peak_surface_temp_k: f64,
}

impl LethalityProbeState {
    /// Fresh zeroed probe state prior to thermal exposure.
    #[must_use]
    pub const fn fresh() -> Self {
        Self {
            pasteurization_p_s: 0.0,
            danger_zone_residence_s: 0.0,
            maillard_extent: 0.0,
            elapsed_s: 0.0,
            peak_core_temp_k: 0.0,
            peak_surface_temp_k: 0.0,
        }
    }

    /// Validate finiteness and non-negativity of all state accumulators.
    pub fn validate(&self) -> Result<(), ConductionError> {
        require_nonneg("pasteurization_p_s", self.pasteurization_p_s)?;
        require_nonneg("danger_zone_residence_s", self.danger_zone_residence_s)?;
        require_nonneg("maillard_extent", self.maillard_extent)?;
        require_nonneg("elapsed_s", self.elapsed_s)?;
        require_nonneg("peak_core_temp_k", self.peak_core_temp_k)?;
        require_nonneg("peak_surface_temp_k", self.peak_surface_temp_k)?;
        Ok(())
    }

    /// Achieved log10 pathogen reduction `P_{T_ref}^z / D_ref`.
    #[must_use]
    pub fn log_reduction(&self, spec: &PasteurizationSpec) -> f64 {
        self.pasteurization_p_s / spec.d_ref_s
    }

    /// True once accumulated log10 reduction reaches `spec.target_log_reduction`.
    #[must_use]
    pub fn target_achieved(&self, spec: &PasteurizationSpec) -> bool {
        self.log_reduction(spec) >= spec.target_log_reduction
    }
}

/// Structured readout pairing integrated probe diagnostics with mandatory
/// `PreOperationalDesignScreen / NoRegulatoryCertification` authority metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeReadout {
    /// Accumulated equivalent pasteurization time `P_{T_ref}^z` [s].
    pub pasteurization_p_s: f64,
    /// Achieved log10 reduction `P_{T_ref}^z / D_ref`.
    pub log_reduction: f64,
    /// Whether `log_reduction >= target_log_reduction`.
    pub target_achieved: bool,
    /// Accumulated FDA Food Code danger-zone (`41–135 F`) residence time [s].
    pub danger_zone_residence_s: f64,
    /// Accumulated dimensionless Maillard extent `integral k_M dt`.
    pub maillard_extent: f64,
    /// Saturating CIELAB `Delta_E*` browning color shift.
    pub maillard_delta_e: f64,
    /// Mandatory design-screen / no-regulatory-certification authority tag.
    pub authority: ProbeAuthorityMetadata,
}

/// Purely observational Wave-1 `Component` integrating USDA FSIS Appendix A
/// pasteurization `P_{T_ref}^z`, FDA danger-zone residence time, and surface
/// Arrhenius Maillard browning without injecting or storing any energy.
///
/// Ports in declaration order:
/// - `core_temp_k` (`SignalIn`, width 1): core temperature [K].
/// - `surface_temp_k` (`SignalIn`, width 1): surface temperature [K].
/// - `surface_aw` (`SignalIn`, width 1, optional when `dynamic_surface_aw = true`):
///   surface water activity in `[0, 1]`.
/// - `pasteurization_p_s` (`SignalOut`, width 1): accumulated `P_{T_ref}^z` [s].
/// - `log_reduction` (`SignalOut`, width 1): accumulated `P_{T_ref}^z / D_ref`.
/// - `danger_zone_s` (`SignalOut`, width 1): accumulated FDA danger-zone time [s].
/// - `maillard_extent` (`SignalOut`, width 1): accumulated Maillard extent.
/// - `maillard_delta_e` (`SignalOut`, width 1): saturating CIELAB `Delta_E*`.
#[derive(Debug, Clone)]
pub struct ThermalLethalityAndSurfaceKineticsProbe {
    pasteurization: PasteurizationSpec,
    maillard: MaillardKineticsSpec,
    default_surface_aw: f64,
    dynamic_surface_aw: bool,
    ports: Vec<PortSpec>,
}

impl ThermalLethalityAndSurfaceKineticsProbe {
    /// Construct a validated purely observational Wave-1 thermal-lethality and
    /// surface-kinetics probe.
    ///
    /// # Errors
    /// Refuses invalid pasteurization or Maillard specs, or `default_surface_aw`
    /// outside `[0, 1]`.
    pub fn new(
        pasteurization: PasteurizationSpec,
        maillard: MaillardKineticsSpec,
        default_surface_aw: f64,
        dynamic_surface_aw: bool,
    ) -> Result<Self, ConductionError> {
        pasteurization.validate()?;
        maillard.validate()?;
        require_unit_interval("default_surface_aw", default_surface_aw)?;

        let one = NonZeroUsize::MIN;
        let mut ports = Vec::with_capacity(if dynamic_surface_aw { 8 } else { 7 });
        ports.push(PortSpec::signal_in(stable_id("core_temp_k")?, one));
        ports.push(PortSpec::signal_in(stable_id("surface_temp_k")?, one));
        if dynamic_surface_aw {
            ports.push(PortSpec::signal_in(stable_id("surface_aw")?, one));
        }
        ports.push(PortSpec::signal_out(stable_id("pasteurization_p_s")?, one));
        ports.push(PortSpec::signal_out(stable_id("log_reduction")?, one));
        ports.push(PortSpec::signal_out(stable_id("danger_zone_s")?, one));
        ports.push(PortSpec::signal_out(stable_id("maillard_extent")?, one));
        ports.push(PortSpec::signal_out(stable_id("maillard_delta_e")?, one));

        Ok(Self {
            pasteurization,
            maillard,
            default_surface_aw,
            dynamic_surface_aw,
            ports,
        })
    }

    /// Authority and non-certification disclaimer metadata for this probe.
    #[must_use]
    pub const fn authority_metadata(&self) -> ProbeAuthorityMetadata {
        ProbeAuthorityMetadata {
            authority_class: PROBE_AUTHORITY_CLASS,
            regulatory_disclaimer: PROBE_REGULATORY_DISCLAIMER,
            lethality_basis: self.pasteurization.basis,
        }
    }

    /// Pasteurization specification retained by this probe.
    #[must_use]
    pub const fn pasteurization_spec(&self) -> &PasteurizationSpec {
        &self.pasteurization
    }

    /// Maillard browning kinetics specification retained by this probe.
    #[must_use]
    pub const fn maillard_spec(&self) -> &MaillardKineticsSpec {
        &self.maillard
    }

    /// Build a structured [`ProbeReadout`] with authority metadata from `state`.
    #[must_use]
    pub fn readout(&self, state: &LethalityProbeState) -> ProbeReadout {
        let log_reduction = state.log_reduction(&self.pasteurization);
        ProbeReadout {
            pasteurization_p_s: state.pasteurization_p_s,
            log_reduction,
            target_achieved: log_reduction >= self.pasteurization.target_log_reduction,
            danger_zone_residence_s: state.danger_zone_residence_s,
            maillard_extent: state.maillard_extent,
            maillard_delta_e: self.maillard.delta_e(state.maillard_extent),
            authority: self.authority_metadata(),
        }
    }

    fn expected_input_len(&self) -> usize {
        if self.dynamic_surface_aw { 3 } else { 2 }
    }
}

impl Component for ThermalLethalityAndSurfaceKineticsProbe {
    type State = LethalityProbeState;
    type Error = ConductionError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-conduction::ThermalLethalityProbe",
        state_family: "thermal-lethality-probe-v1",
        schema_grammar: "pasteurization_p_s:f64, danger_zone_residence_s:f64, maillard_extent:f64, elapsed_s:f64, peak_core_temp_k:f64, peak_surface_temp_k:f64",
        codec_grammar: "six little-endian u64 words (canonical IEEE-754 f64 bits)",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if state.validate().is_err() {
            return false;
        }
        words.extend_from_slice(&[
            canonical_f64_word(state.pasteurization_p_s),
            canonical_f64_word(state.danger_zone_residence_s),
            canonical_f64_word(state.maillard_extent),
            canonical_f64_word(state.elapsed_s),
            canonical_f64_word(state.peak_core_temp_k),
            canonical_f64_word(state.peak_surface_temp_k),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 6 {
            return None;
        }
        let state = LethalityProbeState {
            pasteurization_p_s: f64::from_bits(words[0]),
            danger_zone_residence_s: f64::from_bits(words[1]),
            maillard_extent: f64::from_bits(words[2]),
            elapsed_s: f64::from_bits(words[3]),
            peak_core_temp_k: f64::from_bits(words[4]),
            peak_surface_temp_k: f64::from_bits(words[5]),
        };
        state.validate().ok().map(|()| state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let mut h = DomainHasher::new("fs-conduction/thermal-lethality-probe/v1");
        h.update(PROBE_AUTHORITY_CLASS.as_bytes());
        h.update(&[0]);
        h.update(PROBE_REGULATORY_DISCLAIMER.as_bytes());
        h.update(&[0]);
        h.update(self.pasteurization.basis.as_str().as_bytes());
        h.update(&[0]);
        for v in [
            self.pasteurization.t_ref_k,
            self.pasteurization.d_ref_s,
            self.pasteurization.z_k,
            self.pasteurization.target_log_reduction,
            self.pasteurization.t_min_lethality_k,
            self.maillard.pre_exponential_a_inv_s,
            self.maillard.activation_energy_ea_j_mol,
            self.maillard.aw_peak,
            self.maillard.aw_sigma,
            self.maillard.delta_e_max,
            self.maillard.delta_e_scale,
            self.maillard.t_onset_k,
            self.maillard.t_min_active_k,
            self.default_surface_aw,
        ] {
            h.update(&canonical_f64_word(v).to_le_bytes());
        }
        h.update(&[u8::from(self.dynamic_surface_aw)]);
        identity_of(&h, words);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    /// Purely observational probe: zero stored energy at every state.
    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        state.validate()?;
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint().map_err(|_| ConductionError::Cancelled {
            stage: "thermal-lethality-probe-propose",
            at: 0,
        })?;
        old.validate()?;
        require_pos("dt_s", dt_s)?;
        let expected_in = self.expected_input_len();
        if inputs.len() != expected_in {
            return Err(config_err(format!(
                "lethality probe inputs length {} != expected {expected_in}",
                inputs.len()
            )));
        }
        if outputs.len() != 5 {
            return Err(config_err(format!(
                "lethality probe outputs length {} != expected 5",
                outputs.len()
            )));
        }
        let core_temp_k = inputs[0];
        let surface_temp_k = inputs[1];
        let surface_aw = if self.dynamic_surface_aw {
            inputs[2]
        } else {
            self.default_surface_aw
        };
        require_pos("core_temp_k", core_temp_k)?;
        require_pos("surface_temp_k", surface_temp_k)?;
        require_unit_interval("surface_aw", surface_aw)?;

        let dp = self.pasteurization.lethal_rate(core_temp_k)? * dt_s;
        let in_danger =
            core_temp_k >= FDA_DANGER_ZONE_LOW_K && core_temp_k <= FDA_DANGER_ZONE_HIGH_K;
        let d_danger = if in_danger { dt_s } else { 0.0 };
        let d_maillard = self.maillard.rate_inv_s(surface_temp_k, surface_aw)? * dt_s;

        let next = LethalityProbeState {
            pasteurization_p_s: old.pasteurization_p_s + dp,
            danger_zone_residence_s: old.danger_zone_residence_s + d_danger,
            maillard_extent: old.maillard_extent + d_maillard,
            elapsed_s: old.elapsed_s + dt_s,
            peak_core_temp_k: old.peak_core_temp_k.max(core_temp_k),
            peak_surface_temp_k: old.peak_surface_temp_k.max(surface_temp_k),
        };
        next.validate()?;

        *new = next;
        outputs[0] = next.pasteurization_p_s;
        outputs[1] = next.log_reduction(&self.pasteurization);
        outputs[2] = next.danger_zone_residence_s;
        outputs[3] = next.maillard_extent;
        outputs[4] = self.maillard.delta_e(next.maillard_extent);

        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

fn stable_id(name: &'static str) -> Result<StableId, ConductionError> {
    StableId::new(name).map_err(|error| config_err(format!("port `{name}`: {error:?}")))
}

fn config_err(what: String) -> ConductionError {
    ConductionError::Config {
        parameter: "thermal lethality probe",
        what,
    }
}

fn require_pos(field: &'static str, value: f64) -> Result<(), ConductionError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(config_err(format!(
            "`{field}` must be finite and > 0, got {value}"
        )))
    }
}

fn require_nonneg(field: &'static str, value: f64) -> Result<(), ConductionError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(config_err(format!(
            "`{field}` must be finite and >= 0, got {value}"
        )))
    }
}

fn require_unit_interval(field: &'static str, value: f64) -> Result<(), ConductionError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(config_err(format!(
            "`{field}` must be finite and in [0, 1], got {value}"
        )))
    }
}

fn canonical_f64_word(value: f64) -> u64 {
    if value.to_bits() == (-0.0_f64).to_bits() {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

fn card_param(
    card: &ConstitutiveModelCard,
    name: &str,
    expected_dims: Dims,
) -> Result<f64, ConductionError> {
    let param = card
        .parameters
        .get(name)
        .ok_or_else(|| config_err(format!("card `{}` missing parameter `{name}`", card.law.0)))?;
    if param.dims != expected_dims {
        return Err(ConductionError::Dimensions {
            context: format!("card `{}` parameter `{name}`", card.law.0),
            expected: expected_dims.0,
            found: param.dims.0,
        });
    }
    Ok(param.value)
}
