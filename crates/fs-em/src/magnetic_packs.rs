//! Source-pack bridges for electrical-steel magnetization curves, regime-bounded
//! core-loss fits, permanent-magnet recoil/demagnetization admission, and
//! explicit cross-product non-transfer guards (`frankensim-7sga6.1.12` / M12).
//!
//! # Scientific & Provenance Boundaries
//!
//! 1. **No silent product fusion:** Unrelated electrical-steel or magnet decks
//!    (e.g., NASA-TN-D-8184 M19 B-H curve, Tempel 24N208 0.025 in rating, and
//!    Torrent 2018 Cogent M290-50A 0.50 mm loss fits; or Jinshan N42 vs NGYC
//!    N42; or Sjolund 2020 Y30 midpoints vs Kim & Baek 2026 Y30 FEA demag)
//!    remain distinct sources and are refused if mixed inside one adapter.
//! 2. **Grade names never fabricate a constitutive law:** Incomplete catalog-only
//!    permanent-magnet packs that supply `Br`/`Hcj` without measured
//!    `recoil_magnetic_permeability` and parallel/transverse recoil bounds are
//!    refused by [`ResolvedRecoilMaterial::resolve`].
//! 3. **Exact domain & waveform refusal:** Evaluation outside declared
//!    frequency, flux-density, temperature, or waveform bounds refuses cleanly
//!    instead of extrapolating.

#![forbid(unsafe_code)]

use core::fmt;

use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::{
    field_storage::{
        MAGNETIC_PERMEABILITY_DIMS,
        nonlinear::{REVERSIBLE_FIELD_STRENGTH_PROPERTY, ReversibleMagneticMaterial},
        permanent::{
            FIELD_STRENGTH_DIMS, FLUX_DENSITY_DIMS, RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY,
            RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY, RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY,
            RECOIL_PERMEABILITY_PROPERTY, REMANENT_FLUX_DENSITY_PROPERTY, ResolvedRecoilMaterial,
        },
    },
    state_point::MaterialPropertySelection,
};
use fs_math::det;
use fs_qty::{Dims, QuantitySpec, Temperature};

use crate::loss::{
    LossError, LossMechanism, LossOwnershipReceipt, LossResolution, WaveformClass,
};

/// Vacuum magnetic permeability `mu_0 = 4 * pi * 1e-7` [H/m].
pub const MU_0_H_PER_M: f64 = 4.0e-7 * core::f64::consts::PI;

/// Typed refusal surface for magnetic source-pack adaptation and non-transfer guards.
#[derive(Debug, Clone, PartialEq)]
pub enum MagneticPackError {
    /// A required claim or validity axis was missing from the material card.
    MissingClaim(&'static str),
    /// A curve or parameter violated monotonicity, positivity, or finiteness.
    InvalidData(&'static str),
    /// Attempted to fuse claims originating from distinct electrical-steel or magnet products.
    CrossProductFusionRefused {
        /// Primary source provenance admitted first.
        primary_source: String,
        /// Conflicting source provenance rejected.
        conflicting_source: String,
    },
    /// Query point fell outside the card's declared experimental/fitted domain.
    OutOfDomain {
        /// Violated axis name.
        axis: &'static str,
        /// Observed query coordinate.
        observed: f64,
        /// Declared admissible lower bound.
        min: f64,
        /// Declared admissible upper bound.
        max: f64,
    },
    /// Requested excitation waveform did not match the source calibration class.
    WaveformRefused {
        /// Calibration waveform required by the source card.
        expected: WaveformClass,
        /// Requested excitation waveform.
        observed: WaveformClass,
    },
    /// Downstream `fs-material` field-storage refusal.
    FieldStorage(String),
    /// Downstream `fs-em::loss` error.
    Loss(LossError),
}

impl From<LossError> for MagneticPackError {
    fn from(err: LossError) -> Self {
        Self::Loss(err)
    }
}

impl fmt::Display for MagneticPackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "magnetic pack adapter error: {self:?}")
    }
}

impl std::error::Error for MagneticPackError {}

// ===========================================================================
// 1. Electrical Steel B-H Curve Adapter (NASA-TN-D-8184 M19 & Tabulated Steels)
// ===========================================================================

/// Validated monotone electrical-steel magnetization curve `B(H)` extracted
/// from a single-product `fs-matdb::MaterialCard` and convertible into an
/// executable [`ReversibleMagneticMaterial`] (`H(B)`) for
/// [`crate::planar::nonlinear::PlanarNonlinearMagnetostatics`].
#[derive(Debug, Clone, PartialEq)]
pub struct ElectricalSteelBhAdapter {
    /// Retained single-product source provenance string.
    source_provenance: String,
    /// Retained license identifier.
    license: String,
    /// Strictly increasing `(H [A/m], B [T])` source knots (`H > 0, B > 0`).
    knots_h_b: Vec<(f64, f64)>,
    /// Whether an explicit linear origin closure segment `(0, 0) -> (B_0, H_0)`
    /// is appended below the lowest tabulated flux density `B_0`.
    uses_linear_origin_closure: bool,
}

impl ElectricalSteelBhAdapter {
    /// Extract a strictly monotone electrical-steel `B(H)` curve from `card`.
    ///
    /// Refuses cards that lack `magnetic_flux_density(magnetic_field_strength)`,
    /// contain non-monotone or non-positive knots, or mix unrelated M19 product
    /// provenance inside the same `MaterialCard`.
    pub fn from_material_card(card: &MaterialCard) -> Result<Self, MagneticPackError> {
        let mut bh_claim: Option<&PropertyClaim> = None;
        let mut first_source: Option<&str> = None;
        for (_, claim) in card.claims().claims_ordered() {
            if let Some(prev) = first_source {
                if !sources_belong_to_same_deck(prev, &claim.provenance.source) {
                    return Err(MagneticPackError::CrossProductFusionRefused {
                        primary_source: prev.to_string(),
                        conflicting_source: claim.provenance.source.clone(),
                    });
                }
            } else {
                first_source = Some(&claim.provenance.source);
            }
            if claim.key.name() == "magnetic_flux_density" {
                if bh_claim.is_some() {
                    return Err(MagneticPackError::InvalidData(
                        "ambiguous multiple magnetic_flux_density curves in card",
                    ));
                }
                bh_claim = Some(claim);
            }
        }
        let claim = bh_claim.ok_or(MagneticPackError::MissingClaim("magnetic_flux_density"))?;
        let PropertyValue::Curve {
            abscissa,
            knots,
            ..
        } = &claim.value
        else {
            return Err(MagneticPackError::InvalidData(
                "magnetic_flux_density claim must be a Curve over magnetic_field_strength",
            ));
        };
        if abscissa != "magnetic_field_strength" {
            return Err(MagneticPackError::InvalidData(
                "magnetic_flux_density curve abscissa must be magnetic_field_strength",
            ));
        }
        if knots.len() < 2 {
            return Err(MagneticPackError::InvalidData(
                "electrical-steel B-H curve requires at least two knots",
            ));
        }
        let mut prev_h = 0.0_f64;
        let mut prev_b = 0.0_f64;
        for &(h, b) in knots {
            if !(h.is_finite() && b.is_finite() && h > prev_h && b > prev_b) {
                return Err(MagneticPackError::InvalidData(
                    "B-H knots must be finite and strictly increasing with H > 0, B > 0",
                ));
            }
            prev_h = h;
            prev_b = b;
        }
        Ok(Self {
            source_provenance: claim.provenance.source.clone(),
            license: claim.provenance.license.clone(),
            knots_h_b: knots.clone(),
            uses_linear_origin_closure: knots[0].1 > 0.0,
        })
    }

    /// Retained source provenance string.
    #[must_use]
    pub fn source_provenance(&self) -> &str {
        &self.source_provenance
    }

    /// Tabulated `(H [A/m], B [T])` knots.
    #[must_use]
    pub fn knots_h_b(&self) -> &[(f64, f64)] {
        &self.knots_h_b
    }

    /// Tabulated flux-density domain `[B_first, B_max]` [T].
    #[must_use]
    pub fn tabulated_b_range_t(&self) -> [f64; 2] {
        [
            self.knots_h_b[0].1,
            self.knots_h_b[self.knots_h_b.len() - 1].1,
        ]
    }

    /// Whether a linear `(0, 0) -> (B_0, H_0)` origin segment is required below `B_0`.
    #[must_use]
    pub const fn uses_linear_origin_closure(&self) -> bool {
        self.uses_linear_origin_closure
    }

    /// Evaluate inverse field strength `H(B)` [A/m] via exact piecewise-linear
    /// interpolation inside `[0, B_max]`, refusing `B < 0` or `B > B_max`.
    pub fn eval_h_at_b(&self, b_t: f64) -> Result<f64, MagneticPackError> {
        let b_max = self.knots_h_b[self.knots_h_b.len() - 1].1;
        if !(b_t.is_finite() && (0.0..=b_max).contains(&b_t)) {
            return Err(MagneticPackError::OutOfDomain {
                axis: "magnetic_flux_density_t",
                observed: b_t,
                min: 0.0,
                max: b_max,
            });
        }
        if b_t == 0.0 {
            return Ok(0.0);
        }
        let (h0, b0) = self.knots_h_b[0];
        if b_t <= b0 {
            return Ok(h0 * (b_t / b0));
        }
        for window in self.knots_h_b.windows(2) {
            let (ha, ba) = window[0];
            let (hb, bb) = window[1];
            if b_t <= bb {
                let frac = (b_t - ba) / (bb - ba);
                return Ok(ha + frac * (hb - ha));
            }
        }
        Ok(self.knots_h_b[self.knots_h_b.len() - 1].0)
    }

    /// Secant relative permeability `B / (mu_0 * H)` at knot `index`.
    pub fn knot_relative_permeability(&self, index: usize) -> Result<f64, MagneticPackError> {
        let &(h, b) = self
            .knots_h_b
            .get(index)
            .ok_or(MagneticPackError::InvalidData("knot index out of range"))?;
        Ok(b / (MU_0_H_PER_M * h))
    }

    /// Construct an executable [`ReversibleMagneticMaterial`] (`H(B)` inverse
    /// curve) bounded strictly to `[0, B_max]` for use in
    /// [`crate::planar::nonlinear::PlanarNonlinearMagnetostatics`].
    pub fn build_reversible_material(
        &self,
        temperature_k: f64,
    ) -> Result<ReversibleMagneticMaterial, MagneticPackError> {
        if !(temperature_k.is_finite() && temperature_k > 0.0) {
            return Err(MagneticPackError::OutOfDomain {
                axis: "temperature_k",
                observed: temperature_k,
                min: f64::MIN_POSITIVE,
                max: 1_500.0,
            });
        }
        let b_max = self.knots_h_b[self.knots_h_b.len() - 1].1;
        let mut hb_knots = Vec::with_capacity(self.knots_h_b.len() + 1);
        hb_knots.push((0.0, 0.0));
        for &(h, b) in &self.knots_h_b {
            hb_knots.push((b, h));
        }

        let mut claims = ClaimSet::new();
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(REVERSIBLE_FIELD_STRENGTH_PROPERTY, FIELD_STRENGTH_DIMS),
                value: PropertyValue::Curve {
                    abscissa: "B".into(),
                    abscissa_dims: FLUX_DENSITY_DIMS,
                    knots: hb_knots,
                    dims: FIELD_STRENGTH_DIMS,
                },
                validity: ValidityDomain::unconstrained()
                    .with_quantity(
                        "T",
                        QuantitySpec::dimensional(Temperature::DIMS),
                        temperature_k,
                        temperature_k,
                    )
                    .with_quantity("B", QuantitySpec::dimensional(FLUX_DENSITY_DIMS), 0.0, b_max),
                interpolation: InterpolationPolicy::LinearInside,
                uncertainty: UncertaintyModel::Unstated,
                observations: vec![],
                provenance: Provenance {
                    source: format!(
                        "{} (explicit inverse H(B), linear origin closure below {:.4} T)",
                        self.source_provenance, self.knots_h_b[0].1
                    ),
                    license: self.license.clone(),
                    artifact: None,
                },
            })
            .map_err(|e| MagneticPackError::FieldStorage(format!("{e:?}")))?;

        let card = MaterialCard::assemble(
            MaterialStateId {
                chemistry: "electrical-steel-m19-source-bound".into(),
                phase: "solid".into(),
                process: "single-deck-tabulated-bh".into(),
                revision: 0,
            },
            claims,
            vec![],
        )
        .map_err(|e| MagneticPackError::FieldStorage(format!("{e:?}")))?;

        let point = QueryPoint::new()
            .with_quantity(
                "T",
                QuantitySpec::dimensional(Temperature::DIMS),
                temperature_k,
            )
            .map_err(|e| MagneticPackError::FieldStorage(format!("{e:?}")))?
            .with_quantity("B", QuantitySpec::dimensional(FLUX_DENSITY_DIMS), 0.0)
            .map_err(|e| MagneticPackError::FieldStorage(format!("{e:?}")))?;

        ReversibleMagneticMaterial::resolve(
            &card,
            &point,
            "B",
            b_max,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .map_err(|e| MagneticPackError::FieldStorage(format!("{e:?}")))
    }
}

// ===========================================================================
// 2. Torrent (2018) Cogent M19 (M290-50A 0.5 mm) Separated Core-Loss Adapter
// ===========================================================================

/// Evaluated separated sinusoidal core loss from Torrent et al. (2018) Eq. (4)
/// and Eq. (5) for Cogent M19 (`EN 10106 M290-50A`, `0.50 mm` lamination).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorrentM19LossBreakdown {
    /// Hysteresis volumetric loss density `p_h` [W / m^3].
    pub hysteresis_w_m3: f64,
    /// Eddy-current volumetric loss density `p_e` [W / m^3].
    pub eddy_w_m3: f64,
    /// Total volumetric loss density `p_h + p_e` [W / m^3].
    pub total_w_m3: f64,
    /// Specific hysteresis loss [W / kg] at caller-supplied steel density.
    pub hysteresis_w_kg: f64,
    /// Specific eddy-current loss [W / kg] at caller-supplied steel density.
    pub eddy_w_kg: f64,
    /// Total specific loss [W / kg] at caller-supplied steel density.
    pub total_w_kg: f64,
}

/// Regime-bounded separated hysteresis + eddy core-loss evaluator loaded
/// directly from the `torrent-2018-m19-steinmetz-inputs` `MaterialCard`.
///
/// Torrent et al. (2018), *Energies* 11(6):1549, Eq. (4) & Eq. (5) express loss
/// density in `W / dm^3` (`= 1000 W / m^3`):
/// - `p_h [W/dm^3] = s_4 * k_h * f^a * B^n`
/// - `p_e [W/dm^3] = s_5 * k_f * f^x * e^y * B^z`
#[derive(Debug, Clone, PartialEq)]
pub struct TorrentM19LossAdapter {
    source_provenance: String,
    k_h: f64,
    a_freq: f64,
    n_flux: f64,
    scale_eq4: f64,
    k_f: f64,
    x_freq: f64,
    thickness_m: f64,
    y_thick: f64,
    z_flux: f64,
    scale_eq5: f64,
    freq_range_hz: [f64; 2],
    flux_range_t: [f64; 2],
}

impl TorrentM19LossAdapter {
    /// Extract the Torrent (2018) Cogent M19 Eq. (4) and Eq. (5) coefficients
    /// and validity bounds directly from a compiled `MaterialCard`.
    pub fn from_material_card(card: &MaterialCard) -> Result<Self, MagneticPackError> {
        let mut first_source: Option<&str> = None;
        for (_, claim) in card.claims().claims_ordered() {
            if let Some(prev) = first_source {
                if !sources_belong_to_same_deck(prev, &claim.provenance.source) {
                    return Err(MagneticPackError::CrossProductFusionRefused {
                        primary_source: prev.to_string(),
                        conflicting_source: claim.provenance.source.clone(),
                    });
                }
            } else {
                first_source = Some(&claim.provenance.source);
            }
        }
        let find_scalar = |name: &'static str| -> Result<(f64, &PropertyClaim), MagneticPackError> {
            let (_, claim) = card
                .claims()
                .claims_ordered()
                .find(|(_, c)| c.key.name() == name)
                .ok_or(MagneticPackError::MissingClaim(name))?;
            let PropertyValue::Scalar { value, .. } = claim.value else {
                return Err(MagneticPackError::InvalidData("expected scalar claim"));
            };
            if !(value.is_finite() && value > 0.0) {
                return Err(MagneticPackError::InvalidData(
                    "loss coefficient must be finite strictly positive",
                ));
            }
            Ok((value, claim))
        };

        let (k_h, eq4_claim) = find_scalar("equation_4_reported_k_h_numeric")?;
        let (a_freq, _) = find_scalar("equation_4_frequency_exponent_a")?;
        let (n_flux, _) = find_scalar("equation_4_flux_density_exponent_n")?;
        let (scale_eq4, _) = find_scalar("equation_4_reported_output_scale_numeric")?;

        let (k_f, _) = find_scalar("equation_5_reported_k_f_numeric")?;
        let (x_freq, _) = find_scalar("equation_5_frequency_exponent_x")?;
        let (thickness_m, _) = find_scalar("equation_5_sheet_thickness_e")?;
        let (y_thick, _) = find_scalar("equation_5_thickness_exponent_y")?;
        let (z_flux, _) = find_scalar("equation_5_flux_density_exponent_z")?;
        let (scale_eq5, _) = find_scalar("equation_5_reported_output_scale_numeric")?;

        // Enforce sinusoidal-excitation metadata flag from the source card.
        let Some((sin_lo, sin_hi)) = eq4_claim.validity.bound("source_excitation_is_sinusoidal")
        else {
            return Err(MagneticPackError::MissingClaim(
                "source_excitation_is_sinusoidal",
            ));
        };
        if (sin_lo - 1.0).abs() > 1.0e-12 || (sin_hi - 1.0).abs() > 1.0e-12 {
            return Err(MagneticPackError::InvalidData(
                "Torrent M19 loss card must declare sinusoidal excitation",
            ));
        }
        let (f_min, f_max) = eq4_claim
            .validity
            .bound("source_fit_frequency")
            .ok_or(MagneticPackError::MissingClaim("source_fit_frequency"))?;
        let (b_min, b_max) = eq4_claim
            .validity
            .bound("source_fit_flux_density")
            .ok_or(MagneticPackError::MissingClaim("source_fit_flux_density"))?;

        Ok(Self {
            source_provenance: eq4_claim.provenance.source.clone(),
            k_h,
            a_freq,
            n_flux,
            scale_eq4,
            k_f,
            x_freq,
            thickness_m,
            y_thick,
            z_flux,
            scale_eq5,
            freq_range_hz: [f_min, f_max],
            flux_range_t: [b_min, b_max],
        })
    }

    /// Declared admissible frequency interval `[f_min, f_max]` [Hz].
    #[must_use]
    pub const fn frequency_range_hz(&self) -> [f64; 2] {
        self.freq_range_hz
    }

    /// Declared admissible flux-density interval `[B_min, B_max]` [T].
    #[must_use]
    pub const fn flux_density_range_t(&self) -> [f64; 2] {
        self.flux_range_t
    }

    /// Declared lamination thickness `e` [m].
    #[must_use]
    pub const fn sheet_thickness_m(&self) -> f64 {
        self.thickness_m
    }

    /// Source provenance string.
    #[must_use]
    pub fn source_provenance(&self) -> &str {
        &self.source_provenance
    }

    /// Evaluate separated hysteresis and eddy-current losses at `(freq_hz, peak_b_t)`
    /// for sinusoidal excitation and caller-declared electrical-steel mass density
    /// `steel_density_kg_m3` [kg/m^3] (e.g., `7650.0 kg/m^3` for M290-50A).
    pub fn evaluate_point(
        &self,
        freq_hz: f64,
        peak_b_t: f64,
        waveform: WaveformClass,
        steel_density_kg_m3: f64,
    ) -> Result<TorrentM19LossBreakdown, MagneticPackError> {
        if waveform != WaveformClass::Sinusoidal {
            return Err(MagneticPackError::WaveformRefused {
                expected: WaveformClass::Sinusoidal,
                observed: waveform,
            });
        }
        if !(freq_hz.is_finite()
            && (self.freq_range_hz[0]..=self.freq_range_hz[1]).contains(&freq_hz))
        {
            return Err(MagneticPackError::OutOfDomain {
                axis: "frequency_hz",
                observed: freq_hz,
                min: self.freq_range_hz[0],
                max: self.freq_range_hz[1],
            });
        }
        if !(peak_b_t.is_finite()
            && (self.flux_range_t[0]..=self.flux_range_t[1]).contains(&peak_b_t))
        {
            return Err(MagneticPackError::OutOfDomain {
                axis: "peak_flux_density_t",
                observed: peak_b_t,
                min: self.flux_range_t[0],
                max: self.flux_range_t[1],
            });
        }
        if !(steel_density_kg_m3.is_finite() && steel_density_kg_m3 > 0.0) {
            return Err(MagneticPackError::InvalidData(
                "steel_density_kg_m3 must be finite strictly positive",
            ));
        }

        // Torrent et al. (2018) Eq. (4) & Eq. (5) output in W / dm^3 (= 1000 W / m^3).
        let p_h_w_dm3 = self.scale_eq4
            * self.k_h
            * det::pow(freq_hz, self.a_freq)
            * det::pow(peak_b_t, self.n_flux);
        let p_e_w_dm3 = self.scale_eq5
            * self.k_f
            * det::pow(freq_hz, self.x_freq)
            * det::pow(self.thickness_m, self.y_thick)
            * det::pow(peak_b_t, self.z_flux);

        let hysteresis_w_m3 = 1_000.0 * p_h_w_dm3;
        let eddy_w_m3 = 1_000.0 * p_e_w_dm3;
        let total_w_m3 = hysteresis_w_m3 + eddy_w_m3;
        Ok(TorrentM19LossBreakdown {
            hysteresis_w_m3,
            eddy_w_m3,
            total_w_m3,
            hysteresis_w_kg: hysteresis_w_m3 / steel_density_kg_m3,
            eddy_w_kg: eddy_w_m3 / steel_density_kg_m3,
            total_w_kg: total_w_m3 / steel_density_kg_m3,
        })
    }

    /// Build separate PO-2 non-double-counting [`LossOwnershipReceipt`] entries
    /// for hysteresis (`CoreHysteresis`) and classical eddy (`CoreEddy`) over
    /// `core_volume_m3` so downstream [`crate::loss::LossOwnershipLedger`] can
    /// admit hysteresis-only when eddy currents are field-resolved.
    pub fn build_split_ownership_receipts(
        &self,
        region_id: &str,
        loss_id_prefix: &str,
        core_volume_m3: f64,
        breakdown: &TorrentM19LossBreakdown,
    ) -> Result<(LossOwnershipReceipt, LossOwnershipReceipt), MagneticPackError> {
        if region_id.trim().is_empty()
            || loss_id_prefix.trim().is_empty()
            || !(core_volume_m3.is_finite() && core_volume_m3 > 0.0)
        {
            return Err(MagneticPackError::InvalidData(
                "non-empty region_id/prefix and positive core_volume_m3 required",
            ));
        }
        let p_h_w = breakdown.hysteresis_w_m3 * core_volume_m3;
        let p_e_w = breakdown.eddy_w_m3 * core_volume_m3;
        let hyst = LossOwnershipReceipt {
            loss_id: format!("{loss_id_prefix}.hysteresis"),
            region_id: region_id.to_string(),
            mechanism: LossMechanism::CoreHysteresis,
            resolved_or_modelled: LossResolution::ModelledPostProcessing,
            upstream_debit_w: p_h_w,
            thermal_credit_w: p_h_w,
            exclusions: vec!["excluded_if_resolved_hysteresis_present".to_string()],
        };
        let eddy = LossOwnershipReceipt {
            loss_id: format!("{loss_id_prefix}.eddy"),
            region_id: region_id.to_string(),
            mechanism: LossMechanism::CoreEddy,
            resolved_or_modelled: LossResolution::ModelledPostProcessing,
            upstream_debit_w: p_e_w,
            thermal_credit_w: p_e_w,
            exclusions: vec!["excluded_if_field_resolved_eddy_present".to_string()],
        };
        Ok((hyst, eddy))
    }
}

// ===========================================================================
// 3. Permanent-Magnet Endpoint Reader & Explicit Bounded-Recoil Builder
// ===========================================================================

/// Source-backed permanent-magnet endpoint properties extracted at one exact
/// declared measurement temperature `temperature_k` [K].
#[derive(Debug, Clone, PartialEq)]
pub struct MagnetTemperatureEndpoint {
    /// Retained source provenance string.
    pub source_provenance: String,
    /// Retained license identifier.
    pub license: String,
    /// Exact declared temperature [K] of this endpoint claim.
    pub temperature_k: f64,
    /// Remanent flux density `Br` [T].
    pub remanence_t: f64,
    /// Intrinsic coercivity `Hcj` [A/m].
    pub intrinsic_coercivity_a_m: f64,
    /// Optional normal coercivity `Hcb` [A/m].
    pub normal_coercivity_a_m: Option<f64>,
    /// Optional maximum energy product `(BH)_max` [J/m^3].
    pub bh_max_j_m3: Option<f64>,
}

/// Extract exact permanent-magnet `(Br, Hcj)` endpoints at `temperature_k` [K]
/// from a compiled `MaterialCard`, refusing any temperature outside the card's
/// declared measurement bounds (never extrapolating!).
pub fn extract_magnet_endpoint(
    card: &MaterialCard,
    temperature_k: f64,
) -> Result<MagnetTemperatureEndpoint, MagneticPackError> {
    if !(temperature_k.is_finite() && temperature_k > 0.0) {
        return Err(MagneticPackError::OutOfDomain {
            axis: "temperature_k",
            observed: temperature_k,
            min: f64::MIN_POSITIVE,
            max: 1_000.0,
        });
    }
    let matches_temp = |c: &PropertyClaim| -> bool {
        if let Some((lo, hi)) = c.validity.bound("temperature") {
            temperature_k >= lo - 1.0e-6 && temperature_k <= hi + 1.0e-6
        } else {
            true
        }
    };
    let find_at_temp = |name: &'static str| -> Option<(f64, &PropertyClaim)> {
        card.claims().claims_ordered().find_map(|(_, c)| {
            if c.key.name() == name && matches_temp(c) {
                if let PropertyValue::Scalar { value, .. } = c.value {
                    return Some((value, c));
                }
            }
            None
        })
    };
    let (remanence_t, br_claim) = find_at_temp("remanent_flux_density")
        .ok_or(MagneticPackError::OutOfDomain {
            axis: "temperature_k (remanent_flux_density)",
            observed: temperature_k,
            min: 0.0,
            max: 0.0,
        })?;
    let (intrinsic_coercivity_a_m, _) = find_at_temp("intrinsic_coercive_field_strength")
        .ok_or(MagneticPackError::MissingClaim(
            "intrinsic_coercive_field_strength",
        ))?;
    let normal_coercivity_a_m =
        find_at_temp("coercive_field_strength").map(|(v, _)| v);
    let bh_max_j_m3 =
        find_at_temp("maximum_magnetic_energy_product").map(|(v, _)| v);

    Ok(MagnetTemperatureEndpoint {
        source_provenance: br_claim.provenance.source.clone(),
        license: br_claim.provenance.license.clone(),
        temperature_k,
        remanence_t,
        intrinsic_coercivity_a_m,
        normal_coercivity_a_m,
        bh_max_j_m3,
    })
}

/// Construct an explicitly provenance-tagged [`ResolvedRecoilMaterial`] from a
/// [`MagnetTemperatureEndpoint`] combined with caller-explicit reversible recoil
/// parameters (`recoil_relative_permeability`, signed lower parallel knee limit
/// `h_min_parallel_a_m <= 0`, upper parallel limit `h_max_parallel_a_m >= 0`,
/// transverse limit `h_max_transverse_a_m >= 0`, and `recoil_provenance_note`).
///
/// The recoil slope and irreversible knee are NEVER silently inferred from
/// grade names, `Hcj`, or `Br^2 / (4 * mu_0 * BH_max)`; the caller must supply
/// and declare their provenance explicitly.
#[allow(clippy::too_many_arguments)]
pub fn build_explicit_recoil_material(
    endpoint: &MagnetTemperatureEndpoint,
    chemistry_label: &str,
    recoil_relative_permeability: f64,
    h_min_parallel_a_m: f64,
    h_max_parallel_a_m: f64,
    h_max_transverse_a_m: f64,
    recoil_provenance_note: &str,
) -> Result<ResolvedRecoilMaterial, MagneticPackError> {
    if chemistry_label.trim().is_empty() || recoil_provenance_note.trim().is_empty() {
        return Err(MagneticPackError::InvalidData(
            "chemistry_label and recoil_provenance_note must be non-empty",
        ));
    }
    if !(recoil_relative_permeability.is_finite() && recoil_relative_permeability >= 1.0) {
        return Err(MagneticPackError::InvalidData(
            "recoil_relative_permeability must be finite and >= 1.0",
        ));
    }
    if !(h_min_parallel_a_m.is_finite()
        && h_max_parallel_a_m.is_finite()
        && h_min_parallel_a_m <= 0.0
        && h_max_parallel_a_m >= 0.0
        && h_max_transverse_a_m.is_finite()
        && h_max_transverse_a_m >= 0.0)
    {
        return Err(MagneticPackError::InvalidData(
            "recoil field bounds must be finite with h_min <= 0 <= h_max and h_trans >= 0",
        ));
    }
    let mu_rec = recoil_relative_permeability * MU_0_H_PER_M;
    let validity = ValidityDomain::unconstrained().with_quantity(
        "T",
        QuantitySpec::dimensional(Temperature::DIMS),
        endpoint.temperature_k,
        endpoint.temperature_k,
    );
    let combined_source = format!(
        "{} + explicit-recoil-envelope: {}",
        endpoint.source_provenance, recoil_provenance_note
    );
    let make_claim = |name: &str, dims: Dims, value: f64| PropertyClaim {
        key: PropertyKey::new(name, dims),
        value: PropertyValue::Scalar { value, dims },
        validity: validity.clone(),
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        uncertainty: UncertaintyModel::Unstated,
        observations: vec![],
        provenance: Provenance {
            source: combined_source.clone(),
            license: endpoint.license.clone(),
            artifact: None,
        },
    };

    let mut claims = ClaimSet::new();
    for claim in [
        make_claim(
            RECOIL_PERMEABILITY_PROPERTY,
            MAGNETIC_PERMEABILITY_DIMS,
            mu_rec,
        ),
        make_claim(
            REMANENT_FLUX_DENSITY_PROPERTY,
            FLUX_DENSITY_DIMS,
            endpoint.remanence_t,
        ),
        make_claim(
            RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY,
            FIELD_STRENGTH_DIMS,
            h_min_parallel_a_m,
        ),
        make_claim(
            RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY,
            FIELD_STRENGTH_DIMS,
            h_max_parallel_a_m,
        ),
        make_claim(
            RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY,
            FIELD_STRENGTH_DIMS,
            h_max_transverse_a_m,
        ),
    ] {
        claims
            .insert_claim(claim)
            .map_err(|e| MagneticPackError::FieldStorage(format!("{e:?}")))?;
    }

    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: chemistry_label.to_string(),
            phase: "solid".into(),
            process: format!("explicit-recoil-{:.1}K", endpoint.temperature_k),
            revision: 0,
        },
        claims,
        vec![],
    )
    .map_err(|e| MagneticPackError::FieldStorage(format!("{e:?}")))?;

    let point = QueryPoint::new()
        .with_quantity(
            "T",
            QuantitySpec::dimensional(Temperature::DIMS),
            endpoint.temperature_k,
        )
        .map_err(|e| MagneticPackError::FieldStorage(format!("{e:?}")))?;

    ResolvedRecoilMaterial::resolve(&card, &point, MaterialPropertySelection::SingleClaimOnly)
        .map_err(|e| MagneticPackError::FieldStorage(format!("{e:?}")))
}

/// Detect cross-product fusion between distinct electrical-steel or magnet decks.
fn sources_belong_to_same_deck(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    // Check shared leading source prefix (up to first semicolon or 24 chars)
    // while explicitly flagging known distinct M19 / N42 / Y30 source families.
    let deck_tag = |s: &str| -> &'static str {
        let lower = s.to_ascii_lowercase();
        if lower.contains("nasa-tn-d-8184") {
            "nasa-tn-d-8184"
        } else if lower.contains("nasa-cr-4538") || lower.contains("24n208") {
            "nasa-cr-4538-tempel-24n208"
        } else if lower.contains("torrent") || lower.contains("m290-50a") {
            "torrent-2018-cogent-m19"
        } else if lower.contains("jinshan") || lower.contains("chang") {
            "jinshan-n42"
        } else if lower.contains("ngyc") || lower.contains("ningbo") {
            "ngyc-n42"
        } else if lower.contains("sjölund") || lower.contains("sjolund") {
            "sjolund-2020-y30"
        } else if lower.contains("kim") && lower.contains("baek") {
            "kim-baek-2026-y30"
        } else {
            "other"
        }
    };
    let ta = deck_tag(a);
    let tb = deck_tag(b);
    if ta != "other" && tb != "other" {
        return ta == tb;
    }
    a.split(';').next() == b.split(';').next()
}
