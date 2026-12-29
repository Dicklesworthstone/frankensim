//! Card-backed surface radiation for the steady P1 conduction rung.
//!
//! Three deliberately separate models live here:
//!
//! - [`LinearizedSurfaceRadiation`] produces a Robin row only inside an
//!   explicit small-temperature-departure domain and reports its discrepancy
//!   from the nonlinear Stefan-Boltzmann flux at the evaluated point.
//! - [`solve_with_ambient_radiation`] adds the nonlinear area-mean patch law
//!   to existing Robin convection, with separate convective/radiative heat
//!   records and both temperature and watt convergence gates.
//! - [`GrayDiffuseEnclosure`] solves the opaque, gray, diffuse radiosity
//!   equations for an admitted view-factor matrix.  The outer coupling driver
//!   freezes the resulting face fluxes for one conduction solve and repeats
//!   until both the surface-temperature criterion and the reassembled
//!   nonlinear solid residual pass their original tolerances.
//!
//! [`view_factors`] generates finite-geometry factors with bounded, cancellable
//! diffuse ray sampling and empirical replicate diagnostics. Closed-enclosure
//! use requires an explicit conservation projection within a caller budget.
//! Analytic and externally generated matrices remain supported; admission
//! checks row closure, non-negativity, and area-weighted reciprocity.

use std::collections::BTreeSet;

use fs_blake3::{ContentHash, DomainHasher, hash_domain};
use fs_exec::Cx;
use fs_matdb::{
    ClaimId, ClaimSelection, MaterialCard, PropertyClaim, PropertyUsageReceipt, QueryPoint,
    SelectionPolicy, UncertaintyModel,
};
use fs_qty::QuantitySpec;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};

use crate::ConductionError;
use crate::assemble::DofMap;
use crate::bc::ThermalBc;
use crate::interface::ThermalInterfaces;
use crate::material::TEMPERATURE_AXIS;
use crate::mesh::{BoundaryFace, ConductionMesh};
use crate::solve::{
    ConductionProblem, ConductionSolution, InitialGuess, SolveConfig, solve, solve_with_interfaces,
};

mod ambient;
mod adjoint;
pub use adjoint::{EnclosureRadiationGradient, EnclosureRadiationLinearization, pullback_gray_diffuse_enclosure};
mod radiosity_adjoint;
pub use radiosity_adjoint::{EnclosureRadiosityLinearization, EnclosureRadiosityPullback};
mod balance;
mod convection;
pub(crate) mod enclosure_exchange;
pub use enclosure_exchange::EnclosureExchangeReport;
mod material_exchange;
pub use material_exchange::RadiationExchange;
mod prepared;
/// Diffuse-gray surface exchange through a partially open black environment.
pub mod open;
pub use open::{OpenDiffuseEnclosure, OpenEnclosureSolution, OpenRadiationBoundary,
    OpenRadiosityReport, solve_with_open_gray_diffuse_enclosure};
pub(crate) mod equilibrium;
/// Spatially resolved nonlinear T^4 exchange and its exact local tangent.
pub mod pointwise;
/// Local P1 emission coupled to reflected, patch-uniform irradiation.
pub mod pointwise_enclosure;
/// Source-bearing passive reciprocal optics for two-sided diffuse sheets.
pub mod sheet;
pub use sheet::{ReciprocalSheetOptics, SheetExchange};
/// Layer-resolved nonisothermal plane-parallel absorption and thermal emission.
pub mod slab;
pub use slab::{AbsorbingLayer, AbsorbingSlab, SlabQuadrature, SlabQuadratureReport};
/// Explicit spectral surface data, shared Planck bands and spatial controls.
pub mod spectral;
pub use spectral::{
    BlackbodyBand, BlackbodyBandEmission, PointwisePatchEmissivity,
    SpectralBandEmissivity, SpectralBandExchange, SpectralEmissivityGradient,
    SpectralPointwiseControls, SpectralPointwiseReport, SpectralSpatialReport,
    SpectralSurfaceEmissivity, SurfaceSpectralBand, SurfaceSpectralBands,
};
pub use pointwise_enclosure::{
    MaterialEnclosureRadiationPatch, MaterialPointwiseEnclosureAssembly, MaterialPointwiseEnclosureRadiation,
    PointwiseBlackBathReport, PointwiseEnclosureAssembly, PointwiseEnclosurePatchReport, PointwiseEnclosureRadiation,
    PointwiseEnclosureReport, PointwiseEnclosureTolerance,
};
pub use pointwise::{
    MaterialAmbientRadiationPatch, MaterialGraySurfaceLaw, MaterialGraySurfacePath, MaterialPointwiseAmbientRadiation, MaterialRadiationNodeState,
    PointwiseAmbientRadiation, PointwiseRadiationAssembly, PointwiseRadiationParameterGradient,
    PointwiseRadiationPatchReport,
    PointwiseRadiationReport,
};
pub use prepared::PreparedRadiosity;
pub use equilibrium::EnclosureEquilibriumReport;
pub use convection::{ConvectiveEnclosureSolution, solve_with_convective_gray_diffuse_enclosure};
/// Mesh-independent multi-body gray and spectral radiosity over admitted view factors.
pub mod multibody;
pub use multibody::{
    MultiBodyRadiositySolution, MultiBodySpectralRadiositySolution, SpectralBandRadiosityReport,
    solve_multibody_gray_radiosity, solve_multibody_gray_radiosity_with_tangent,
    solve_multibody_spectral_radiosity,
};
pub mod view_factors;
pub use ambient::{
    AmbientRadiationConfig, AmbientRadiationPatch, AmbientRadiationPatchReport,
    AmbientRadiationReport, AmbientRadiationSolution, solve_with_ambient_radiation,
    AmbientRadiationGradient, AmbientRadiationLinearization, pullback_ambient_radiation,
};
pub(crate) use ambient::{AmbientRadiationTrial, solve_ambient_radiation_with};

/// CODATA exact SI value after the 2019 kelvin redefinition, W/(m² K⁴).
pub const STEFAN_BOLTZMANN_W_M2_K4: f64 = 5.670_374_419e-8;

/// A cancellation poll at a named radiosity stage and step. The `Cx` entry points
/// pass `Cx::checkpoint` mapped to `ConductionError::Cancelled { stage, at }`; an
/// owner that holds only a checkpoint closure passes its own.
pub(crate) type RadiosityPoll<'p> =
    dyn FnMut(&'static str, usize) -> Result<(), ConductionError> + 'p;

pub use fs_material::thermal::source::{EMISSIVITY_DIMS, SURFACE_EMISSIVITY_PROPERTY};

const VIEW_FACTOR_IDENTITY_DOMAIN: &str = "org.frankensim.fs-conduction.view-factors.v1";
const RADIATION_MESH_IDENTITY_DOMAIN: &str = "org.frankensim.fs-conduction.radiation-mesh.v1";
const MAX_ENCLOSURE_SURFACES: usize = 256;

fn radiation_error(
    surface: impl Into<String>,
    what: impl Into<String>,
    fix: impl Into<String>,
) -> ConductionError {
    ConductionError::Radiation {
        surface: surface.into(),
        what: what.into(),
        fix: fix.into(),
    }
}

fn require_temperature(
    surface: &str,
    field: &'static str,
    value: f64,
) -> Result<(), ConductionError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(radiation_error(
            surface,
            format!("{field} {value} K must be finite and strictly positive"),
            "supply an absolute thermodynamic temperature in kelvin",
        ))
    }
}

/// Where a card query puts the surface temperature: the axis and descriptor
/// of the emissivity claims it can select (the pinned claim, or every claim
/// of the property). When each of them types exactly one axis as absolute
/// temperature (or kelvin) and they agree, the query uses that axis and
/// descriptor. A compiled pack does this, naming the axis `temperature`;
/// fs-matdb admits only claims whose axis descriptors match the
/// coordinate's, so the untyped `T` coordinate used before was refused by
/// every compiled pack (bead tyllb). Otherwise the coordinate is the legacy
/// untyped [`TEMPERATURE_AXIS`], exactly as before, and fs-matdb judges it.
fn emissivity_temperature_coordinate(
    card: &MaterialCard,
    selection: ClaimSelection,
) -> (String, Option<QuantitySpec>) {
    let absolute = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let kelvin = QuantitySpec::dimensional(crate::TEMPERATURE_DIMS);
    let typed = |claim: &PropertyClaim| -> Vec<(String, QuantitySpec)> {
        claim
            .validity
            .axis_quantities()
            .iter()
            .filter(|(_, quantity)| **quantity == absolute || **quantity == kelvin)
            .map(|(axis, quantity)| (axis.clone(), *quantity))
            .collect()
    };
    let claims: Vec<&PropertyClaim> = match selection {
        ClaimSelection::Pinned(id) => card.claims().claim(id).into_iter().collect(),
        ClaimSelection::Policy(_) => card
            .claims_for(SURFACE_EMISSIVITY_PROPERTY)
            .into_iter()
            .map(|(_, claim)| claim)
            .collect(),
    };
    let axes = claims.first().map(|claim| typed(claim)).unwrap_or_default();
    match axes.as_slice() {
        [(axis, quantity)] if claims.iter().all(|claim| typed(claim) == axes) => {
            (axis.clone(), Some(*quantity))
        }
        _ => (TEMPERATURE_AXIS.to_owned(), None),
    }
}

fn fourth_power(value: f64) -> f64 {
    let square = value * value;
    square * square
}

/// One material-card-backed hemispherical total emissivity.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceEmissivity {
    value: f64,
    uncertainty: UncertaintyModel,
    temperature_k: f64,
    temperature_validity_k: Option<(f64, f64)>,
    card_identity: ContentHash,
    material_state: String,
    receipt: PropertyUsageReceipt,
}

impl SurfaceEmissivity {
    /// Resolve emissivity from an immutable as-manufactured material card.
    /// The material-state string, card identity, and exact selection receipt
    /// travel with every downstream radiation report. The temperature goes on
    /// the one absolute-temperature axis the emissivity claims all declare,
    /// with its descriptor (a compiled pack's typed `temperature`), and
    /// otherwise on the legacy untyped `T` axis.
    ///
    /// # Errors
    /// A material-query refusal for missing, ambiguous, or out-of-domain data;
    /// [`ConductionError::Dimensions`] for a non-dimensionless claim; or a
    /// typed radiation refusal when emissivity is outside `(0, 1]`.
    pub fn from_card(
        surface_name: &str,
        card: &MaterialCard,
        temperature_k: f64,
        policy: SelectionPolicy,
    ) -> Result<Self, ConductionError> {
        Self::from_card_selection(surface_name, card, temperature_k, ClaimSelection::Policy(policy))
    }

    /// Resolve the exact declared emissivity claim. A missing or out-of-domain
    /// pin refuses; it never falls back to another claim on the card.
    pub fn from_card_pinned(
        surface_name: &str,
        card: &MaterialCard,
        temperature_k: f64,
        pinned: ClaimId,
    ) -> Result<Self, ConductionError> {
        Self::from_card_selection(surface_name, card, temperature_k, ClaimSelection::Pinned(pinned))
    }

    fn from_card_selection(
        surface_name: &str,
        card: &MaterialCard,
        temperature_k: f64,
        selection: ClaimSelection,
    ) -> Result<Self, ConductionError> {
        if surface_name.trim().is_empty() {
            return Err(radiation_error(
                "<unnamed>",
                "surface name is blank",
                "name the radiating surface so diagnostics and receipts identify it",
            ));
        }
        require_temperature(surface_name, "emissivity query temperature", temperature_k)?;
        let (axis, quantity) = emissivity_temperature_coordinate(card, selection);
        let point = match quantity {
            Some(quantity) => {
                QueryPoint::new().with_quantity(axis.as_str(), quantity, temperature_k)
            }
            None => QueryPoint::new().with(axis.as_str(), temperature_k),
        }
        .map_err(|error| ConductionError::MaterialQuery {
            property: SURFACE_EMISSIVITY_PROPERTY.to_string(),
            temperature: temperature_k,
            upstream: error.to_string(),
        })?;
        let answer = match selection {
            ClaimSelection::Policy(policy) => card.claims().query(SURFACE_EMISSIVITY_PROPERTY, &point, policy),
            ClaimSelection::Pinned(pinned) => card.claims().query_pinned(SURFACE_EMISSIVITY_PROPERTY, &point, pinned),
        }
            .map_err(|error| ConductionError::MaterialQuery {
                property: SURFACE_EMISSIVITY_PROPERTY.to_string(),
                temperature: temperature_k,
                upstream: error.to_string(),
            })?;
        let sample = &answer.evidence.value;
        if sample.dims != EMISSIVITY_DIMS {
            return Err(ConductionError::Dimensions {
                context: format!(
                    "surface {surface_name:?} property {SURFACE_EMISSIVITY_PROPERTY:?}"
                ),
                expected: EMISSIVITY_DIMS.0,
                found: sample.dims.0,
            });
        }
        if !(sample.value.is_finite() && sample.value > 0.0 && sample.value <= 1.0) {
            return Err(radiation_error(
                surface_name,
                format!(
                    "hemispherical emissivity {} must lie in (0, 1]",
                    sample.value
                ),
                "attach one in-domain surface-finish claim with physical emissivity",
            ));
        }
        Ok(Self {
            value: sample.value,
            uncertainty: sample.uncertainty.clone(),
            temperature_k,
            temperature_validity_k: answer.evidence.model.validity.bound(&axis),
            card_identity: card.content_hash(),
            material_state: card.id().to_string(),
            receipt: answer.receipt,
        })
    }

    /// Dimensionless emissivity in `(0, 1]`.
    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }

    /// Temperature at which the property card was queried, K.
    #[must_use]
    pub const fn temperature_k(&self) -> f64 {
        self.temperature_k
    }

    /// Selected claim's closed temperature-validity interval, K.
    ///
    /// `None` means the selected claim did not constrain temperature.
    #[must_use]
    pub const fn temperature_validity_k(&self) -> Option<(f64, f64)> {
        self.temperature_validity_k
    }

    /// Source uncertainty; `Unstated` remains an explicit unknown.
    #[must_use]
    pub const fn uncertainty(&self) -> &UncertaintyModel {
        &self.uncertainty
    }

    /// Immutable material-card identity, including process/surface state.
    #[must_use]
    pub const fn card_identity(&self) -> ContentHash {
        self.card_identity
    }

    /// Human-readable named material state bound into the card identity.
    #[must_use]
    pub fn material_state(&self) -> &str {
        &self.material_state
    }

    /// Exact property-use receipt.
    #[must_use]
    pub const fn receipt(&self) -> &PropertyUsageReceipt {
        &self.receipt
    }

    fn validate_temperature(
        &self,
        surface_name: &str,
        field: &'static str,
        temperature_k: f64,
    ) -> Result<(), ConductionError> {
        require_temperature(surface_name, field, temperature_k)?;
        if let Some((lower_k, upper_k)) = self.temperature_validity_k
            && !(lower_k..=upper_k).contains(&temperature_k)
        {
            // The reader has two ways out, and which two depends on the side.
            let fix = if temperature_k > upper_k {
                format!(
                    "the emissivity claim holds only up to {upper_k} K: use a card or claim \
                     measured to a higher temperature, or keep the {field} at or below \
                     {upper_k} K (for a surface the solve heats: more cooling or less heat)"
                )
            } else {
                format!(
                    "the emissivity claim holds only from {lower_k} K: use a card or claim \
                     measured to a lower temperature, or keep the {field} at or above \
                     {lower_k} K"
                )
            };
            return Err(radiation_error(
                surface_name,
                format!(
                    "{field} {temperature_k} K is outside the selected emissivity claim's \
                     retained validity [{lower_k}, {upper_k}] K"
                ),
                fix,
            ));
        }
        Ok(())
    }

    /// Half-width of the value, with its confidence where the source gives one.
    fn half_width(&self) -> Option<(f64, Option<f64>)> {
        self.uncertainty
            .half_width_at(self.value)
            .map(|half_width| (half_width, self.uncertainty.confidence()))
    }
}

/// Evaluation of the linearized surface-to-ambient rung at one surface
/// temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearizedRadiationPoint {
    /// Robin row carrying `h_rad` and the declared ambient temperature.
    pub boundary: ThermalBc,
    /// `4 eps sigma T_m^3`, W/(m² K).
    pub h_rad_w_m2k: f64,
    /// `h_rad (T_s - T_ambient)`, W/m², positive outward.
    pub linearized_outward_flux_w_m2: f64,
    /// `eps sigma (T_s^4 - T_ambient^4)`, W/m², positive outward.
    pub nonlinear_outward_flux_w_m2: f64,
    /// Absolute pointwise difference between the two rungs, W/m².
    pub discrepancy_w_m2: f64,
    /// Propagated half-width on `h_rad`, when emissivity uncertainty is stated.
    pub h_rad_half_width_w_m2k: Option<f64>,
    /// Confidence attached to `h_rad_half_width_w_m2k`.
    pub uncertainty_confidence: Option<f64>,
}

/// Small-departure surface-to-ambient radiation represented as a Robin row.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearizedSurfaceRadiation {
    surface_name: String,
    emissivity: SurfaceEmissivity,
    mean_temperature_k: f64,
    ambient_temperature_k: f64,
    max_abs_departure_k: f64,
}

impl LinearizedSurfaceRadiation {
    /// Construct a card-backed linearization domain.
    ///
    /// Both the ambient and every later surface evaluation must lie within
    /// `max_abs_departure_k` of `mean_temperature_k`; otherwise the model
    /// refuses rather than silently stretching the small-delta assumption.
    pub fn new(
        surface_name: impl Into<String>,
        emissivity: SurfaceEmissivity,
        mean_temperature_k: f64,
        ambient_temperature_k: f64,
        max_abs_departure_k: f64,
    ) -> Result<Self, ConductionError> {
        let surface_name = surface_name.into();
        if surface_name.trim().is_empty() {
            return Err(radiation_error(
                "<unnamed>",
                "surface name is blank",
                "name the linearized radiation model",
            ));
        }
        emissivity.validate_temperature(
            &surface_name,
            "linearization mean temperature",
            mean_temperature_k,
        )?;
        emissivity.validate_temperature(
            &surface_name,
            "ambient temperature",
            ambient_temperature_k,
        )?;
        if !(max_abs_departure_k.is_finite() && max_abs_departure_k > 0.0) {
            return Err(radiation_error(
                &surface_name,
                format!(
                    "linearization half-width {max_abs_departure_k} K must be finite and positive"
                ),
                "declare the small-temperature-departure validity half-width",
            ));
        }
        if (ambient_temperature_k - mean_temperature_k).abs() > max_abs_departure_k {
            return Err(radiation_error(
                &surface_name,
                "ambient temperature lies outside the declared linearization domain",
                "move the expansion point, widen it only with discrepancy evidence, or use full T^4 radiation",
            ));
        }
        Ok(Self {
            surface_name,
            emissivity,
            mean_temperature_k,
            ambient_temperature_k,
            max_abs_departure_k,
        })
    }

    /// Evaluate and lower this rung to a Robin row.
    pub fn evaluate(
        &self,
        surface_temperature_k: f64,
    ) -> Result<LinearizedRadiationPoint, ConductionError> {
        self.emissivity.validate_temperature(
            &self.surface_name,
            "surface temperature",
            surface_temperature_k,
        )?;
        if (surface_temperature_k - self.mean_temperature_k).abs() > self.max_abs_departure_k {
            return Err(radiation_error(
                &self.surface_name,
                format!(
                    "surface temperature {surface_temperature_k} K is outside [{}, {}] K",
                    self.mean_temperature_k - self.max_abs_departure_k,
                    self.mean_temperature_k + self.max_abs_departure_k
                ),
                "use the nonlinear gray-diffuse rung or a justified wider linearization card",
            ));
        }
        let h_rad = 4.0
            * self.emissivity.value
            * STEFAN_BOLTZMANN_W_M2_K4
            * self.mean_temperature_k
            * self.mean_temperature_k
            * self.mean_temperature_k;
        let linearized = h_rad * (surface_temperature_k - self.ambient_temperature_k);
        let nonlinear = self.emissivity.value
            * STEFAN_BOLTZMANN_W_M2_K4
            * balance::emission_difference(1.0, surface_temperature_k, self.ambient_temperature_k);
        let (h_rad_half_width_w_m2k, uncertainty_confidence) =
            self.emissivity
                .half_width()
                .map_or((None, None), |(half_width, confidence)| {
                    (Some(h_rad * half_width / self.emissivity.value), confidence)
                });
        Ok(LinearizedRadiationPoint {
            boundary: ThermalBc::robin(h_rad, self.ambient_temperature_k)?,
            h_rad_w_m2k: h_rad,
            linearized_outward_flux_w_m2: linearized,
            nonlinear_outward_flux_w_m2: nonlinear,
            discrepancy_w_m2: (linearized - nonlinear).abs(),
            h_rad_half_width_w_m2k,
            uncertainty_confidence,
        })
    }

    /// Emissivity card and receipt retained by this model.
    #[must_use]
    pub const fn emissivity(&self) -> &SurfaceEmissivity {
        &self.emissivity
    }

    /// Declared linearization center, K.
    #[must_use]
    pub const fn mean_temperature_k(&self) -> f64 {
        self.mean_temperature_k
    }

    /// Declared validity half-width, K.
    #[must_use]
    pub const fn max_abs_departure_k(&self) -> f64 {
        self.max_abs_departure_k
    }
}

/// Evidence attached to an admitted view-factor matrix.
#[derive(Debug, Clone, PartialEq)]
pub enum ViewFactorEvidence {
    /// A named analytic limiting or closed-form geometry.
    Analytic {
        /// Stable formula/geometry identifier.
        geometry: String,
    },
    /// An externally generated randomized/QMC estimate.  This crate validates
    /// the matrix and retains the generation coordinates; it does not claim
    /// to have checked the external generator's geometry.
    ExternalQmc {
        /// Counter-based seed used by the external generator.
        seed: u64,
        /// Number of admitted rays/samples.
        samples: u64,
        /// Stable generator/version identifier.
        generator: String,
    },
    /// This crate's geometry sampler followed by an explicit bounded
    /// conservation projection. Discrete closure is not geometric validation.
    GeometryQmc {
        /// Identity of exact mesh, patch partition, sampling coordinates and
        /// all independent replicate hit/loss counts.
        estimate: ContentHash,
        /// Actual largest absolute correction of a raw sampled factor.
        max_abs_adjustment: f64,
    },
}

/// Numerical admission tolerances for a view-factor matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewFactorTolerance {
    /// Maximum absolute deviation of any row sum from one.
    pub row_sum_abs: f64,
    /// Maximum relative area-weighted reciprocity residual.
    pub reciprocity_rel: f64,
}

impl Default for ViewFactorTolerance {
    fn default() -> Self {
        Self {
            row_sum_abs: 1.0e-12,
            reciprocity_rel: 1.0e-12,
        }
    }
}

/// Admitted enclosure view factors with areas and evidence bound into a
/// stable content identity.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewFactorMatrix {
    areas_m2: Vec<f64>,
    factors: Vec<Vec<f64>>,
    row_sums: Vec<f64>,
    max_reciprocity_residual: f64,
    evidence: ViewFactorEvidence,
    identity: ContentHash,
}

impl ViewFactorMatrix {
    /// Admit a complete matrix after row-closure and reciprocity checks.
    pub fn admit(
        areas_m2: Vec<f64>,
        factors: Vec<Vec<f64>>,
        evidence: ViewFactorEvidence,
        tolerance: ViewFactorTolerance,
    ) -> Result<Self, ConductionError> {
        let n = areas_m2.len();
        if !(2..=MAX_ENCLOSURE_SURFACES).contains(&n) {
            return Err(radiation_error(
                "view-factors",
                format!("surface count {n} is outside 2..={MAX_ENCLOSURE_SURFACES}"),
                "supply a finite, nonempty enclosure within the declared resource cap",
            ));
        }
        match &evidence {
            ViewFactorEvidence::Analytic { geometry } if geometry.trim().is_empty() => {
                return Err(radiation_error(
                    "view-factors",
                    "analytic view-factor evidence has a blank geometry/formula identifier",
                    "name the exact analytic geometry or formula revision",
                ));
            }
            ViewFactorEvidence::ExternalQmc {
                samples, generator, ..
            } if *samples == 0 || generator.trim().is_empty() => {
                return Err(radiation_error(
                    "view-factors",
                    "external-QMC evidence requires a positive sample count and generator identifier",
                    "retain the explicit seed, positive ray count, and generator/version label",
                ));
            }
            ViewFactorEvidence::GeometryQmc { max_abs_adjustment, .. }
                if !max_abs_adjustment.is_finite()
                    || !(0.0..1.0).contains(max_abs_adjustment) =>
            {
                return Err(radiation_error(
                    "view-factors",
                    "geometry-QMC evidence requires a finite factor correction in [0,1)",
                    "retain the actual bounded conservation projection report",
                ));
            }
            _ => {}
        }
        if !(tolerance.row_sum_abs.is_finite()
            && tolerance.row_sum_abs >= 0.0
            && tolerance.row_sum_abs < 1.0
            && tolerance.reciprocity_rel.is_finite()
            && tolerance.reciprocity_rel >= 0.0
            && tolerance.reciprocity_rel < 1.0)
        {
            return Err(radiation_error(
                "view-factors",
                "view-factor tolerances must be finite and lie in [0, 1)",
                "declare bounded row-sum and reciprocity tolerances",
            ));
        }
        if factors.len() != n || factors.iter().any(|row| row.len() != n) {
            return Err(radiation_error(
                "view-factors",
                format!("matrix shape is not {n} by {n}"),
                "supply one factor from every surface to every surface",
            ));
        }
        for (i, &area) in areas_m2.iter().enumerate() {
            if !(area.is_finite() && area > 0.0) {
                return Err(radiation_error(
                    format!("surface-{i}"),
                    format!("area {area} m^2 must be finite and positive"),
                    "supply the same physical surface area used by the conduction trace",
                ));
            }
        }
        let mut row_sums = Vec::with_capacity(n);
        for (i, row) in factors.iter().enumerate() {
            let mut sum = 0.0;
            for (j, &factor) in row.iter().enumerate() {
                if !(factor.is_finite() && (0.0..=1.0).contains(&factor)) {
                    return Err(radiation_error(
                        format!("view-factor-{i}-{j}"),
                        format!("factor {factor} must lie in [0, 1]"),
                        "regenerate the enclosure matrix without clipping or NaNs",
                    ));
                }
                sum += factor;
            }
            if (sum - 1.0).abs() > tolerance.row_sum_abs {
                return Err(radiation_error(
                    format!("view-factor-row-{i}"),
                    format!(
                        "row sum {sum} differs from one beyond {}",
                        tolerance.row_sum_abs
                    ),
                    "close the enclosure or provide explicit environment surfaces",
                ));
            }
            row_sums.push(sum);
        }
        let mut max_reciprocity_residual = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let lhs = areas_m2[i] * factors[i][j];
                let rhs = areas_m2[j] * factors[j][i];
                let scale = lhs.abs().max(rhs.abs()).max(f64::MIN_POSITIVE);
                let residual = (lhs - rhs).abs() / scale;
                max_reciprocity_residual = max_reciprocity_residual.max(residual);
                if residual > tolerance.reciprocity_rel {
                    return Err(radiation_error(
                        format!("view-factor-{i}-{j}"),
                        format!(
                            "view-factor reciprocity fails: A_i F_ij = {lhs} and A_j F_ji = {rhs} \
                             differ by relative {residual}"
                        ),
                        "use an area-consistent reciprocal matrix or retain a larger justified tolerance",
                    ));
                }
            }
        }
        let identity = view_factor_identity(&areas_m2, &factors, &evidence, tolerance);
        Ok(Self {
            areas_m2,
            factors,
            row_sums,
            max_reciprocity_residual,
            evidence,
            identity,
        })
    }

    /// Infinite parallel plates of equal area: `F12 = F21 = 1` exactly.
    pub fn infinite_parallel_plates(area_m2: f64) -> Result<Self, ConductionError> {
        Self::admit(
            vec![area_m2, area_m2],
            vec![vec![0.0, 1.0], vec![1.0, 0.0]],
            ViewFactorEvidence::Analytic {
                geometry: "infinite-parallel-plates".to_string(),
            },
            ViewFactorTolerance {
                row_sum_abs: 0.0,
                reciprocity_rel: 0.0,
            },
        )
    }

    /// Closed-form diffuse view factors for two concentric spherical surfaces.
    ///
    /// The inner convex surface sees only the outer surface, while the outer
    /// surface sees the inner sphere with the area ratio and itself otherwise.
    /// Both radii are in metres and must describe distinct, finite spheres.
    pub fn concentric_spheres(
        inner_radius_m: f64,
        outer_radius_m: f64,
    ) -> Result<Self, ConductionError> {
        if !(inner_radius_m.is_finite() && inner_radius_m > 0.0) {
            return Err(radiation_error(
                "concentric-spheres",
                format!("inner radius {inner_radius_m} m must be finite and positive"),
                "supply a positive finite inner-sphere radius",
            ));
        }
        if !(outer_radius_m.is_finite() && outer_radius_m > inner_radius_m) {
            return Err(radiation_error(
                "concentric-spheres",
                format!(
                    "outer radius {outer_radius_m} m must be finite and exceed inner radius {inner_radius_m} m"
                ),
                "supply a finite outer-sphere radius larger than the inner sphere",
            ));
        }

        let surface_scale = 4.0 * core::f64::consts::PI;
        let inner_area_m2 = surface_scale * inner_radius_m * inner_radius_m;
        let outer_area_m2 = surface_scale * outer_radius_m * outer_radius_m;
        if !(inner_area_m2.is_finite()
            && inner_area_m2 > 0.0
            && outer_area_m2.is_finite()
            && outer_area_m2 > 0.0)
        {
            return Err(radiation_error(
                "concentric-spheres",
                "sphere radius leaves the finite positive surface-area domain",
                "supply radii whose 4 pi r^2 areas remain finite and positive",
            ));
        }
        let radius_ratio = inner_radius_m / outer_radius_m;
        let inner_to_outer = radius_ratio * radius_ratio;
        // The ratio is mathematically positive after the radius checks above.
        // Publishing zero would turn a representable, finite-area enclosure
        // into a false all-self outer row and can be masked by the generic
        // reciprocity residual floor.
        if inner_to_outer == 0.0 {
            return Err(radiation_error(
                "concentric-spheres",
                "positive outer-to-inner view factor underflows the f64 domain",
                "supply radii whose squared ratio remains representable as a positive f64",
            ));
        }
        Self::admit(
            vec![inner_area_m2, outer_area_m2],
            vec![vec![0.0, 1.0], vec![inner_to_outer, 1.0 - inner_to_outer]],
            ViewFactorEvidence::Analytic {
                geometry: "concentric-spheres-v1".to_string(),
            },
            ViewFactorTolerance::default(),
        )
        .map_err(|error| {
            radiation_error(
                "concentric-spheres",
                format!("closed-form enclosure is not representable: {error}"),
                "supply radii whose closed-form factors satisfy the admitted reciprocity tolerance",
            )
        })
    }

    /// Closed-form diffuse view factors for two long concentric cylindrical
    /// surfaces of common axial length (end effects omitted).
    ///
    /// The inner convex cylinder sees only the outer cylinder (`F12 = 1`),
    /// while the outer concave cylinder sees the inner cylinder with the radius
    /// ratio `F21 = r1 / r2` and itself with `F22 = 1 - r1 / r2`.
    pub fn concentric_cylinders(
        inner_radius_m: f64,
        outer_radius_m: f64,
        length_m: f64,
    ) -> Result<Self, ConductionError> {
        if !(inner_radius_m.is_finite() && inner_radius_m > 0.0) {
            return Err(radiation_error(
                "concentric-cylinders",
                format!("inner radius {inner_radius_m} m must be finite and positive"),
                "supply a positive finite inner-cylinder radius",
            ));
        }
        if !(outer_radius_m.is_finite() && outer_radius_m > inner_radius_m) {
            return Err(radiation_error(
                "concentric-cylinders",
                format!(
                    "outer radius {outer_radius_m} m must be finite and exceed inner radius {inner_radius_m} m"
                ),
                "supply a finite outer-cylinder radius larger than the inner cylinder",
            ));
        }
        if !(length_m.is_finite() && length_m > 0.0) {
            return Err(radiation_error(
                "concentric-cylinders",
                format!("axial length {length_m} m must be finite and positive"),
                "supply a positive finite axial length",
            ));
        }
        let surface_scale = 2.0 * core::f64::consts::PI * length_m;
        let inner_area_m2 = surface_scale * inner_radius_m;
        let outer_area_m2 = surface_scale * outer_radius_m;
        if !(inner_area_m2.is_finite()
            && inner_area_m2 > 0.0
            && outer_area_m2.is_finite()
            && outer_area_m2 > 0.0)
        {
            return Err(radiation_error(
                "concentric-cylinders",
                "cylinder dimensions leave the finite positive surface-area domain",
                "supply radii and length whose 2 pi r L areas remain finite and positive",
            ));
        }
        let inner_to_outer = inner_radius_m / outer_radius_m;
        if !(inner_to_outer.is_finite() && inner_to_outer > 0.0 && inner_to_outer < 1.0) {
            return Err(radiation_error(
                "concentric-cylinders",
                "outer-to-inner view factor underflows or saturates the f64 domain",
                "supply distinct radii whose ratio remains representable inside (0, 1)",
            ));
        }
        Self::admit(
            vec![inner_area_m2, outer_area_m2],
            vec![vec![0.0, 1.0], vec![inner_to_outer, 1.0 - inner_to_outer]],
            ViewFactorEvidence::Analytic {
                geometry: "concentric-cylinders-v1".to_string(),
            },
            ViewFactorTolerance::default(),
        )
        .map_err(|error| {
            radiation_error(
                "concentric-cylinders",
                format!("closed-form enclosure is not representable: {error}"),
                "supply radii whose closed-form factors satisfy the admitted reciprocity tolerance",
            )
        })
    }

    /// Number of enclosure surfaces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.areas_m2.len()
    }

    /// True only for an impossible admitted state; supplied for ordinary
    /// collection ergonomics.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.areas_m2.is_empty()
    }

    /// Areas in matrix order, m².
    #[must_use]
    pub fn areas_m2(&self) -> &[f64] {
        &self.areas_m2
    }

    /// Matrix rows in deterministic surface order.
    #[must_use]
    pub fn factors(&self) -> &[Vec<f64>] {
        &self.factors
    }

    /// Row sums retained from admission.
    #[must_use]
    pub fn row_sums(&self) -> &[f64] {
        &self.row_sums
    }

    /// Largest admitted area-weighted reciprocity residual.
    #[must_use]
    pub const fn max_reciprocity_residual(&self) -> f64 {
        self.max_reciprocity_residual
    }

    /// Formula or external-QMC evidence tag.
    #[must_use]
    pub const fn evidence(&self) -> &ViewFactorEvidence {
        &self.evidence
    }

    /// Stable identity over areas, matrix entries, tolerances, and evidence.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }
}

fn view_factor_identity(
    areas: &[f64],
    factors: &[Vec<f64>],
    evidence: &ViewFactorEvidence,
    tolerance: ViewFactorTolerance,
) -> ContentHash {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(areas.len() as u64).to_le_bytes());
    for &area in areas {
        bytes.extend_from_slice(&area.to_bits().to_le_bytes());
    }
    for row in factors {
        for &factor in row {
            bytes.extend_from_slice(&factor.to_bits().to_le_bytes());
        }
    }
    bytes.extend_from_slice(&tolerance.row_sum_abs.to_bits().to_le_bytes());
    bytes.extend_from_slice(&tolerance.reciprocity_rel.to_bits().to_le_bytes());
    match evidence {
        ViewFactorEvidence::Analytic { geometry } => {
            bytes.push(0);
            bytes.extend_from_slice(&(geometry.len() as u64).to_le_bytes());
            bytes.extend_from_slice(geometry.as_bytes());
        }
        ViewFactorEvidence::ExternalQmc {
            seed,
            samples,
            generator,
        } => {
            bytes.push(1);
            bytes.extend_from_slice(&seed.to_le_bytes());
            bytes.extend_from_slice(&samples.to_le_bytes());
            bytes.extend_from_slice(&(generator.len() as u64).to_le_bytes());
            bytes.extend_from_slice(generator.as_bytes());
        }
        ViewFactorEvidence::GeometryQmc { estimate, max_abs_adjustment } => {
            bytes.push(2);
            bytes.extend_from_slice(estimate.as_bytes());
            bytes.extend_from_slice(&max_abs_adjustment.to_bits().to_le_bytes());
        }
    }
    hash_domain(VIEW_FACTOR_IDENTITY_DOMAIN, &bytes)
}

/// One named P1 boundary trace and its card-backed emissivity.
#[derive(Debug, Clone, PartialEq)]
pub struct RadiationSurface {
    name: String,
    face_slots: Vec<usize>,
    area_m2: f64,
    emissivity: SurfaceEmissivity,
    mesh_identity: ContentHash,
}

impl RadiationSurface {
    /// Select a nonempty boundary trace.  Slots are retained in mesh order.
    pub fn new(
        mesh: &ConductionMesh,
        name: impl Into<String>,
        select: impl Fn(&BoundaryFace) -> bool,
        emissivity: SurfaceEmissivity,
    ) -> Result<Self, ConductionError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(radiation_error(
                "<unnamed>",
                "radiation surface name is blank",
                "name the trace so coupling reports are stable",
            ));
        }
        let face_slots = mesh
            .boundary()
            .iter()
            .enumerate()
            .filter_map(|(slot, face)| select(face).then_some(slot))
            .collect::<Vec<_>>();
        if face_slots.is_empty() {
            return Err(radiation_error(
                &name,
                "surface selector matched no boundary faces",
                "bind the radiation card to a nonempty exterior trace",
            ));
        }
        let area_m2 = face_slots
            .iter()
            .map(|&slot| mesh.boundary()[slot].area)
            .sum::<f64>();
        if !(area_m2.is_finite() && area_m2 > 0.0) {
            return Err(radiation_error(
                &name,
                format!("selected area {area_m2} m^2 must be finite and positive"),
                "repair the boundary geometry",
            ));
        }
        Ok(Self {
            name,
            face_slots,
            area_m2,
            emissivity,
            mesh_identity: radiation_mesh_identity(mesh),
        })
    }

    /// Stable surface name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Boundary-face slots in ascending mesh order.
    #[must_use]
    pub fn face_slots(&self) -> &[usize] {
        &self.face_slots
    }

    /// Integrated P1 trace area, m².
    #[must_use]
    pub const fn area_m2(&self) -> f64 {
        self.area_m2
    }

    /// Card-backed emissivity and receipt.
    #[must_use]
    pub const fn emissivity(&self) -> &SurfaceEmissivity {
        &self.emissivity
    }

    /// Exact area average of the P1 trace: each triangular face average is
    /// the arithmetic mean of its three nodal values.
    pub fn mean_temperature(
        &self,
        mesh: &ConductionMesh,
        temperature: &[f64],
    ) -> Result<f64, ConductionError> {
        self.validate_for(mesh)?;
        if temperature.len() != mesh.vertex_count() {
            return Err(ConductionError::FieldLength {
                field: "radiation surface temperature",
                expected: mesh.vertex_count(),
                found: temperature.len(),
            });
        }
        let mut integral = 0.0;
        for &slot in &self.face_slots {
            let face = &mesh.boundary()[slot];
            let average = face
                .vertices
                .iter()
                .map(|&vertex| temperature[vertex as usize])
                .sum::<f64>()
                / 3.0;
            require_temperature(&self.name, "surface nodal average", average)?;
            integral = face.area.mul_add(average, integral);
        }
        Ok(integral / self.area_m2)
    }

    fn validate_for(&self, mesh: &ConductionMesh) -> Result<(), ConductionError> {
        if self.mesh_identity != radiation_mesh_identity(mesh) {
            return Err(radiation_error(
                &self.name,
                "radiation surface was bound to a different conduction mesh",
                "rebuild RadiationSurface from the exact mesh used by this solve",
            ));
        }
        Ok(())
    }
}

fn radiation_mesh_identity(mesh: &ConductionMesh) -> ContentHash {
    match radiation_mesh_identity_with_poll(mesh, |_| Ok::<(), std::convert::Infallible>(())) {
        Ok(identity) => identity,
        Err(never) => match never {},
    }
}

// One canonical byte sequence for existing radiation bindings and cancellable
// geometry admission. Streaming preserves all existing roots and avoids an
// unbounded temporary buffer for interior tetrahedra.
fn radiation_mesh_identity_with_poll<E>(
    mesh: &ConductionMesh,
    mut poll: impl FnMut(usize) -> Result<(), E>,
) -> Result<ContentHash, E> {
    let mut hasher = DomainHasher::new(RADIATION_MESH_IDENTITY_DOMAIN);
    hasher.update(&(mesh.vertex_count() as u64).to_le_bytes());
    hasher.update(&(mesh.element_count() as u64).to_le_bytes());
    for (index, position) in mesh.positions().iter().enumerate() {
        if index % 256 == 0 { poll(index)?; }
        for coordinate in position {
            hasher.update(&coordinate.to_bits().to_le_bytes());
        }
    }
    for (index, tet) in mesh.complex().tets.iter().enumerate() {
        if index % 256 == 0 { poll(index)?; }
        for vertex in tet {
            hasher.update(&vertex.to_le_bytes());
        }
    }
    Ok(hasher.finalize())
}

/// Nonlinear gray-diffuse enclosure with fixed view factors.
#[derive(Debug, Clone, PartialEq)]
pub struct GrayDiffuseEnclosure {
    surfaces: Vec<RadiationSurface>,
    view_factors: ViewFactorMatrix,
}

impl GrayDiffuseEnclosure {
    /// Bind surface traces to the view-factor order.
    pub fn new(
        surfaces: Vec<RadiationSurface>,
        view_factors: ViewFactorMatrix,
    ) -> Result<Self, ConductionError> {
        if surfaces.len() != view_factors.len() {
            return Err(radiation_error(
                "enclosure",
                format!(
                    "{} surfaces cannot bind a {} by {} view-factor matrix",
                    surfaces.len(),
                    view_factors.len(),
                    view_factors.len()
                ),
                "supply exactly one trace and emissivity per matrix row",
            ));
        }
        let mut names = BTreeSet::new();
        let mut slots = BTreeSet::new();
        let mesh_identity = surfaces.first().map(|surface| surface.mesh_identity);
        for (index, surface) in surfaces.iter().enumerate() {
            if Some(surface.mesh_identity) != mesh_identity {
                return Err(radiation_error(
                    &surface.name,
                    "enclosure surfaces were bound to different conduction meshes",
                    "construct every enclosure surface from one exact mesh",
                ));
            }
            if !names.insert(surface.name.clone()) {
                return Err(radiation_error(
                    &surface.name,
                    "surface name is duplicated",
                    "use stable unique names",
                ));
            }
            for &slot in &surface.face_slots {
                if !slots.insert(slot) {
                    return Err(radiation_error(
                        &surface.name,
                        format!("boundary-face slot {slot} belongs to two radiation surfaces"),
                        "partition the radiating trace without overlap",
                    ));
                }
            }
            let declared = view_factors.areas_m2[index];
            let scale = declared
                .abs()
                .max(surface.area_m2.abs())
                .max(f64::MIN_POSITIVE);
            if (declared - surface.area_m2).abs() > 1.0e-12 * scale {
                return Err(radiation_error(
                    &surface.name,
                    format!(
                        "view-factor area {declared} m^2 differs from mesh trace area {} m^2",
                        surface.area_m2
                    ),
                    "generate the matrix from the same surface partition used by conduction",
                ));
            }
        }
        Ok(Self {
            surfaces,
            view_factors,
        })
    }

    /// Bound surfaces in deterministic matrix order.
    #[must_use]
    pub fn surfaces(&self) -> &[RadiationSurface] {
        &self.surfaces
    }

    /// Admitted view factors and their content identity.
    #[must_use]
    pub const fn view_factors(&self) -> &ViewFactorMatrix {
        &self.view_factors
    }

    /// Factor the immutable enclosure once for repeated temperature solves.
    ///
    /// Reuses the original radiosity equations, pivot policy, and report.
    /// Preparation and subsequent applications retain Cx cancellation checks.
    /// Use `solve` for a single evaluation; coupled iteration uses this reusable
    /// operator so it does not repeat a cubic factorization at every step.
    pub fn prepare_radiosity(&self, cx: &Cx<'_>) -> Result<PreparedRadiosity<'_>, ConductionError> {
        PreparedRadiosity::new(cx, self)
    }

    /// Solve `J_i - (1-eps_i) sum_j F_ij J_j = eps_i sigma T_i^4`.
    pub fn solve(
        &self,
        cx: &Cx<'_>,
        surface_temperatures_k: &[f64],
    ) -> Result<RadiosityReport, ConductionError> {
        self.solve_with_factors(
            &mut |stage, at| prepared::poll(cx, stage, at),
            surface_temperatures_k,
            None,
        )
    }

    fn solve_with_factors(
        &self,
        poll: &mut RadiosityPoll<'_>,
        surface_temperatures_k: &[f64],
        factors: Option<&prepared::DenseRadiosityFactorization>,
    ) -> Result<RadiosityReport, ConductionError> {
        let n = self.surfaces.len();
        if surface_temperatures_k.len() != n {
            return Err(radiation_error(
                "enclosure",
                format!(
                    "{} surface temperatures supplied for {n} surfaces",
                    surface_temperatures_k.len()
                ),
                "supply temperatures in view-factor row order",
            ));
        }
        for (surface, &temperature) in self.surfaces.iter().zip(surface_temperatures_k) {
            surface.emissivity.validate_temperature(
                surface.name(), "gray-diffuse surface temperature", temperature,
            )?;
        }
        solve_radiosity_system(poll, surface_temperatures_k,
            |i| self.surfaces[i].emissivity.value, |i| self.surfaces[i].area_m2,
            &self.view_factors,
            self.surfaces.iter().all(|surface| {
                !matches!(surface.emissivity.uncertainty, UncertaintyModel::Unstated)
            }), factors)
    }

    fn validate_for(&self, mesh: &ConductionMesh) -> Result<(), ConductionError> {
        for surface in &self.surfaces {
            surface.validate_for(mesh)?;
        }
        Ok(())
    }
}

// Both the closed-surface model and an open model completed by an explicitly
// black bath use the SAME radiosity and stable heat equations. Callers admit
// physical temperatures and retain the material evidence before this kernel.
pub(crate) fn solve_radiosity_system(
    poll: &mut RadiosityPoll<'_>,
    surface_temperatures_k: &[f64],
    emissivity: impl Fn(usize) -> f64,
    area_m2: impl Fn(usize) -> f64,
    view_factors: &ViewFactorMatrix,
    emissivity_uncertainty_complete: bool,
    factors: Option<&prepared::DenseRadiosityFactorization>,
) -> Result<RadiosityReport, ConductionError> {
        let n = view_factors.len();
        // The large common blackbody background carries no exchange in a
        // closed enclosure. Solve only its departures, preserving even heat
        // driven by adjacent representable temperatures. Row-sum defects stay
        // in both the load and heat law; shifting does not normalize geometry.
        // The coldest surface also avoids reconstructing a small positive
        // radiosity by cancellation against a much hotter reference emission.
        let reference_temperature = surface_temperatures_k
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let reference_emission = STEFAN_BOLTZMANN_W_M2_K4 * fourth_power(reference_temperature);
        let mut emission_delta = vec![0.0; n];
        let mut matrix = vec![vec![0.0; n]; n];
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            poll("radiation-radiosity-assemble", i)?;
            let emissivity = emissivity(i);
            for j in 0..n {
                matrix[i][j] = if i == j { 1.0 } else { 0.0 }
                    - (1.0 - emissivity) * view_factors.factors[i][j];
            }
            emission_delta[i] = balance::emission_difference(
                STEFAN_BOLTZMANN_W_M2_K4,
                surface_temperatures_k[i],
                reference_temperature,
            );
            rhs[i] = balance::shifted_load(
                emissivity,
                emission_delta[i],
                reference_emission,
                view_factors.row_sums[i],
            );
        }
        let radiosity_delta = match factors {
            Some(factors) => factors.solve_polled(poll, &rhs)?,
            None => solve_dense(poll, &matrix, &rhs)?,
        };
        let radiosity_w_m2 = radiosity_delta
            .iter()
            .map(|&value| reference_emission + value)
            .collect();
        let mut irradiation_w_m2 = vec![0.0; n];
        let mut net_outward_flux_w_m2 = vec![0.0; n];
        let mut net_outward_heat_w = vec![0.0; n];
        let mut heat_sum = 0.0;
        let mut heat_scale = 0.0;
        let mut linear_residual_max = 0.0f64;
        for i in 0..n {
            let mut irradiation = 0.0;
            let mut lhs = 0.0;
            for j in 0..n {
                irradiation =
                    view_factors.factors[i][j].mul_add(radiosity_delta[j], irradiation);
                lhs = matrix[i][j].mul_add(radiosity_delta[j], lhs);
            }
            irradiation_w_m2[i] =
                reference_emission.mul_add(view_factors.row_sums[i], irradiation);
            net_outward_flux_w_m2[i] = balance::outward_flux(
                emissivity(i),
                emission_delta[i],
                irradiation,
                reference_emission,
                view_factors.row_sums[i],
            );
            net_outward_heat_w[i] = area_m2(i) * net_outward_flux_w_m2[i];
            heat_sum += net_outward_heat_w[i];
            heat_scale += net_outward_heat_w[i].abs();
            linear_residual_max = linear_residual_max.max((lhs - rhs[i]).abs());
        }
        Ok(RadiosityReport {
            surface_temperatures_k: surface_temperatures_k.to_vec(),
            radiosity_w_m2,
            irradiation_w_m2,
            net_outward_flux_w_m2,
            net_outward_heat_w,
            enclosure_energy_closure_w: heat_sum,
            enclosure_energy_scale_w: heat_scale.max(f64::MIN_POSITIVE),
            linear_residual_max_w_m2: linear_residual_max,
            view_factor_identity: view_factors.identity,
            view_factor_row_sums: view_factors.row_sums.clone(),
            max_reciprocity_residual: view_factors.max_reciprocity_residual,
            emissivity_uncertainty_complete,
        })
}

/// Evidence from one gray-diffuse radiosity solve.
#[derive(Debug, Clone, PartialEq)]
pub struct RadiosityReport {
    /// Area-averaged P1 surface temperatures used by this solve, K.
    pub surface_temperatures_k: Vec<f64>,
    /// Surface radiosities `J_i`, W/m².
    pub radiosity_w_m2: Vec<f64>,
    /// Surface irradiations `G_i = sum_j F_ij J_j`, W/m².
    pub irradiation_w_m2: Vec<f64>,
    /// Net outward flux `epsilon_i (sigma T_i^4 - G_i) = J_i - G_i`, W/m².
    /// Evaluated in reference-shifted coordinates so close temperatures and
    /// reflective surfaces do not lose heat to background subtraction. Subtracting
    /// the rounded absolute J/G diagnostics need not reproduce this small flux.
    pub net_outward_flux_w_m2: Vec<f64>,
    /// `A_i (J_i - G_i)`, W.
    pub net_outward_heat_w: Vec<f64>,
    /// Sum of all enclosure heat rates, W; zero for a closed reciprocal matrix
    /// up to algebraic rounding.
    pub enclosure_energy_closure_w: f64,
    /// Sum of absolute enclosure heat rates, W.
    pub enclosure_energy_scale_w: f64,
    /// Largest absolute residual of the original radiosity system, W/m²,
    /// evaluated in equivalent shifted coordinates to retain small balances.
    pub linear_residual_max_w_m2: f64,
    /// Identity of the exact admitted view-factor matrix.
    pub view_factor_identity: ContentHash,
    /// Row sums retained for structured diagnostics.
    pub view_factor_row_sums: Vec<f64>,
    /// Largest admitted area-weighted reciprocity residual.
    pub max_reciprocity_residual: f64,
    /// True only when every emissivity source stated a quantitative width.
    /// This does not claim that the nonlinear output uncertainty was propagated.
    pub emissivity_uncertainty_complete: bool,
}

impl RadiosityReport {
    /// Relative enclosure energy closure.
    #[must_use]
    pub fn relative_energy_closure(&self) -> f64 {
        self.enclosure_energy_closure_w.abs() / self.enclosure_energy_scale_w
    }
}

/// Outer fixed-point controls for conduction-radiosity coupling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledRadiationConfig {
    /// Surface-temperature relative tolerance.
    pub surface_temperature_rtol: f64,
    /// Surface-temperature absolute tolerance, K.
    pub surface_temperature_atol_k: f64,
    /// Under-relaxation applied to the temperatures that drive the next
    /// radiosity solve, in `(0, 1]`.
    pub relaxation: f64,
    /// Outer-iteration budget.
    pub max_iterations: usize,
}

impl Default for CoupledRadiationConfig {
    fn default() -> Self {
        Self {
            surface_temperature_rtol: 1.0e-9,
            surface_temperature_atol_k: 1.0e-9,
            relaxation: 0.5,
            max_iterations: 100,
        }
    }
}

impl CoupledRadiationConfig {
    fn validate(self) -> Result<(), ConductionError> {
        if !(self.surface_temperature_rtol.is_finite()
            && self.surface_temperature_rtol >= 0.0
            && self.surface_temperature_atol_k.is_finite()
            && self.surface_temperature_atol_k >= 0.0
            && self.relaxation.is_finite()
            && self.relaxation > 0.0
            && self.relaxation <= 1.0
            && self.max_iterations > 0)
        {
            return Err(radiation_error(
                "coupling",
                "coupling tolerances/relaxation/budget are inadmissible",
                "use finite non-negative tolerances, relaxation in (0, 1], and a positive budget",
            ));
        }
        Ok(())
    }
}

/// Outer-coupling evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledRadiationReport {
    /// Outer fixed-point iterations performed.
    pub iterations: usize,
    /// Maximum raw surface-temperature update per iteration, K.
    pub surface_update_history_k: Vec<f64>,
    /// Threshold used on the accepted iteration, K.
    pub final_threshold_k: f64,
    /// Last radiosity solve whose fluxes were applied to conduction.
    pub radiosity: RadiosityReport,
    /// Actual final-state radiation and full nonlinear free-equilibrium check.
    pub equilibrium: EnclosureEquilibriumReport,
    /// Number of extra final-state residual assemblies, including failed checks.
    /// These are not additional physical solid solves or Krylov iterations.
    pub equilibrium_checks: usize,
}

/// Coupled conduction field plus enclosure evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledRadiationSolution {
    /// Accepted inner conduction solution.
    pub conduction: ConductionSolution,
    /// Outer fixed-point and radiosity evidence.
    pub radiation: CoupledRadiationReport,
}

/// Couple a gray-diffuse enclosure to steady conduction with a declared outer
/// fixed point. Radiation faces must be part of the base boundary's explicit
/// adiabatic remainder; this prevents accidental replacement of Dirichlet,
/// Neumann, or convective rows. A candidate must pass the declared surface
/// update test AND the original solid residual threshold after radiation is
/// recomputed at that candidate and the complete nonlinear equations are
/// reassembled. A failed final-state check continues the same bounded loop;
/// it never relaxes the inner tolerance or spends an uncounted solid solve.
pub fn solve_with_gray_diffuse_enclosure(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    enclosure: &GrayDiffuseEnclosure,
    conduction_config: SolveConfig,
    coupling_config: CoupledRadiationConfig,
) -> Result<CoupledRadiationSolution, ConductionError> {
    let apply_boundary = |radiosity: &RadiosityReport| {
        let rows = enclosure.surfaces.iter().zip(&radiosity.net_outward_flux_w_m2)
            .map(|(surface, &flux)| (surface.name.clone(), surface.face_slots.clone(), flux))
            .collect::<Vec<_>>();
        problem.boundary.with_uniform_outward_flux_overlays(problem.mesh, &rows)
    };
    solve_enclosure(cx, problem, interfaces, enclosure, conduction_config, coupling_config,
        &apply_boundary, false).map(|(solution, _)| solution)
}

// Both physical boundary choices use the same radiosity/solid iteration and
// final nonlinear residual gate. The callback only composes a frozen load;
// it neither evolves state nor changes the solid/material/contact owner.
#[allow(clippy::too_many_arguments)]
fn solve_enclosure<F>(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    enclosure: &GrayDiffuseEnclosure,
    conduction_config: SolveConfig,
    coupling_config: CoupledRadiationConfig,
    apply_boundary: &F,
    convection: bool,
) -> Result<(CoupledRadiationSolution, crate::ThermalBoundary), ConductionError>
where
    F: Fn(&RadiosityReport) -> Result<crate::ThermalBoundary, ConductionError>,
{
    enclosure.validate_for(problem.mesh)?;
    let prepared = enclosure.prepare_radiosity(cx)?;
    solve_radiating_surfaces(cx, problem, interfaces, &enclosure.surfaces,
        conduction_config, coupling_config, apply_boundary,
        &|temperatures| prepared.solve(cx, temperatures), convection)
}

// One physical iteration owner for both closed enclosures and open black-bath
// exchange. A reservoir row has no solid trace: only supplied surfaces enter
// the field binding and the original nonlinear conduction residual.
#[allow(clippy::too_many_arguments)]
fn solve_radiating_surfaces<F, R>(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    surfaces: &[RadiationSurface],
    conduction_config: SolveConfig,
    coupling_config: CoupledRadiationConfig,
    apply_boundary: &F,
    evaluate: &R,
    convection: bool,
) -> Result<(CoupledRadiationSolution, crate::ThermalBoundary), ConductionError>
where
    F: Fn(&RadiosityReport) -> Result<crate::ThermalBoundary, ConductionError>,
    R: Fn(&[f64]) -> Result<RadiosityReport, ConductionError>,
{
    let (conduction, radiation, boundary) = solve_radiating_surfaces_with(
        cx, problem, surfaces, coupling_config, apply_boundary, evaluate,
        |problem, warm| {
            let mut config = conduction_config.clone();
            if let Some(temperature) = warm {
                let dofs = DofMap::new(problem.boundary, problem.mesh.vertex_count())?;
                config.initial = InitialGuess::Free(dofs.gather(temperature));
            }
            let solution = run_conduction(cx, problem, interfaces, config)?;
            require_enclosure_solid_residual(cx, &solution)?;
            Ok(solution)
        },
        |solution| &solution.temperature,
        |candidate, nonlinear, applied| {
            let equilibrium = equilibrium::check(cx, problem, interfaces,
                candidate, nonlinear, applied, apply_boundary, convection.then_some(surfaces))?;
            let accepted = equilibrium.residual_w <= equilibrium.residual_threshold_w;
            Ok((equilibrium, accepted))
        },
    )?;
    Ok((CoupledRadiationSolution { conduction, radiation }, boundary))
}

/// One original radiosity iteration for static or source-backed solid owners.
/// Every response callback must retain its own inner physical acceptance gate;
/// the final callback audits the unchanged field under fresh constitutive laws.
/// The default closed/open entry points above keep their original callbacks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_radiating_surfaces_with<T, F, R, S, V, A>(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    surfaces: &[RadiationSurface],
    coupling_config: CoupledRadiationConfig,
    apply_boundary: &F,
    evaluate: &R,
    mut solve_solid: S,
    temperature: V,
    mut audit: A,
) -> Result<(T, CoupledRadiationReport, crate::ThermalBoundary), ConductionError>
where
    F: Fn(&RadiosityReport) -> Result<crate::ThermalBoundary, ConductionError>,
    R: Fn(&[f64]) -> Result<RadiosityReport, ConductionError>,
    S: FnMut(ConductionProblem<'_>, Option<&[f64]>) -> Result<T, ConductionError>,
    V: Fn(&T) -> &[f64],
    A: FnMut(&mut T, RadiosityReport, &RadiosityReport)
        -> Result<(EnclosureEquilibriumReport, bool), ConductionError>,
{
    coupling_config.validate()?;
    let surface_temperatures = |temperature: &[f64]| {
        surfaces.iter().map(|surface| surface.mean_temperature(problem.mesh, temperature))
            .collect::<Result<Vec<_>, ConductionError>>()
    };
    let mut conduction = solve_solid(problem, None)?;
    let mut driving_temperatures = surface_temperatures(temperature(&conduction))?;
    let mut update_history = Vec::new();
    let mut equilibrium_checks = 0usize;
    let mut last_equilibrium_residual = None;

    for iteration in 0..coupling_config.max_iterations {
        cx.checkpoint().map_err(|_| ConductionError::Cancelled {
            stage: "radiation-coupling",
            at: iteration,
        })?;
        let radiosity = evaluate(&driving_temperatures)?;
        let overlaid = apply_boundary(&radiosity)?;
        // Radiation changes boundary loads, not the solid's material laws.
        // Retain heterogeneous assignments (including k(T)) on EVERY iterate.
        let next_problem = ConductionProblem {
            boundary: &overlaid,
            ..problem
        };
        let next = solve_solid(next_problem, Some(temperature(&conduction)))?;
        let actual_temperatures = surface_temperatures(temperature(&next))?;
        for (surface, &temperature_k) in surfaces.iter().zip(&actual_temperatures) {
            surface.emissivity.validate_temperature(
                surface.name(),
                "coupled surface temperature",
                temperature_k,
            )?;
        }
        let update = actual_temperatures
            .iter()
            .zip(&driving_temperatures)
            .map(|(next, prior)| (next - prior).abs())
            .fold(0.0f64, f64::max);
        let scale = actual_temperatures
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0f64, f64::max);
        let threshold = coupling_config
            .surface_temperature_rtol
            .mul_add(scale, coupling_config.surface_temperature_atol_k);
        update_history.push(update);
        conduction = next;
        if update <= threshold {
            let nonlinear = evaluate(&actual_temperatures)?;
            let (equilibrium, accepted) = audit(&mut conduction, nonlinear, &radiosity)?;
            equilibrium_checks += 1;
            last_equilibrium_residual = Some(equilibrium.residual_w);
            if accepted && equilibrium.residual_w <= equilibrium.residual_threshold_w {
                return Ok((conduction, CoupledRadiationReport {
                        iterations: iteration + 1,
                        surface_update_history_k: update_history,
                        final_threshold_k: threshold,
                        radiosity,
                        equilibrium,
                        equilibrium_checks,
                    }, overlaid));
            }
        }
        for (driving, actual) in driving_temperatures.iter_mut().zip(actual_temperatures) {
            *driving = coupling_config
                .relaxation
                .mul_add(actual, (1.0 - coupling_config.relaxation) * *driving);
        }
    }
    Err(radiation_error(
        "coupling",
        format!(
            "surface-temperature fixed point did not converge in {} iterations; final update was {} K; nonlinear residual after {equilibrium_checks} final-state checks: {last_equilibrium_residual:?} W",
            coupling_config.max_iterations,
            update_history.last().copied().unwrap_or(f64::INFINITY)
        ),
        "increase the declared budget, reduce relaxation, or use a monolithic nonlinear radiation operator",
    ))
}

// General conduction may stop on a caller-declared small step. That is not
// sufficient for an enclosure equilibrium: neither the initial field nor a
// radiation-loaded iterate may bypass the original solid residual gate.
pub(crate) fn require_enclosure_solid_residual(
    cx: &Cx<'_>,
    solution: &ConductionSolution,
) -> Result<(), ConductionError> {
    cx.checkpoint().map_err(|_| ConductionError::Cancelled {
        stage: "radiation-solid-acceptance",
        at: solution.report.iterations,
    })?;
    let residual = solution.report.final_residual;
    let threshold = solution.report.residual_threshold;
    if !residual.is_finite() || !threshold.is_finite()
        || residual < 0.0 || threshold < 0.0 || residual > threshold
    {
        return Err(radiation_error(
            "enclosure-solid",
            format!("inner solid stopped without meeting its residual gate: residual {residual} W, threshold {threshold} W"),
            "disable premature step-only convergence or provide sufficient original solid/linear iterations; a small outer update is not equilibrium",
        ));
    }
    Ok(())
}

fn run_conduction(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    config: SolveConfig,
) -> Result<ConductionSolution, ConductionError> {
    match interfaces {
        Some(interfaces) => solve_with_interfaces(cx, problem, interfaces, config),
        None => solve(cx, problem, config),
    }
}

pub(crate) fn solve_dense(
    poll: &mut RadiosityPoll<'_>,
    matrix: &[Vec<f64>],
    rhs: &[f64],
) -> Result<Vec<f64>, ConductionError> {
    let n = rhs.len();
    let mut a = matrix.to_vec();
    let mut b = rhs.to_vec();
    let scale = a
        .iter()
        .flatten()
        .copied()
        .map(f64::abs)
        .fold(0.0f64, f64::max)
        .max(f64::MIN_POSITIVE);
    for column in 0..n {
        poll("radiation-radiosity-factor", column)?;
        let mut pivot = column;
        let mut pivot_abs = a[column][column].abs();
        for (row, values) in a.iter().enumerate().skip(column + 1) {
            let candidate = values[column].abs();
            if candidate > pivot_abs {
                pivot = row;
                pivot_abs = candidate;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 64.0 * f64::EPSILON * scale {
            return Err(radiation_error(
                "radiosity-system",
                format!("pivot {column} has magnitude {pivot_abs}"),
                "repair the emissivity/view-factor model; the radiosity operator is singular or ill-conditioned",
            ));
        }
        if pivot != column {
            a.swap(column, pivot);
            b.swap(column, pivot);
        }
        let pivot_row = a[column].clone();
        let pivot_rhs = b[column];
        for row in (column + 1)..n {
            let factor = a[row][column] / pivot_row[column];
            a[row][column] = 0.0;
            for entry in (column + 1)..n {
                a[row][entry] = (-factor).mul_add(pivot_row[entry], a[row][entry]);
            }
            b[row] = (-factor).mul_add(pivot_rhs, b[row]);
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut value = b[row];
        for (column, &known) in x.iter().enumerate().skip(row + 1) {
            value = (-a[row][column]).mul_add(known, value);
        }
        x[row] = value / a[row][row];
        if !x[row].is_finite() {
            return Err(radiation_error(
                "radiosity-system",
                format!("solution component {row} is not finite"),
                "repair the enclosure inputs",
            ));
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::{ViewFactorEvidence, ViewFactorMatrix, ViewFactorTolerance};

    #[test]
    fn view_factor_identity_moves_with_evidence() {
        let factors = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let a = ViewFactorMatrix::admit(
            vec![1.0, 1.0],
            factors.clone(),
            ViewFactorEvidence::Analytic {
                geometry: "parallel-plates-a".to_string(),
            },
            ViewFactorTolerance::default(),
        )
        .expect("matrix");
        let b = ViewFactorMatrix::admit(
            vec![1.0, 1.0],
            factors,
            ViewFactorEvidence::Analytic {
                geometry: "parallel-plates-b".to_string(),
            },
            ViewFactorTolerance::default(),
        )
        .expect("matrix");
        assert_ne!(a.identity(), b.identity());
    }
}
