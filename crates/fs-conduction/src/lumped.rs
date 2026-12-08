//! The lumped-network reduced transient rung: the cheap tier of the fidelity
//! graph, with an explicit validity gate.
//!
//! Bead `frankensim-extreal-program-f85xj.5.13`, the third item staged by
//! `f85xj.5.9`. The method-of-lines march in [`crate::transient`] is the
//! expensive answer; most early design questions ("does this die exceed its
//! limit during a thirty-second burst?") are answered by a small RC network in
//! microseconds.
//!
//! # Cost and authority are separate axes
//!
//! The point of a fidelity graph is that a cheaper model is not merely a
//! faster version of an expensive one — it is a WEAKER one, and both facts
//! have to be explicit. This rung is cheaper AND it is only valid in a stated
//! regime. It therefore refuses outside that regime rather than returning a
//! cheap wrong number, because a cheap wrong number is worse than no number:
//! it looks like an answer.
//!
//! # The validity gate is the Biot number
//!
//! Lumping asserts that a body is isothermal — that internal conduction is
//! fast compared with surface transfer. The Biot number `Bi = h Lc / k`
//! measures exactly that, and the `fs-vvreg` Level-A lumped row states the
//! admitted context as `Bi <= 0.1`. [`LumpedNode`] therefore carries the
//! quantities that determine Biot and [`BiotGate`] adjudicates them, so a
//! caller cannot construct a network that silently lies about its own
//! applicability.
//!
//! # One power declaration, two rungs
//!
//! Node power comes from the same [`crate::power::PowerMap`] the full rung
//! consumes — the caller supplies the per-node watts that map already
//! validated and audited. Two rungs describing the same hardware differently
//! is the failure mode a fidelity graph exists to prevent, so the reduced
//! rung deliberately has no power vocabulary of its own.

pub mod interference;
/// Exact held-bath convection on the original sensible/latent chart.
pub mod exchange;
/// Prepared original uniform-body residual for coupled endpoint solves.
pub mod endpoint;
/// Original conductivity and emissivity along a complete caloric phase path.
pub mod phase_transport;
pub use phase_transport::LumpedPhaseThermalTransport;

use fs_blake3::{ContentHash, DomainHasher};
use fs_exec::Cx;
use fs_matdb::{
    ClaimSelection, MaterialCard, PropertyKey, PropertyUsageReceipt, PropertyValue, QueryPoint,
    SelectionPolicy,
};
use fs_material::phase::{EquilibriumEnthalpyPhaseCurve, EquilibriumPhaseState};

use crate::ConductionError;
use crate::material::ConductivityTable;
use crate::radiation::{STEFAN_BOLTZMANN_W_M2_K4, SURFACE_EMISSIVITY_PROPERTY, SurfaceEmissivity};

/// The admitted Biot ceiling for lumped treatment.
///
/// Matches the `fs-vvreg` Level-A `thermal-a-lumped-transient` row's declared
/// context. Duplicated as a constant rather than read at runtime because this
/// crate must not depend on the corpus registry; `tests/lumped.rs` asserts the
/// two agree, so the duplication cannot drift silently.
pub const LUMPED_BIOT_CEILING: f64 = 0.1;

/// Maximum nodes admitted in one reduced network.
pub const MAX_LUMPED_NODES: usize = 1_024;
/// Maximum accepted implicit enthalpy steps in one reduced march.
pub const MAX_LUMPED_ENTHALPY_STEPS: usize = 10_000_000;
/// Maximum temperature samples retained by one reduced transport model.
pub const MAX_LUMPED_THERMAL_TRANSPORT_SAMPLES: usize = 4_096;
/// Fixed bisection ceiling for each monotone backward-Euler enthalpy step.
pub const LUMPED_ENTHALPY_BISECTION_ITERATIONS: usize = 96;

#[derive(Debug, Clone, PartialEq)]
enum LumpedEmissivityModel {
    Declared(f64),
    MaterialCard(Vec<SurfaceEmissivity>),
}

/// Temperature-dependent transport data used by a lumped enthalpy body.
///
/// A declared transport says explicitly that its two constants have no
/// material-database provenance. A card-backed transport retains every
/// active conductivity and emissivity query receipt over one shared temperature
/// grid, and refuses outside that grid rather than extrapolating toward a
/// phase boundary. Radiation may instead be explicitly disabled without
/// asserting a material emissivity observation.
#[derive(Debug, Clone, PartialEq)]
pub struct LumpedThermalTransport {
    conductivity: ConductivityTable,
    emissivity: LumpedEmissivityModel,
    material_card_identity: Option<ContentHash>,
    minimum_conductivity_w_per_m_k: f64,
    maximum_emissivity: f64,
    identity: ContentHash,
}

impl LumpedThermalTransport {
    /// Construct an explicitly unproven constant transport model.
    pub fn try_declared(
        conductivity_w_per_m_k: f64,
        emissivity: f64,
    ) -> Result<Self, ConductionError> {
        if !(emissivity.is_finite() && (0.0..=1.0).contains(&emissivity)) {
            return Err(lumped_error(
                "declared thermal transport",
                format!("emissivity {emissivity} is outside [0,1]"),
            ));
        }
        let conductivity = ConductivityTable::declared(conductivity_w_per_m_k)?;
        let mut identity =
            DomainHasher::new("org.frankensim.fs-conduction.lumped-thermal-transport.v1");
        identity.update(&[0]);
        identity.update(&conductivity_w_per_m_k.to_bits().to_le_bytes());
        identity.update(&emissivity.to_bits().to_le_bytes());
        Ok(Self {
            conductivity,
            emissivity: LumpedEmissivityModel::Declared(emissivity),
            material_card_identity: None,
            minimum_conductivity_w_per_m_k: conductivity_w_per_m_k,
            maximum_emissivity: emissivity,
            identity: identity.finalize(),
        })
    }

    /// Resolve conductivity and hemispherical-total emissivity from one card.
    ///
    /// Both properties are queried at every strictly increasing temperature
    /// in `grid_k`, augmented with every source curve knot in that span.
    /// Each property must have one continuously supported claim throughout
    /// the span. All receipts remain load-bearing. The grid must cover the
    /// entire phase curve later attached to the body.
    pub fn from_material_card(
        card: &MaterialCard,
        conductivity_property: &str,
        grid_k: &[f64],
        policy: SelectionPolicy,
    ) -> Result<Self, ConductionError> {
        if grid_k.len() > MAX_LUMPED_THERMAL_TRANSPORT_SAMPLES {
            return Err(lumped_error(
                "card-backed thermal transport",
                format!(
                    "temperature grid has {} samples, above hard maximum {MAX_LUMPED_THERMAL_TRANSPORT_SAMPLES}",
                    grid_k.len()
                ),
            ));
        }
        if grid_k.len() < 2
            || grid_k.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || grid_k.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(lumped_error(
                "card-backed thermal transport",
                "temperature grid requires at least two strictly increasing positive finite kelvin values".to_owned(),
            ));
        }
        let lower = QueryPoint::new()
            .with("T", grid_k[0])
            .map_err(|error| lumped_error("card-backed thermal transport", format!("{error:?}")))?;
        let upper = QueryPoint::new()
            .with("T", grid_k[grid_k.len() - 1])
            .map_err(|error| lumped_error("card-backed thermal transport", format!("{error:?}")))?;
        let mut supported_grid = Vec::new();
        supported_grid
            .try_reserve_exact(MAX_LUMPED_THERMAL_TRANSPORT_SAMPLES)
            .map_err(|_| {
                lumped_error(
                    "card-backed thermal transport",
                    "grid capacity exceeded".to_owned(),
                )
            })?;
        supported_grid.extend_from_slice(grid_k);
        for property in [conductivity_property, SURFACE_EMISSIVITY_PROPERTY] {
            let support = card
                .claims()
                .query_envelope(property, &lower, &upper, ClaimSelection::Policy(policy))
                .map_err(|error| {
                    lumped_error(
                        "card-backed thermal transport",
                        format!("{property} lacks continuous source support: {error:?}"),
                    )
                })?;
            let claim = card
                .claims()
                .claim(support.lower.receipt.selected)
                .expect("envelope selected an existing immutable claim");
            if let PropertyValue::Curve { knots, .. } = &claim.value {
                // Preserve every linear piece and its extrema; resampling only
                // caller endpoints can change fluxes and understate the Biot gate.
                for &(temperature, _) in knots {
                    if (grid_k[0]..=grid_k[grid_k.len() - 1]).contains(&temperature)
                        && let Err(index) =
                            supported_grid.binary_search_by(|t| t.total_cmp(&temperature))
                    {
                        if supported_grid.len() == MAX_LUMPED_THERMAL_TRANSPORT_SAMPLES {
                            return Err(lumped_error(
                                "card-backed thermal transport",
                                "source-complete temperature grid exceeds hard sample maximum"
                                    .to_owned(),
                            ));
                        }
                        supported_grid.insert(index, temperature);
                    }
                }
            }
        }
        let grid_k = supported_grid.as_slice();
        let conductivity =
            ConductivityTable::from_claims(card.claims(), conductivity_property, grid_k, policy)?;
        let mut emissivity = Vec::new();
        emissivity.try_reserve_exact(grid_k.len()).map_err(|_| {
            lumped_error(
                "card-backed thermal transport",
                format!(
                    "retaining {} card-backed emissivity samples exceeded capacity",
                    grid_k.len()
                ),
            )
        })?;
        for &temperature_k in grid_k {
            emissivity.push(SurfaceEmissivity::from_card(
                "lumped-body whole boundary",
                card,
                temperature_k,
                policy,
            )?);
        }
        let minimum_conductivity_w_per_m_k = conductivity
            .knots()
            .iter()
            .map(|(_, value)| *value)
            .fold(f64::INFINITY, f64::min);
        let maximum_emissivity = emissivity
            .iter()
            .map(SurfaceEmissivity::value)
            .fold(0.0_f64, f64::max);
        let card_identity = card.content_hash();
        let mut identity =
            DomainHasher::new("org.frankensim.fs-conduction.lumped-thermal-transport.v1");
        identity.update(&[1]);
        identity.update(card_identity.as_bytes());
        identity.update(&(conductivity_property.len() as u64).to_le_bytes());
        identity.update(conductivity_property.as_bytes());
        identity.update(&(conductivity.knots().len() as u64).to_le_bytes());
        for ((temperature_k, conductivity_value), emissivity_sample) in
            conductivity.knots().iter().zip(&emissivity)
        {
            identity.update(&temperature_k.to_bits().to_le_bytes());
            identity.update(&conductivity_value.to_bits().to_le_bytes());
            identity.update(emissivity_sample.receipt().content_hash().as_bytes());
            identity.update(&emissivity_sample.value().to_bits().to_le_bytes());
        }
        for receipt in conductivity.receipts() {
            identity.update(receipt.content_hash().as_bytes());
        }
        Ok(Self {
            conductivity,
            emissivity: LumpedEmissivityModel::MaterialCard(emissivity),
            material_card_identity: Some(card_identity),
            minimum_conductivity_w_per_m_k,
            maximum_emissivity,
            identity: identity.finalize(),
        })
    }

    /// Resolve source conductivity with radiation explicitly disabled.
    ///
    /// Uses complete typed query points, preserving fixed source context and
    /// every conductivity knot in the requested span. No emissivity claim is
    /// requested or inferred: zero radiation is a boundary-model choice.
    /// The same-card and temperature-span checks still apply when attached to
    /// an enthalpy body, and the source minimum conductivity gates convection.
    pub fn from_material_card_without_radiation(
        card: &MaterialCard,
        conductivity_property: &PropertyKey,
        temperature_axis: &str,
        points: &[QueryPoint],
        policy: SelectionPolicy,
    ) -> Result<Self, ConductionError> {
        if points.len() > MAX_LUMPED_THERMAL_TRANSPORT_SAMPLES {
            return Err(lumped_error(
                "card-backed thermal transport",
                "temperature grid exceeds hard sample maximum".to_owned(),
            ));
        }
        let conductivity = ConductivityTable::from_claims_at_query_points(
            card.claims(),
            conductivity_property,
            temperature_axis,
            points,
            policy,
        )?;
        if conductivity.knots().len() > MAX_LUMPED_THERMAL_TRANSPORT_SAMPLES {
            return Err(lumped_error(
                "card-backed thermal transport",
                "source-complete temperature grid exceeds hard sample maximum".to_owned(),
            ));
        }
        let minimum_conductivity_w_per_m_k = conductivity
            .knots()
            .iter()
            .map(|(_, value)| *value)
            .fold(f64::INFINITY, f64::min);
        let card_identity = card.content_hash();
        let mut identity =
            DomainHasher::new("org.frankensim.fs-conduction.lumped-thermal-transport.v1");
        // Distinct from declared constants (0) and sourced emissivity (1).
        identity.update(&[2]);
        identity.update(card_identity.as_bytes());
        identity.update(&(conductivity.knots().len() as u64).to_le_bytes());
        for ((temperature, value), receipt) in
            conductivity.knots().iter().zip(conductivity.receipts())
        {
            identity.update(&temperature.to_bits().to_le_bytes());
            identity.update(&value.to_bits().to_le_bytes());
            identity.update(receipt.content_hash().as_bytes());
        }
        Ok(Self {
            conductivity,
            emissivity: LumpedEmissivityModel::Declared(0.0),
            material_card_identity: Some(card_identity),
            minimum_conductivity_w_per_m_k,
            maximum_emissivity: 0.0,
            identity: identity.finalize(),
        })
    }

    /// Whether radiation is explicitly disabled over the entire admitted transport span.
    /// Surface compositions use this before moving convection to a distinct node.
    #[must_use]
    pub const fn radiation_is_disabled(&self) -> bool {
        self.maximum_emissivity == 0.0
    }

    /// Retained conductivity query receipts, empty for declared constants.
    #[must_use]
    pub fn conductivity_receipts(&self) -> &[PropertyUsageReceipt] {
        self.conductivity.receipts()
    }

    /// Card that supplied the active properties, or `None` for declared constants.
    #[must_use]
    pub const fn material_card_identity(&self) -> Option<ContentHash> {
        self.material_card_identity
    }

    /// Complete transport-property and receipt identity.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }

    fn conductivity_at(&self, temperature_k: f64) -> Result<f64, ConductionError> {
        self.conductivity.eval(temperature_k)
    }

    fn emissivity_at(&self, temperature_k: f64) -> Result<f64, ConductionError> {
        match &self.emissivity {
            LumpedEmissivityModel::Declared(value) => Ok(*value),
            LumpedEmissivityModel::MaterialCard(samples) => {
                let low = samples
                    .first()
                    .expect("card-backed transport has a nonempty admitted grid")
                    .temperature_k();
                let high = samples
                    .last()
                    .expect("card-backed transport has a nonempty admitted grid")
                    .temperature_k();
                if !(low..=high).contains(&temperature_k) {
                    return Err(ConductionError::Radiation {
                        surface: "lumped-body whole boundary".to_owned(),
                        what: format!(
                            "temperature {temperature_k} K is outside sampled emissivity span [{low}, {high}] K"
                        ),
                        fix: "extend the material-card temperature grid; emissivity is never extrapolated"
                            .to_owned(),
                    });
                }
                match samples
                    .binary_search_by(|sample| sample.temperature_k().total_cmp(&temperature_k))
                {
                    Ok(index) => Ok(samples[index].value()),
                    Err(upper) => {
                        let lower = upper - 1;
                        let left = &samples[lower];
                        let right = &samples[upper];
                        let alpha = (temperature_k - left.temperature_k())
                            / (right.temperature_k() - left.temperature_k());
                        Ok(alpha.mul_add(right.value() - left.value(), left.value()))
                    }
                }
            }
        }
    }
}

/// The transport authority used by an enthalpy body.
///
/// A phase model borrows the original prepared material laws and caloric chart.
/// It does not freeze their values into a representative temperature table.
#[derive(Debug, Clone)]
pub enum LumpedEnthalpyTransport<'a> {
    Temperature(LumpedThermalTransport),
    MaterialPhase(&'a LumpedPhaseThermalTransport<'a>),
}

impl PartialEq for LumpedEnthalpyTransport<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Temperature(a), Self::Temperature(b)) => a == b,
            (Self::MaterialPhase(a), Self::MaterialPhase(b)) => a.identity() == b.identity(),
            _ => false,
        }
    }
}

impl<'a> From<LumpedThermalTransport> for LumpedEnthalpyTransport<'a> {
    fn from(transport: LumpedThermalTransport) -> Self {
        Self::Temperature(transport)
    }
}

impl<'a> From<&'a LumpedPhaseThermalTransport<'a>> for LumpedEnthalpyTransport<'a> {
    fn from(transport: &'a LumpedPhaseThermalTransport<'a>) -> Self {
        Self::MaterialPhase(transport)
    }
}

impl LumpedEnthalpyTransport<'_> {
    /// Original conductivity receipts, including all retained phase-path knots.
    /// Iteration allocates nothing and never substitutes a representative state.
    pub fn conductivity_receipts(&self) -> impl Iterator<Item = &PropertyUsageReceipt> {
        let (temperature, phase): (&[PropertyUsageReceipt], _) = match self {
            Self::Temperature(transport) => (transport.conductivity_receipts(), None),
            Self::MaterialPhase(transport) => (&[], Some(*transport)),
        };
        temperature.iter().chain(
            phase
                .into_iter()
                .flat_map(|transport| transport.conductivity().source_paths())
                .flat_map(|path| path.knots.iter().map(|(_, answer)| &answer.receipt)),
        )
    }

    /// Original material card, absent only for declared constant transport.
    #[must_use]
    pub fn material_card_identity(&self) -> Option<ContentHash> {
        match self {
            Self::Temperature(transport) => transport.material_card_identity(),
            Self::MaterialPhase(transport) => {
                Some(transport.caloric_curve().material_card_identity())
            }
        }
    }

    /// Complete immutable source/condition/caloric identity.
    #[must_use]
    pub fn identity(&self) -> ContentHash {
        match self {
            Self::Temperature(transport) => transport.identity(),
            Self::MaterialPhase(transport) => transport.identity(),
        }
    }

    fn minimum_conductivity_w_per_m_k(&self) -> f64 {
        match self {
            Self::Temperature(transport) => transport.minimum_conductivity_w_per_m_k,
            Self::MaterialPhase(transport) => transport.minimum_conductivity_w_per_m_k(),
        }
    }

    fn maximum_emissivity(&self) -> f64 {
        match self {
            Self::Temperature(transport) => transport.maximum_emissivity,
            Self::MaterialPhase(transport) => transport.maximum_emissivity(),
        }
    }

    fn emissivity_at(&self, h: f64, temperature_k: f64) -> Result<f64, ConductionError> {
        match self {
            Self::Temperature(transport) => transport.emissivity_at(temperature_k),
            Self::MaterialPhase(transport) => Ok(transport.radiation().evaluate(h)?.0.emissivity),
        }
    }
}

/// One isothermal body whose constitutive coordinate is specific enthalpy.
///
/// Unlike [`LumpedNode`], this body does not assume a constant heat capacity.
/// Its temperature, density, and phase fraction come from an admitted
/// [`EquilibriumEnthalpyPhaseCurve`], allowing an isothermal latent-heat
/// interval without a fabricated effective heat capacity.
#[derive(Debug, Clone, PartialEq)]
pub struct LumpedEnthalpyBody<'a> {
    name: String,
    mass_kg: f64,
    surface_area_m2: f64,
    convection_w_per_m2_k: f64,
    characteristic_length_m: f64,
    transport: LumpedEnthalpyTransport<'a>,
    phase_curve: &'a EquilibriumEnthalpyPhaseCurve,
    identity: ContentHash,
}

impl<'a> LumpedEnthalpyBody<'a> {
    /// Admit a uniform-body enthalpy model and the quantities needed to gate
    /// its isothermal assumption.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        name: impl Into<String>,
        mass_kg: f64,
        surface_area_m2: f64,
        convection_w_per_m2_k: f64,
        emissivity: f64,
        characteristic_length_m: f64,
        conductivity_w_per_m_k: f64,
        phase_curve: &'a EquilibriumEnthalpyPhaseCurve,
    ) -> Result<Self, ConductionError> {
        let transport = LumpedThermalTransport::try_declared(conductivity_w_per_m_k, emissivity)?;
        Self::try_new_with_transport(
            name,
            mass_kg,
            surface_area_m2,
            convection_w_per_m2_k,
            characteristic_length_m,
            transport,
            phase_curve,
        )
    }

    /// Admit a body with receipt-bearing temperature-dependent transport.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_transport(
        name: impl Into<String>,
        mass_kg: f64,
        surface_area_m2: f64,
        convection_w_per_m2_k: f64,
        characteristic_length_m: f64,
        transport: impl Into<LumpedEnthalpyTransport<'a>>,
        phase_curve: &'a EquilibriumEnthalpyPhaseCurve,
    ) -> Result<Self, ConductionError> {
        let name = name.into();
        let transport = transport.into();
        if name.trim().is_empty() {
            return Err(lumped_error(
                "<unnamed>",
                "enthalpy body has a blank name".to_owned(),
            ));
        }
        for (value, field) in [
            (mass_kg, "mass"),
            (surface_area_m2, "surface area"),
            (characteristic_length_m, "characteristic length"),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(lumped_error(
                    &name,
                    format!("{field} {value} is not finite and positive"),
                ));
            }
        }
        if !(convection_w_per_m2_k.is_finite() && convection_w_per_m2_k >= 0.0) {
            return Err(lumped_error(
                &name,
                format!(
                    "convection coefficient {convection_w_per_m2_k} W/(m2 K) is not finite and non-negative"
                ),
            ));
        }
        if let Some(card_identity) = transport.material_card_identity()
            && card_identity != phase_curve.material_card_identity()
        {
            return Err(lumped_error(
                &name,
                "thermal transport and equilibrium phase curve come from different material cards"
                    .to_owned(),
            ));
        }
        match &transport {
            LumpedEnthalpyTransport::Temperature(model) => {
                for knot in phase_curve.knots() {
                    model.conductivity_at(knot.temperature_k)?;
                    model.emissivity_at(knot.temperature_k)?;
                }
            }
            LumpedEnthalpyTransport::MaterialPhase(model) => {
                if !std::ptr::eq(model.caloric_curve(), phase_curve) {
                    return Err(lumped_error(
                        &name,
                        "phase transport and storage require the same original caloric object"
                            .to_owned(),
                    ));
                }
            }
        }
        let mut identity =
            DomainHasher::new("org.frankensim.fs-conduction.lumped-enthalpy-body.v2");
        identity.update(&(name.len() as u64).to_le_bytes());
        identity.update(name.as_bytes());
        for value in [
            mass_kg,
            surface_area_m2,
            convection_w_per_m2_k,
            characteristic_length_m,
        ] {
            identity.update(&value.to_bits().to_le_bytes());
        }
        identity.update(transport.identity().as_bytes());
        identity.update(phase_curve.identity().as_bytes());
        Ok(Self {
            name,
            mass_kg,
            surface_area_m2,
            convection_w_per_m2_k,
            characteristic_length_m,
            transport,
            phase_curve,
            identity: identity.finalize(),
        })
    }

    /// Complete body, transfer, and phase-curve identity.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }

    /// Invariant material mass advanced by the specific-enthalpy balance [kg].
    #[must_use]
    pub const fn mass_kg(&self) -> f64 {
        self.mass_kg
    }

    /// Complete external area participating in convection and radiation [m2].
    #[must_use]
    pub const fn surface_area_m2(&self) -> f64 {
        self.surface_area_m2
    }

    /// Volume-to-area length used by the Biot applicability gate [m].
    #[must_use]
    pub const fn characteristic_length_m(&self) -> f64 {
        self.characteristic_length_m
    }

    /// Original temperature-table or caloric-phase transport authority.
    #[must_use]
    pub const fn transport(&self) -> &LumpedEnthalpyTransport<'a> {
        &self.transport
    }

    /// Equilibrium phase curve that closes temperature from enthalpy.
    #[must_use]
    pub const fn phase_curve(&self) -> &EquilibriumEnthalpyPhaseCurve {
        self.phase_curve
    }

    /// Conservative Biot number including convection and the maximum
    /// linearized radiative transfer coefficient over the admitted curve and
    /// declared radiation enclosure. The fluid temperature does not enter the
    /// radiative coefficient; convection already supplies its own coefficient.
    #[must_use]
    pub fn maximum_biot(&self, radiation_temperature_k: f64) -> f64 {
        if radiation_temperature_k.is_nan() || radiation_temperature_k < 0.0 {
            return f64::NAN;
        }
        if !radiation_temperature_k.is_finite() {
            return f64::INFINITY;
        }
        let maximum_curve_temperature = self
            .phase_curve
            .knots()
            .iter()
            .map(|knot| knot.temperature_k)
            .fold(0.0_f64, f64::max);
        let maximum_temperature = maximum_curve_temperature.max(radiation_temperature_k);
        let radiation = 4.0
            * self.transport.maximum_emissivity()
            * STEFAN_BOLTZMANN_W_M2_K4
            * maximum_temperature
            * maximum_temperature
            * maximum_temperature;
        (self.convection_w_per_m2_k + radiation) * self.characteristic_length_m
            / self.transport.minimum_conductivity_w_per_m_k()
    }
}

/// Controls for one constant-environment uniform enthalpy march.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumpedEnthalpyMarchConfig {
    /// Initial specific enthalpy [J/kg].
    pub initial_specific_enthalpy_j_kg: f64,
    /// Constant convection-fluid temperature [K].
    pub ambient_temperature_k: f64,
    /// Constant effective temperature of the enclosing radiation field [K].
    /// Whole-surface diffuse-gray exchange with a large enclosure; this is not
    /// a directional illumination or finite-reservoir model.
    pub radiation_temperature_k: f64,
    /// Constant internally deposited power [W], positive into the body.
    pub internal_power_w: f64,
    /// Requested physical horizon [s].
    pub duration_s: f64,
    /// Maximum backward-Euler step or exact-history sampling interval [s].
    /// The final interval is shortened exactly.
    /// Temperature-dependent radiative feedback can require smaller steps to
    /// keep each implicit balance single-valued. Every subdivision counts
    /// against maximum_steps; this admission is not temporal error control.
    pub maximum_step_s: f64,
    /// Maximum accepted step count.
    pub maximum_steps: usize,
    /// Absolute bisection interval tolerance in specific enthalpy [J/kg].
    /// The constant-power march also requires the actual discrete energy
    /// residual to be at most `mass_kg * enthalpy_tolerance_j_kg` joules.
    /// Spectrum-driven callers retain their separately declared joule budget.
    /// Adjacent representable enthalpies may terminate interval refinement
    /// only when that energy budget still passes. This is not a time-error bound.
    pub enthalpy_tolerance_j_kg: f64,
}

/// One accepted state and the discrete energy ledger for the preceding step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumpedEnthalpySample {
    /// Physical time [s].
    pub time_s: f64,
    /// Equilibrium thermodynamic state at this boundary.
    pub phase_state: EquilibriumPhaseState,
    /// Convective power into the body [W].
    pub convection_into_body_w: f64,
    /// Net radiative power into the body [W].
    pub radiation_into_body_w: f64,
    /// Declared internal power [W].
    pub internal_power_w: f64,
    /// Total power into the body [W].
    pub net_power_into_body_w: f64,
    /// Stored enthalpy minus the preceding interval's integrated heat [J].
    /// Backward Euler uses dt*P_end; exact history uses retained source/bath heat.
    pub step_energy_residual_j: f64,
}

/// Complete admitted reduced enthalpy trajectory.
#[derive(Debug, Clone, PartialEq)]
pub struct LumpedEnthalpyMarch {
    /// Exact admitted body that supplied mass, area, transport, and phase data.
    body_identity: ContentHash,
    /// Conservative Biot number that admitted the isothermal rung.
    maximum_biot: f64,
    /// Ordered initial and accepted endpoint samples.
    samples: Vec<LumpedEnthalpySample>,
    /// Sum of absolute per-step discrete energy residuals [J].
    cumulative_absolute_energy_residual_j: f64,
    /// Identity binding body, controls, and every accepted phase state.
    identity: ContentHash,
}

impl LumpedEnthalpyMarch {
    /// Exact admitted body that supplied mass, area, transport, and phase data.
    #[must_use]
    pub const fn body_identity(&self) -> ContentHash {
        self.body_identity
    }

    /// Conservative Biot number that admitted the isothermal rung.
    #[must_use]
    pub const fn maximum_biot(&self) -> f64 {
        self.maximum_biot
    }

    /// Ordered initial and accepted endpoint samples.
    #[must_use]
    pub fn samples(&self) -> &[LumpedEnthalpySample] {
        &self.samples
    }

    /// Sum of absolute per-step discrete energy residuals [J].
    #[must_use]
    pub const fn cumulative_absolute_energy_residual_j(&self) -> f64 {
        self.cumulative_absolute_energy_residual_j
    }

    /// Identity binding body, controls, and every accepted phase state.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }
}

/// March a Biot-admitted isothermal body in specific enthalpy.
///
/// Each step solves a monotone backward-Euler balance by deterministic
/// bisection over the phase curve's admitted enthalpy interval. Temperature-
/// dependent emissivity can introduce positive feedback, so the maximum step
/// is reduced using the original source segments and caloric slopes before
/// marching. This prevents selecting a distant root across thermal equilibria;
/// it does not replace a temporal refinement study. Exhausting the phase domain
/// or the caller's step budget refuses without publishing a partial trajectory.
pub fn solve_lumped_enthalpy(
    cx: &Cx<'_>,
    body: &LumpedEnthalpyBody<'_>,
    gate: BiotGate,
    config: LumpedEnthalpyMarchConfig,
) -> Result<LumpedEnthalpyMarch, ConductionError> {
    solve_lumped_enthalpy_with_scheme::<false>(cx, body, gate, config)
}

/// Sample exact held-source/convection evolution on the original phase chart.
///
/// Uses the same body, controls, sample clock and complete history result as
/// the native enthalpy march. Each interval is an exact original-Cp/latent
/// exchange, so maximum_step_s controls output cadence rather than temporal
/// discretization accuracy. The material source support, maximum sample count,
/// cancellation and mass-scaled enthalpy representation budget remain binding.
///
/// Radiation must be explicitly disabled; the radiation temperature remains a
/// validated input of the shared configuration but supplies no heat. Geometry,
/// pressure/work convention and source power are held for the complete history.
/// A refused interval returns no partial history or committed source debit.
pub fn solve_lumped_enthalpy_exact(
    cx: &Cx<'_>,
    body: &LumpedEnthalpyBody<'_>,
    gate: BiotGate,
    config: LumpedEnthalpyMarchConfig,
) -> Result<LumpedEnthalpyMarch, ConductionError> {
    solve_lumped_enthalpy_with_scheme::<true>(cx, body, gate, config)
}

fn solve_lumped_enthalpy_with_scheme<const EXACT: bool>(
    cx: &Cx<'_>,
    body: &LumpedEnthalpyBody<'_>,
    gate: BiotGate,
    config: LumpedEnthalpyMarchConfig,
) -> Result<LumpedEnthalpyMarch, ConductionError> {
    validate_enthalpy_config(body, config)?;
    let exact_energy_tolerance_j = if EXACT {
        if body.transport.maximum_emissivity() != 0.0 {
            return Err(lumped_error(
                &body.name,
                "exact held-source enthalpy history requires radiation to be explicitly disabled".into(),
            ));
        }
        let tolerance = body.mass_kg * config.enthalpy_tolerance_j_kg;
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(lumped_error(
                &body.name,
                "exact history's native-energy tolerance is not representable".into(),
            ));
        }
        tolerance
    } else {
        0.0
    };
    let maximum_biot = if EXACT {
        // Radiation is disabled, and transport already retains the complete
        // original chart's minimum conductivity. No per-sample chart scan.
        body.convection_w_per_m2_k * body.characteristic_length_m
            / body.transport.minimum_conductivity_w_per_m_k()
    } else {
        body.maximum_biot(config.radiation_temperature_k)
    };
    if !maximum_biot.is_finite() || maximum_biot > gate.ceiling()
        || (EXACT && body.convection_w_per_m2_k > 0.0 && maximum_biot == 0.0)
    {
        return Err(lumped_error(
            &body.name,
            format!(
                "convection-plus-radiation Biot {maximum_biot} exceeds ceiling {}; escalate to spatial transient enthalpy transport",
                gate.ceiling()
            ),
        ));
    }
    let admitted_step_s = if EXACT || config.duration_s == 0.0 {
        config.maximum_step_s
    } else {
        config.maximum_step_s.min(monotone_enthalpy_step_limit_s(
            body,
            config.radiation_temperature_k,
            || {
                cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                    stage: "lumped-enthalpy-feedback",
                    at: 0,
                })
            },
        )?)
    };
    let requested_steps_f64 = if config.duration_s == 0.0 {
        0.0
    } else {
        (config.duration_s / admitted_step_s).ceil().max(1.0)
    };
    if !requested_steps_f64.is_finite()
        || requested_steps_f64 > config.maximum_steps as f64
        || requested_steps_f64 > MAX_LUMPED_ENTHALPY_STEPS as f64
    {
        return Err(lumped_error(
            &body.name,
            format!(
                "enthalpy march requests {requested_steps_f64} steps, above caller maximum {} or hard maximum {MAX_LUMPED_ENTHALPY_STEPS}",
                config.maximum_steps,
            ),
        ));
    }
    let requested_steps = requested_steps_f64 as usize;
    cx.checkpoint().map_err(|_| ConductionError::Cancelled {
        stage: "lumped-enthalpy",
        at: 0,
    })?;
    let initial = phase_state(body, config.initial_specific_enthalpy_j_kg)?;
    let (convection, radiation, net) = enthalpy_power(body, config, initial.specific_enthalpy_j_kg(), initial.temperature_k())?;
    let mut samples = Vec::with_capacity(requested_steps.saturating_add(1));
    samples.push(LumpedEnthalpySample {
        time_s: 0.0,
        phase_state: initial,
        convection_into_body_w: convection,
        radiation_into_body_w: radiation,
        internal_power_w: config.internal_power_w,
        net_power_into_body_w: net,
        step_energy_residual_j: 0.0,
    });
    let mut time_s = 0.0;
    let mut specific_enthalpy = config.initial_specific_enthalpy_j_kg;
    let mut cumulative_absolute_energy_residual_j = 0.0;
    for step in 0..requested_steps {
        cx.checkpoint().map_err(|_| ConductionError::Cancelled {
            stage: "lumped-enthalpy",
            at: step,
        })?;
        // The final interval uses the actual remainder, rather than leaving
        // an accumulated floating-point clock error beyond the requested end.
        let final_step = step + 1 == requested_steps;
        let dt_s = if final_step {
            config.duration_s - time_s
        } else {
            admitted_step_s.min(config.duration_s - time_s)
        };
        let next_time_s = if final_step {
            config.duration_s
        } else {
            time_s + dt_s
        };
        if !(dt_s.is_finite() && dt_s > 0.0 && next_time_s > time_s) {
            return Err(lumped_error(
                &body.name,
                "enthalpy timestep cannot make representable clock progress".to_owned(),
            ));
        }
        let (next, state, exact_balance) = if EXACT {
            let proposal = exchange::solve_lumped_driven_exchange(
                cx, body, gate,
                exchange::LumpedDrivenExchangeConfig {
                    initial_specific_enthalpy_j_kg: specific_enthalpy,
                    reservoir_temperature_k: config.ambient_temperature_k,
                    applied_power_w: config.internal_power_w,
                    duration_s: dt_s,
                    energy_tolerance_j: exact_energy_tolerance_j,
                },
            )?;
            (
                proposal.caloric.state.specific_enthalpy_j_kg(),
                proposal.caloric.state,
                Some(-proposal.energy_balance_residual_j),
            )
        } else {
            let next = solve_enthalpy_step(body, config, specific_enthalpy, dt_s)?;
            (next, phase_state(body, next)?, None)
        };
        let (convection, radiation, net) = enthalpy_power(body, config, next, state.temperature_k())?;
        let residual = exact_balance.unwrap_or_else(|| {
            body.mass_kg * (next - specific_enthalpy) - dt_s * net
        });
        cumulative_absolute_energy_residual_j += residual.abs();
        if !residual.is_finite() || !cumulative_absolute_energy_residual_j.is_finite() {
            return Err(lumped_error(
                &body.name,
                "enthalpy energy accounting is not representable".to_owned(),
            ));
        }
        time_s = next_time_s;
        specific_enthalpy = next;
        samples.push(LumpedEnthalpySample {
            time_s,
            phase_state: state,
            convection_into_body_w: convection,
            radiation_into_body_w: radiation,
            internal_power_w: config.internal_power_w,
            net_power_into_body_w: net,
            step_energy_residual_j: residual,
        });
    }
    let mut identity = DomainHasher::new(if EXACT {
        "org.frankensim.fs-conduction.lumped-enthalpy-exact-linear-march.v1"
    } else {
        "org.frankensim.fs-conduction.lumped-enthalpy-march.v2"
    });
    identity.update(body.identity().as_bytes());
    for value in [
        config.initial_specific_enthalpy_j_kg,
        config.ambient_temperature_k,
        config.radiation_temperature_k,
        config.internal_power_w,
        config.duration_s,
        config.maximum_step_s,
        config.enthalpy_tolerance_j_kg,
        maximum_biot,
    ] {
        identity.update(&value.to_bits().to_le_bytes());
    }
    identity.update(&(config.maximum_steps as u64).to_le_bytes());
    for sample in &samples {
        identity.update(&sample.time_s.to_bits().to_le_bytes());
        identity.update(sample.phase_state.identity().as_bytes());
        identity.update(&sample.step_energy_residual_j.to_bits().to_le_bytes());
    }
    Ok(LumpedEnthalpyMarch {
        body_identity: body.identity(),
        maximum_biot,
        samples,
        cumulative_absolute_energy_residual_j,
        identity: identity.finalize(),
    })
}

/// Initial states, supplied heat and numerical budget for finite-body exchange.
#[derive(Debug, Clone, Copy)]
pub struct LumpedContactStepConfig {
    /// Initial specific enthalpy of side A, J/kg.
    pub specific_enthalpy_a_j_kg: f64,
    /// Initial specific enthalpy of side B, J/kg.
    pub specific_enthalpy_b_j_kg: f64,
    /// Signed heat supplied to A during the step, excluding contact transfer [J].
    pub supplied_heat_a_j: f64,
    /// Signed heat supplied to B during the step, excluding contact transfer [J].
    pub supplied_heat_b_j: f64,
    /// Step duration, seconds (zero returns unchanged states).
    pub duration_s: f64,
    /// Absolute tolerance for the implicit heat law and total energy, joules.
    pub energy_tolerance_j: f64,
}

/// Entropy balance of one accepted finite-body contact step, in J/K.
///
/// The original caloric charts own storage, including latent heat. Their fixed
/// pressure/composition and negligible body pV-work assumptions still apply.
/// Summed storage change equals contact generation, supplied heat divided by
/// each receiving body's selected temperature effort, the temporal defect, and the
/// energy-residual contribution (up to floating-point summation).
///
/// Supplied heat carries no source temperature or source entropy. Consequently
/// this is NOT a total entropy-generation claim for an externally heated pair.
/// A coupled owner must add the actual source/boundary entropy separately.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumpedContactEntropy {
    /// Exact chart integrals `m_i integral(dh/T)` for A and B.
    pub storage_change_j_k: [f64; 2],
    /// Passive contact quadrature `Q (1/Theta_B - 1/Theta_A)`.
    /// Theta is the endpoint temperature for backward Euler and the exact
    /// finite entropy conjugate for the discrete-gradient path. This is the
    /// selected step quadrature, not an exact unresolved trajectory integral.
    pub contact_generation_j_k: f64,
    /// Supplied heat divided by the receiving body's selected temperature effort.
    /// This is neither external source entropy nor a claim of entropy-free work.
    pub supplied_heat_at_body_temperature_j_k: [f64; 2],
    /// `m_i [integral(dh/T) - delta_h/Theta_i]`: temporal entropy, separate
    /// from material dissipation. Backward Euler gives a nonnegative defect
    /// in exact arithmetic; the discrete-gradient conjugate leaves only
    /// floating-point roundoff. Neither path clamps this reported difference.
    pub temporal_defect_j_k: [f64; 2],
    /// Each body's accepted energy residual divided by its temperature effort.
    /// Kept separate so solver tolerance cannot masquerade as physical entropy.
    pub energy_residual_entropy_j_k: [f64; 2],
}

/// Both candidate states from one conservative contact transfer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumpedContactStep {
    /// Accepted candidate for side A.
    pub state_a: EquilibriumPhaseState,
    /// Accepted candidate for side B.
    pub state_b: EquilibriumPhaseState,
    /// Heat removed from A and delivered to B, joules; negative reverses flow.
    pub heat_a_to_b_j: f64,
    /// Residual of `Q = dt (Theta_A - Theta_B) / R`, joules. The original
    /// backward-Euler entry uses endpoint temperatures; the discrete-gradient
    /// entry reports its original-chart efforts separately.
    pub contact_residual_j: f64,
    /// Combined stored-energy change minus supplied heat, joules.
    pub energy_residual_j: f64,
    /// Larger of the two contact Biot bounds.
    pub maximum_biot: f64,
    /// Physical, storage, source and numerical entropy from these same states.
    pub entropy: LumpedContactEntropy,
}

/// Propose a backward-Euler heat/contact step between two finite bodies.
///
/// The existing series network supplies total resistance in K/W, held fixed
/// for this step. Each body uses its own mass and enthalpy/phase curve. One
/// signed heat transfer debits A and credits B, including latent heat already
/// owned by those curves. Nothing is published or mutated on refusal.
///
/// Supplied heat and contact enter the same enthalpy balance; there is no
/// intermediate heat-only state to admit. No ambient or radiation law is
/// invented. The body's declared surface area is the effective exchange area for
/// the reduced Biot check `Lc / (R A k_min)`; spatial spreading is not solved.
/// Callers own composition with other operators and atomic publication.
pub fn solve_lumped_contact_step(
    cx: &Cx,
    a: &LumpedEnthalpyBody<'_>,
    b: &LumpedEnthalpyBody<'_>,
    resistance: &crate::interface::SeriesThermalResistance,
    config: LumpedContactStepConfig,
) -> Result<LumpedContactStep, ConductionError> {
    solve_lumped_contact_step_with_temperatures(cx, a, b, resistance, config, None)
        .map(|solution| solution.step)
}

/// Finite heat/contact update using the original entropy-conjugate efforts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumpedContactDiscreteGradientStep {
    /// The same finite states, physical heat, Biot and energy/entropy accounts.
    pub step: LumpedContactStep,
    /// Exact original-chart delta_h/delta_s for A and B, or T(h) at zero change.
    pub mean_temperatures_k: [f64; 2],
    /// Total original caloric intervals visited across ALL root trials.
    pub entropy_intervals: usize,
    /// Complete two-body heat-law evaluations, including bracket trials.
    pub residual_evaluations: usize,
}

struct ContactTemperatureSolution {
    step: LumpedContactStep,
    mean_temperatures_k: [f64; 2],
    entropy_intervals: usize,
    residual_evaluations: usize,
}

/// Propose an entropy-consistent contact step on the existing finite-body owner.
///
/// One signed Q satisfies the original two enthalpy balances and
/// `Q = duration * (Theta_A - Theta_B) / resistance`, with each Theta supplied
/// by its ORIGINAL chart's exact finite entropy integral. Consequently contact
/// entropy is `Q*(1/Theta_B - 1/Theta_A) >= 0`, and the caloric chain rule has
/// only floating-point and separately reported energy-residual defects.
/// Sensible and latent heat share the same material storage throughout.
///
/// The existing source-chart bracket, Biot gate and local/total energy gates
/// remain authoritative. Source heat is prescribed per step; its division by
/// the receiving body's mean temperature is not external source entropy.
/// The resistance is held over the interval, as in
/// [`solve_lumped_contact_step`]. For smooth calorics and held source power
/// this symmetric quadrature is second order; time refinement remains necessary.
///
/// An isolated pair must also retain the final hot/cold ordering. A large
/// interval whose root would cross thermal equilibrium refuses, rather than
/// returning an oscillatory relaxation. Reduce its duration or use the original
/// backward-Euler path for unresolved stiff relaxation. An equilibrium crossing
/// is never repaired by clipping. Externally supplied heat may change endpoint
/// ordering; its actual source history and refinement remain the caller's responsibility.
///
/// `maximum_entropy_intervals` bounds the SUM of crossed original intervals
/// over both bodies and every trial, including bracket trials. The existing
/// fixed nonlinear-iteration ceiling also remains active. Original-chart
/// queries poll cancellation throughout traversal. Exact derivatives accelerate
/// the same scalar solve with safeguarded Newton proposals; no additional
/// thermal state or solver is owned.
pub fn solve_lumped_contact_step_discrete_gradient(
    cx: &Cx,
    a: &LumpedEnthalpyBody<'_>,
    b: &LumpedEnthalpyBody<'_>,
    resistance: &crate::interface::SeriesThermalResistance,
    config: LumpedContactStepConfig,
    maximum_entropy_intervals: usize,
) -> Result<LumpedContactDiscreteGradientStep, ConductionError> {
    let solution = solve_lumped_contact_step_with_temperatures(
        cx, a, b, resistance, config, Some(maximum_entropy_intervals),
    )?;
    Ok(LumpedContactDiscreteGradientStep {
        step: solution.step,
        mean_temperatures_k: solution.mean_temperatures_k,
        entropy_intervals: solution.entropy_intervals,
        residual_evaluations: solution.residual_evaluations,
    })
}

fn solve_lumped_contact_step_with_temperatures(
    cx: &Cx,
    a: &LumpedEnthalpyBody<'_>,
    b: &LumpedEnthalpyBody<'_>,
    resistance: &crate::interface::SeriesThermalResistance,
    config: LumpedContactStepConfig,
    maximum_entropy_intervals: Option<usize>,
) -> Result<ContactTemperatureSolution, ConductionError> {
    let fail = |what: &str| lumped_error("finite-body contact", what.to_owned());
    cx.checkpoint().map_err(|_| ConductionError::Cancelled {
        stage: "lumped-contact",
        at: 0,
    })?;
    if !(config.duration_s.is_finite()
        && config.duration_s >= 0.0
        && config.energy_tolerance_j.is_finite()
        && config.energy_tolerance_j > 0.0
        && config.supplied_heat_a_j.is_finite()
        && config.supplied_heat_b_j.is_finite())
    {
        return Err(fail(
            "duration must be finite/nonnegative, heat finite and energy tolerance finite/positive",
        ));
    }
    if config.duration_s == 0.0
        && (config.supplied_heat_a_j != 0.0 || config.supplied_heat_b_j != 0.0)
    {
        return Err(fail("nonzero supplied heat requires a positive duration"));
    }
    let source_a = config.supplied_heat_a_j;
    let source_b = config.supplied_heat_b_j;
    let ha = config.specific_enthalpy_a_j_kg;
    let hb = config.specific_enthalpy_b_j_kg;
    phase_state(a, ha)?;
    phase_state(b, hb)?;
    let r = resistance.budget().value_k_per_w;
    let mut maximum_biot = 0.0_f64;
    for body in [a, b] {
        let biot = body.characteristic_length_m
            / r
            / body.surface_area_m2
            / body.transport.minimum_conductivity_w_per_m_k();
        if !biot.is_finite() || biot > LUMPED_BIOT_CEILING {
            return Err(fail(
                "contact Biot exceeds the lumped limit; use spatial enthalpy transport",
            ));
        }
        maximum_biot = maximum_biot.max(biot);
    }
    // The endpoint path keeps entropy outside its root trials. The conjugate
    // path shares one bounded original-chart query for effort, tangent and
    // final entropy; it never reevaluates an accepted entropy integral.
    struct Work {
        remaining_entropy_intervals: usize,
        residual_evaluations: usize,
    }
    let entropy_limit = maximum_entropy_intervals.unwrap_or(0);
    let mut work = Work {
        remaining_entropy_intervals: entropy_limit,
        residual_evaluations: 0,
    };
    struct Trial {
        state_a: EquilibriumPhaseState,
        state_b: EquilibriumPhaseState,
        heat_a_to_b_j: f64,
        contact_residual_j: f64,
        energy_residual_j: f64,
        effort_temperatures_k: [f64; 2],
        entropy_changes_j_kg_k: Option<[f64; 2]>,
        residual_derivative: Option<f64>,
    }
    let evaluate = |q: f64, work: &mut Work| -> Result<Trial, ConductionError> {
        work.residual_evaluations += 1;
        let resolve = |body: &LumpedEnthalpyBody<'_>, initial: f64, source: f64, transfer: f64| {
            let delta = (source + transfer) / body.mass_kg;
            let value = initial + delta;
            let low = body.phase_curve.knots()[0].specific_enthalpy_j_kg;
            let high = body
                .phase_curve
                .knots()
                .last()
                .unwrap()
                .specific_enthalpy_j_kg;
            let bounded = value.clamp(low, high);
            // Q is bracketed by both charts. Multiplication to form that
            // bracket followed by division here can place its endpoint a few
            // ulps outside a chart. Correct only this arithmetic roundoff;
            // the resulting stored-energy error still faces the caller budget.
            let roundoff = 8.0
                * f64::EPSILON
                * initial
                    .abs()
                    .max(source.abs().max(transfer.abs()) / body.mass_kg);
            let corrected = if value.is_finite() && (bounded - value).abs() <= roundoff {
                bounded
            } else {
                value
            };
            phase_state(body, corrected)
        };
        let state_a = resolve(a, ha, source_a, -q)?;
        let state_b = resolve(b, hb, source_b, q)?;
        let mut effort_temperatures_k = [state_a.temperature_k(), state_b.temperature_k()];
        let mut entropy_changes_j_kg_k = None;
        let mut residual_derivative = None;
        if maximum_entropy_intervals.is_some() {
            let mut entropy = [0.0; 2];
            let mut slope_sum = 0.0;
            for (side, (body, initial, final_h)) in [
                (a, ha, state_a.specific_enthalpy_j_kg()),
                (b, hb, state_b.specific_enthalpy_j_kg()),
            ]
            .into_iter()
            .enumerate()
            {
                let mean = body
                    .phase_curve
                    .thermodynamic_mean_temperature(
                        initial,
                        final_h,
                        work.remaining_entropy_intervals,
                        || cx.checkpoint().is_err(),
                    )
                    .map_err(|error| {
                        if matches!(
                            error,
                            fs_material::phase::PhaseStateError::EntropyEvaluationCancelled
                        ) {
                            ConductionError::Cancelled {
                                stage: "lumped-contact-entropy",
                                at: work.residual_evaluations,
                            }
                        } else {
                            fail(&error.to_string())
                        }
                    })?;
                work.remaining_entropy_intervals -= mean.intervals;
                effort_temperatures_k[side] = mean.temperature_k;
                entropy[side] = mean.specific_entropy_change_j_kg_k;
                slope_sum += mean.d_temperature_d_final_enthalpy_kg_k_j / body.mass_kg;
            }
            // dR/dQ = 1 + dt/R * (dTheta_A/dh_A / m_A + dTheta_B/dh_B / m_B).
            // Each derivative is nonnegative, even across latent plateaus.
            let derivative = 1.0 + config.duration_s * (slope_sum / r);
            if !derivative.is_finite() || derivative < 1.0 {
                return Err(fail("contact entropy-conjugate tangent is not representable"));
            }
            entropy_changes_j_kg_k = Some(entropy);
            residual_derivative = Some(derivative);
        }
        let contact_residual_j = q
            - config.duration_s * ((effort_temperatures_k[0] - effort_temperatures_k[1]) / r);
        let residual_a = a.mass_kg * (state_a.specific_enthalpy_j_kg() - ha) - source_a + q;
        let residual_b = b.mass_kg * (state_b.specific_enthalpy_j_kg() - hb) - source_b - q;
        let energy_residual_j = residual_a + residual_b;
        if !contact_residual_j.is_finite() || !energy_residual_j.is_finite() {
            return Err(fail("contact energy arithmetic is not representable"));
        }
        Ok(Trial {
            state_a,
            state_b,
            heat_a_to_b_j: q,
            contact_residual_j,
            energy_residual_j,
            effort_temperatures_k,
            entropy_changes_j_kg_k,
            residual_derivative,
        })
    };
    let accept = |step: Trial, work: &Work| {
        if maximum_entropy_intervals.is_some()
            && source_a == 0.0
            && source_b == 0.0
            && ((step.heat_a_to_b_j > 0.0
                && step.state_a.temperature_k() < step.state_b.temperature_k())
                || (step.heat_a_to_b_j < 0.0
                    && step.state_b.temperature_k() < step.state_a.temperature_k()))
        {
            return Err(fail(
                "isolated entropy-conjugate contact step crosses thermal equilibrium; reduce duration",
            ));
        }
        let residual_a = a.mass_kg * (step.state_a.specific_enthalpy_j_kg() - ha) - source_a
            + step.heat_a_to_b_j;
        let residual_b = b.mass_kg * (step.state_b.specific_enthalpy_j_kg() - hb)
            - source_b
            - step.heat_a_to_b_j;
        if !residual_a.is_finite()
            || !residual_b.is_finite()
            || residual_a.abs() > config.energy_tolerance_j
            || residual_b.abs() > config.energy_tolerance_j
            || step.energy_residual_j.abs() > config.energy_tolerance_j
        {
            return Err(fail(
                "stored-state roundoff exceeds the contact energy budget",
            ));
        }
        let states = [step.state_a, step.state_b];
        let initial = [ha, hb];
        let sources = [source_a, source_b];
        let residuals = [residual_a, residual_b];
        let mut storage_change_j_k = [0.0; 2];
        let mut supplied_heat_at_body_temperature_j_k = [0.0; 2];
        let mut temporal_defect_j_k = [0.0; 2];
        let mut energy_residual_entropy_j_k = [0.0; 2];
        for (side, body) in [a, b].into_iter().enumerate() {
            let final_h = states[side].specific_enthalpy_j_kg();
            let temperature = step.effort_temperatures_k[side];
            let delta_s = if let Some(entropy) = step.entropy_changes_j_kg_k {
                entropy[side]
            } else {
                body.phase_curve
                    .specific_entropy_change_j_kg_k(initial[side], final_h)
                    .map_err(|error| fail(&error.to_string()))?
            };
            storage_change_j_k[side] = body.mass_kg * delta_s;
            supplied_heat_at_body_temperature_j_k[side] = sources[side] / temperature;
            temporal_defect_j_k[side] =
                body.mass_kg * (delta_s - (final_h - initial[side]) / temperature);
            energy_residual_entropy_j_k[side] = residuals[side] / temperature;
        }
        let [ta, tb] = step.effort_temperatures_k;
        // Relative temperature difference avoids subtracting nearly equal
        // reciprocals and avoids an overflowing T_A*T_B intermediate.
        let contact_generation_j_k = if ta >= tb {
            (step.heat_a_to_b_j / tb) * ((ta - tb) / ta)
        } else {
            (-step.heat_a_to_b_j / ta) * ((tb - ta) / tb)
        };
        if !contact_generation_j_k.is_finite()
            || contact_generation_j_k < 0.0
            || storage_change_j_k
                .into_iter()
                .chain(supplied_heat_at_body_temperature_j_k)
                .chain(temporal_defect_j_k)
                .chain(energy_residual_entropy_j_k)
                .any(|value| !value.is_finite())
        {
            return Err(fail("contact entropy arithmetic is not finite or passive"));
        }
        cx.checkpoint().map_err(|_| ConductionError::Cancelled {
            stage: "lumped-contact-entropy",
            at: 0,
        })?;
        Ok(ContactTemperatureSolution {
            step: LumpedContactStep {
                state_a: step.state_a,
                state_b: step.state_b,
                heat_a_to_b_j: step.heat_a_to_b_j,
                contact_residual_j: step.contact_residual_j,
                energy_residual_j: step.energy_residual_j,
                maximum_biot,
                entropy: LumpedContactEntropy {
                    storage_change_j_k,
                    contact_generation_j_k,
                    supplied_heat_at_body_temperature_j_k,
                    temporal_defect_j_k,
                    energy_residual_entropy_j_k,
                },
            },
            mean_temperatures_k: step.effort_temperatures_k,
            entropy_intervals: entropy_limit - work.remaining_entropy_intervals,
            residual_evaluations: work.residual_evaluations,
        })
    };
    // Bound Q by both finite source charts, never by an extrapolated state.
    let mut lo = (a.mass_kg * (ha - a.phase_curve.knots().last().unwrap().specific_enthalpy_j_kg)
        + source_a)
        .max(b.mass_kg * (b.phase_curve.knots()[0].specific_enthalpy_j_kg - hb) - source_b);
    let mut hi = (a.mass_kg * (ha - a.phase_curve.knots()[0].specific_enthalpy_j_kg) + source_a)
        .min(
            b.mass_kg * (b.phase_curve.knots().last().unwrap().specific_enthalpy_j_kg - hb)
                - source_b,
        );
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(fail(
            "finite-body contact heat bounds are not representable",
        ));
    }
    if lo <= 0.0 && hi >= 0.0 {
        let initial = evaluate(0.0, &mut work)?;
        if initial.contact_residual_j == 0.0 {
            return accept(initial, &work);
        }
        if initial.contact_residual_j < 0.0 {
            lo = 0.0;
        } else {
            hi = 0.0;
        }
    }
    if evaluate(lo, &mut work)?.contact_residual_j > 0.0
        || evaluate(hi, &mut work)?.contact_residual_j < 0.0
    {
        return Err(fail(
            "contact step leaves a body's admitted enthalpy domain",
        ));
    }
    // Endpoint and entropy-conjugate temperatures are nondecreasing in final
    // h, so the original scalar residual has at most one root. The endpoint
    // path retains bisection; conjugate tangents propose safeguarded Newton
    // steps within this SAME original-chart bracket.
    let mut q = lo * 0.5 + hi * 0.5;
    for iteration in 0..LUMPED_ENTHALPY_BISECTION_ITERATIONS {
        cx.checkpoint().map_err(|_| ConductionError::Cancelled {
            stage: "lumped-contact",
            at: iteration,
        })?;
        let candidate = evaluate(q, &mut work)?;
        let downhill = if q >= 0.0 {
            candidate.effort_temperatures_k[0] >= candidate.effort_temperatures_k[1]
        } else {
            candidate.effort_temperatures_k[1] >= candidate.effort_temperatures_k[0]
        };
        if downhill && candidate.contact_residual_j.abs() <= config.energy_tolerance_j {
            return accept(candidate, &work);
        }
        let newton = candidate
            .residual_derivative
            .map(|derivative| q - candidate.contact_residual_j / derivative);
        if candidate.contact_residual_j < 0.0 {
            lo = q;
        } else {
            hi = q;
        }
        q = if let Some(proposed) =
            newton.filter(|value| value.is_finite() && *value > lo && *value < hi)
        {
            proposed
        } else {
            lo * 0.5 + hi * 0.5
        };
    }
    Err(fail(
        "contact solve exhausted its bounded iterations; reduce the step or relax the energy tolerance",
    ))
}

fn validate_enthalpy_config(
    body: &LumpedEnthalpyBody<'_>,
    config: LumpedEnthalpyMarchConfig,
) -> Result<(), ConductionError> {
    for (value, field, strictly_positive) in [
        (config.ambient_temperature_k, "ambient temperature", true),
        (
            config.radiation_temperature_k,
            "radiation temperature",
            true,
        ),
        (config.duration_s, "duration", false),
        (config.maximum_step_s, "maximum step", true),
        (config.enthalpy_tolerance_j_kg, "enthalpy tolerance", true),
    ] {
        if !value.is_finite()
            || (strictly_positive && value <= 0.0)
            || (!strictly_positive && value < 0.0)
        {
            return Err(lumped_error(
                &body.name,
                format!("{field} {value} is outside its finite admitted domain"),
            ));
        }
    }
    if !config.initial_specific_enthalpy_j_kg.is_finite() || !config.internal_power_w.is_finite() {
        return Err(lumped_error(
            &body.name,
            "initial enthalpy and internal power must be finite".to_owned(),
        ));
    }
    if config.maximum_steps == 0 {
        return Err(lumped_error(
            &body.name,
            "maximum_steps must be positive".to_owned(),
        ));
    }
    Ok(())
}

/// Sufficient timestep for a unique implicit balance on the WHOLE chart.
///
/// With held convection and prescribed source power,
/// P'(T) = -htc*A + sigma*A*(epsilon'(T)*(Tr^4-T^4) - 4*epsilon(T)*T^3).
/// Dropping the two nonpositive terms bounds positive feedback. On each
/// original linear emissivity segment, epsilon' is constant and Tr^4-T^4
/// decreases with T, so its relevant endpoint supplies an upper bound.
/// Multiplication by the chart's maximum dT/dh then bounds positive P'(h).
/// On a source Cp(T) interval this is the reciprocal of its minimum ORIGINAL
/// Cp, not the reciprocal mean capacity described by its h/T boundary chord.
/// Isothermal latent intervals have exactly zero temperature slope.
/// Taking dt <= mass/(2*bound) leaves R'(h) >= mass/2 in exact arithmetic.
///
/// This is a sufficient source-law admission, not an optimal step, a thermal
/// accuracy certificate or permission to change source data. It visits each
/// source/caloric segment once and allocates nothing. Constant emissivity and
/// feedback-free temperature ranges retain an unbounded implicit step.
fn monotone_enthalpy_step_limit_s(
    body: &LumpedEnthalpyBody<'_>,
    radiation_temperature_k: f64,
    mut checkpoint: impl FnMut() -> Result<(), ConductionError>,
) -> Result<f64, ConductionError> {
    let transport = match &body.transport {
        LumpedEnthalpyTransport::Temperature(transport) => transport,
        LumpedEnthalpyTransport::MaterialPhase(transport) => {
            let feedback = transport.maximum_positive_radiative_feedback_w_per_j_kg(
                body.surface_area_m2,
                radiation_temperature_k,
                &mut checkpoint,
            )?;
            if feedback == 0.0 {
                return Ok(f64::INFINITY);
            }
            let rate = (feedback / body.mass_kg).next_up();
            let limit = (0.5 / rate).next_down();
            if !rate.is_finite() || rate <= 0.0 || limit <= 0.0 || limit.is_nan() {
                return Err(lumped_error(
                    &body.name,
                    "phase radiative-feedback step bound is not representable".to_owned(),
                ));
            }
            return Ok(limit);
        }
    };
    let LumpedEmissivityModel::MaterialCard(samples) = &transport.emissivity else {
        return Ok(f64::INFINITY);
    };
    let knots = body.phase_curve.knots();
    let minimum_temperature_k = knots[0].temperature_k;
    let maximum_temperature_k = knots[knots.len() - 1].temperature_k;
    let invalid = || {
        lumped_error(
            &body.name,
            "radiative-feedback timestep bound is not representable".to_owned(),
        )
    };
    let mut maximum_feedback_w_k = 0.0_f64;
    for (index, pair) in samples.windows(2).enumerate() {
        if index % 256 == 0 {
            checkpoint()?;
        }
        let lower = pair[0].temperature_k().max(minimum_temperature_k);
        let upper = pair[1].temperature_k().min(maximum_temperature_k);
        let emissivity_change = pair[1].value() - pair[0].value();
        if upper <= lower || emissivity_change == 0.0 {
            continue;
        }
        let temperature = if emissivity_change > 0.0 {
            lower
        } else {
            upper
        };
        let contrast = if emissivity_change > 0.0 {
            radiation_temperature_k - temperature
        } else {
            temperature - radiation_temperature_k
        };
        if contrast <= 0.0 {
            continue;
        }
        let emissivity_slope = (emissivity_change.abs()
            / (pair[1].temperature_k() - pair[0].temperature_k()))
        .next_up();
        // Factor the fourth-power difference, as the original power owner
        // does. No radiative energy is approximated or added by this bound.
        let feedback = STEFAN_BOLTZMANN_W_M2_K4
            * body.surface_area_m2
            * emissivity_slope
            * contrast
            * (radiation_temperature_k + temperature)
            * (radiation_temperature_k * radiation_temperature_k + temperature * temperature);
        if !feedback.is_finite() || feedback <= 0.0 {
            return Err(invalid());
        }
        maximum_feedback_w_k = maximum_feedback_w_k.max(feedback.next_up());
    }
    if maximum_feedback_w_k == 0.0 {
        return Ok(f64::INFINITY);
    }
    let mut maximum_temperature_slope = 0.0_f64;
    for (index, pair) in knots.windows(2).enumerate() {
        if index % 256 == 0 {
            checkpoint()?;
        }
        let temperature_change = pair[1].temperature_k - pair[0].temperature_k;
        if temperature_change == 0.0 {
            continue;
        }
        let minimum_capacity = body
            .phase_curve
            .sensible_heat_capacity_bounds_j_kg_k(index)
            .map_err(|error| lumped_error(&body.name, error.to_string()))?[0];
        let slope = (1.0 / minimum_capacity).next_up();
        if !slope.is_finite() || slope <= 0.0 {
            return Err(invalid());
        }
        maximum_temperature_slope = maximum_temperature_slope.max(slope);
    }
    if maximum_temperature_slope == 0.0 {
        return Ok(f64::INFINITY);
    }
    let rate =
        ((maximum_feedback_w_k * maximum_temperature_slope).next_up() / body.mass_kg).next_up();
    if !rate.is_finite() || rate <= 0.0 {
        return Err(invalid());
    }
    let limit = (0.5 / rate).next_down();
    if limit <= 0.0 {
        return Err(invalid());
    }
    checkpoint()?;
    Ok(limit)
}

fn solve_enthalpy_step(
    body: &LumpedEnthalpyBody<'_>,
    config: LumpedEnthalpyMarchConfig,
    previous_h: f64,
    dt_s: f64,
) -> Result<f64, ConductionError> {
    let residual = |specific_enthalpy: f64| -> Result<f64, ConductionError> {
        // Trial states use the same chart admission without hashing an
        // identity; only accepted samples construct a published phase state.
        let values = body
            .phase_curve
            .values_at_specific_enthalpy(specific_enthalpy)
            .map_err(|error| lumped_error(&body.name, error.to_string()))?;
        let (_, _, power) = enthalpy_power(body, config, specific_enthalpy, values.temperature_k)?;
        Ok(body.mass_kg * (specific_enthalpy - previous_h) - dt_s * power)
    };
    bisect_enthalpy_step(
        body,
        previous_h,
        config.enthalpy_tolerance_j_kg,
        body.mass_kg * config.enthalpy_tolerance_j_kg,
        residual,
    )
}

/// Shared native bounded bisection; callers supply their original energy
/// residual and joule allowance. A narrow enthalpy bracket alone cannot bound
/// energy error for a stiff boundary law. Exact roots return immediately;
/// otherwise both interval refinement and actual energy closure are required.
fn bisect_enthalpy_step(
    body: &LumpedEnthalpyBody<'_>,
    previous_h: f64,
    enthalpy_tolerance_j_kg: f64,
    energy_tolerance_j: f64,
    mut residual: impl FnMut(f64) -> Result<f64, ConductionError>,
) -> Result<f64, ConductionError> {
    if !energy_tolerance_j.is_finite() || energy_tolerance_j < 0.0 {
        return Err(lumped_error(
            &body.name,
            "enthalpy energy tolerance must be finite and nonnegative".to_owned(),
        ));
    }
    let mut evaluate = |h| {
        let value = residual(h)?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(lumped_error(
                &body.name,
                "enthalpy energy residual is not representable".to_owned(),
            ))
        }
    };
    let previous_residual = evaluate(previous_h)?;
    if previous_residual == 0.0 {
        return Ok(previous_h);
    }
    let knots = body.phase_curve.knots();
    let mut lower = knots[0].specific_enthalpy_j_kg;
    let mut upper = knots[knots.len() - 1].specific_enthalpy_j_kg;
    // The previous state anchors the sign bracket, retaining the physically
    // selected heating/cooling direction even for a loose requested tolerance.
    let mut lower_residual = if previous_residual < 0.0 {
        lower = previous_h;
        previous_residual
    } else {
        evaluate(lower)?
    };
    let mut upper_residual = if previous_residual > 0.0 {
        upper = previous_h;
        previous_residual
    } else {
        evaluate(upper)?
    };
    if lower_residual > 0.0 || upper_residual < 0.0 {
        return Err(lumped_error(
            &body.name,
            format!(
                "one implicit step leaves the admitted phase-curve enthalpy interval [{lower}, {upper}] J/kg; extend evidence-backed phase data or reduce the step/environment"
            ),
        ));
    }
    if lower_residual == 0.0 {
        return Ok(lower);
    }
    if upper_residual == 0.0 {
        return Ok(upper);
    }
    for _ in 0..LUMPED_ENTHALPY_BISECTION_ITERATIONS {
        let midpoint = 0.5 * lower + 0.5 * upper;
        if midpoint == lower || midpoint == upper {
            let (candidate, error) = if lower_residual.abs() <= upper_residual.abs() {
                (lower, lower_residual)
            } else {
                (upper, upper_residual)
            };
            if error.abs() <= energy_tolerance_j {
                return Ok(candidate);
            }
            return Err(lumped_error(
                &body.name,
                format!(
                    "representable enthalpy states cannot close the energy residual {error} J within {energy_tolerance_j} J; reduce the step or revise the numerical budget"
                ),
            ));
        }
        let midpoint_residual = evaluate(midpoint)?;
        if midpoint_residual == 0.0
            || (upper - lower <= enthalpy_tolerance_j_kg
                && midpoint_residual.abs() <= energy_tolerance_j)
        {
            return Ok(midpoint);
        }
        if midpoint_residual < 0.0 {
            lower = midpoint;
            lower_residual = midpoint_residual;
        } else {
            upper = midpoint;
            upper_residual = midpoint_residual;
        }
    }
    Err(lumped_error(
        &body.name,
        "enthalpy solve exhausted its bounded iterations before interval and energy closure; reduce the step or revise the numerical budget".to_owned(),
    ))
}

fn phase_state(
    body: &LumpedEnthalpyBody<'_>,
    specific_enthalpy_j_kg: f64,
) -> Result<EquilibriumPhaseState, ConductionError> {
    body.phase_curve
        .state_at_specific_enthalpy(specific_enthalpy_j_kg)
        .map_err(|error| lumped_error(&body.name, error.to_string()))
}

fn enthalpy_power(
    body: &LumpedEnthalpyBody<'_>,
    config: LumpedEnthalpyMarchConfig,
    specific_enthalpy_j_kg: f64,
    body_temperature_k: f64,
) -> Result<(f64, f64, f64), ConductionError> {
    let convection = body.convection_w_per_m2_k
        * body.surface_area_m2
        * (config.ambient_temperature_k - body_temperature_k);
    let emissivity = body.transport.emissivity_at(specific_enthalpy_j_kg, body_temperature_k)?;
    let radiation = if emissivity == 0.0 {
        // A disabled reservoir must not introduce 0*infinity or NaN through
        // an irrelevant fourth power of its otherwise finite temperature.
        0.0
    } else {
        let enclosure = config.radiation_temperature_k;
        // Factor the fourth-power difference to retain near-equilibrium flux
        // rather than subtracting two large, nearly equal rounded powers.
        emissivity
            * STEFAN_BOLTZMANN_W_M2_K4
            * body.surface_area_m2
            * (enclosure - body_temperature_k)
            * (enclosure + body_temperature_k)
            * (enclosure * enclosure + body_temperature_k * body_temperature_k)
    };
    let net = config.internal_power_w + convection + radiation;
    if ![convection, radiation, net].into_iter().all(f64::is_finite) {
        return Err(lumped_error(
            &body.name,
            "enthalpy boundary or source power is not representable".to_owned(),
        ));
    }
    Ok((convection, radiation, net))
}

/// Finite support coupled to a uniform specimen through a fixed thermal path.
/// The support state is an accepted input, never mutated by this adapter.
pub struct LumpedFiniteThermalContact<'a> {
    /// Finite support geometry, mass, transport and equilibrium chart.
    pub support: &'a LumpedEnthalpyBody<'a>,
    /// Accepted support state on its own chart.
    pub support_state: EquilibriumPhaseState,
    /// Existing total series resistance in K/W, frozen over this step.
    pub resistance: &'a crate::interface::SeriesThermalResistance,
    /// Specimen conductivity used for its reduced Biot check.
    pub specimen_transport: LumpedThermalTransport,
    /// Absolute contact-law and combined stored-energy residual budget [J].
    pub energy_tolerance_j: f64,
}

/// Joint source deposition and finite-body contact, without publication.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteThermalContactReport {
    /// Contact transfer with specimen on A and finite support on B.
    pub contact: LumpedContactStep,
    /// Internally deposited specimen heat, counted once [J].
    pub internal_heat_j: f64,
    /// Combined stored-energy change minus deposited heat [J].
    pub total_energy_residual_j: f64,
}


/// Joint source/contact update using the finite entropy-conjugate efforts.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteThermalContactDiscreteGradientReport {
    /// Contact update with the specimen on A and finite support on B.
    pub contact: LumpedContactDiscreteGradientStep,
    /// Internally deposited specimen heat, counted once [J].
    pub internal_heat_j: f64,
    /// Combined represented storage minus internal heat [J].
    pub total_energy_residual_j: f64,
}

impl LumpedFiniteThermalContact<'_> {
    fn specimen_body<'a>(
        &self,
        input: &fs_material::phase::UniformEnthalpyStepInput<'a>,
    ) -> Result<LumpedEnthalpyBody<'a>, ConductionError> {
        if self.support_state.phase_curve_identity() != self.support.phase_curve.identity()
            || input.initial.phase_curve_identity() != input.curve.identity()
            || !(input.volume_m3.is_finite() && input.volume_m3 > 0.0)
            || !(input.duration_s.is_finite() && input.duration_s > 0.0)
        {
            return Err(lumped_error("finite thermal support",
                "both states must match their charts and specimen volume/duration must be positive and finite".to_owned()));
        }
        LumpedEnthalpyBody::try_new_with_transport(
            "coupled contact specimen",
            input.mass_kg,
            input.surface_area_m2,
            0.0,
            input.volume_m3 / input.surface_area_m2,
            self.specimen_transport.clone(),
            input.curve,
        )
    }

    /// Joint source/contact proposal using the original entropy-conjugate law.
    ///
    /// The same specimen, support, original charts and Biot gate as
    /// [`Self::advance`] are used. One signed contact heat is debited and
    /// credited atomically with the prescribed internal heat. The returned
    /// support state remains tentative until the coupled owner accepts it.
    ///
    /// The total original-interval budget and isolated-equilibrium admission
    /// are those of [`solve_lumped_contact_step_discrete_gradient`]. This
    /// method neither publishes the support nor subdivides an unspecified
    /// internal-source history.
    pub fn advance_discrete_gradient(
        &self,
        cx: &Cx<'_>,
        input: fs_material::phase::UniformEnthalpyStepInput<'_>,
        maximum_entropy_intervals: usize,
    ) -> Result<
        fs_material::phase::UniformEnthalpyStep<FiniteThermalContactDiscreteGradientReport>,
        ConductionError,
    > {
        let specimen = self.specimen_body(&input)?;
        let contact = solve_lumped_contact_step_discrete_gradient(
            cx,
            &specimen,
            self.support,
            self.resistance,
            LumpedContactStepConfig {
                specific_enthalpy_a_j_kg: input.initial.specific_enthalpy_j_kg(),
                specific_enthalpy_b_j_kg: self.support_state.specific_enthalpy_j_kg(),
                supplied_heat_a_j: input.internal_heat_j,
                supplied_heat_b_j: 0.0,
                duration_s: input.duration_s,
                energy_tolerance_j: self.energy_tolerance_j,
            },
            maximum_entropy_intervals,
        )?;
        let step = &contact.step;
        let specimen_change = input.mass_kg
            * (step.state_a.specific_enthalpy_j_kg() - input.initial.specific_enthalpy_j_kg());
        let total_energy_residual_j = specimen_change
            + self.support.mass_kg
                * (step.state_b.specific_enthalpy_j_kg()
                    - self.support_state.specific_enthalpy_j_kg())
            - input.internal_heat_j;
        let specimen_residual = specimen_change - input.internal_heat_j + step.heat_a_to_b_j;
        if !total_energy_residual_j.is_finite()
            || total_energy_residual_j.abs() > self.energy_tolerance_j
            || !specimen_residual.is_finite()
            || specimen_residual.abs() > self.energy_tolerance_j
        {
            return Err(lumped_error(
                "finite thermal support",
                "source/contact stored-energy residual exceeds the declared budget".to_owned(),
            ));
        }
        Ok(fs_material::phase::UniformEnthalpyStep {
            state: step.state_a,
            external_heat_j: -step.heat_a_to_b_j,
            energy_residual_tolerance_j: self.energy_tolerance_j,
            report: FiniteThermalContactDiscreteGradientReport {
                contact,
                internal_heat_j: input.internal_heat_j,
                total_energy_residual_j,
            },
        })
    }

    /// Propose both states using the existing uniform-body callback contract.
    ///
    /// Backward Euler solves supplied internal heat and contact jointly;
    /// final states must remain inside their charts. Residual tolerances do
    /// not bound temporal discretization error. Contact covers the declared effective
    /// exchange area; no ambient, radiation or extra power term is added.
    /// The caller must publish `report.contact.state_b` only after accepting
    /// the specimen transaction, including its mechanical/regime checks.
    pub fn advance(
        &self,
        cx: &Cx<'_>,
        input: fs_material::phase::UniformEnthalpyStepInput<'_>,
    ) -> Result<fs_material::phase::UniformEnthalpyStep<FiniteThermalContactReport>, ConductionError>
    {
        let specimen = self.specimen_body(&input)?;
        let contact = solve_lumped_contact_step(
            cx,
            &specimen,
            self.support,
            self.resistance,
            LumpedContactStepConfig {
                specific_enthalpy_a_j_kg: input.initial.specific_enthalpy_j_kg(),
                specific_enthalpy_b_j_kg: self.support_state.specific_enthalpy_j_kg(),
                supplied_heat_a_j: input.internal_heat_j,
                supplied_heat_b_j: 0.0,
                duration_s: input.duration_s,
                energy_tolerance_j: self.energy_tolerance_j,
            },
        )?;
        let total_energy_residual_j = input.mass_kg
            * (contact.state_a.specific_enthalpy_j_kg() - input.initial.specific_enthalpy_j_kg())
            + self.support.mass_kg
                * (contact.state_b.specific_enthalpy_j_kg()
                    - self.support_state.specific_enthalpy_j_kg())
            - input.internal_heat_j;
        // Bound the specimen balance separately: opposing state-roundoff
        // errors must not cancel into a misleading combined residual.
        let specimen_residual = input.mass_kg
            * (contact.state_a.specific_enthalpy_j_kg() - input.initial.specific_enthalpy_j_kg())
            - input.internal_heat_j
            + contact.heat_a_to_b_j;
        if !total_energy_residual_j.is_finite()
            || total_energy_residual_j.abs() > self.energy_tolerance_j
            || !specimen_residual.is_finite()
            || specimen_residual.abs() > self.energy_tolerance_j
        {
            return Err(lumped_error(
                "finite thermal support",
                "source/contact stored-energy residual exceeds the declared budget".to_owned(),
            ));
        }
        Ok(fs_material::phase::UniformEnthalpyStep {
            state: contact.state_a,
            external_heat_j: -contact.heat_a_to_b_j,
            energy_residual_tolerance_j: self.energy_tolerance_j,
            report: FiniteThermalContactReport {
                contact,
                internal_heat_j: input.internal_heat_j,
                total_energy_residual_j,
            },
        })
    }
}

/// Independently prescribed uniform fluid and enclosing radiation field.
/// The whole declared body boundary is exposed; there is no contact or finite
/// reservoir debit. Transport may be declared or material-card-backed.
#[derive(Clone, Debug, PartialEq)]
pub struct LumpedThermalEnvironment {
    /// Infinite convection-fluid reservoir temperature during a step [K].
    pub temperature_k: f64,
    /// Effective enclosing radiation temperature during a step [K].
    pub radiation_temperature_k: f64,
    /// Declared whole-surface convection coefficient [W/(m2 K)].
    pub convection_w_per_m2_k: f64,
    /// Conductivity and total hemispherical emissivity authority.
    pub transport: LumpedThermalTransport,
    /// Specific-enthalpy bisection interval tolerance [J/kg].
    pub enthalpy_tolerance_j_kg: f64,
    /// Maximum accepted thermal balance residual [J], separate from time error.
    pub maximum_thermal_residual_j: f64,
}

impl LumpedThermalEnvironment {
    /// Propose one implicit thermal step for geometry supplied by a physical
    /// owner. No state is published here: the owner accepts or rejects the
    /// proposal together with its other physics and observations.
    ///
    /// Uses the fixed corpus Biot ceiling and geometric `V/A`. Initially uniform
    /// temperature and homogenized internal heating remain caller assumptions;
    /// a small Biot value alone does not justify a rapid local heat source.
    pub fn advance(
        &self,
        cx: &Cx<'_>,
        input: fs_material::phase::UniformEnthalpyStepInput<'_>,
    ) -> Result<fs_material::phase::UniformEnthalpyStep<LumpedEnthalpyMarch>, ConductionError> {
        if input.initial.phase_curve_identity() != input.curve.identity()
            || !(input.duration_s.is_finite() && input.duration_s > 0.0)
            || !(input.volume_m3.is_finite() && input.volume_m3 > 0.0)
            || !(self.maximum_thermal_residual_j.is_finite()
                && self.maximum_thermal_residual_j >= 0.0)
        {
            return Err(lumped_error("coupled uniform body",
                "thermal proposal needs its initial chart, positive duration/volume and a finite nonnegative energy-residual budget".to_owned()));
        }
        let body = LumpedEnthalpyBody::try_new_with_transport(
            "coupled uniform body",
            input.mass_kg,
            input.surface_area_m2,
            self.convection_w_per_m2_k,
            input.volume_m3 / input.surface_area_m2,
            self.transport.clone(),
            input.curve,
        )?;
        let report = solve_lumped_enthalpy(
            cx,
            &body,
            BiotGate::corpus_default(),
            LumpedEnthalpyMarchConfig {
                initial_specific_enthalpy_j_kg: input.initial.specific_enthalpy_j_kg(),
                ambient_temperature_k: self.temperature_k,
                radiation_temperature_k: self.radiation_temperature_k,
                internal_power_w: input.internal_heat_j / input.duration_s,
                duration_s: input.duration_s,
                maximum_step_s: input.duration_s,
                maximum_steps: 1,
                enthalpy_tolerance_j_kg: self.enthalpy_tolerance_j_kg,
            },
        )?;
        let endpoint = *report.samples().last().expect("one admitted thermal step");
        if !endpoint.step_energy_residual_j.is_finite()
            || endpoint.step_energy_residual_j.abs() > self.maximum_thermal_residual_j
        {
            return Err(lumped_error(
                "coupled uniform body",
                "ambient thermal solve exceeds its energy-residual budget".to_owned(),
            ));
        }
        // Integrate actual boundary powers. Inferring this from delta enthalpy
        // minus internal heat would silently relabel solver error as heat input.
        let external_heat_j =
            input.duration_s * (endpoint.convection_into_body_w + endpoint.radiation_into_body_w);
        Ok(fs_material::phase::UniformEnthalpyStep {
            state: endpoint.phase_state,
            external_heat_j,
            energy_residual_tolerance_j: self.maximum_thermal_residual_j,
            report,
        })
    }
}

/// One lumped node: an isothermal body with a surface path to ambient.
#[derive(Debug, Clone, PartialEq)]
pub struct LumpedNode {
    name: String,
    capacitance_j_per_k: f64,
    conductance_w_per_k: f64,
    characteristic_length_m: f64,
    conductivity_w_per_m_k: f64,
    surface_area_m2: f64,
}

impl LumpedNode {
    /// Declare a node from the quantities that determine both its dynamics
    /// and its validity.
    ///
    /// `conductance_w_per_k` is the surface path to ambient, `h·A`. The
    /// characteristic length, conductivity and area are not redundant with
    /// it: they are what make the Biot number computable, and a node that
    /// could not state its own Biot could not be gated.
    ///
    /// # Errors
    /// [`ConductionError::ScenarioRow`] for a blank name or any non-positive
    /// or non-finite quantity.
    pub fn new(
        name: impl Into<String>,
        capacitance_j_per_k: f64,
        conductance_w_per_k: f64,
        characteristic_length_m: f64,
        conductivity_w_per_m_k: f64,
        surface_area_m2: f64,
    ) -> Result<Self, ConductionError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(lumped_error(
                "<unnamed>",
                "lumped node has a blank name".to_string(),
            ));
        }
        for (value, field) in [
            (capacitance_j_per_k, "capacitance"),
            (conductance_w_per_k, "surface conductance"),
            (characteristic_length_m, "characteristic length"),
            (conductivity_w_per_m_k, "conductivity"),
            (surface_area_m2, "surface area"),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(lumped_error(
                    &name,
                    format!("{field} {value} is not finite and positive"),
                ));
            }
        }
        Ok(Self {
            name,
            capacitance_j_per_k,
            conductance_w_per_k,
            characteristic_length_m,
            conductivity_w_per_m_k,
            surface_area_m2,
        })
    }

    /// Node name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Thermal capacitance, J/K.
    #[must_use]
    pub const fn capacitance_j_per_k(&self) -> f64 {
        self.capacitance_j_per_k
    }

    /// Surface conductance to ambient, W/K.
    #[must_use]
    pub const fn conductance_w_per_k(&self) -> f64 {
        self.conductance_w_per_k
    }

    /// Effective surface transfer coefficient `h = (hA) / A`, W/(m²·K).
    #[must_use]
    pub fn transfer_coefficient_w_per_m2_k(&self) -> f64 {
        self.conductance_w_per_k / self.surface_area_m2
    }

    /// The node's Biot number, `h Lc / k`.
    ///
    /// This is the quantity that decides whether lumping is admissible at
    /// all, so it is derived from declared inputs rather than accepted as one.
    #[must_use]
    pub fn biot(&self) -> f64 {
        self.transfer_coefficient_w_per_m2_k() * self.characteristic_length_m
            / self.conductivity_w_per_m_k
    }

    /// The node's time constant `C / (hA)`, s.
    #[must_use]
    pub fn time_constant_s(&self) -> f64 {
        self.capacitance_j_per_k / self.conductance_w_per_k
    }

    /// Half-life of temperature deviation from the constant-power equilibrium,
    /// `ln(2) C / (hA)`, in seconds. This is not a half-life of absolute kelvin.
    /// A value outside the binary64 range rounds to zero or positive infinity.
    #[must_use]
    pub fn temperature_deviation_half_life_s(&self) -> f64 {
        let tau = self.time_constant_s();
        if tau.is_finite() {
            core::f64::consts::LN_2 * tau
        } else {
            (core::f64::consts::LN_2 * self.capacitance_j_per_k) / self.conductance_w_per_k
        }
    }
}

/// The verdict of the lumped validity gate.
#[derive(Debug, Clone, PartialEq)]
pub enum ValidityVerdict {
    /// Every node is inside the declared Biot ceiling.
    Admitted {
        /// Largest Biot number in the network.
        worst_biot: f64,
    },
    /// At least one node is outside it. The rung REFUSES rather than
    /// returning a cheap wrong number.
    Refused {
        /// The offending node.
        node: String,
        /// Its Biot number.
        biot: f64,
        /// The ceiling it exceeded.
        ceiling: f64,
    },
}

impl ValidityVerdict {
    /// Whether the network may be solved on this rung.
    #[must_use]
    pub const fn admitted(&self) -> bool {
        matches!(self, Self::Admitted { .. })
    }
}

/// The Biot gate, with its ceiling declared rather than assumed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiotGate {
    ceiling: f64,
}

impl BiotGate {
    /// The gate at the corpus-declared ceiling.
    #[must_use]
    pub const fn corpus_default() -> Self {
        Self {
            ceiling: LUMPED_BIOT_CEILING,
        }
    }

    /// A gate at a caller-declared ceiling.
    ///
    /// Loosening this is a modelling decision the caller owns; the returned
    /// verdict always reports the ceiling actually applied, so a loosened
    /// gate cannot be mistaken for the corpus one.
    ///
    /// # Errors
    /// A non-positive or non-finite ceiling.
    pub fn at(ceiling: f64) -> Result<Self, ConductionError> {
        if !ceiling.is_finite() || ceiling <= 0.0 {
            return Err(lumped_error(
                "biot gate",
                format!("ceiling {ceiling} is not finite and positive"),
            ));
        }
        Ok(Self { ceiling })
    }

    /// The applied ceiling.
    #[must_use]
    pub const fn ceiling(self) -> f64 {
        self.ceiling
    }

    /// Adjudicate a network.
    #[must_use]
    pub fn adjudicate(self, network: &LumpedNetwork) -> ValidityVerdict {
        let mut worst = 0.0f64;
        for node in &network.nodes {
            let biot = node.biot();
            if biot > self.ceiling {
                return ValidityVerdict::Refused {
                    node: node.name.clone(),
                    biot,
                    ceiling: self.ceiling,
                };
            }
            worst = worst.max(biot);
        }
        ValidityVerdict::Admitted { worst_biot: worst }
    }
}

/// A reduced thermal network: isothermal nodes coupled to one ambient.
#[derive(Debug, Clone, PartialEq)]
pub struct LumpedNetwork {
    nodes: Vec<LumpedNode>,
    ambient_k: f64,
}

impl LumpedNetwork {
    /// Admit a network.
    ///
    /// # Errors
    /// [`ConductionError::ScenarioRow`] for an empty or oversized node set, a
    /// duplicated node name, or a non-finite ambient.
    pub fn new(nodes: Vec<LumpedNode>, ambient_k: f64) -> Result<Self, ConductionError> {
        if nodes.is_empty() {
            return Err(lumped_error(
                "lumped network",
                "declares no nodes".to_string(),
            ));
        }
        if nodes.len() > MAX_LUMPED_NODES {
            return Err(lumped_error(
                "lumped network",
                format!(
                    "declares {} nodes, above the admitted maximum {MAX_LUMPED_NODES}",
                    nodes.len()
                ),
            ));
        }
        if !ambient_k.is_finite() {
            return Err(lumped_error(
                "lumped network",
                format!("ambient temperature {ambient_k} K is not finite"),
            ));
        }
        let mut nodes = nodes;
        nodes.sort_by(|a, b| a.name.cmp(&b.name));
        for pair in nodes.windows(2) {
            if pair[0].name == pair[1].name {
                return Err(lumped_error(
                    &pair[0].name,
                    "lumped node name is duplicated".to_string(),
                ));
            }
        }
        Ok(Self { nodes, ambient_k })
    }

    /// Nodes in deterministic name order.
    #[must_use]
    pub fn nodes(&self) -> &[LumpedNode] {
        &self.nodes
    }

    /// Declared ambient temperature, K.
    #[must_use]
    pub const fn ambient_k(&self) -> f64 {
        self.ambient_k
    }

    /// Steady temperature of every node under a constant power vector, K.
    ///
    /// Nodes are uncoupled here (each has its own path to one ambient), so
    /// the steady state is `T_amb + P/(hA)` node by node.
    ///
    /// # Errors
    /// A power vector of the wrong length, or a non-finite entry.
    pub fn steady(&self, power_w: &[f64]) -> Result<Vec<f64>, ConductionError> {
        self.admit_power(power_w)?;
        Ok(self
            .nodes
            .iter()
            .zip(power_w.iter())
            .map(|(node, power)| self.ambient_k + power / node.conductance_w_per_k)
            .collect())
    }

    /// The closed-form response at time `t` from an initial temperature.
    ///
    /// Each node is a first-order system, so the reduced rung has an ANALYTIC
    /// solution — no time stepping and no step-size choice. That is exactly
    /// what makes it the cheap tier, and it also means the rung introduces no
    /// integration error of its own to confuse with model error.
    ///
    /// # Errors
    /// A mismatched power or initial vector, a non-finite entry, or a
    /// negative time.
    pub fn response_at(
        &self,
        power_w: &[f64],
        initial_k: &[f64],
        time_s: f64,
    ) -> Result<Vec<f64>, ConductionError> {
        self.admit_power(power_w)?;
        if initial_k.len() != self.nodes.len() {
            return Err(lumped_error(
                "lumped network",
                format!(
                    "initial vector has {} entries for {} nodes",
                    initial_k.len(),
                    self.nodes.len()
                ),
            ));
        }
        if !time_s.is_finite() || time_s < 0.0 {
            return Err(lumped_error(
                "lumped network",
                format!("time {time_s} s is not finite and non-negative"),
            ));
        }
        let steady = self.steady(power_w)?;
        let mut out = Vec::with_capacity(self.nodes.len());
        for ((node, start), settle) in self.nodes.iter().zip(initial_k.iter()).zip(steady.iter()) {
            let value = if time_s == 0.0 {
                *start
            } else {
                let tau = node.time_constant_s();
                let exposure = if tau.is_normal() {
                    time_s / tau
                } else {
                    // C/G may overflow or underflow although t*G/C is
                    // representable. Prefer a normal intermediate product;
                    // the other order retains tiny times with tiny C.
                    let product = time_s * node.conductance_w_per_k;
                    if product.is_normal() {
                        product / node.capacitance_j_per_k
                    } else {
                        (time_s / node.capacitance_j_per_k) * node.conductance_w_per_k
                    }
                };
                fs_math::decay::relax_toward(*start, *settle, exposure)
            };
            if !value.is_finite() {
                return Err(lumped_error(
                    &node.name,
                    format!("response at {time_s} s left the finite range"),
                ));
            }
            out.push(value);
        }
        Ok(out)
    }

    fn admit_power(&self, power_w: &[f64]) -> Result<(), ConductionError> {
        if power_w.len() != self.nodes.len() {
            return Err(lumped_error(
                "lumped network",
                format!(
                    "power vector has {} entries for {} nodes",
                    power_w.len(),
                    self.nodes.len()
                ),
            ));
        }
        for (node, power) in self.nodes.iter().zip(power_w.iter()) {
            if !power.is_finite() || *power < 0.0 {
                return Err(lumped_error(
                    &node.name,
                    format!("node power {power} W is not finite and non-negative"),
                ));
            }
        }
        Ok(())
    }
}

/// A solved reduced-rung response, with the verdict that admitted it.
#[derive(Debug, Clone, PartialEq)]
pub struct LumpedSolution {
    /// Nodal temperatures at the requested time, K.
    pub temperature_k: Vec<f64>,
    /// Steady temperatures the response is approaching, K.
    pub steady_k: Vec<f64>,
    /// The validity verdict under which this was produced.
    pub verdict: ValidityVerdict,
}

/// Solve the reduced rung, GATED.
///
/// The gate runs first and a refusal short-circuits: outside the declared
/// Biot regime this returns an error rather than a number, because the whole
/// value of a cheap rung is destroyed if it answers questions it cannot
/// answer.
///
/// # Errors
/// [`ConductionError::ScenarioRow`] when the gate refuses or any input is
/// inadmissible.
pub fn solve_gated(
    network: &LumpedNetwork,
    gate: BiotGate,
    power_w: &[f64],
    initial_k: &[f64],
    time_s: f64,
) -> Result<LumpedSolution, ConductionError> {
    let verdict = gate.adjudicate(network);
    match &verdict {
        ValidityVerdict::Refused {
            node,
            biot,
            ceiling,
        } => Err(lumped_error(
            node,
            format!(
                "Biot {biot} exceeds the admitted ceiling {ceiling}: the body is not isothermal, so the lumped rung cannot answer this and escalating to the full transient is the correct move rather than loosening the gate"
            ),
        )),
        ValidityVerdict::Admitted { .. } => Ok(LumpedSolution {
            temperature_k: network.response_at(power_w, initial_k, time_s)?,
            steady_k: network.steady(power_w)?,
            verdict,
        }),
    }
}

/// Build a single-node reduced model from a measured steady response.
///
/// Given the steady temperature rise a body reaches under a known power, the
/// surface conductance is `hA = P / dT`. That is an EXTRACTION, not a
/// derivation: it assumes the steady rise is dominated by the surface path
/// the reduced model represents, and it inherits every modelling assumption
/// of the run it was extracted from. Callers should record it as model-form
/// evidence, not as a measured property.
///
/// # Errors
/// [`ConductionError::ScenarioRow`] for a non-positive rise or power, or any
/// non-finite input.
#[allow(clippy::too_many_arguments)]
pub fn extract_node_from_steady_rise(
    name: impl Into<String>,
    power_w: f64,
    steady_rise_k: f64,
    capacitance_j_per_k: f64,
    characteristic_length_m: f64,
    conductivity_w_per_m_k: f64,
    surface_area_m2: f64,
) -> Result<LumpedNode, ConductionError> {
    let name = name.into();
    for (value, field) in [
        (power_w, "extraction power"),
        (steady_rise_k, "steady rise"),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(lumped_error(
                &name,
                format!("{field} {value} is not finite and positive"),
            ));
        }
    }
    let conductance = power_w / steady_rise_k;
    LumpedNode::new(
        name,
        capacitance_j_per_k,
        conductance,
        characteristic_length_m,
        conductivity_w_per_m_k,
        surface_area_m2,
    )
}

fn lumped_error(node: &str, what: String) -> ConductionError {
    ConductionError::ScenarioRow {
        region: node.to_string(),
        what,
        fix: "correct the declared lumped network, or escalate to the full transient rung"
            .to_string(),
    }
}
