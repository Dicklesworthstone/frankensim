//! Owner-extensible lowering registry: from canonical assembly descriptions to
//! sealed kernel [`System`] graphs, static [`ExecutionPlan`]s, and auditable
//! [`LoweringReceipt`]s (bead `frankensim-rc-1109-root-3gc12.11.2`).
//!
//! # Architecture
//!
//! Rather than a monolithic `if/else` dispatcher over device slots, each
//! physics owner registers constructors keyed by canonical structural tuples:
//!
//! - **Parts**: `(DraftPartKind, BTreeSet<PhysicsDomain>, FidelityRungKind)` ->
//!   [`PartConstructor`]
//! - **Interfaces**: `(InterfaceKindTag, card_family)` -> [`InterfaceConstructor`]
//! - **Joints**: [`JointLoweringKey`] -> [`JointConstructor`]
//! - **Gear meshes**: [`GearMeshLoweringKey`] -> [`GearMeshConstructor`]
//! - **Acoustic families**: [`AcousticFamilyKey`] -> [`AcousticFamilyConstructor`]
//!
//! Lowering resolves geometry fingerprints and `fs-matdb` material/interface
//! cards (collecting real [`PropertyUsageReceipt`]s), populates one
//! [`SystemBuilder`], finalizes shared port junctions, runs kernel admission
//! (`SystemBuilder::seal`), hands the sealed graph to the structural planner
//! (`System::execution_plan_for_dt` + `System::causalization_audit`), and
//! verifies receipt completeness (no parameter without an explicit source).

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fmt;
use std::sync::Arc;

use fs_blake3::{ContentHash, hash_domain};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, MatDbError, MaterialCard, PropertyKey, PropertySample,
    PropertyUsageReceipt, Provenance, QueryPoint, SelectionPolicy,
};
use fs_ports::PortKind;
use fs_ports::component::{Carrier, PortRole};
use fs_qty::semantic::QuantityKind::{AbsoluteTemperature as AbsTemp, ThermalConductivity};
use fs_qty::semantic::{SemanticType, ValueForm};
use fs_qty::{Dims, QtyAny, QuantitySpec};
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftGeometrySource, DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl,
    DraftPartKind, FidelityRung, GearMeshDecl, JointDecl, JointKind, PhysicsDomain, PrimitiveShape,
    SourceDecl, SourceTarget, SpiralSpringGenerator, StepPolicy, ThirdBodyDecl, TimeHistory,
};
use fs_scenario::assembly::{GeometrySource, MaterialRef, ParameterKey};
use fs_scenario::entity::{Entity, EntityCatalog, EntityId, EntityKind};

use crate::elements::{
    Conductance, Damper, ElementError, FlowSource, Force, HeatCapacity, Heater, Mass, Motion,
    Slider, SliderEnd, Slip, SourceAccount, Spring, Storage, Waveform,
};
use crate::{
    AdmissionError, BlockPrecision, CausalizationAudit, ExecutionPlan, HeatSink, NodeId, PortRef,
    RouteTemperature, System, SystemBuilder, heat_sink,
};

/// Budgeted fidelity-rung and precision selection over a [`LoweringRegistry`].
pub mod budget_select;
pub use budget_select::{
    BudgetedSelectionReport, FidelitySelectionBudget, RungCandidateReport, format_rung_label,
    registered_ladder_depth, rung_complexity_key, select_budgeted_rung_with_probe,
    series_discrepancy,
};

/// Owner constructors: thin adapters over the physics owners' public
/// Components, registered by [`owners::register_owner_defaults`].
#[cfg(feature = "slices")]
pub mod owners;

/// Controllers from the description, lowered onto held sampled laws.
mod control;

/// Tracked Component oracle table and registration-time validation gate.
pub mod oracle_table;

/// Card-bound diffuse-gray surface exchange on the shared thermal ports.
mod radiation;
mod thermal_contact;

pub use oracle_table::{
    COMPONENT_ORACLE_SCHEMA, ComponentOracleRow, ComponentOracleTable, OracleKind,
    TRACKED_COMPONENT_ORACLES_JSON, canonical_component_name, canonicalize_type_name,
};

/// Schema identifier for serialized [`LoweringReceipt`] payloads stored in
/// `fs-ledger`.
pub const LOWERING_RECEIPT_SCHEMA: &str = "frankensim.lowering_receipt.v1";

/// Dispatch family of a card-less [`DraftInterfaceKind::HeatRoute`].
pub const HEAT_ROUTE_FAMILY: &str = "heat-route";
/// Dispatch family of a card-less [`DraftInterfaceKind::ShearFilm`].
pub const SHEAR_FILM_FAMILY: &str = "shear-film";

/// Dispatch family of a cylindrical/Sommerfeld journal bearing declared on
/// [`DraftInterfaceKind::ShearFilm`] via `inner_radius` (or `inner-radius`).
pub const JOURNAL_BEARING_FAMILY: &str = "journal-bearing";

/// Whether a [`DraftInterfaceKind::ShearFilm`] carries cylindrical journal
/// bearing geometry (`inner_radius` / `inner-radius`) rather than a flat shear
/// area.
pub(crate) fn is_journal_bearing_shear_film(
    state: &[(fs_scenario::assembly::ParameterKey, QtyAny)],
) -> bool {
    state
        .iter()
        .any(|(k, _)| matches!(k.name.as_str(), "inner_radius" | "inner-radius"))
}
/// Dispatch family of a card-less [`DraftInterfaceKind::TemperatureSource`].
pub const TEMPERATURE_SOURCE_FAMILY: &str = "temperature-source";
/// Dispatch family of a card-less [`DraftInterfaceKind::PistonFace`].
pub const PISTON_FACE_FAMILY: &str = "piston-face";
/// Dispatch family of a card-less [`DraftInterfaceKind::HertzContact`].
pub const HERTZ_CONTACT_FAMILY: &str = "hertz-contact";
/// Dispatch family of a [`DraftInterfaceKind::Rope`], whose one card is its own material.
pub const ROPE_FAMILY: &str = "rope";
/// Dispatch family of a card-less [`DraftInterfaceKind::Latch`].
pub const LATCH_FAMILY: &str = "latch";
/// Dispatch family of a card-less [`DraftInterfaceKind::NormalLoad`].
pub const NORMAL_LOAD_FAMILY: &str = "normal-load";
/// Dispatch family of equal-area, full-view diffuse-gray thermal exchange.
pub const THERMAL_RADIATION_FAMILY: &str = "thermal-radiation";

/// BLAKE3 domain for parametric geometry fingerprints minted during lowering.
pub const LOWERING_GEOMETRY_HASH_DOMAIN: &str = "org.frankensim.fs-system.lowering.geometry.v1";

/// BLAKE3 domain for canonical [`LoweringReceipt`] content hashes.
pub const LOWERING_RECEIPT_HASH_DOMAIN: &str = "org.frankensim.fs-system.lowering.receipt.v1";

/// BLAKE3 domain for [`PowerPortSchemaCard`] content identities.
pub const POWER_PORT_SCHEMA_HASH_DOMAIN: &str =
    "org.frankensim.fs-system.lowering.power-port-schema.v1";

const MASS_DIMS: Dims = Dims([0, 1, 0, 0, 0, 0]);
const INERTIA_DIMS: Dims = Dims([2, 1, 0, 0, 0, 0]);
pub(crate) const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const VOLUME_DIMS: Dims = Dims([3, 0, 0, 0, 0, 0]);
const STIFFNESS_DIMS: Dims = Dims([0, 1, -2, 0, 0, 0]);
const TORSIONAL_STIFFNESS_DIMS: Dims = Dims([2, 1, -2, 0, 0, 0]);
const DAMPING_DIMS: Dims = Dims([0, 1, -1, 0, 0, 0]);
const TORSIONAL_DAMPING_DIMS: Dims = Dims([2, 1, -1, 0, 0, 0]);
pub(crate) const HEAT_CAPACITY_DIMS: Dims = Dims([2, 1, -2, -1, 0, 0]);
const CONDUCTANCE_DIMS: Dims = Dims([2, 1, -3, -1, 0, 0]);
const THERMAL_CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);
const AREA_DIMS: Dims = Dims([2, 0, 0, 0, 0, 0]);
const CONTACT_RESISTANCE_DIMS: Dims = Dims([0, -1, 3, 1, 0, 0]);
const TEMPERATURE_DIMS: Dims = Dims([0, 0, 0, 1, 0, 0]);
const POWER_DIMS: Dims = Dims([2, 1, -3, 0, 0, 0]);
const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const FREQUENCY_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
pub(crate) const FORCE_DIMS: Dims = Dims([1, 1, -2, 0, 0, 0]);
pub(crate) const VELOCITY_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);
pub(crate) const PRESSURE_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);

// ============================================================================
// Registry Keys
// ============================================================================

/// Discriminant of a [`FidelityRung`] used as the third element of a
/// [`PartLoweringKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FidelityRungKind {
    /// Lumped-parameter ODE/DAE model.
    Lumped,
    /// Truncated modal basis.
    Modal,
    /// Reduced-order state-space basis.
    ReducedOrder,
    /// 1D finite-volume / finite-cell discretisation.
    OneDField,
    /// Finite-element discretisation.
    FiniteElement,
    /// Lattice-Boltzmann discretisation.
    LatticeBoltzmann,
    /// Boundary-element discretisation.
    BoundaryElement,
}

impl FidelityRungKind {
    /// Stable canonical label for diagnostics and receipts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lumped => "lumped",
            Self::Modal => "modal",
            Self::ReducedOrder => "reduced_order",
            Self::OneDField => "one_d_field",
            Self::FiniteElement => "finite_element",
            Self::LatticeBoltzmann => "lattice_boltzmann",
            Self::BoundaryElement => "boundary_element",
        }
    }

    /// Relative fidelity rank from cheapest (`0`) to highest-resolution (`6`).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Lumped => 0,
            Self::Modal => 1,
            Self::ReducedOrder => 2,
            Self::OneDField => 3,
            Self::FiniteElement => 4,
            Self::LatticeBoltzmann => 5,
            Self::BoundaryElement => 6,
        }
    }
}

impl From<&FidelityRung> for FidelityRungKind {
    fn from(rung: &FidelityRung) -> Self {
        match rung {
            FidelityRung::Lumped => Self::Lumped,
            FidelityRung::Modal { .. } => Self::Modal,
            FidelityRung::ReducedOrder { .. } => Self::ReducedOrder,
            FidelityRung::OneDField { .. } => Self::OneDField,
            FidelityRung::FiniteElement { .. } => Self::FiniteElement,
            FidelityRung::LatticeBoltzmann { .. } => Self::LatticeBoltzmann,
            FidelityRung::BoundaryElement { .. } => Self::BoundaryElement,
        }
    }
}

impl fmt::Display for FidelityRungKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strategy used to pick one rung from a part's ordered `FidelityPolicy::rungs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FidelitySelectionPolicy {
    /// Pick the first rung in the draft's ordered preference ladder that has a
    /// registered constructor.
    #[default]
    FirstRegistered,
    /// Pick the highest-complexity registered rung in the ladder.
    HighestRegistered,
    /// Pick the lowest-complexity (cheapest) registered rung in the ladder.
    LowestRegistered,
    /// Pick the `idx`-th registered rung in the draft's declared ladder order,
    /// clamping to the last registered rung when a part declares fewer rungs
    /// than `idx + 1`.
    LadderIndex(usize),
}

impl FidelitySelectionPolicy {
    /// Stable canonical tag for receipts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FirstRegistered => "first_registered",
            Self::HighestRegistered => "highest_registered",
            Self::LowestRegistered => "lowest_registered",
            Self::LadderIndex(_) => "ladder_index",
        }
    }
}

/// Canonical dispatch key for part constructors:
/// `(part kind, physics set, fidelity rung kind)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartLoweringKey {
    /// Physical part class.
    pub kind: DraftPartKind,
    /// Active physics domain set.
    pub physics: BTreeSet<PhysicsDomain>,
    /// Fidelity rung class.
    pub rung: FidelityRungKind,
}

impl PartLoweringKey {
    /// Construct a part lowering key from a kind, iterator of physics domains,
    /// and fidelity rung class.
    #[must_use]
    pub fn new(
        kind: DraftPartKind,
        physics: impl IntoIterator<Item = PhysicsDomain>,
        rung: FidelityRungKind,
    ) -> Self {
        Self {
            kind,
            physics: physics.into_iter().collect(),
            rung,
        }
    }
}

impl fmt::Display for PartLoweringKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {{", self.kind.as_str())?;
        for (i, domain) in self.physics.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            f.write_str(domain.as_str())?;
        }
        write!(f, "}}, {})", self.rung)
    }
}

/// Discriminant of a [`DraftInterfaceKind`] used in [`InterfaceLoweringKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InterfaceKindTag {
    /// Typed power-conjugate port schema.
    PowerPort,
    /// Mechanical / tribological contact interface.
    MechanicalContact,
    /// Bonded / adhesive interface.
    Glue,
    /// Thermal interface conductance / contact resistance.
    ThermalContact,
    /// Electrical contact interface.
    ElectricalContact,
    /// Card-less heat route.
    HeatRoute,
    /// Card-less temperature source.
    TemperatureSource,
    /// Card-less mechanical-to-fluid piston face.
    PistonFace,
    /// Card-less normal Hertzian contact.
    HertzContact,
    /// A rope: a one-sided linear spring from its own card.
    Rope,
    /// Card-less latch: a slide held until a source cuts it.
    Latch,
    /// Card-less normal-load signal link.
    NormalLoad,
}

impl InterfaceKindTag {
    /// Stable canonical label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PowerPort => "power_port",
            Self::MechanicalContact => "mechanical_contact",
            Self::Glue => "glue",
            Self::ThermalContact => "thermal_contact",
            Self::ElectricalContact => "electrical_contact",
            Self::HeatRoute => "heat_route",
            Self::TemperatureSource => "temperature_source",
            Self::PistonFace => "piston_face",
            Self::HertzContact => "hertz_contact",
            Self::Rope => "rope",
            Self::Latch => "latch",
            Self::NormalLoad => "normal_load",
        }
    }
}

impl From<&DraftInterfaceKind> for InterfaceKindTag {
    fn from(kind: &DraftInterfaceKind) -> Self {
        match kind {
            DraftInterfaceKind::PowerPort { .. } => Self::PowerPort,
            DraftInterfaceKind::MechanicalContact { .. } | DraftInterfaceKind::ShearFilm { .. } => {
                Self::MechanicalContact
            }
            DraftInterfaceKind::Glue { .. } => Self::Glue,
            DraftInterfaceKind::ThermalContact { .. } => Self::ThermalContact,
            DraftInterfaceKind::ElectricalContact { .. } => Self::ElectricalContact,
            DraftInterfaceKind::HeatRoute { .. } => Self::HeatRoute,
            DraftInterfaceKind::TemperatureSource => Self::TemperatureSource,
            DraftInterfaceKind::PistonFace { .. } => Self::PistonFace,
            DraftInterfaceKind::HertzContact { .. } => Self::HertzContact,
            DraftInterfaceKind::Rope { .. } => Self::Rope,
            DraftInterfaceKind::Latch => Self::Latch,
            DraftInterfaceKind::NormalLoad => Self::NormalLoad,
        }
    }
}

impl fmt::Display for InterfaceKindTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical dispatch key for interface constructors:
/// `(interface kind, card family)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InterfaceLoweringKey {
    /// Interface class tag.
    pub kind: InterfaceKindTag,
    /// Card family name declared by the resolved card entry.
    pub card_family: String,
}

impl InterfaceLoweringKey {
    /// Construct an interface lowering key.
    #[must_use]
    pub fn new(kind: InterfaceKindTag, card_family: impl Into<String>) -> Self {
        Self {
            kind,
            card_family: card_family.into(),
        }
    }
}

impl fmt::Display for InterfaceLoweringKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, family=\"{}\")", self.kind, self.card_family)
    }
}

/// Canonical dispatch key for kinematic joint constructors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JointLoweringKey(pub JointKind);

impl JointLoweringKey {
    /// Stable canonical label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self.0 {
            JointKind::Fixed => "fixed",
            JointKind::Revolute => "revolute",
            JointKind::Prismatic => "prismatic",
            JointKind::Helical => "helical",
        }
    }

    const fn discriminant(self) -> u8 {
        match self.0 {
            JointKind::Fixed => 0,
            JointKind::Revolute => 1,
            JointKind::Prismatic => 2,
            JointKind::Helical => 3,
        }
    }
}

impl PartialOrd for JointLoweringKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for JointLoweringKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.discriminant().cmp(&other.discriminant())
    }
}

impl fmt::Display for JointLoweringKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "joint({})", self.as_str())
    }
}

/// Canonical dispatch key for gear-mesh constructors, keyed by mesh card family.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GearMeshLoweringKey {
    /// Card family name of the resolved gear-mesh card.
    pub card_family: String,
}

impl GearMeshLoweringKey {
    /// Construct a gear-mesh lowering key.
    #[must_use]
    pub fn new(card_family: impl Into<String>) -> Self {
        Self {
            card_family: card_family.into(),
        }
    }
}

impl fmt::Display for GearMeshLoweringKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gear_mesh(family=\"{}\")", self.card_family)
    }
}

/// Canonical dispatch key for acoustic assembly family entries (re-expressing
/// `AcousticAssembly` realization family by family).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AcousticFamilyKey(pub String);

impl AcousticFamilyKey {
    /// Construct an acoustic family key (e.g. `"string"`, `"plate"`, `"duct"`,
    /// `"cavity"`, `"reed"`, `"bow"`, `"obstacle"`).
    #[must_use]
    pub fn new(family: impl Into<String>) -> Self {
        Self(family.into())
    }

    /// Borrow the family label.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for AcousticFamilyKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "acoustic_family(\"{}\")", self.0)
    }
}

// ============================================================================
// Card Store & Provenance
// ============================================================================

/// Schema card for a [`DraftInterfaceKind::PowerPort`] interface, binding a
/// canonical family tag, power domain, and provenance to a content address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PowerPortSchemaCard {
    /// Card family used to dispatch into [`LoweringRegistry`].
    pub family: String,
    /// Human-readable schema name (e.g. `"mechanical-1d-bond"`).
    pub schema_name: String,
    /// Power domain carried across the bond.
    pub domain: PortKind,
    /// Description of sign convention and pairing.
    pub description: String,
    /// Provenance record (source + license required).
    pub provenance: Provenance,
}

impl PowerPortSchemaCard {
    /// Validate required non-empty fields and provenance.
    ///
    /// # Errors
    /// Returns [`LoweringError::Invalid`] when required metadata is blank.
    pub fn validate(&self) -> Result<(), LoweringError> {
        if self.family.trim().is_empty() {
            return Err(LoweringError::Invalid {
                item: "power_port_schema".to_owned(),
                detail: "card family must be non-empty".to_owned(),
            });
        }
        if self.schema_name.trim().is_empty() {
            return Err(LoweringError::Invalid {
                item: format!("power_port_schema:{}", self.family),
                detail: "schema_name must be non-empty".to_owned(),
            });
        }
        if self.provenance.source.trim().is_empty() || self.provenance.license.trim().is_empty() {
            return Err(LoweringError::Invalid {
                item: format!("power_port_schema:{}", self.schema_name),
                detail: "provenance source and license must be non-empty".to_owned(),
            });
        }
        Ok(())
    }

    /// Deterministic BLAKE3 content identity of this power-port schema card.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        let mut payload = Vec::new();
        push_len_prefixed(&mut payload, self.family.as_bytes());
        push_len_prefixed(&mut payload, self.schema_name.as_bytes());
        push_len_prefixed(&mut payload, format!("{:?}", self.domain).as_bytes());
        push_len_prefixed(&mut payload, self.description.as_bytes());
        push_len_prefixed(&mut payload, self.provenance.source.as_bytes());
        push_len_prefixed(&mut payload, self.provenance.license.as_bytes());
        if let Some(artifact) = self.provenance.artifact {
            push_len_prefixed(&mut payload, &artifact.0);
        }
        hash_domain(POWER_PORT_SCHEMA_HASH_DOMAIN, &payload)
    }
}

/// Content-addressed interface card binding an [`InterfaceSystemCard`] to its
/// lowering family tag (e.g. `"thermal-conductance"`, `"viscous-damper"`,
/// `"involute-gear-mesh"`).
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceCardEntry {
    /// Interface law family name used by [`InterfaceLoweringKey`].
    pub family: String,
    /// Immutable `fs-matdb` interface system card holding claims and models.
    pub card: InterfaceSystemCard,
}

impl InterfaceCardEntry {
    /// Canonical content hash of the underlying [`InterfaceSystemCard`].
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        self.card.content_hash()
    }
}

/// Immutable-by-hash card catalog consulted during lowering to resolve
/// [`MaterialCard`], [`InterfaceCardEntry`], and [`PowerPortSchemaCard`]
/// references into typed parameters and [`PropertyUsageReceipt`]s.
#[derive(Debug, Clone, Default)]
pub struct CardStore {
    materials: BTreeMap<ContentHash, MaterialCard>,
    interfaces: BTreeMap<ContentHash, InterfaceCardEntry>,
    power_port_schemas: BTreeMap<ContentHash, PowerPortSchemaCard>,
}

impl CardStore {
    /// Create an empty card store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a validated [`MaterialCard`] indexed by its canonical
    /// `content_hash()`, returning that hash.
    pub fn insert_material(&mut self, card: MaterialCard) -> ContentHash {
        let hash = card.content_hash();
        self.materials.insert(hash, card);
        hash
    }

    /// Insert an [`InterfaceSystemCard`] tagged with its dispatch `family`,
    /// indexed by `card.content_hash()`.
    ///
    /// # Errors
    /// Refuses a blank family name.
    pub fn insert_interface(
        &mut self,
        family: impl Into<String>,
        card: InterfaceSystemCard,
    ) -> Result<ContentHash, LoweringError> {
        let family = family.into();
        if family.trim().is_empty() {
            return Err(LoweringError::Invalid {
                item: "card_store.interface".to_owned(),
                detail: "interface card family must be non-empty".to_owned(),
            });
        }
        let hash = card.content_hash();
        self.interfaces
            .insert(hash, InterfaceCardEntry { family, card });
        Ok(hash)
    }

    /// Insert a [`PowerPortSchemaCard`] indexed by its content hash.
    ///
    /// # Errors
    /// Propagates [`PowerPortSchemaCard::validate`].
    pub fn insert_power_port_schema(
        &mut self,
        card: PowerPortSchemaCard,
    ) -> Result<ContentHash, LoweringError> {
        card.validate()?;
        let hash = card.content_hash();
        self.power_port_schemas.insert(hash, card);
        Ok(hash)
    }

    /// Look up a [`MaterialCard`] by content hash.
    #[must_use]
    pub fn material(&self, hash: &ContentHash) -> Option<&MaterialCard> {
        self.materials.get(hash)
    }

    /// Look up an [`InterfaceCardEntry`] by content hash.
    #[must_use]
    pub fn interface(&self, hash: &ContentHash) -> Option<&InterfaceCardEntry> {
        self.interfaces.get(hash)
    }

    /// Look up a [`PowerPortSchemaCard`] by content hash.
    #[must_use]
    pub fn power_port_schema(&self, hash: &ContentHash) -> Option<&PowerPortSchemaCard> {
        self.power_port_schemas.get(hash)
    }
}

/// Auditable origin of a single numeric parameter consumed while lowering a
/// component, interface, joint, source, or acoustic member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParameterSource {
    /// Value evaluated from an `fs-matdb` claim with a persisted
    /// [`PropertyUsageReceipt`].
    MatDbClaim {
        /// Content hash of the material or interface card queried.
        card_hash: ContentHash,
        /// Property name queried.
        property: String,
        /// Canonical content hash of the matching [`PropertyUsageReceipt`].
        receipt_hash: ContentHash,
        /// Selected claim content hash.
        selected_claim: ContentHash,
        /// Whether the selected claim is backed by observations.
        observation_backed: bool,
    },
    /// Value read from a validated `ConstitutiveModelCard` parameter block.
    ConstitutiveModelParam {
        /// Content hash of the owning material or interface card.
        card_hash: ContentHash,
        /// Content hash of the constitutive model card.
        model_hash: ContentHash,
        /// Law identifier.
        law: String,
        /// Law version.
        law_version: u32,
        /// Parameter name in the model's parameter block.
        parameter: String,
    },
    /// Value derived deterministically from resolved geometry (and optionally
    /// from already-receipted material properties named in `formula`).
    GeometryDerived {
        /// Deterministic geometry fingerprint of the owning part.
        geometry_fingerprint: ContentHash,
        /// Generator identifier or `"imported"`.
        generator: String,
        /// Explicit algebraic derivation (e.g. `"mass = density * box_volume"`).
        formula: String,
    },
    /// Value taken directly from an explicitly declared field in the admitted
    /// assembly or environment (e.g. `"joint:slide.stiffness"` or
    /// `"environment.ambient_temperature"`).
    DeclaredAssemblyField {
        /// Item scope (e.g. `"joint:slide"`).
        item: String,
        /// Field name on that item.
        field: String,
    },
}

/// One parameter recorded in a [`LoweringReceipt`], pairing value and SI
/// dimensions with its mandatory [`ParameterSource`].
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterProvenance {
    /// Parameter name used by the constructed component/connection.
    pub parameter: String,
    /// Numeric value in SI base units (must be finite).
    pub value: f64,
    /// Physical dimensions of `value`.
    pub dims: Dims,
    /// Non-optional provenance source.
    pub source: ParameterSource,
}

/// Per-part record inside a [`LoweringReceipt`].
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentLoweringReceipt {
    /// Part name in the assembly draft.
    pub part_name: String,
    /// Persistent catalog entity identity.
    pub entity: EntityId,
    /// Physical part kind.
    pub part_kind: DraftPartKind,
    /// Active physics domain set.
    pub physics: BTreeSet<PhysicsDomain>,
    /// Resolved geometry fingerprint.
    pub geometry_fingerprint: ContentHash,
    /// Fidelity rung actually chosen by the registry.
    pub chosen_fidelity: FidelityRung,
    /// Human- and machine-readable rationale for why `chosen_fidelity` was selected.
    pub fidelity_rationale: String,
    /// Names of kernel nodes created for this part.
    pub created_nodes: Vec<String>,
    /// All `fs-matdb` [`PropertyUsageReceipt`]s consumed when lowering this part.
    pub property_receipts: Vec<PropertyUsageReceipt>,
    /// Every numeric parameter used to construct this part, each with a source.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Per-interface record inside a [`LoweringReceipt`].
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceLoweringReceipt {
    /// Interface name in the assembly draft.
    pub interface_name: String,
    /// Catalog interface entity identity.
    pub entity: EntityId,
    /// Interface class tag.
    pub kind: InterfaceKindTag,
    /// Resolved law/schema card hash (`None` for a card-less heat route).
    pub card_hash: Option<ContentHash>,
    /// Card family dispatched to the constructor.
    pub card_family: String,
    /// Optional third-body material card hash.
    pub third_body_card: Option<ContentHash>,
    /// Names of kernel nodes created for this interface.
    pub created_nodes: Vec<String>,
    /// All `fs-matdb` [`PropertyUsageReceipt`]s consumed.
    pub property_receipts: Vec<PropertyUsageReceipt>,
    /// Every numeric parameter used, each with a source.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Per-joint record inside a [`LoweringReceipt`].
#[derive(Debug, Clone, PartialEq)]
pub struct JointLoweringReceipt {
    /// Joint name in the assembly draft.
    pub joint_name: String,
    /// Kinematic joint class.
    pub kind: JointKind,
    /// Parent entity (`root` for ground).
    pub parent: EntityId,
    /// Child entity.
    pub child: EntityId,
    /// Names of kernel nodes created for this joint.
    pub created_nodes: Vec<String>,
    /// Every numeric parameter used, each with a source.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Per-gear-mesh record inside a [`LoweringReceipt`].
#[derive(Debug, Clone, PartialEq)]
pub struct GearMeshLoweringReceipt {
    /// Gear-mesh name in the assembly draft.
    pub mesh_name: String,
    /// Driving gear entity.
    pub driver: EntityId,
    /// Driven gear entity.
    pub driven: EntityId,
    /// Mesh card content hash.
    pub mesh_card: ContentHash,
    /// Mesh card family dispatched.
    pub card_family: String,
    /// Kinematic transmission ratio applied.
    pub ratio: f64,
    /// Names of kernel nodes created.
    pub created_nodes: Vec<String>,
    /// All `fs-matdb` [`PropertyUsageReceipt`]s consumed.
    pub property_receipts: Vec<PropertyUsageReceipt>,
    /// Every numeric parameter used, each with a source.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Per-source record inside a [`LoweringReceipt`].
#[derive(Debug, Clone, PartialEq)]
pub struct SourceLoweringReceipt {
    /// Source name in the assembly draft.
    pub source_name: String,
    /// Target port or parameter description.
    pub target_description: String,
    /// Names of kernel nodes created (empty for direct boundary bindings).
    pub created_nodes: Vec<String>,
    /// Every numeric parameter used, each with a source.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Per-acoustic-member record inside a [`LoweringReceipt`].
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticMemberLoweringReceipt {
    /// Acoustic member name.
    pub member_name: String,
    /// Dispatched acoustic family key.
    pub family: String,
    /// Names of kernel nodes created.
    pub created_nodes: Vec<String>,
    /// All `fs-matdb` [`PropertyUsageReceipt`]s consumed.
    pub property_receipts: Vec<PropertyUsageReceipt>,
    /// Every numeric parameter used, each with a source.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Complete provenance receipt emitted for one lowered assembly, suitable for
/// canonical JSON serialization and persistence in `fs-ledger`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoweringReceipt {
    /// Stable schema identifier ([`LOWERING_RECEIPT_SCHEMA`]).
    pub schema: &'static str,
    /// Assembly name.
    pub assembly_name: String,
    /// Deterministic content hash of the input assembly description.
    pub assembly_hash: ContentHash,
    /// Canonical scenario IR hash bound to the assembly.
    pub scenario_ir_hash: ContentHash,
    /// Static execution plan content hash produced after sealing.
    pub plan_hash: ContentHash,
    /// Deterministic BLAKE3 digest of this receipt's canonical JSON payload.
    pub receipt_hash: ContentHash,
    /// Component lowering records in declaration order.
    pub components: Vec<ComponentLoweringReceipt>,
    /// Interface lowering records in declaration order.
    pub interfaces: Vec<InterfaceLoweringReceipt>,
    /// Joint lowering records in declaration order.
    pub joints: Vec<JointLoweringReceipt>,
    /// Gear-mesh lowering records in declaration order.
    pub gear_meshes: Vec<GearMeshLoweringReceipt>,
    /// External source lowering records in declaration order.
    pub sources: Vec<SourceLoweringReceipt>,
    /// Acoustic family member records in declaration order.
    pub acoustic_members: Vec<AcousticMemberLoweringReceipt>,
}

impl LoweringReceipt {
    /// Total count of `fs-matdb` [`PropertyUsageReceipt`]s across all lowered
    /// parts, interfaces, gear meshes, and acoustic members.
    #[must_use]
    pub fn total_property_receipts(&self) -> usize {
        self.components
            .iter()
            .map(|c| c.property_receipts.len())
            .sum::<usize>()
            + self
                .interfaces
                .iter()
                .map(|i| i.property_receipts.len())
                .sum::<usize>()
            + self
                .gear_meshes
                .iter()
                .map(|g| g.property_receipts.len())
                .sum::<usize>()
            + self
                .acoustic_members
                .iter()
                .map(|a| a.property_receipts.len())
                .sum::<usize>()
    }

    /// Audit receipt completeness: every parameter must have a valid non-empty
    /// source and every `MatDbClaim` must match a [`PropertyUsageReceipt`]
    /// stored on the same item.
    ///
    /// # Errors
    /// [`LoweringError::MissingParameterSource`] on any missing, non-finite, or
    /// unlinked parameter provenance entry.
    pub fn verify_completeness(&self) -> Result<(), LoweringError> {
        for c in &self.components {
            let scope = format!("part:{}", c.part_name);
            if c.geometry_fingerprint.0 == [0_u8; 32] {
                return Err(LoweringError::MissingParameterSource {
                    item: scope,
                    parameter: "geometry_fingerprint".to_owned(),
                    detail: "geometry fingerprint must be nonzero".to_owned(),
                });
            }
            if c.fidelity_rationale.trim().is_empty() {
                return Err(LoweringError::MissingParameterSource {
                    item: scope,
                    parameter: "fidelity_rationale".to_owned(),
                    detail: "fidelity selection rationale must be non-empty".to_owned(),
                });
            }
            verify_param_list(&scope, &c.parameter_sources, &c.property_receipts)?;
        }
        for i in &self.interfaces {
            let scope = format!("interface:{}", i.interface_name);
            verify_param_list(&scope, &i.parameter_sources, &i.property_receipts)?;
        }
        for j in &self.joints {
            let scope = format!("joint:{}", j.joint_name);
            verify_param_list(&scope, &j.parameter_sources, &[])?;
        }
        for g in &self.gear_meshes {
            let scope = format!("gear_mesh:{}", g.mesh_name);
            verify_param_list(&scope, &g.parameter_sources, &g.property_receipts)?;
        }
        for s in &self.sources {
            let scope = format!("source:{}", s.source_name);
            verify_param_list(&scope, &s.parameter_sources, &[])?;
        }
        for a in &self.acoustic_members {
            let scope = format!("acoustic:{}", a.member_name);
            verify_param_list(&scope, &a.parameter_sources, &a.property_receipts)?;
        }
        Ok(())
    }

    /// Render the canonical deterministic JSON document suitable for
    /// `fs_ledger::Ledger::record_lowering_receipt`.
    #[must_use]
    pub fn canonical_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("{\"schema\":");
        push_json_str(&mut out, self.schema);
        out.push_str(",\"receipt_hash\":");
        push_json_str(&mut out, &self.receipt_hash.to_hex());
        out.push_str(",\"body\":");
        out.push_str(&self.canonical_body_json());
        out.push('}');
        out
    }

    fn canonical_body_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("{\"assembly_name\":");
        push_json_str(&mut out, &self.assembly_name);
        out.push_str(",\"assembly_hash\":");
        push_json_str(&mut out, &self.assembly_hash.to_hex());
        out.push_str(",\"scenario_ir_hash\":");
        push_json_str(&mut out, &self.scenario_ir_hash.to_hex());
        out.push_str(",\"plan_hash\":");
        push_json_str(&mut out, &self.plan_hash.to_hex());

        out.push_str(",\"components\":");
        push_json_components(&mut out, &self.components);
        out.push_str(",\"interfaces\":");
        push_json_interfaces(&mut out, &self.interfaces);
        out.push_str(",\"joints\":");
        push_json_joints(&mut out, &self.joints);
        out.push_str(",\"gear_meshes\":");
        push_json_gear_meshes(&mut out, &self.gear_meshes);
        out.push_str(",\"sources\":");
        push_json_sources(&mut out, &self.sources);
        out.push_str(",\"acoustic_members\":");
        push_json_acoustic_members(&mut out, &self.acoustic_members);
        out.push('}');
        out
    }

    fn finalize_hash(&mut self) {
        let body = self.canonical_body_json();
        self.receipt_hash = hash_domain(LOWERING_RECEIPT_HASH_DOMAIN, body.as_bytes());
    }
}

fn push_json_components(out: &mut String, components: &[ComponentLoweringReceipt]) {
    out.push('[');
    for (idx, c) in components.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"part_name\":");
        push_json_str(out, &c.part_name);
        out.push_str(",\"entity\":");
        push_json_str(out, &c.entity.token());
        out.push_str(",\"part_kind\":");
        push_json_str(out, c.part_kind.as_str());
        out.push_str(",\"physics\":[");
        for (p_idx, p) in c.physics.iter().enumerate() {
            if p_idx > 0 {
                out.push(',');
            }
            push_json_str(out, p.as_str());
        }
        out.push_str("],\"geometry_fingerprint\":");
        push_json_str(out, &c.geometry_fingerprint.to_hex());
        out.push_str(",\"chosen_fidelity\":");
        push_json_fidelity(out, &c.chosen_fidelity);
        out.push_str(",\"fidelity_rationale\":");
        push_json_str(out, &c.fidelity_rationale);
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &c.created_nodes);
        out.push_str(",\"property_receipts\":");
        push_json_property_receipts(out, &c.property_receipts);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &c.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_interfaces(out: &mut String, interfaces: &[InterfaceLoweringReceipt]) {
    out.push('[');
    for (idx, iface) in interfaces.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"interface_name\":");
        push_json_str(out, &iface.interface_name);
        out.push_str(",\"entity\":");
        push_json_str(out, &iface.entity.token());
        out.push_str(",\"kind\":");
        push_json_str(out, iface.kind.as_str());
        out.push_str(",\"card_hash\":");
        match iface.card_hash {
            Some(h) => push_json_str(out, &h.to_hex()),
            None => out.push_str("null"),
        }
        out.push_str(",\"card_family\":");
        push_json_str(out, &iface.card_family);
        out.push_str(",\"third_body_card\":");
        match iface.third_body_card {
            Some(h) => push_json_str(out, &h.to_hex()),
            None => out.push_str("null"),
        }
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &iface.created_nodes);
        out.push_str(",\"property_receipts\":");
        push_json_property_receipts(out, &iface.property_receipts);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &iface.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_joints(out: &mut String, joints: &[JointLoweringReceipt]) {
    out.push('[');
    for (idx, j) in joints.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"joint_name\":");
        push_json_str(out, &j.joint_name);
        out.push_str(",\"kind\":");
        push_json_str(out, JointLoweringKey(j.kind).as_str());
        out.push_str(",\"parent\":");
        push_json_str(out, &j.parent.token());
        out.push_str(",\"child\":");
        push_json_str(out, &j.child.token());
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &j.created_nodes);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &j.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_gear_meshes(out: &mut String, gear_meshes: &[GearMeshLoweringReceipt]) {
    out.push('[');
    for (idx, g) in gear_meshes.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"mesh_name\":");
        push_json_str(out, &g.mesh_name);
        out.push_str(",\"driver\":");
        push_json_str(out, &g.driver.token());
        out.push_str(",\"driven\":");
        push_json_str(out, &g.driven.token());
        out.push_str(",\"mesh_card\":");
        push_json_str(out, &g.mesh_card.to_hex());
        out.push_str(",\"card_family\":");
        push_json_str(out, &g.card_family);
        out.push_str(",\"ratio\":");
        push_json_f64(out, g.ratio);
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &g.created_nodes);
        out.push_str(",\"property_receipts\":");
        push_json_property_receipts(out, &g.property_receipts);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &g.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_sources(out: &mut String, sources: &[SourceLoweringReceipt]) {
    out.push('[');
    for (idx, s) in sources.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"source_name\":");
        push_json_str(out, &s.source_name);
        out.push_str(",\"target\":");
        push_json_str(out, &s.target_description);
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &s.created_nodes);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &s.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn push_json_acoustic_members(out: &mut String, members: &[AcousticMemberLoweringReceipt]) {
    out.push('[');
    for (idx, a) in members.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"member_name\":");
        push_json_str(out, &a.member_name);
        out.push_str(",\"family\":");
        push_json_str(out, &a.family);
        out.push_str(",\"created_nodes\":");
        push_json_str_slice(out, &a.created_nodes);
        out.push_str(",\"property_receipts\":");
        push_json_property_receipts(out, &a.property_receipts);
        out.push_str(",\"parameter_sources\":");
        push_json_param_sources(out, &a.parameter_sources);
        out.push('}');
    }
    out.push(']');
}

fn verify_param_list(
    scope: &str,
    params: &[ParameterProvenance],
    receipts: &[PropertyUsageReceipt],
) -> Result<(), LoweringError> {
    if params.is_empty() {
        return Err(LoweringError::MissingParameterSource {
            item: scope.to_owned(),
            parameter: "<all>".to_owned(),
            detail: "lowered item recorded zero parameter provenance entries".to_owned(),
        });
    }
    for p in params {
        if p.parameter.trim().is_empty() {
            return Err(LoweringError::MissingParameterSource {
                item: scope.to_owned(),
                parameter: "<empty>".to_owned(),
                detail: "parameter name must be non-empty".to_owned(),
            });
        }
        if !p.value.is_finite() {
            return Err(LoweringError::MissingParameterSource {
                item: scope.to_owned(),
                parameter: p.parameter.clone(),
                detail: format!("parameter value {} is not finite", p.value),
            });
        }
        verify_param_source(scope, p, receipts)?;
    }
    Ok(())
}

fn verify_param_source(
    scope: &str,
    p: &ParameterProvenance,
    receipts: &[PropertyUsageReceipt],
) -> Result<(), LoweringError> {
    match &p.source {
        ParameterSource::MatDbClaim {
            card_hash,
            property,
            receipt_hash,
            selected_claim,
            ..
        } => {
            if card_hash.0 == [0_u8; 32]
                || receipt_hash.0 == [0_u8; 32]
                || selected_claim.0 == [0_u8; 32]
                || property.trim().is_empty()
            {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: "MatDbClaim source requires nonzero hashes and non-empty property"
                        .to_owned(),
                });
            }
            let matched = receipts.iter().any(|r| {
                r.content_hash() == *receipt_hash
                    && r.property == *property
                    && r.selected.0 == *selected_claim
            });
            if !matched {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: format!(
                        "MatDbClaim cites receipt {} for property '{}' which is absent from item property_receipts",
                        receipt_hash.to_hex(),
                        property
                    ),
                });
            }
        }
        ParameterSource::ConstitutiveModelParam {
            card_hash,
            model_hash,
            law,
            parameter,
            ..
        } => {
            if card_hash.0 == [0_u8; 32]
                || model_hash.0 == [0_u8; 32]
                || law.trim().is_empty()
                || parameter.trim().is_empty()
            {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: "ConstitutiveModelParam requires nonzero hashes, law, and parameter"
                        .to_owned(),
                });
            }
        }
        ParameterSource::GeometryDerived {
            geometry_fingerprint,
            generator,
            formula,
        } => {
            if geometry_fingerprint.0 == [0_u8; 32]
                || generator.trim().is_empty()
                || formula.trim().is_empty()
            {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: "GeometryDerived requires nonzero fingerprint, generator, and formula"
                        .to_owned(),
                });
            }
        }
        ParameterSource::DeclaredAssemblyField { item, field } => {
            if item.trim().is_empty() || field.trim().is_empty() {
                return Err(LoweringError::MissingParameterSource {
                    item: scope.to_owned(),
                    parameter: p.parameter.clone(),
                    detail: "DeclaredAssemblyField requires non-empty item and field".to_owned(),
                });
            }
        }
    }
    Ok(())
}

// ============================================================================
// Errors (Do 3: Named Refusals Stating Missing Constructor)
// ============================================================================

/// Structured, teaching refusal from [`LoweringRegistry`] lowering.
#[derive(Debug)]
pub enum LoweringError {
    /// No registered part constructor matches any fidelity rung in the part's
    /// ladder.
    MissingPartConstructor {
        /// Offending part name.
        part: String,
        /// Part kind.
        kind: DraftPartKind,
        /// Active physics domains.
        physics: BTreeSet<PhysicsDomain>,
        /// Rungs attempted in preference order.
        tried_rungs: Vec<FidelityRungKind>,
    },
    /// No registered interface constructor matches `(kind, card_family)`.
    MissingInterfaceConstructor {
        /// Offending interface name.
        interface: String,
        /// Interface class tag.
        kind: InterfaceKindTag,
        /// Card family resolved from [`CardStore`].
        card_family: String,
    },
    /// No registered joint constructor matches `kind`.
    MissingJointConstructor {
        /// Offending joint name.
        joint: String,
        /// Missing joint class.
        kind: JointKind,
    },
    /// No registered gear-mesh constructor matches `card_family`.
    MissingGearMeshConstructor {
        /// Offending gear-mesh name.
        mesh: String,
        /// Card family resolved from [`CardStore`].
        card_family: String,
    },
    /// No registered acoustic family constructor matches `family`.
    MissingAcousticFamilyConstructor {
        /// Offending acoustic member name.
        member: String,
        /// Missing acoustic family key.
        family: String,
    },
    /// A content-addressed material, interface, or schema card is missing from
    /// [`CardStore`].
    MissingCard {
        /// Offending assembly item name.
        item: String,
        /// Card table expected (`"material"`, `"interface"`, `"power_port_schema"`).
        card_kind: &'static str,
        /// Missing content hash.
        card_hash: ContentHash,
    },
    /// A constructor attempted to query or default a property marked
    /// `UnknownProperty` on a `MaterialRef`.
    UnknownPropertyDefaulted {
        /// Offending item name.
        item: String,
        /// Property marked unknown.
        property: String,
    },
    /// Receipt completeness gate refused an un-sourced or invalid parameter.
    MissingParameterSource {
        /// Offending item scope.
        item: String,
        /// Offending parameter name.
        parameter: String,
        /// Teaching reason.
        detail: String,
    },
    /// A joint, interface, or source referenced a port not exposed by the
    /// lowered target entity.
    MissingPort {
        /// Offending item scope.
        item: String,
        /// Target entity.
        entity: EntityId,
        /// Missing port name.
        port: String,
    },
    /// Failure querying an `fs-matdb` card (extrapolation, missing property,
    /// ambiguity, etc.).
    MatDb {
        /// Offending item scope.
        item: String,
        /// Underlying `fs-matdb` refusal.
        source: Box<MatDbError>,
    },
    /// Failure constructing a kernel element.
    Element {
        /// Offending item scope.
        item: String,
        /// Underlying element refusal.
        source: ElementError,
    },
    /// Failure during kernel graph admission (`SystemBuilder::seal` or
    /// connection wiring).
    Admission(Box<AdmissionError>),
    /// Component registration or lowering refused because the Component lacks
    /// a validated (non-self-consistency) row in the tracked oracle table.
    MissingOracleRow {
        /// Canonical Component name that failed the oracle table gate.
        component: String,
        /// Teaching detail stating why the row is missing or not validatable.
        detail: String,
    },
    /// General structural or lowering validation refusal.
    Invalid {
        /// Offending item scope.
        item: String,
        /// Teaching detail.
        detail: String,
    },
}

impl fmt::Display for LoweringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingPartConstructor {
                part,
                kind,
                physics,
                tried_rungs,
            } => {
                write!(
                    f,
                    "lowering refusal for part '{part}': missing part constructor for ({}, {{",
                    kind.as_str()
                )?;
                for (i, d) in physics.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    f.write_str(d.as_str())?;
                }
                f.write_str("}) across fidelity rungs [")?;
                for (i, r) in tried_rungs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{r}")?;
                }
                f.write_str("]")
            }
            Self::MissingInterfaceConstructor {
                interface,
                kind,
                card_family,
            } => write!(
                f,
                "lowering refusal for interface '{interface}': missing interface constructor for ({kind}, family=\"{card_family}\")"
            ),
            Self::MissingJointConstructor { joint, kind } => write!(
                f,
                "lowering refusal for joint '{joint}': missing joint constructor for {}",
                JointLoweringKey(*kind)
            ),
            Self::MissingGearMeshConstructor { mesh, card_family } => write!(
                f,
                "lowering refusal for gear_mesh '{mesh}': missing gear-mesh constructor for family=\"{card_family}\""
            ),
            Self::MissingAcousticFamilyConstructor { member, family } => write!(
                f,
                "lowering refusal for acoustic member '{member}': missing acoustic family constructor for \"{family}\""
            ),
            Self::MissingCard {
                item,
                card_kind,
                card_hash,
            } => write!(
                f,
                "lowering refusal for {item}: missing {card_kind} card {}",
                card_hash.to_hex()
            ),
            Self::UnknownPropertyDefaulted { item, property } => write!(
                f,
                "lowering refusal for {item}: property '{property}' is explicitly declared unknown and cannot be defaulted"
            ),
            Self::MissingParameterSource {
                item,
                parameter,
                detail,
            } => write!(
                f,
                "lowering receipt refusal for {item} parameter '{parameter}': {detail}"
            ),
            Self::MissingPort { item, entity, port } => write!(
                f,
                "lowering refusal for {item}: entity {} has no exposed port '{port}'",
                entity.token()
            ),
            Self::MatDb { item, source } => {
                write!(f, "lowering matdb refusal for {item}: {source}")
            }
            Self::Element { item, source } => {
                write!(f, "lowering element refusal for {item}: {source}")
            }
            Self::Admission(err) => write!(f, "lowering graph admission refusal: {err}"),
            Self::MissingOracleRow { component, detail } => write!(
                f,
                "lowering oracle refusal for component '{component}': {detail}"
            ),
            Self::Invalid { item, detail } => {
                write!(f, "lowering refusal for {item}: {detail}")
            }
        }
    }
}

impl std::error::Error for LoweringError {}

impl From<AdmissionError> for LoweringError {
    fn from(value: AdmissionError) -> Self {
        Self::Admission(Box::new(value))
    }
}

// ============================================================================
// Geometry Fingerprinting & Parametric Mensuration Helpers
// ============================================================================

/// Compute the deterministic BLAKE3 fingerprint of a [`DraftGeometrySource`].
///
/// Imported charts preserve their exact catalog fingerprint; parametric
/// generators hash their canonical generator name and ordered dimensioned
/// parameter table under [`LOWERING_GEOMETRY_HASH_DOMAIN`].
#[must_use]
pub fn resolve_geometry_fingerprint(geom: &DraftGeometrySource) -> ContentHash {
    match geom {
        DraftGeometrySource::Standard(GeometrySource::Imported { fingerprint, .. }) => {
            fingerprint.hash()
        }
        DraftGeometrySource::Standard(src @ GeometrySource::Parametric { .. }) => {
            hash_parametric_geometry(src)
        }
        DraftGeometrySource::Gear(g) => hash_parametric_geometry(&g.to_geometry_source()),
        DraftGeometrySource::SpiralSpring(s) => hash_parametric_geometry(&s.to_geometry_source()),
        DraftGeometrySource::TensionedDisk(d) => hash_parametric_geometry(&d.to_geometry_source()),
        DraftGeometrySource::Primitive(p) => hash_parametric_geometry(&p.to_geometry_source()),
    }
}

/// Human-readable generator label for receipts.
#[must_use]
pub fn geometry_generator_label(geom: &DraftGeometrySource) -> String {
    match geom {
        DraftGeometrySource::Standard(GeometrySource::Parametric { generator, .. }) => {
            generator.clone()
        }
        DraftGeometrySource::Standard(GeometrySource::Imported {
            representation,
            ledger_row,
            ..
        }) => format!("imported:{representation:?}:{ledger_row}"),
        DraftGeometrySource::Gear(_) => "Gear.draft.v1".to_owned(),
        DraftGeometrySource::SpiralSpring(_) => "SpiralSpring.draft.v1".to_owned(),
        DraftGeometrySource::TensionedDisk(_) => "TensionedDisk.draft.v1".to_owned(),
        DraftGeometrySource::Primitive(p) => match p {
            PrimitiveShape::Box { .. } => "Primitive.Box.draft.v1".to_owned(),
            PrimitiveShape::Cylinder { .. } => "Primitive.Cylinder.draft.v1".to_owned(),
            PrimitiveShape::Sphere { .. } => "Primitive.Sphere.draft.v1".to_owned(),
            PrimitiveShape::Tube { .. } => "Primitive.Tube.draft.v1".to_owned(),
        },
    }
}

/// Exact analytical volume [m^3] for closed-form parametric primitives and gears.
#[must_use]
pub fn geometry_volume_m3(geom: &DraftGeometrySource) -> Option<(f64, &'static str)> {
    match geom {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            Some((lx.value * ly.value * lz.value, "volume = lx * ly * lz"))
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => Some((
            PI * radius.value * radius.value * height.value,
            "volume = pi * radius^2 * height",
        )),
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius }) => Some((
            (4.0 / 3.0) * PI * radius.value.powi(3),
            "volume = (4/3) * pi * radius^3",
        )),
        DraftGeometrySource::Primitive(PrimitiveShape::Tube {
            inner_radius,
            outer_radius,
            length,
        }) => Some((
            PI * (outer_radius.value * outer_radius.value
                - inner_radius.value * inner_radius.value)
                * length.value,
            "volume = pi * (r_outer^2 - r_inner^2) * length",
        )),
        DraftGeometrySource::Gear(g) => {
            let r_pitch = g.pitch_radius_m();
            let r_bore = g.bore_radius.value;
            Some((
                PI * (r_pitch * r_pitch - r_bore * r_bore) * g.face_width.value,
                "volume = pi * (r_pitch^2 - r_bore^2) * face_width",
            ))
        }
        DraftGeometrySource::SpiralSpring(s) => {
            let mean_r = 0.5 * (s.inner_radius.value + s.outer_radius.value);
            let active_length = 2.0 * PI * mean_r * s.turns;
            Some((
                active_length * s.blade_thickness.value * s.blade_height.value,
                "volume = (2 * pi * r_mean * turns) * blade_thickness * blade_height",
            ))
        }
        DraftGeometrySource::TensionedDisk(d) => Some((
            PI * d.radius.value * d.radius.value * d.thickness.value,
            "volume = pi * radius^2 * thickness",
        )),
        DraftGeometrySource::Standard(_) => None,
    }
}

/// Analytical axial polar moment of inertia `I_zz / rho` [m^5] for rotational
/// primitives (`Gear`, `Cylinder`, `Tube`) so rotational inertia `J = rho * I_zz_over_rho`.
#[must_use]
pub fn geometry_polar_inertia_over_rho(geom: &DraftGeometrySource) -> Option<(f64, &'static str)> {
    match geom {
        DraftGeometrySource::Gear(g) => {
            let r_pitch = g.pitch_radius_m();
            let r_bore = g.bore_radius.value;
            let vol = PI * (r_pitch * r_pitch - r_bore * r_bore) * g.face_width.value;
            Some((
                0.5 * vol * (r_pitch * r_pitch + r_bore * r_bore),
                "J = 0.5 * rho * V * (r_pitch^2 + r_bore^2)",
            ))
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
            let vol = PI * radius.value * radius.value * height.value;
            Some((
                0.5 * vol * radius.value * radius.value,
                "J = 0.5 * rho * V * radius^2",
            ))
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Tube {
            inner_radius,
            outer_radius,
            length,
        }) => {
            let r_o = outer_radius.value;
            let r_i = inner_radius.value;
            let vol = PI * (r_o * r_o - r_i * r_i) * length.value;
            Some((
                0.5 * vol * (r_o * r_o + r_i * r_i),
                "J = 0.5 * rho * V * (r_outer^2 + r_inner^2)",
            ))
        }
        _ => None,
    }
}

/// Compute axial bar/rod geometric factor `A / L` [m] for a `SpringBeam` part.
#[must_use]
pub fn geometry_axial_area_over_length_m(
    geom: &DraftGeometrySource,
) -> Option<(f64, &'static str)> {
    match geom {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            Some(((ly.value * lz.value) / lx.value, "k = E * (ly * lz) / lx"))
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => Some((
            (PI * radius.value * radius.value) / height.value,
            "k = E * (pi * radius^2) / height",
        )),
        DraftGeometrySource::Primitive(PrimitiveShape::Tube {
            inner_radius,
            outer_radius,
            length,
        }) => Some((
            (PI * (outer_radius.value.powi(2) - inner_radius.value.powi(2))) / length.value,
            "k = E * pi * (r_outer^2 - r_inner^2) / length",
        )),
        _ => None,
    }
}

/// Compute torsional spring geometric factor `b * h^3 / (12 * L_coil)` [m^3]
/// for a [`SpiralSpringGenerator`], so torsional stiffness is `k_theta = E * factor`.
#[must_use]
pub fn spiral_spring_stiffness_factor_m3(s: &SpiralSpringGenerator) -> f64 {
    let mean_r = 0.5 * (s.inner_radius.value + s.outer_radius.value);
    let active_length = 2.0 * PI * mean_r * s.turns;
    (s.blade_height.value * s.blade_thickness.value.powi(3)) / (12.0 * active_length)
}

fn hash_parametric_geometry(src: &GeometrySource) -> ContentHash {
    let mut payload = Vec::new();
    match src {
        GeometrySource::Parametric { generator, params } => {
            push_len_prefixed(&mut payload, b"parametric");
            push_len_prefixed(&mut payload, generator.as_bytes());
            payload.extend_from_slice(&(params.len() as u64).to_le_bytes());
            for (key, qty) in params {
                push_len_prefixed(&mut payload, key.name.as_bytes());
                for d in key.dims.0 {
                    payload.push(d as u8);
                }
                payload.extend_from_slice(&qty.value.to_bits().to_le_bytes());
            }
        }
        GeometrySource::Imported { fingerprint, .. } => {
            return fingerprint.hash();
        }
    }
    hash_domain(LOWERING_GEOMETRY_HASH_DOMAIN, &payload)
}

// ============================================================================
// Graph Assembly & Deferred Junctions
// ============================================================================

struct HeatRouteSpec {
    source: PortRef,
    sinks: Vec<(PortRef, f64)>,
    remainder: Option<HeatSink>,
    temperature: RouteTemperature,
}

struct SealedLoweringGraph {
    system: System,
    node_map: BTreeMap<String, NodeId>,
    entity_nodes: BTreeMap<EntityId, Vec<NodeId>>,
    entity_ports: BTreeMap<(EntityId, String), PortRef>,
    observers: BTreeMap<EntityId, Observer>,
    #[cfg(feature = "plate-slices")]
    radiating_surfaces: BTreeMap<EntityId, crate::acoustic::RadiatingModalSurface>,
}

/// Mutable graph construction surface passed to registered constructors.
///
/// Wraps [`SystemBuilder`] while tracking exposed entity ports and aggregating
/// multi-member junctions (`common_flow`, `common_effort`, `heat_route`) so
/// independent joints, interfaces, and sources targeting the same part compose
/// automatically without knowing how many peers attach to that port.
pub struct LoweringGraph {
    builder: SystemBuilder,
    oracle_table: ComponentOracleTable,
    node_map: BTreeMap<String, NodeId>,
    entity_nodes: BTreeMap<EntityId, Vec<NodeId>>,
    entity_ports: BTreeMap<(EntityId, String), PortRef>,
    port_meta: BTreeMap<PortRef, (Carrier, PortRole, usize)>,
    sensors: BTreeMap<(EntityId, String), (PortRef, Dims)>,
    common_flow_hubs: BTreeMap<PortRef, Vec<(PortRef, f64)>>,
    common_effort_hubs: BTreeMap<PortRef, Vec<(PortRef, f64)>>,
    heat_routes: Vec<HeatRouteSpec>,
    boundary_zero_ports: BTreeSet<PortRef>,
    fallback_zero_ports: BTreeSet<PortRef>,
    ground_entities: BTreeSet<EntityId>,
    initial_guesses: BTreeMap<PortRef, Vec<f64>>,
    deferred_signals: Vec<(EntityId, &'static str, EntityId, &'static str, String)>,
    observers: BTreeMap<EntityId, Observer>,
    #[cfg(feature = "plate-slices")]
    radiating_surfaces: BTreeMap<EntityId, crate::acoustic::RadiatingModalSurface>,
    consumed_sources: BTreeMap<usize, SourceLoweringReceipt>,
    constant_source_bindings: BTreeMap<String, ConstantSourceBinding>,
    /// Lowered masses [kg] with their part's geometry, and each child a
    /// prismatic joint has weighed, with its `g . n` [m/s^2].
    masses: BTreeMap<EntityId, (f64, ContentHash, String)>,
    weighed: BTreeMap<EntityId, f64>,
}

impl LoweringGraph {
    #[cfg(test)]
    fn new() -> Self {
        Self::with_oracle_table(ComponentOracleTable::tracked_defaults())
    }

    fn with_oracle_table(oracle_table: ComponentOracleTable) -> Self {
        Self {
            builder: SystemBuilder::new(),
            oracle_table,
            node_map: BTreeMap::new(),
            entity_nodes: BTreeMap::new(),
            entity_ports: BTreeMap::new(),
            port_meta: BTreeMap::new(),
            sensors: BTreeMap::new(),
            common_flow_hubs: BTreeMap::new(),
            common_effort_hubs: BTreeMap::new(),
            heat_routes: Vec::new(),
            boundary_zero_ports: BTreeSet::new(),
            fallback_zero_ports: BTreeSet::new(),
            ground_entities: BTreeSet::new(),
            initial_guesses: BTreeMap::new(),
            deferred_signals: Vec::new(),
            observers: BTreeMap::new(),
            #[cfg(feature = "plate-slices")]
            radiating_surfaces: BTreeMap::new(),
            consumed_sources: BTreeMap::new(),
            constant_source_bindings: BTreeMap::new(),
            masses: BTreeMap::new(),
            weighed: BTreeMap::new(),
        }
    }

    #[cfg(feature = "plate-slices")]
    pub(crate) fn register_radiating_surface(
        &mut self,
        entity: EntityId,
        surface: crate::acoustic::RadiatingModalSurface,
    ) {
        self.radiating_surfaces.insert(entity, surface);
    }

    /// Record the translational mass [kg], density times volume, that a lumped
    /// part constructor lowered, so that a prismatic joint whose child the part
    /// is can give it its weight.
    pub(crate) fn record_mass(&mut self, ctx: &PartLoweringContext<'_>, mass_kg: f64) {
        let generator = geometry_generator_label(&ctx.part.geometry);
        let geometry = (mass_kg, ctx.geometry_fingerprint, generator);
        self.masses.insert(ctx.part.entity, geometry);
    }

    /// Borrow the underlying [`SystemBuilder`] for direct component addition or
    /// custom connections.
    pub fn builder_mut(&mut self) -> &mut SystemBuilder {
        &mut self.builder
    }

    /// Borrow the underlying [`SystemBuilder`] immutably.
    #[must_use]
    pub fn builder(&self) -> &SystemBuilder {
        &self.builder
    }

    /// Mark a declared source index as consumed natively by a part or owner
    /// constructor, recording its [`SourceLoweringReceipt`] directly.
    #[cfg_attr(not(feature = "slices"), allow(dead_code))]
    pub(crate) fn consume_source(&mut self, index: usize, receipt: SourceLoweringReceipt) {
        self.consumed_sources.insert(index, receipt);
    }

    /// Take a live value for a declared constant source. Only owner constructors
    /// which preserve the source's native power accounting consume a binding.
    pub(crate) fn take_constant_source_binding(
        &mut self,
        name: &str,
    ) -> Option<ConstantSourceBinding> {
        self.constant_source_bindings.remove(name)
    }

    /// Add a [`fs_ports::component::Component`] with [`fs_ports::component::PortTangent`],
    /// recording its node name in the lowering index.
    ///
    /// # Errors
    /// Propagates [`LoweringError::MissingOracleRow`] or [`AdmissionError`].
    pub fn add_with_tangent<C>(
        &mut self,
        name: &str,
        owner: Option<EntityId>,
        component: C,
        state: C::State,
    ) -> Result<NodeId, LoweringError>
    where
        C: fs_ports::component::PortTangent + 'static,
        C::State: 'static,
    {
        self.oracle_table.require_validated_type::<C>()?;
        let specs: Vec<(Carrier, PortRole, usize)> = component
            .ports()
            .iter()
            .map(|p| (p.carrier(), p.role(), p.width()))
            .collect();
        let node = self.builder.add_with_tangent(name, component, state)?;
        self.register_node_meta(name, owner, node, &specs);
        Ok(node)
    }

    /// Add a [`fs_ports::component::Component`] with both
    /// [`fs_ports::component::PortTangent`] and
    /// [`fs_ports::component::StageResidual`], recording its node name in the
    /// lowering index.
    ///
    /// # Errors
    /// Propagates [`LoweringError::MissingOracleRow`] or [`AdmissionError`].
    pub fn add_with_tangent_and_residual<C>(
        &mut self,
        name: &str,
        owner: Option<EntityId>,
        component: C,
        state: C::State,
    ) -> Result<NodeId, LoweringError>
    where
        C: fs_ports::component::PortTangent + fs_ports::component::StageResidual + 'static,
        C::State: 'static,
    {
        self.oracle_table.require_validated_type::<C>()?;
        let specs: Vec<(Carrier, PortRole, usize)> = component
            .ports()
            .iter()
            .map(|p| (p.carrier(), p.role(), p.width()))
            .collect();
        let node = self
            .builder
            .add_with_tangent_and_stage_residual(name, component, state)?;
        self.register_node_meta(name, owner, node, &specs);
        Ok(node)
    }

    /// Add a plain [`fs_ports::component::Component`], recording its node name
    /// in the lowering index.
    ///
    /// # Errors
    /// Propagates [`LoweringError::MissingOracleRow`] or [`AdmissionError`].
    pub fn add<C>(
        &mut self,
        name: &str,
        owner: Option<EntityId>,
        component: C,
        state: C::State,
    ) -> Result<NodeId, LoweringError>
    where
        C: fs_ports::component::Component + 'static,
        C::State: 'static,
    {
        self.oracle_table.require_validated_type::<C>()?;
        let specs: Vec<(Carrier, PortRole, usize)> = component
            .ports()
            .iter()
            .map(|p| (p.carrier(), p.role(), p.width()))
            .collect();
        let node = self.builder.add(name, component, state)?;
        self.register_node_meta(name, owner, node, &specs);
        Ok(node)
    }

    /// Add a non-smooth [`fs_ports::component::LoadLine`] component to the
    /// lowering graph, recording its node name and port metadata.
    ///
    /// # Errors
    /// Propagates [`LoweringError::MissingOracleRow`] or [`AdmissionError`].
    pub fn add_on_line<C>(
        &mut self,
        name: &str,
        owner: Option<EntityId>,
        component: C,
        state: C::State,
    ) -> Result<NodeId, LoweringError>
    where
        C: fs_ports::component::LoadLine + 'static,
        C::State: 'static,
    {
        self.oracle_table.require_validated_type::<C>()?;
        let specs: Vec<(Carrier, PortRole, usize)> = component
            .ports()
            .iter()
            .map(|p| (p.carrier(), p.role(), p.width()))
            .collect();
        let node = self.builder.add_on_line(name, component, state)?;
        self.register_node_meta(name, owner, node, &specs);
        Ok(node)
    }

    /// Connect a signal output port to a signal input port of equal width.
    ///
    /// # Errors
    /// Propagates [`AdmissionError`].
    pub fn connect_signal(&mut self, from: PortRef, to: PortRef) -> Result<(), LoweringError> {
        Ok(self.builder.signal(from, to)?)
    }

    /// Defer a signal link between two entity-exposed ports until sealing.
    pub fn connect_entity_signal(
        &mut self,
        from: (EntityId, &'static str),
        to: (EntityId, &'static str),
        item: impl Into<String>,
    ) {
        self.deferred_signals
            .push((from.0, from.1, to.0, to.1, item.into()));
    }

    fn register_node_meta(
        &mut self,
        name: &str,
        owner: Option<EntityId>,
        node: NodeId,
        specs: &[(Carrier, PortRole, usize)],
    ) {
        self.node_map.insert(name.to_owned(), node);
        if let Some(entity) = owner {
            self.entity_nodes.entry(entity).or_default().push(node);
        }
        for (port, &(carrier, role, width)) in specs.iter().enumerate() {
            self.port_meta
                .insert(PortRef { node: node.0, port }, (carrier, role, width));
        }
    }

    /// Expose a named port on an assembly entity so joints, interfaces, gear
    /// meshes, and sources can look it up by `(entity, logical_port_name)`.
    pub fn expose_port(&mut self, entity: EntityId, port_name: impl Into<String>, port: PortRef) {
        self.entity_ports.insert((entity, port_name.into()), port);
    }

    /// Register an owner's scalar observation and its SI dimensions for sampled
    /// controllers. Sensor and actuator names are independent: e.g. a cavity's
    /// accepted pressure and its pressure-work port can both be called `pressure`.
    ///
    /// # Errors
    /// Refuses ports that are not scalar signal outputs.
    pub fn expose_sensor(
        &mut self,
        entity: EntityId,
        name: &str,
        port: PortRef,
        dims: Dims,
    ) -> Result<(), LoweringError> {
        if self.port_meta.get(&port) != Some(&(Carrier::Signal, PortRole::SignalOut, 1)) {
            return Err(LoweringError::Invalid {
                item: format!("sensor:{}.{}", entity.token(), name),
                detail: "a controller sensor must be a scalar signal output".to_owned(),
            });
        }
        self.sensors.insert((entity, name.to_owned()), (port, dims));
        Ok(())
    }

    /// Look up an exposed port on `entity`.
    #[must_use]
    pub fn entity_port(&self, entity: EntityId, port_name: &str) -> Option<PortRef> {
        self.entity_ports
            .get(&(entity, port_name.to_owned()))
            .copied()
    }

    /// Look up an exposed port on `entity`, walking up its parent chain in
    /// `catalog` when `entity` is a child surface/region feature of a part.
    #[must_use]
    pub fn resolve_entity_port(
        &self,
        catalog: &EntityCatalog,
        entity: EntityId,
        port_name: &str,
    ) -> Option<PortRef> {
        let mut cur = Some(entity);
        for _ in 0..=catalog.entities().len() {
            let id = cur?;
            if let Some(port) = self.entity_port(id, port_name) {
                return Some(port);
            }
            cur = catalog.get(id).and_then(Entity::parent);
        }
        None
    }

    /// Mark `entity` (for example a stationary `DrivenBody` frame/chassis part)
    /// as a zero-velocity reference ground so surfaces owned by it terminate
    /// mechanical/electrical contact endpoints at zero boundary input.
    pub fn mark_ground_entity(&mut self, entity: EntityId) {
        self.ground_entities.insert(entity);
    }

    /// Return whether `entity` represents the ground assembly root, a marked
    /// ground entity, or a surface/region child whose ancestor is grounded.
    #[must_use]
    pub fn is_ground_feature(
        &self,
        catalog: &EntityCatalog,
        entity: EntityId,
        root: EntityId,
    ) -> bool {
        if entity == root || self.ground_entities.contains(&entity) {
            return true;
        }
        let mut cur = catalog.get(entity).and_then(Entity::parent);
        if cur == Some(root) {
            return entity.kind() == EntityKind::Surface;
        }
        for _ in 0..=catalog.entities().len() {
            let Some(id) = cur else { break };
            if self.ground_entities.contains(&id) {
                return true;
            }
            if id == root {
                return false;
            }
            cur = catalog.get(id).and_then(Entity::parent);
        }
        false
    }

    /// Register an explicit starting guess for a looped port input (applied
    /// right after [`SystemBuilder::seal`]).
    pub fn set_initial_guess(&mut self, port: PortRef, values: Vec<f64>) {
        self.initial_guesses.insert(port, values);
    }

    /// Look up the `(Carrier, PortRole)` recorded for a port added through this
    /// graph.
    #[must_use]
    pub fn port_meta(&self, port: PortRef) -> Option<(Carrier, PortRole)> {
        self.port_meta
            .get(&port)
            .map(|&(carrier, role, _)| (carrier, role))
    }

    /// Attach a `FlowIn` power port to a shared `common_flow` junction driven by
    /// `setter` (an `EffortIn` port such as a rigid body's mechanical port),
    /// scaled by `ratio` (`1.0` for unit-ratio direct connection).
    pub fn attach_common_flow(&mut self, setter: PortRef, member: PortRef, ratio: f64) {
        self.common_flow_hubs
            .entry(setter)
            .or_default()
            .push((member, ratio));
    }

    /// Attach an `EffortIn` port to a shared `common_effort` junction driven by
    /// `setter` (a `FlowIn` port such as a `HeatCapacity`'s thermal port or an
    /// electrical/acoustic `Storage` port), scaled by `ratio`.
    pub fn attach_common_effort(&mut self, setter: PortRef, member: PortRef, ratio: f64) {
        self.common_effort_hubs
            .entry(setter)
            .or_default()
            .push((member, ratio));
    }

    /// Schedule a `heat_route` from a dissipative heat source port to one or
    /// more thermal sinks and/or an external remainder [`HeatSink`].
    pub fn add_heat_route(
        &mut self,
        source: PortRef,
        sinks: Vec<(PortRef, f64)>,
        remainder: Option<HeatSink>,
        temperature: RouteTemperature,
    ) {
        self.heat_routes.push(HeatRouteSpec {
            source,
            sinks,
            remainder,
            temperature,
        });
    }

    /// Bind a port to prescribed zero input (e.g. ground velocity = 0 m/s for a
    /// spring or damper anchored to the assembly root).
    pub fn bind_zero_boundary(&mut self, port: PortRef) {
        self.boundary_zero_ports.insert(port);
    }

    /// Supply zero input only if no declared connection or boundary uses
    /// this port once lowering finishes. An owner's optional external heat
    /// input can therefore remain insulated without pre-empting loss routes.
    pub fn bind_zero_boundary_if_unconnected(&mut self, port: PortRef) {
        self.fallback_zero_ports.insert(port);
    }

    /// Look up a `PortRef` on a previously added node.
    ///
    /// # Errors
    /// Propagates [`AdmissionError::UnknownPort`].
    pub fn port(&self, node: NodeId, id: &str) -> Result<PortRef, LoweringError> {
        Ok(self.builder.port(node, id)?)
    }

    fn finalize_and_seal(
        mut self,
        ambient_temp_k: f64,
    ) -> Result<SealedLoweringGraph, LoweringError> {
        for (setter, members) in self.common_flow_hubs {
            let unit_ratios = members.iter().all(|&(_, r)| (r - 1.0).abs() == 0.0);
            if unit_ratios {
                let ports: Vec<PortRef> = members.iter().map(|&(p, _)| p).collect();
                self.builder.common_flow(setter, &ports)?;
            } else {
                self.builder.common_flow_ratios(setter, &members)?;
            }
        }
        for (setter, members) in self.common_effort_hubs {
            let unit_ratios = members.iter().all(|&(_, r)| (r - 1.0).abs() == 0.0);
            if unit_ratios {
                let ports: Vec<PortRef> = members.iter().map(|&(p, _)| p).collect();
                self.builder.common_effort(setter, &ports)?;
            } else {
                self.builder.common_effort_ratios(setter, &members)?;
            }
        }
        for route in self.heat_routes {
            self.builder.heat_route(
                route.source,
                &route.sinks,
                route.remainder,
                route.temperature,
            )?;
        }
        for port in self.boundary_zero_ports {
            self.builder.boundary(
                port,
                Box::new(|_t_s: f64, _dt_s: f64, out: &mut [f64]| out.fill(0.0)),
            )?;
        }
        for (fe, fp, te, tp, item) in self.deferred_signals {
            let get = |e, p: &str, it| {
                self.entity_ports.get(&(e, p.to_owned())).copied().ok_or(
                    LoweringError::MissingPort {
                        item: it,
                        entity: e,
                        port: p.to_owned(),
                    },
                )
            };
            self.builder
                .signal(get(fe, fp, item.clone())?, get(te, tp, item)?)?;
        }
        for port in self.fallback_zero_ports {
            match self.builder.boundary(
                port,
                Box::new(|_t_s: f64, _dt_s: f64, out: &mut [f64]| out.fill(0.0)),
            ) {
                // Boundary admission refuses an occupied port before
                // mutation; every actual connection keeps priority.
                Ok(()) | Err(AdmissionError::AlreadyConnected { .. }) => {}
                Err(error) => return Err(error.into()),
            }
        }
        let mut system = self.builder.seal()?;
        // Seed positive ambient temperature starting guesses for looped heat
        // effort-in ports so thermal loops start inside the valid T > 0 K
        // domain without altering any conservation law.
        if ambient_temp_k.is_finite() && ambient_temp_k > 0.0 {
            for (&port, &(carrier, role, _)) in &self.port_meta {
                if carrier == Carrier::Heat && role == PortRole::EffortIn {
                    let _ = system.guess(port, &[ambient_temp_k]);
                }
            }
        }
        for (port, values) in self.initial_guesses {
            let _ = system.guess(port, &values);
        }
        Ok(SealedLoweringGraph {
            system,
            node_map: self.node_map,
            entity_nodes: self.entity_nodes,
            entity_ports: self.entity_ports,
            observers: self.observers,
            #[cfg(feature = "plate-slices")]
            radiating_surfaces: self.radiating_surfaces,
        })
    }
}

// ============================================================================
// Constructor Contexts & Output Records
// ============================================================================

/// Ambient query state and claim-selection policy passed to `fs-matdb` lookups
/// through [`ProvenanceRecorder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatDbQueryEnv {
    /// Ambient temperature [K] supplied when the item's query point omits `T`.
    pub ambient_temp_k: f64,
    /// Ambient pressure [Pa] supplied when the item's query point omits `P`.
    pub ambient_pressure_pa: f64,
    /// Material claim selection policy.
    pub policy: SelectionPolicy,
}

/// Identifying reference to a parameter sourced from a `ConstitutiveModelCard`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstitutiveModelRef<'a> {
    /// Content hash of the enclosing material or interface card.
    pub card_hash: ContentHash,
    /// Content hash of the constitutive model card.
    pub model_hash: ContentHash,
    /// Constitutive law name.
    pub law: &'a str,
    /// Constitutive law schema version.
    pub law_version: u32,
    /// Parameter name inside the constitutive model.
    pub parameter: &'a str,
}

/// Provenance-tracking query helper shared across constructor contexts so every
/// `fs-matdb` lookup automatically records its [`PropertyUsageReceipt`] and
/// [`ParameterProvenance`].
#[derive(Debug, Default)]
pub struct ProvenanceRecorder {
    property_receipts: Vec<PropertyUsageReceipt>,
    parameter_sources: Vec<ParameterProvenance>,
}

impl ProvenanceRecorder {
    /// Query a property from a [`MaterialCard`] referenced by `mat_ref`,
    /// checking [`MaterialRef::require_known`] first and recording both the
    /// [`PropertyUsageReceipt`] and a [`ParameterProvenance`] entry.
    ///
    /// # Errors
    /// Refuses missing cards, explicitly unknown properties, out-of-domain
    /// queries, missing properties, or ambiguous selections.
    pub fn query_material_property(
        &mut self,
        item_scope: &str,
        cards: &CardStore,
        mat_ref: &MaterialRef,
        property: &str,
        parameter_name: &str,
        env: MatDbQueryEnv,
    ) -> Result<(PropertySample, PropertyUsageReceipt), LoweringError> {
        let (_, _, answer) =
            Self::select_material_property(item_scope, cards, mat_ref, property, env)?;
        let sample = answer.evidence.value;
        let receipt = answer.receipt;
        self.record_matdb_claim(parameter_name, &sample, mat_ref.card, &receipt);
        Ok((sample, receipt))
    }

    /// Select the reference claim once. Live laws retain this exact card, query context and claim.
    fn select_material_property<'a>(
        item_scope: &str,
        cards: &'a CardStore,
        mat_ref: &MaterialRef,
        property: &str,
        env: MatDbQueryEnv,
    ) -> Result<(&'a MaterialCard, QueryPoint, fs_matdb::MaterialAnswer), LoweringError> {
        if mat_ref.require_known(property).is_err() {
            return Err(LoweringError::UnknownPropertyDefaulted {
                item: item_scope.to_owned(),
                property: property.to_owned(),
            });
        }
        let card = cards
            .material(&mat_ref.card)
            .ok_or(LoweringError::MissingCard {
                item: item_scope.to_owned(),
                card_kind: "material",
                card_hash: mat_ref.card,
            })?;
        let point = build_query_point(
            item_scope,
            &mat_ref.query_point,
            env.ambient_temp_k,
            env.ambient_pressure_pa,
            (card.claims(), property),
        )?;
        let k_spec =
            QuantitySpec::semantic(SemanticType::new(ThermalConductivity, ValueForm::Static));
        let k_list = card.claims().claims_for(property);
        let is_k = matches!(property, "thermal-conductivity" | "thermal_conductivity")
            && !k_list.is_empty()
            && k_list.iter().all(|(_, c)| c.key.quantity() == k_spec);
        let answer = if is_k {
            let key = PropertyKey::with_quantity(property, k_spec);
            card.claims().query_typed(&key, &point, env.policy)
        } else {
            card.claims().query(property, &point, env.policy)
        }
        .map_err(|source| LoweringError::MatDb {
            item: item_scope.to_owned(),
            source: Box::new(source),
        })?;
        Ok((card, point, answer))
    }

    /// Query a property from an [`InterfaceSystemCard`], automatically
    /// recording both its [`PropertyUsageReceipt`] and [`ParameterProvenance`].
    ///
    /// # Errors
    /// Propagates [`LoweringError::MatDb`] on query refusals.
    pub fn query_interface_property(
        &mut self,
        item_scope: &str,
        entry: &InterfaceCardEntry,
        query_state: &[(fs_scenario::assembly::ParameterKey, fs_qty::QtyAny)],
        property: &str,
        parameter_name: &str,
        env: MatDbQueryEnv,
    ) -> Result<(PropertySample, PropertyUsageReceipt), LoweringError> {
        let point = build_query_point(
            item_scope,
            query_state,
            env.ambient_temp_k,
            env.ambient_pressure_pa,
            (entry.card.claims(), property),
        )?;
        let answer = entry
            .card
            .claims()
            .query(property, &point, env.policy)
            .map_err(|source| LoweringError::MatDb {
                item: item_scope.to_owned(),
                source: Box::new(source),
            })?;
        let sample = answer.evidence.value.clone();
        let receipt = answer.receipt;
        self.record_matdb_claim(parameter_name, &sample, entry.content_hash(), &receipt);
        Ok((sample, receipt))
    }

    /// Query a property from a [`ThirdBodyDecl`]'s material card.
    ///
    /// # Errors
    /// Refuses missing cards or matdb query failures.
    pub fn query_third_body_property(
        &mut self,
        item_scope: &str,
        cards: &CardStore,
        third_body: &ThirdBodyDecl,
        property: &str,
        parameter_name: &str,
        env: MatDbQueryEnv,
    ) -> Result<(PropertySample, PropertyUsageReceipt), LoweringError> {
        let card = cards
            .material(&third_body.material_card)
            .ok_or(LoweringError::MissingCard {
                item: item_scope.to_owned(),
                card_kind: "material",
                card_hash: third_body.material_card,
            })?;
        let point = build_query_point(
            item_scope,
            &third_body.query_point,
            env.ambient_temp_k,
            env.ambient_pressure_pa,
            (card.claims(), property),
        )?;
        let answer = card
            .claims()
            .query(property, &point, env.policy)
            .map_err(|source| LoweringError::MatDb {
                item: item_scope.to_owned(),
                source: Box::new(source),
            })?;
        let sample = answer.evidence.value.clone();
        let receipt = answer.receipt;
        self.record_matdb_claim(parameter_name, &sample, third_body.material_card, &receipt);
        Ok((sample, receipt))
    }

    /// Record a parameter backed by an already-produced [`PropertyUsageReceipt`].
    pub fn record_matdb_claim(
        &mut self,
        parameter: impl Into<String>,
        sample: &PropertySample,
        card_hash: ContentHash,
        receipt: &PropertyUsageReceipt,
    ) {
        let receipt_hash = receipt.content_hash();
        self.property_receipts.push(receipt.clone());
        self.parameter_sources.push(ParameterProvenance {
            parameter: parameter.into(),
            value: sample.value,
            dims: sample.dims,
            source: ParameterSource::MatDbClaim {
                card_hash,
                property: receipt.property.clone(),
                receipt_hash,
                selected_claim: receipt.selected.0,
                observation_backed: receipt.observation_backed,
            },
        });
    }

    /// Record a parameter derived from geometry (and/or receipted properties).
    pub fn record_geometry_derived(
        &mut self,
        parameter: impl Into<String>,
        value: f64,
        dims: Dims,
        geometry_fingerprint: ContentHash,
        generator: impl Into<String>,
        formula: impl Into<String>,
    ) {
        self.parameter_sources.push(ParameterProvenance {
            parameter: parameter.into(),
            value,
            dims,
            source: ParameterSource::GeometryDerived {
                geometry_fingerprint,
                generator: generator.into(),
                formula: formula.into(),
            },
        });
    }

    /// Record a parameter taken directly from an explicitly declared assembly
    /// or environment field.
    pub fn record_declared_field(
        &mut self,
        parameter: impl Into<String>,
        value: f64,
        dims: Dims,
        item: impl Into<String>,
        field: impl Into<String>,
    ) {
        self.parameter_sources.push(ParameterProvenance {
            parameter: parameter.into(),
            value,
            dims,
            source: ParameterSource::DeclaredAssemblyField {
                item: item.into(),
                field: field.into(),
            },
        });
    }

    /// Record a parameter from a `ConstitutiveModelCard`.
    pub fn record_model_parameter(
        &mut self,
        parameter: impl Into<String>,
        value: f64,
        dims: Dims,
        model: ConstitutiveModelRef<'_>,
    ) {
        self.parameter_sources.push(ParameterProvenance {
            parameter: parameter.into(),
            value,
            dims,
            source: ParameterSource::ConstitutiveModelParam {
                card_hash: model.card_hash,
                model_hash: model.model_hash,
                law: model.law.to_owned(),
                law_version: model.law_version,
                parameter: model.parameter.to_owned(),
            },
        });
    }

    /// Consume recorded property receipts and parameter provenances.
    #[must_use]
    pub fn finish(self) -> (Vec<PropertyUsageReceipt>, Vec<ParameterProvenance>) {
        (self.property_receipts, self.parameter_sources)
    }
}

pub(crate) fn build_query_point(
    item_scope: &str,
    declared: &[(fs_scenario::assembly::ParameterKey, fs_qty::QtyAny)],
    ambient_temp_k: f64,
    ambient_pressure_pa: f64,
    (claims, property): (&ClaimSet, &str),
) -> Result<QueryPoint, LoweringError> {
    let abs_t = QuantitySpec::semantic(SemanticType::new(AbsTemp, ValueForm::Static));
    let list = claims.claims_for(property);
    let typed_t = !list.is_empty()
        && list
            .iter()
            .all(|(_, c)| c.validity.axis_quantities().get("T") == Some(&abs_t));
    // A declared key takes the one spec its bounding claims agree on; never a guess. A bare
    // quantity has dims alone, so the one semantic kind it takes is absolute temperature
    // (kelvin); under another it stays untyped and the query refuses the axis.
    let spec = |name: &str, dims: Dims| {
        let spec_of = |c: &fs_matdb::PropertyClaim| c.validity.axis_quantities().get(name).copied();
        let mut bounding = list
            .iter()
            .filter(|(_, c)| c.validity.bound(name).is_some());
        let first = bounding.next().and_then(|(_, c)| spec_of(c));
        let agreed = bounding.all(|(_, c)| spec_of(c) == first);
        match first {
            _ if !agreed => Err("its claims disagree on its quantity"),
            Some(s) if s.dims() != dims => Err("its dims are not its claims' axis dims"),
            Some(s) if s.semantic_type().is_none() || s == abs_t => Ok(Some(s)),
            _ => Ok(None),
        }
        .map_err(|why| LoweringError::Invalid {
            item: item_scope.to_owned(),
            detail: format!("query key `{name}`: {why}"),
        })
    };
    let mut point = QueryPoint::new();
    let mut has_temp = false;
    let mut has_pressure = false;
    for (k, q) in declared {
        if k.name == "T" {
            has_temp = true;
        }
        if k.name == "P" {
            has_pressure = true;
        }
        point = match spec(&k.name, q.dims)? {
            Some(s) => point.with_quantity(&k.name, s, q.value),
            None => point.with(&k.name, q.value),
        }
        .map_err(|source| LoweringError::MatDb {
            item: item_scope.to_owned(),
            source: Box::new(source),
        })?;
    }
    if !has_temp && ambient_temp_k.is_finite() {
        point = if typed_t {
            point.with_quantity("T", abs_t, ambient_temp_k)
        } else {
            point.with("T", ambient_temp_k)
        }
        .map_err(|source| LoweringError::MatDb {
            item: item_scope.to_owned(),
            source: Box::new(source),
        })?;
    }
    if !has_pressure && ambient_pressure_pa.is_finite() {
        point = point
            .with("P", ambient_pressure_pa)
            .map_err(|source| LoweringError::MatDb {
                item: item_scope.to_owned(),
                source: Box::new(source),
            })?;
    }
    Ok(point)
}

/// Context passed to a registered [`PartConstructor`].
pub struct PartLoweringContext<'a> {
    /// Assembly being lowered.
    pub draft: &'a DraftAssembly,
    /// Part declaration being lowered.
    pub part: &'a DraftPartDecl,
    /// Chosen fidelity rung from `part.fidelity.rungs`.
    pub chosen_rung: &'a FidelityRung,
    /// Deterministic geometry fingerprint of `part.geometry`.
    pub geometry_fingerprint: ContentHash,
    /// Card store for `fs-matdb` lookups.
    pub cards: &'a CardStore,
    /// Material claim selection policy.
    pub selection_policy: SelectionPolicy,
    /// Declared block arithmetic precision for this lowering pass.
    pub precision: BlockPrecision,
}

impl PartLoweringContext<'_> {
    /// Ambient temperature [K] from the assembly environment.
    #[must_use]
    pub fn ambient_temperature_k(&self) -> f64 {
        self.draft
            .input()
            .environment
            .base
            .ambient_temperature
            .value
    }

    /// Ambient pressure [Pa] from the assembly environment.
    #[must_use]
    pub fn ambient_pressure_pa(&self) -> f64 {
        self.draft.input().environment.base.ambient_pressure.value
    }

    /// Ambient state and claim selection policy for `fs-matdb` lookups.
    #[must_use]
    pub fn query_env(&self) -> MatDbQueryEnv {
        MatDbQueryEnv {
            ambient_temp_k: self.ambient_temperature_k(),
            ambient_pressure_pa: self.ambient_pressure_pa(),
            policy: self.selection_policy,
        }
    }

    /// Convenience helper to query a property from `part.materials[material_idx]`.
    ///
    /// # Errors
    /// Refuses missing material index, missing card, unknown property, or
    /// `fs-matdb` query errors.
    pub fn query_material(
        &self,
        recorder: &mut ProvenanceRecorder,
        material_idx: usize,
        property: &str,
        parameter_name: &str,
    ) -> Result<(PropertySample, PropertyUsageReceipt), LoweringError> {
        let scope = format!("part:{}", self.part.name);
        let mat_ref =
            self.part
                .materials
                .get(material_idx)
                .ok_or_else(|| LoweringError::Invalid {
                    item: scope.clone(),
                    detail: format!("material reference index {material_idx} is missing"),
                })?;
        recorder.query_material_property(
            &scope,
            self.cards,
            mat_ref,
            property,
            parameter_name,
            self.query_env(),
        )
    }
}

/// Output returned by a [`PartConstructor`].
#[derive(Debug, Default)]
pub struct LoweredPartOutput {
    /// Names of kernel nodes created for this part.
    pub created_nodes: Vec<String>,
    /// All `fs-matdb` property receipts consumed.
    pub property_receipts: Vec<PropertyUsageReceipt>,
    /// All parameter provenances consumed.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Resolved card passed to an [`InterfaceConstructor`].
#[derive(Debug, Clone, Copy)]
pub enum ResolvedInterfaceCard<'a> {
    /// `fs-matdb` interface system card entry (contact, thermal, electrical, glue).
    System(&'a InterfaceCardEntry),
    /// Power-port schema card entry.
    PowerPort(&'a PowerPortSchemaCard),
    /// No card: a [`DraftInterfaceKind::HeatRoute`], [`DraftInterfaceKind::ShearFilm`] or
    /// [`DraftInterfaceKind::TemperatureSource`].
    None,
}

/// Context passed to a registered [`InterfaceConstructor`].
pub struct InterfaceLoweringContext<'a> {
    /// Assembly being lowered.
    pub draft: &'a DraftAssembly,
    /// Interface declaration being lowered.
    pub interface: &'a DraftInterfaceDecl,
    /// Resolved card hash (`None` for a card-less heat route).
    pub card_hash: Option<ContentHash>,
    /// Resolved card entry.
    pub card: ResolvedInterfaceCard<'a>,
    /// Card store (for third-body lookups).
    pub cards: &'a CardStore,
    /// Material claim selection policy.
    pub selection_policy: SelectionPolicy,
}

impl InterfaceLoweringContext<'_> {
    /// Ambient temperature [K] from the assembly environment.
    #[must_use]
    pub fn ambient_temperature_k(&self) -> f64 {
        self.draft
            .input()
            .environment
            .base
            .ambient_temperature
            .value
    }

    /// Ambient pressure [Pa] from the assembly environment.
    #[must_use]
    pub fn ambient_pressure_pa(&self) -> f64 {
        self.draft.input().environment.base.ambient_pressure.value
    }

    /// Ambient state and claim selection policy for `fs-matdb` lookups.
    #[must_use]
    pub fn query_env(&self) -> MatDbQueryEnv {
        MatDbQueryEnv {
            ambient_temp_k: self.ambient_temperature_k(),
            ambient_pressure_pa: self.ambient_pressure_pa(),
            policy: self.selection_policy,
        }
    }
}

/// Output returned by an [`InterfaceConstructor`].
#[derive(Debug, Default)]
pub struct LoweredInterfaceOutput {
    /// Names of kernel nodes created for this interface.
    pub created_nodes: Vec<String>,
    /// All `fs-matdb` property receipts consumed.
    pub property_receipts: Vec<PropertyUsageReceipt>,
    /// All parameter provenances consumed.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Context passed to a registered [`JointConstructor`].
pub struct JointLoweringContext<'a> {
    /// Assembly being lowered.
    pub draft: &'a DraftAssembly,
    /// Joint declaration being lowered.
    pub joint: &'a JointDecl,
    /// Card store.
    pub cards: &'a CardStore,
}

/// Output returned by a [`JointConstructor`].
#[derive(Debug, Default)]
pub struct LoweredJointOutput {
    /// Names of kernel nodes created for this joint.
    pub created_nodes: Vec<String>,
    /// All parameter provenances consumed.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Context passed to a registered [`GearMeshConstructor`].
pub struct GearMeshLoweringContext<'a> {
    /// Assembly being lowered.
    pub draft: &'a DraftAssembly,
    /// Gear-mesh declaration being lowered.
    pub mesh: &'a GearMeshDecl,
    /// Resolved mesh card entry.
    pub card: &'a InterfaceCardEntry,
    /// Card store.
    pub cards: &'a CardStore,
    /// Material claim selection policy.
    pub selection_policy: SelectionPolicy,
}

/// Output returned by a [`GearMeshConstructor`].
#[derive(Debug, Default)]
pub struct LoweredGearMeshOutput {
    /// Kinematic transmission ratio applied.
    pub ratio: f64,
    /// Names of kernel nodes created.
    pub created_nodes: Vec<String>,
    /// All `fs-matdb` property receipts consumed.
    pub property_receipts: Vec<PropertyUsageReceipt>,
    /// All parameter provenances consumed.
    pub parameter_sources: Vec<ParameterProvenance>,
}

// ============================================================================
// AcousticAssembly Family Registry Types (Do 5)
// ============================================================================

/// One acoustic member described by family key + explicitly sourced parameters
/// (re-expressing `AcousticAssembly` members family by family without a
/// monolithic slot table).
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticMemberSpec {
    /// Unique member name (e.g. `"e4_string"`, `"spruce_top"`, `"bore_duct"`).
    pub name: String,
    /// Family dispatch key (e.g. `"string"`, `"plate"`, `"duct"`, `"cavity"`,
    /// `"reed"`, `"bow"`, `"obstacle"`).
    pub family: String,
    /// Optional `fs-matdb` material card reference for sourced properties.
    pub material_card: Option<ContentHash>,
    /// Dimensioned geometric / tuning parameters with SI units.
    pub parameters: BTreeMap<String, (f64, Dims)>,
    /// Target member name to couple mechanically/acoustically to, if any.
    pub coupled_to: Option<String>,
}

/// Acoustic assembly description lowered via registered family entries in
/// [`LoweringRegistry`].
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticAssemblySpec {
    /// Instrument / device name.
    pub name: String,
    /// Sample rate [Hz].
    pub sample_rate_hz: u32,
    /// Ambient temperature [K].
    pub ambient_temperature_k: f64,
    /// Ambient pressure [Pa].
    pub ambient_pressure_pa: f64,
    /// Ordered list of acoustic members.
    pub members: Vec<AcousticMemberSpec>,
}

/// Context passed to a registered [`AcousticFamilyConstructor`].
pub struct AcousticFamilyContext<'a> {
    /// Whole acoustic spec being lowered.
    pub spec: &'a AcousticAssemblySpec,
    /// Member being lowered.
    pub member: &'a AcousticMemberSpec,
    /// Card store.
    pub cards: &'a CardStore,
    /// Material claim selection policy.
    pub selection_policy: SelectionPolicy,
    /// Ports exposed by previously lowered acoustic members (`member_name -> PortRef`).
    pub member_ports: &'a BTreeMap<String, PortRef>,
}

/// Output returned by an [`AcousticFamilyConstructor`].
#[derive(Debug, Default)]
pub struct LoweredAcousticMemberOutput {
    /// Names of kernel nodes created.
    pub created_nodes: Vec<String>,
    /// Optional primary coupling port exposed by this member to subsequent members.
    pub exposed_port: Option<PortRef>,
    /// All `fs-matdb` property receipts consumed.
    pub property_receipts: Vec<PropertyUsageReceipt>,
    /// All parameter provenances consumed.
    pub parameter_sources: Vec<ParameterProvenance>,
}

/// Constructor callback registered for a [`PartLoweringKey`].
pub type PartConstructor = Box<
    dyn Fn(
        &PartLoweringContext<'_>,
        &mut LoweringGraph,
    ) -> Result<LoweredPartOutput, LoweringError>,
>;

/// Constructor callback registered for an [`InterfaceLoweringKey`].
pub type InterfaceConstructor = Box<
    dyn Fn(
        &InterfaceLoweringContext<'_>,
        &mut LoweringGraph,
    ) -> Result<LoweredInterfaceOutput, LoweringError>,
>;

/// Constructor callback registered for a [`JointLoweringKey`].
pub type JointConstructor = Box<
    dyn Fn(
        &JointLoweringContext<'_>,
        &mut LoweringGraph,
    ) -> Result<LoweredJointOutput, LoweringError>,
>;

/// Constructor callback registered for a [`GearMeshLoweringKey`].
pub type GearMeshConstructor = Box<
    dyn Fn(
        &GearMeshLoweringContext<'_>,
        &mut LoweringGraph,
    ) -> Result<LoweredGearMeshOutput, LoweringError>,
>;

/// Constructor callback registered for an [`AcousticFamilyKey`].
pub type AcousticFamilyConstructor = Box<
    dyn Fn(
        &AcousticFamilyContext<'_>,
        &mut LoweringGraph,
    ) -> Result<LoweredAcousticMemberOutput, LoweringError>,
>;

/// Which parts, interfaces and sources of a draft one owner Component takes
/// whole, as indices into the draft's `parts`, `interfaces` and `sources`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupSelection {
    /// Indices into `DraftAssemblyInput::parts`, in assembly order.
    pub parts: Vec<usize>,
    /// Indices into `DraftAssemblyInput::interfaces`, in assembly order.
    pub interfaces: Vec<usize>,
    /// Indices into `DraftAssemblyInput::sources`, in assembly order.
    pub sources: Vec<usize>,
}

/// Context passed to a registered [`GroupConstructor`].
pub struct GroupLoweringContext<'a> {
    /// Assembly being lowered.
    pub draft: &'a DraftAssembly,
    /// The items this constructor lowers.
    pub selection: &'a GroupSelection,
    /// Card store for `fs-matdb` lookups.
    pub cards: &'a CardStore,
    /// Material claim selection policy.
    pub selection_policy: SelectionPolicy,
}

/// Output of a [`GroupConstructor`]: one record per selected item, in the
/// selection's order.
#[derive(Debug, Default)]
pub struct LoweredGroupOutput {
    /// One record per selected part.
    pub parts: Vec<LoweredPartOutput>,
    /// One record per selected interface.
    pub interfaces: Vec<LoweredInterfaceOutput>,
    /// One receipt per selected source.
    pub sources: Vec<SourceLoweringReceipt>,
}

/// Selector of an owner group: the selections it lowers in one draft.
pub type GroupSelector =
    Box<dyn Fn(&DraftAssembly, &CardStore) -> Result<Vec<GroupSelection>, LoweringError>>;

/// Constructor of an owner group: lowers one [`GroupSelection`].
pub type GroupConstructor = Box<
    dyn Fn(
        &GroupLoweringContext<'_>,
        &mut LoweringGraph,
    ) -> Result<LoweredGroupOutput, LoweringError>,
>;

struct GroupEntry {
    name: String,
    selector: GroupSelector,
    constructor: GroupConstructor,
}

/// Record that `group` lowered item `index`; refuse an item two groups take.
fn claim<T>(
    claimed: &mut BTreeMap<usize, (String, T)>,
    index: usize,
    group: &str,
    item: impl FnOnce() -> String,
    out: T,
) -> Result<(), LoweringError> {
    if let Some((first, _)) = claimed.get(&index) {
        return Err(LoweringError::Invalid {
            item: item(),
            detail: format!("selected by owner groups '{first}' and '{group}'"),
        });
    }
    claimed.insert(index, (group.to_owned(), out));
    Ok(())
}

// ============================================================================
// Lowering Output
// ============================================================================

/// Complete output of lowering an assembly: the sealed kernel [`System`], its
/// static [`ExecutionPlan`], its [`CausalizationAudit`], its complete
/// [`LoweringReceipt`], and lookup tables from assembly entities/names to
/// kernel [`NodeId`]s and [`PortRef`]s.
pub struct LoweredSystem {
    /// Admitted, sealed composition kernel system ready to step or analyze.
    pub system: System,
    /// Static structural execution plan computed after sealing.
    pub plan: ExecutionPlan,
    /// Static causalization audit computed after sealing.
    pub causalization_audit: CausalizationAudit,
    /// Complete provenance receipt ready to store in `fs-ledger`.
    pub receipt: LoweringReceipt,
    /// Mapping from created kernel node name to [`NodeId`].
    pub node_map: BTreeMap<String, NodeId>,
    /// Mapping from catalog [`EntityId`] to all kernel [`NodeId`]s owned by it.
    pub entity_nodes: BTreeMap<EntityId, Vec<NodeId>>,
    /// Mapping from `(EntityId, logical_port_name)` to [`PortRef`].
    pub part_ports: BTreeMap<(EntityId, String), PortRef>,
    /// Readers of each part's physical state (a body in a network, a cell in a
    /// timeline, or a gas parcel), registered by the owner constructors:
    /// `observers.get(&part).and_then(|read| read(system))`.
    pub observers: BTreeMap<EntityId, Observer>,
    /// Lowered radiating modal head metadata keyed by part [`EntityId`], for
    /// baffled-pressure microphone observers.
    #[cfg(feature = "plate-slices")]
    pub radiating_surfaces: BTreeMap<EntityId, crate::acoustic::RadiatingModalSurface>,
}

/// One part's physical observables, read from its accepted owner state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Observed {
    /// A rigid body's centre-of-mass velocity (m/s) and angular velocity
    /// (rad/s), both in the assembly frame.
    Body {
        /// Centre-of-mass velocity, m/s.
        velocity_m_s: [f64; 3],
        /// Angular velocity, rad/s.
        angular_velocity_rad_s: [f64; 3],
    },
    /// A cell's temperature, K, computed from its stored enthalpy.
    Cell(f64),
    /// A closed gas parcel's accepted thermodynamic state. Internal energy
    /// uses the material caloric law's datum, not a fixed-heat-capacity fit.
    Gas {
        /// Absolute temperature, K.
        temperature_k: f64,
        /// Absolute pressure, Pa.
        pressure_pa: f64,
        /// Current volume, m^3.
        volume_m3: f64,
        /// Total internal energy in the species' caloric datum, J.
        internal_energy_j: f64,
    },
    /// A 1-D thermal conductance's steady heat rate [W] entering port `"a"`.
    HeatRate(f64),
}

/// Reads one part's [`Observed`] value from a state of its lowered system.
pub type Observer = Box<dyn Fn(&System) -> Option<Observed>>;

/// A live scalar value held for a declared constant source during a step.
///
/// The caller must keep the returned value finite and unchanged throughout a
/// kernel step, including its proposal retries. Runtime bindings latch their
/// input before stepping. The closure's external state is not a System checkpoint.
pub type ConstantSourceBinding = Arc<dyn Fn() -> f64 + Send + Sync>;

// ============================================================================
// Lowering Registry
// ============================================================================

/// Owner-extensible registry translating canonical assembly drafts and acoustic
/// specs into sealed [`System`] graphs, static [`ExecutionPlan`]s, and
/// auditable [`LoweringReceipt`]s.
pub struct LoweringRegistry {
    parts: BTreeMap<PartLoweringKey, PartConstructor>,
    interfaces: BTreeMap<InterfaceLoweringKey, InterfaceConstructor>,
    joints: BTreeMap<JointLoweringKey, JointConstructor>,
    gear_meshes: BTreeMap<GearMeshLoweringKey, GearMeshConstructor>,
    acoustic_families: BTreeMap<AcousticFamilyKey, AcousticFamilyConstructor>,
    groups: Vec<GroupEntry>,
    oracle_table: ComponentOracleTable,
    declared_components: BTreeMap<String, Vec<String>>,
    fidelity_policy: FidelitySelectionPolicy,
    selection_policy: SelectionPolicy,
    precision: BlockPrecision,
    boundary_backed_sources: BTreeSet<String>,
    constant_source_bindings: BTreeMap<String, ConstantSourceBinding>,
}

impl Default for LoweringRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl LoweringRegistry {
    /// Create an empty registry with no pre-registered constructors and the
    /// tracked Component oracle table loaded from
    /// `data/validation/component_oracles.json`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            parts: BTreeMap::new(),
            interfaces: BTreeMap::new(),
            joints: BTreeMap::new(),
            gear_meshes: BTreeMap::new(),
            acoustic_families: BTreeMap::new(),
            groups: Vec::new(),
            oracle_table: ComponentOracleTable::tracked_defaults(),
            declared_components: BTreeMap::new(),
            fidelity_policy: FidelitySelectionPolicy::FirstRegistered,
            selection_policy: SelectionPolicy::SingleClaimOnly,
            precision: BlockPrecision::F64,
            boundary_backed_sources: BTreeSet::new(),
            constant_source_bindings: BTreeMap::new(),
        }
    }

    /// Borrow the active [`ComponentOracleTable`] enforced at constructor
    /// registration and graph lowering.
    #[must_use]
    pub fn oracle_table(&self) -> &ComponentOracleTable {
        &self.oracle_table
    }

    /// Replace the active [`ComponentOracleTable`].
    #[must_use]
    pub fn with_oracle_table(mut self, oracle_table: ComponentOracleTable) -> Self {
        self.oracle_table = oracle_table;
        self
    }

    /// Register or update one [`ComponentOracleRow`] on this registry's table.
    ///
    /// # Errors
    /// Refuses rows failing [`ComponentOracleRow::validate`] (for example
    /// marking `self_consistency` as validation or exceeding `tolerance`).
    pub fn register_oracle_row(&mut self, row: ComponentOracleRow) -> Result<(), LoweringError> {
        self.oracle_table.insert(row)
    }

    /// Verify that every Component declared by verified registrations currently
    /// has a validated (non-self-consistency) row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] for the first missing or
    /// non-validatable Component.
    pub fn verify_registered_oracles(&self) -> Result<(), LoweringError> {
        for components in self.declared_components.values() {
            for component in components {
                self.oracle_table.require_validated(component)?;
            }
        }
        Ok(())
    }

    fn check_and_record_components(
        &mut self,
        slot_key: String,
        components: &[&str],
    ) -> Result<(), LoweringError> {
        let mut canonical = Vec::with_capacity(components.len());
        for &component in components {
            let row = self.oracle_table.require_validated(component)?;
            canonical.push(row.component.clone());
        }
        self.declared_components.insert(slot_key, canonical);
        Ok(())
    }

    /// Create a registry populated with the kernel's default lumped
    /// multi-domain constructors (mechanical, rotational, thermal, contacts,
    /// joints, gear meshes, and acoustic family adapters).
    ///
    /// Physics owners can extend or override any entry with the `register_*`
    /// methods.
    #[must_use]
    pub fn with_kernel_defaults() -> Self {
        let mut reg = Self::new();
        register_kernel_defaults(&mut reg);
        reg
    }

    /// Configure how a rung is chosen from each part's `FidelityPolicy::rungs`.
    #[must_use]
    pub const fn with_fidelity_policy(mut self, policy: FidelitySelectionPolicy) -> Self {
        self.fidelity_policy = policy;
        self
    }

    /// Configure the `fs-matdb` [`SelectionPolicy`] used when querying material
    /// and interface cards.
    #[must_use]
    pub const fn with_selection_policy(mut self, policy: SelectionPolicy) -> Self {
        self.selection_policy = policy;
        self
    }

    /// Configure the declared block arithmetic precision (`f64`, `f32`, or
    /// `mixed`) applied to precision-aware owners and the sealed [`System`].
    #[must_use]
    pub const fn with_precision(mut self, precision: BlockPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Active declared block arithmetic precision.
    #[must_use]
    pub const fn precision(&self) -> BlockPrecision {
        self.precision
    }

    /// Whether a part constructor is registered for `key`.
    #[must_use]
    pub fn has_part_constructor(&self, key: &PartLoweringKey) -> bool {
        self.parts.contains_key(key)
    }

    /// Lower named constant effort/heat sources onto `ControlledSource` /
    /// `Heater::commanded()` with an explicit kernel `boundary` on port
    /// `"command"` so [`System::trajectory_adjoint`] and
    /// [`System::step_sensitivity_adjoint`] compute exact reverse-mode
    /// sensitivities with respect to their levels.
    #[must_use]
    pub fn with_boundary_backed_sources<I: IntoIterator<Item = String>>(
        mut self,
        names: I,
    ) -> Self {
        self.boundary_backed_sources = names.into_iter().collect();
        self
    }

    /// Bind a declared constant source to a live scalar without replacing its
    /// owner or changing the native power-accounting path. The declaration
    /// retains its initial value, units and provenance.
    ///
    /// Currently supported by the MBD owner's body `force_x/y/z` and
    /// `torque_x/y/z` sources. Every binding must name a constant source and be
    /// consumed by its selected owner; unsupported bindings refuse at lowering.
    /// The caller must hold `value()` unchanged throughout each kernel step.
    ///
    /// # Errors
    /// Refuses an empty or duplicate source name. Missing, nonconstant and
    /// unsupported sources are refused by [`Self::lower`].
    pub fn bind_constant_source(
        &mut self,
        name: impl Into<String>,
        value: ConstantSourceBinding,
    ) -> Result<(), LoweringError> {
        let name = name.into();
        if name.trim().is_empty() || self.constant_source_bindings.contains_key(&name) {
            return Err(LoweringError::Invalid {
                item: format!("source:{name}"),
                detail: "a live constant source needs a nonempty, unique binding name".to_owned(),
            });
        }
        self.constant_source_bindings.insert(name, value);
        Ok(())
    }

    /// Register an owner group: every selection `selector` makes in a draft
    /// lowers whole through `constructor`, before any per-item constructor
    /// runs. Groups lower in registration order; registering a name again
    /// replaces that group in its place.
    pub fn register_group<S, F>(&mut self, name: impl Into<String>, selector: S, constructor: F)
    where
        S: Fn(&DraftAssembly, &CardStore) -> Result<Vec<GroupSelection>, LoweringError> + 'static,
        F: Fn(
                &GroupLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredGroupOutput, LoweringError>
            + 'static,
    {
        let entry = GroupEntry {
            name: name.into(),
            selector: Box::new(selector),
            constructor: Box::new(constructor),
        };
        match self
            .groups
            .iter_mut()
            .find(|group| group.name == entry.name)
        {
            Some(slot) => *slot = entry,
            None => self.groups.push(entry),
        }
    }

    /// Register a part constructor for `(part kind, physics set, fidelity rung)`.
    pub fn register_part<F>(&mut self, key: PartLoweringKey, constructor: F)
    where
        F: Fn(
                &PartLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredPartOutput, LoweringError>
            + 'static,
    {
        self.parts.insert(key, Box::new(constructor));
    }

    /// Register an interface constructor for `(interface kind, card family)`.
    pub fn register_interface<F>(&mut self, key: InterfaceLoweringKey, constructor: F)
    where
        F: Fn(
                &InterfaceLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredInterfaceOutput, LoweringError>
            + 'static,
    {
        self.interfaces.insert(key, Box::new(constructor));
    }

    /// Register a kinematic joint constructor for `kind`.
    pub fn register_joint<F>(&mut self, kind: JointKind, constructor: F)
    where
        F: Fn(
                &JointLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredJointOutput, LoweringError>
            + 'static,
    {
        self.joints
            .insert(JointLoweringKey(kind), Box::new(constructor));
    }

    /// Register a gear-mesh constructor for `card_family`.
    pub fn register_gear_mesh<F>(&mut self, card_family: impl Into<String>, constructor: F)
    where
        F: Fn(
                &GearMeshLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredGearMeshOutput, LoweringError>
            + 'static,
    {
        self.gear_meshes
            .insert(GearMeshLoweringKey::new(card_family), Box::new(constructor));
    }

    /// Register an acoustic assembly family constructor (Do 5).
    pub fn register_acoustic_family<F>(&mut self, family: impl Into<String>, constructor: F)
    where
        F: Fn(
                &AcousticFamilyContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredAcousticMemberOutput, LoweringError>
            + 'static,
    {
        self.acoustic_families
            .insert(AcousticFamilyKey::new(family), Box::new(constructor));
    }

    /// Register an owner group after verifying that every Component in
    /// `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_group_verified<S, F>(
        &mut self,
        name: impl Into<String>,
        components: &[&str],
        selector: S,
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        S: Fn(&DraftAssembly, &CardStore) -> Result<Vec<GroupSelection>, LoweringError> + 'static,
        F: Fn(
                &GroupLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredGroupOutput, LoweringError>
            + 'static,
    {
        let name = name.into();
        self.check_and_record_components(format!("group:{name}"), components)?;
        self.register_group(name, selector, constructor);
        Ok(())
    }

    /// Register a part constructor after verifying that every Component in
    /// `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_part_verified<F>(
        &mut self,
        key: PartLoweringKey,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &PartLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredPartOutput, LoweringError>
            + 'static,
    {
        self.check_and_record_components(format!("part:{key}"), components)?;
        self.register_part(key, constructor);
        Ok(())
    }

    /// Register an interface constructor after verifying that every Component in
    /// `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_interface_verified<F>(
        &mut self,
        key: InterfaceLoweringKey,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &InterfaceLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredInterfaceOutput, LoweringError>
            + 'static,
    {
        self.check_and_record_components(format!("interface:{key}"), components)?;
        self.register_interface(key, constructor);
        Ok(())
    }

    /// Register a kinematic joint constructor after verifying that every
    /// Component in `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_joint_verified<F>(
        &mut self,
        kind: JointKind,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &JointLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredJointOutput, LoweringError>
            + 'static,
    {
        self.check_and_record_components(format!("joint:{}", JointLoweringKey(kind)), components)?;
        self.register_joint(kind, constructor);
        Ok(())
    }

    /// Register a gear-mesh constructor after verifying that every Component in
    /// `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_gear_mesh_verified<F>(
        &mut self,
        card_family: impl Into<String>,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &GearMeshLoweringContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredGearMeshOutput, LoweringError>
            + 'static,
    {
        let card_family = card_family.into();
        self.check_and_record_components(format!("gear_mesh:{card_family}"), components)?;
        self.register_gear_mesh(card_family, constructor);
        Ok(())
    }

    /// Register an acoustic family constructor after verifying that every
    /// Component in `components` has a validated row in [`Self::oracle_table`].
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] and leaves the registry
    /// unchanged when any named Component lacks a validated oracle row.
    pub fn register_acoustic_family_verified<F>(
        &mut self,
        family: impl Into<String>,
        components: &[&str],
        constructor: F,
    ) -> Result<(), LoweringError>
    where
        F: Fn(
                &AcousticFamilyContext<'_>,
                &mut LoweringGraph,
            ) -> Result<LoweredAcousticMemberOutput, LoweringError>
            + 'static,
    {
        let family = family.into();
        self.check_and_record_components(format!("acoustic_family:{family}"), components)?;
        self.register_acoustic_family(family, constructor);
        Ok(())
    }

    /// List all registered part keys in canonical order.
    #[must_use]
    pub fn registered_part_keys(&self) -> Vec<&PartLoweringKey> {
        self.parts.keys().collect()
    }

    /// List all registered interface keys in canonical order.
    #[must_use]
    pub fn registered_interface_keys(&self) -> Vec<&InterfaceLoweringKey> {
        self.interfaces.keys().collect()
    }

    /// List all registered joint keys in canonical order.
    #[must_use]
    pub fn registered_joint_keys(&self) -> Vec<JointLoweringKey> {
        self.joints.keys().copied().collect()
    }

    /// List all registered acoustic family keys in canonical order.
    #[must_use]
    pub fn registered_acoustic_families(&self) -> Vec<&AcousticFamilyKey> {
        self.acoustic_families.keys().collect()
    }

    /// List all registered gear-mesh family keys in canonical order.
    #[must_use]
    pub fn registered_gear_meshes(&self) -> Vec<&GearMeshLoweringKey> {
        self.gear_meshes.keys().collect()
    }

    /// List all registered owner group names in registration order.
    #[must_use]
    pub fn registered_group_names(&self) -> Vec<&str> {
        self.groups.iter().map(|g| g.name.as_str()).collect()
    }

    /// Map from canonical lowering slot key (`part:*`, `interface:*`, `joint:*`,
    /// `gear_mesh:*`, `group:*`, `acoustic_family:*`, `builtins:kernel`) to the
    /// validated `Component` type paths registered for that slot.
    #[must_use]
    pub fn declared_components(&self) -> &BTreeMap<String, Vec<String>> {
        &self.declared_components
    }

    /// Render deterministic Markdown reference tables describing every entry
    /// currently registered in this [`LoweringRegistry`], suitable for embedding
    /// directly inside `docs/ASSEMBLY_REFERENCE.md`.
    #[must_use]
    pub fn render_reference_tables_markdown(&self) -> String {
        use core::fmt::Write as _;

        let format_components = |slot: &str| -> String {
            match self.declared_components.get(slot) {
                Some(list) if !list.is_empty() => list
                    .iter()
                    .map(|c| format!("`{c}`"))
                    .collect::<Vec<_>>()
                    .join(", "),
                _ => "_wiring / pure junction (no standalone storage Component)_".to_owned(),
            }
        };

        let mut out = String::new();

        // 1. Registered Parts
        let _ = writeln!(out, "### Registered Parts (`part:<kind>[<domains>]@<rung>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Part kind | Physics domains | Fidelity rung | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- | --- | --- |");
        for key in self.parts.keys() {
            let slot = format!("part:{key}");
            let domains = key
                .physics
                .iter()
                .map(|d| d.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                out,
                "| `{slot}` | `{}` | `{domains}` | `{}` | {} |",
                key.kind.as_str(),
                key.rung.as_str(),
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 2. Registered Interfaces
        let _ = writeln!(out, "### Registered Interfaces (`interface:<kind>:<family>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Interface kind | Family | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- | --- |");
        for key in self.interfaces.keys() {
            let slot = format!("interface:{key}");
            let _ = writeln!(
                out,
                "| `{slot}` | `{}` | `{}` | {} |",
                key.kind.as_str(),
                key.card_family,
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 3. Registered Joints
        let _ = writeln!(out, "### Registered Joints (`joint:<kind>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Joint kind | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- |");
        for key in self.joints.keys() {
            let slot = format!("joint:{key}");
            let _ = writeln!(
                out,
                "| `{slot}` | `{key}` | {} |",
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 4. Registered Gear Meshes
        let _ = writeln!(out, "### Registered Gear Meshes (`gear_mesh:<family>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Card family | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- |");
        for key in self.gear_meshes.keys() {
            let slot = format!("gear_mesh:{}", key.card_family);
            let _ = writeln!(
                out,
                "| `{slot}` | `{}` | {} |",
                key.card_family,
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 5. Registered Multi-Part Owner Groups
        let _ = writeln!(out, "### Registered Multi-Part Owner Groups (`group:<name>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Group name | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- |");
        let mut group_names: Vec<&str> = self.groups.iter().map(|g| g.name.as_str()).collect();
        group_names.sort_unstable();
        for name in group_names {
            let slot = format!("group:{name}");
            let _ = writeln!(
                out,
                "| `{slot}` | `{name}` | {} |",
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 6. Registered Acoustic Families
        let _ = writeln!(out, "### Registered Acoustic Families (`acoustic_family:<family>`)");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Slot key | Family | Lowered Component(s) |");
        let _ = writeln!(out, "| --- | --- | --- |");
        for key in self.acoustic_families.keys() {
            let slot = format!("acoustic_family:{}", key.0);
            let _ = writeln!(
                out,
                "| `{slot}` | `{}` | {} |",
                key.0,
                format_components(&slot),
            );
        }
        let _ = writeln!(out);

        // 7. Kernel Source & Controller Builtins
        if let Some(builtins) = self.declared_components.get("builtins:kernel") {
            let _ = writeln!(out, "### Kernel Source, Controller & Signal Builtins (`builtins:kernel`)");
            let _ = writeln!(out);
            let _ = writeln!(out, "| Slot key | Lowered Component(s) |");
            let _ = writeln!(out, "| --- | --- |");
            let list = builtins
                .iter()
                .map(|c| format!("`{c}`"))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(out, "| `builtins:kernel` | {list} |");
        }

        out
    }

    /// Lower an admitted [`DraftAssembly`] against `cards`:
    ///
    /// 1. Resolve geometry fingerprints and pick each part's fidelity rung.
    /// 2. Dispatch parts, joints, gear meshes, interfaces, and sources onto one
    ///    [`LoweringGraph`].
    /// 3. Finalize shared junctions and run kernel admission (`seal()`).
    /// 4. Hand the sealed [`System`] to the planner (`execution_plan_for_dt` +
    ///    `causalization_audit`).
    /// 5. Assemble and completeness-audit the [`LoweringReceipt`].
    ///
    /// # Errors
    /// Returns a named [`LoweringError`] stating the offending item and missing
    /// constructor, card, source, or admission failure.
    pub fn lower(
        &self,
        draft: &DraftAssembly,
        cards: &CardStore,
    ) -> Result<LoweredSystem, LoweringError> {
        self.lower_with(draft, cards, self.fidelity_policy, self.precision)
    }

    /// Lower an admitted [`DraftAssembly`] against `cards` using explicit
    /// `fidelity_policy` and `precision` overrides without mutating `self`.
    ///
    /// # Errors
    /// Same named refusals as [`Self::lower`].
    #[allow(clippy::too_many_lines)]
    pub fn lower_with(
        &self,
        draft: &DraftAssembly,
        cards: &CardStore,
        fidelity_policy: FidelitySelectionPolicy,
        precision: BlockPrecision,
    ) -> Result<LoweredSystem, LoweringError> {
        self.verify_registered_oracles()?;
        let input = draft.input();
        let mut graph = LoweringGraph::with_oracle_table(self.oracle_table.clone());
        for name in self.constant_source_bindings.keys() {
            let source = input.sources.iter().find(|source| source.name == *name);
            if !source.is_some_and(|source| matches!(source.history, TimeHistory::Constant(_))) {
                return Err(LoweringError::Invalid {
                    item: format!("source:{name}"),
                    detail: "a live constant source binding must name a declared Constant history"
                        .to_owned(),
                });
            }
        }
        graph.constant_source_bindings = self.constant_source_bindings.clone();
        let mut component_receipts = Vec::with_capacity(input.parts.len());
        let mut joint_receipts = Vec::with_capacity(input.joints.len());
        let mut gear_mesh_receipts = Vec::with_capacity(input.gear_meshes.len());
        let mut interface_receipts = Vec::with_capacity(input.interfaces.len());
        let mut source_receipts = Vec::with_capacity(input.sources.len());

        // 0. Owner groups, in registration order: each selection lowers
        //    whole into one owner Component, and its items skip the
        //    per-item constructors below.
        let mut group_parts = BTreeMap::new();
        let mut group_interfaces = BTreeMap::new();
        let mut group_sources = BTreeMap::new();
        let beyond = |items: &[usize], count: usize| items.iter().any(|&i| i >= count);
        for group in &self.groups {
            for selection in (group.selector)(draft, cards)? {
                let scope = format!("group:{}", group.name);
                if beyond(&selection.parts, input.parts.len())
                    || beyond(&selection.interfaces, input.interfaces.len())
                    || beyond(&selection.sources, input.sources.len())
                {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: "selection names an item the draft does not have".to_owned(),
                    });
                }
                let ctx = GroupLoweringContext {
                    draft,
                    selection: &selection,
                    cards,
                    selection_policy: self.selection_policy,
                };
                let out = (group.constructor)(&ctx, &mut graph)?;
                if out.parts.len() != selection.parts.len()
                    || out.interfaces.len() != selection.interfaces.len()
                    || out.sources.len() != selection.sources.len()
                {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: "one record per selected item is required".to_owned(),
                    });
                }
                for (&i, part_out) in selection.parts.iter().zip(out.parts) {
                    let item = || format!("part:{}", input.parts[i].name);
                    claim(&mut group_parts, i, &group.name, item, part_out)?;
                }
                for (&i, iface_out) in selection.interfaces.iter().zip(out.interfaces) {
                    let item = || format!("interface:{}", input.interfaces[i].name);
                    claim(&mut group_interfaces, i, &group.name, item, iface_out)?;
                }
                for (&i, receipt) in selection.sources.iter().zip(out.sources) {
                    let item = || format!("source:{}", input.sources[i].name);
                    claim(&mut group_sources, i, &group.name, item, receipt)?;
                }
            }
        }

        // 1. Lower parts.
        for (index, part) in input.parts.iter().enumerate() {
            if let Some((group, out)) = group_parts.remove(&index) {
                let chosen_fidelity =
                    part.fidelity
                        .rungs
                        .first()
                        .cloned()
                        .ok_or_else(|| LoweringError::Invalid {
                            item: format!("part:{}", part.name),
                            detail: "part declares no fidelity rung".to_owned(),
                        })?;
                component_receipts.push(ComponentLoweringReceipt {
                    part_name: part.name.clone(),
                    entity: part.entity,
                    part_kind: part.kind,
                    physics: part.physics.clone(),
                    geometry_fingerprint: resolve_geometry_fingerprint(&part.geometry),
                    chosen_fidelity,
                    fidelity_rationale: format!("lowered whole by owner group '{group}'"),
                    created_nodes: out.created_nodes,
                    property_receipts: out.property_receipts,
                    parameter_sources: out.parameter_sources,
                });
                continue;
            }
            let (chosen_rung, rationale, ctor) =
                self.select_part_constructor(part, fidelity_policy)?;
            let geometry_fingerprint = resolve_geometry_fingerprint(&part.geometry);
            let ctx = PartLoweringContext {
                draft,
                part,
                chosen_rung,
                geometry_fingerprint,
                cards,
                selection_policy: self.selection_policy,
                precision,
            };
            let out = ctor(&ctx, &mut graph)?;
            component_receipts.push(ComponentLoweringReceipt {
                part_name: part.name.clone(),
                entity: part.entity,
                part_kind: part.kind,
                physics: part.physics.clone(),
                geometry_fingerprint,
                chosen_fidelity: chosen_rung.clone(),
                fidelity_rationale: rationale,
                created_nodes: out.created_nodes,
                property_receipts: out.property_receipts,
                parameter_sources: out.parameter_sources,
            });
        }

        // 2. Lower kinematic joints.
        for joint in &input.joints {
            let key = JointLoweringKey(joint.kind);
            let ctor =
                self.joints
                    .get(&key)
                    .ok_or_else(|| LoweringError::MissingJointConstructor {
                        joint: joint.name.clone(),
                        kind: joint.kind,
                    })?;
            let ctx = JointLoweringContext {
                draft,
                joint,
                cards,
            };
            let out = ctor(&ctx, &mut graph)?;
            joint_receipts.push(JointLoweringReceipt {
                joint_name: joint.name.clone(),
                kind: joint.kind,
                parent: joint.parent,
                child: joint.child,
                created_nodes: out.created_nodes,
                parameter_sources: out.parameter_sources,
            });
        }

        // 3. Lower gear meshes.
        for mesh in &input.gear_meshes {
            let entry =
                cards
                    .interface(&mesh.mesh_card)
                    .ok_or_else(|| LoweringError::MissingCard {
                        item: format!("gear_mesh:{}", mesh.name),
                        card_kind: "interface",
                        card_hash: mesh.mesh_card,
                    })?;
            let key = GearMeshLoweringKey::new(entry.family.clone());
            let ctor = self.gear_meshes.get(&key).ok_or_else(|| {
                LoweringError::MissingGearMeshConstructor {
                    mesh: mesh.name.clone(),
                    card_family: entry.family.clone(),
                }
            })?;
            let ctx = GearMeshLoweringContext {
                draft,
                mesh,
                card: entry,
                cards,
                selection_policy: self.selection_policy,
            };
            let out = ctor(&ctx, &mut graph)?;
            gear_mesh_receipts.push(GearMeshLoweringReceipt {
                mesh_name: mesh.name.clone(),
                driver: mesh.driver,
                driven: mesh.driven,
                mesh_card: mesh.mesh_card,
                card_family: entry.family.clone(),
                ratio: out.ratio,
                created_nodes: out.created_nodes,
                property_receipts: out.property_receipts,
                parameter_sources: out.parameter_sources,
            });
        }

        // 4. Lower card-bound interfaces.
        for (index, iface) in input.interfaces.iter().enumerate() {
            let kind_tag = InterfaceKindTag::from(&iface.kind);
            let scope = format!("interface:{}", iface.name);
            let (card_hash, card_family, resolved_card, third_body_card) =
                match &iface.kind {
                    DraftInterfaceKind::PowerPort { schema } => {
                        let card = cards.power_port_schema(schema).ok_or_else(|| {
                            LoweringError::MissingCard {
                                item: scope.clone(),
                                card_kind: "power_port_schema",
                                card_hash: *schema,
                            }
                        })?;
                        (
                            Some(*schema),
                            card.family.clone(),
                            ResolvedInterfaceCard::PowerPort(card),
                            None,
                        )
                    }
                    DraftInterfaceKind::MechanicalContact {
                        law_card,
                        third_body,
                        ..
                    }
                    | DraftInterfaceKind::ThermalContact {
                        law_card,
                        third_body,
                        ..
                    }
                    | DraftInterfaceKind::ElectricalContact {
                        law_card,
                        third_body,
                        ..
                    } => {
                        let entry = cards.interface(law_card).ok_or_else(|| {
                            LoweringError::MissingCard {
                                item: scope.clone(),
                                card_kind: "interface",
                                card_hash: *law_card,
                            }
                        })?;
                        (
                            Some(*law_card),
                            entry.family.clone(),
                            ResolvedInterfaceCard::System(entry),
                            third_body.as_ref().map(|tb| tb.material_card),
                        )
                    }
                    DraftInterfaceKind::Glue { law_card } => {
                        let entry = cards.interface(law_card).ok_or_else(|| {
                            LoweringError::MissingCard {
                                item: scope.clone(),
                                card_kind: "interface",
                                card_hash: *law_card,
                            }
                        })?;
                        (
                            Some(*law_card),
                            entry.family.clone(),
                            ResolvedInterfaceCard::System(entry),
                            None,
                        )
                    }
                    DraftInterfaceKind::HeatRoute { .. } => (
                        None,
                        HEAT_ROUTE_FAMILY.to_owned(),
                        ResolvedInterfaceCard::None,
                        None,
                    ),
                    DraftInterfaceKind::ShearFilm { third_body, state } => (
                        None,
                        if is_journal_bearing_shear_film(state) {
                            JOURNAL_BEARING_FAMILY.to_owned()
                        } else {
                            SHEAR_FILM_FAMILY.to_owned()
                        },
                        ResolvedInterfaceCard::None,
                        Some(third_body.material_card),
                    ),
                    // A rope is the body between its sides: its card is the third body's.
                    DraftInterfaceKind::Rope { rope, .. } => (
                        None,
                        ROPE_FAMILY.to_owned(),
                        ResolvedInterfaceCard::None,
                        Some(rope.card),
                    ),
                    DraftInterfaceKind::TemperatureSource => (
                        None,
                        TEMPERATURE_SOURCE_FAMILY.to_owned(),
                        ResolvedInterfaceCard::None,
                        None,
                    ),
                    DraftInterfaceKind::Latch => (
                        None,
                        LATCH_FAMILY.to_owned(),
                        ResolvedInterfaceCard::None,
                        None,
                    ),
                    DraftInterfaceKind::PistonFace { .. }
                    | DraftInterfaceKind::HertzContact { .. }
                    | DraftInterfaceKind::NormalLoad => {
                        let fam = match &iface.kind {
                            DraftInterfaceKind::PistonFace { .. } => PISTON_FACE_FAMILY,
                            DraftInterfaceKind::HertzContact { .. } => HERTZ_CONTACT_FAMILY,
                            _ => NORMAL_LOAD_FAMILY,
                        };
                        (None, fam.to_owned(), ResolvedInterfaceCard::None, None)
                    }
                };
            let key = InterfaceLoweringKey::new(kind_tag, card_family.clone());
            let ctor = self.interfaces.get(&key).ok_or_else(|| {
                LoweringError::MissingInterfaceConstructor {
                    interface: iface.name.clone(),
                    kind: kind_tag,
                    card_family: card_family.clone(),
                }
            });
            let ctx = InterfaceLoweringContext {
                draft,
                interface: iface,
                card_hash,
                card: resolved_card,
                cards,
                selection_policy: self.selection_policy,
            };
            let out = match group_interfaces.remove(&index) {
                Some((_, out)) => out,
                None => (ctor?)(&ctx, &mut graph)?,
            };
            interface_receipts.push(InterfaceLoweringReceipt {
                interface_name: iface.name.clone(),
                entity: iface.entity,
                kind: kind_tag,
                card_hash,
                card_family,
                third_body_card,
                created_nodes: out.created_nodes,
                property_receipts: out.property_receipts,
                parameter_sources: out.parameter_sources,
            });
        }

        // 5. Lower declared external sources.
        for (index, src) in input.sources.iter().enumerate() {
            if let Some((_, rec)) = group_sources.remove(&index) {
                source_receipts.push(rec);
                continue;
            }
            if let Some(rec) = graph.consumed_sources.remove(&index) {
                source_receipts.push(rec);
                continue;
            }
            let boundary_backed = self.boundary_backed_sources.contains(&src.name);
            let rec = lower_source(src, &input.catalog, &mut graph, boundary_backed)?;
            source_receipts.push(rec);
        }
        // 5b. Lower declared controllers onto held sampled laws and commanded
        //     sources; their receipt rows join the sources'.
        for ctrl in &input.controllers {
            source_receipts.push(control::lower_controller(ctrl, &input.catalog, &mut graph)?);
        }

        if let Some(name) = graph.constant_source_bindings.keys().next() {
            return Err(LoweringError::Invalid {
                item: format!("source:{name}"),
                detail: "the selected owner does not support this live constant source binding"
                    .to_owned(),
            });
        }

        // 6. Seal graph (runs unit, port-pairing, and power-closure admission)
        //    and hand to the structural planner.
        let ambient_temp_k = input.environment.base.ambient_temperature.value;
        let SealedLoweringGraph {
            mut system,
            node_map,
            entity_nodes,
            entity_ports: part_ports,
            observers,
            #[cfg(feature = "plate-slices")]
            radiating_surfaces,
        } = graph.finalize_and_seal(ambient_temp_k)?;
        system.set_all_block_precisions(precision);
        let probe_dt = match input.time_plan.step_policy {
            StepPolicy::Fixed { dt } => dt.value,
            StepPolicy::Adaptive { dt_initial, .. } => dt_initial.value,
        };
        let plan = system.execution_plan_for_dt(probe_dt);
        let causalization_audit = system.causalization_audit();
        #[cfg(feature = "plate-slices")]
        let acoustic_members = {
            let mut m = Vec::new();
            crate::acoustic::lower_microphone_receipts(input, &radiating_surfaces, &mut m)?;
            m
        };
        #[cfg(not(feature = "plate-slices"))]
        let acoustic_members = {
            if let Some(p) = input.probes.iter().find(|p| {
                matches!(
                    p.kind,
                    fs_scenario::assembly::draft::ProbeKind::Microphone { .. }
                )
            }) {
                return Err(LoweringError::Invalid {
                    item: format!("probe:{}", p.name),
                    detail: "microphone lowering requires feature plate-slices".to_owned(),
                });
            }
            Vec::new()
        };

        // 7. Assemble and audit receipt completeness.
        let mut receipt = LoweringReceipt {
            schema: LOWERING_RECEIPT_SCHEMA,
            assembly_name: input.name.clone(),
            assembly_hash: draft.content_hash(),
            scenario_ir_hash: draft.scenario_ir_hash(),
            plan_hash: ContentHash(plan.plan_hash),
            receipt_hash: ContentHash([0_u8; 32]),
            components: component_receipts,
            interfaces: interface_receipts,
            joints: joint_receipts,
            gear_meshes: gear_mesh_receipts,
            sources: source_receipts,
            acoustic_members,
        };
        receipt.verify_completeness()?;
        receipt.finalize_hash();

        Ok(LoweredSystem {
            system,
            plan,
            causalization_audit,
            receipt,
            node_map,
            entity_nodes,
            part_ports,
            observers,
            #[cfg(feature = "plate-slices")]
            radiating_surfaces,
        })
    }

    /// Lower an [`AcousticAssemblySpec`] family by family through the
    /// registered [`AcousticFamilyConstructor`] entries (Do 5).
    ///
    /// # Errors
    /// Refuses missing acoustic family constructors, invalid sample rate,
    /// incomplete parameter provenance, or kernel admission errors.
    pub fn lower_acoustic_spec(
        &self,
        spec: &AcousticAssemblySpec,
        cards: &CardStore,
    ) -> Result<LoweredSystem, LoweringError> {
        if spec.name.trim().is_empty() {
            return Err(LoweringError::Invalid {
                item: "acoustic_spec".to_owned(),
                detail: "assembly name must be non-empty".to_owned(),
            });
        }
        if spec.sample_rate_hz == 0 {
            return Err(LoweringError::Invalid {
                item: format!("acoustic_spec:{}", spec.name),
                detail: "sample_rate_hz must be positive".to_owned(),
            });
        }
        if spec.members.is_empty() {
            return Err(LoweringError::Invalid {
                item: format!("acoustic_spec:{}", spec.name),
                detail: "acoustic spec requires at least one member".to_owned(),
            });
        }
        self.verify_registered_oracles()?;
        let mut graph = LoweringGraph::with_oracle_table(self.oracle_table.clone());
        let mut member_ports = BTreeMap::new();
        let mut acoustic_receipts = Vec::with_capacity(spec.members.len());

        for member in &spec.members {
            let key = AcousticFamilyKey::new(member.family.clone());
            let ctor = self.acoustic_families.get(&key).ok_or_else(|| {
                LoweringError::MissingAcousticFamilyConstructor {
                    member: member.name.clone(),
                    family: member.family.clone(),
                }
            })?;
            let ctx = AcousticFamilyContext {
                spec,
                member,
                cards,
                selection_policy: self.selection_policy,
                member_ports: &member_ports,
            };
            let out = ctor(&ctx, &mut graph)?;
            if let Some(port) = out.exposed_port {
                member_ports.insert(member.name.clone(), port);
            }
            acoustic_receipts.push(AcousticMemberLoweringReceipt {
                member_name: member.name.clone(),
                family: member.family.clone(),
                created_nodes: out.created_nodes,
                property_receipts: out.property_receipts,
                parameter_sources: out.parameter_sources,
            });
        }

        let SealedLoweringGraph {
            system,
            node_map,
            entity_nodes,
            entity_ports: part_ports,
            observers,
            #[cfg(feature = "plate-slices")]
            radiating_surfaces,
        } = graph.finalize_and_seal(spec.ambient_temperature_k)?;
        let dt_s = 1.0 / f64::from(spec.sample_rate_hz);
        let plan = system.execution_plan_for_dt(dt_s);
        let causalization_audit = system.causalization_audit();

        let assembly_hash = hash_domain(
            "org.frankensim.fs-system.lowering.acoustic-spec.v1",
            format!("{spec:?}").as_bytes(),
        );
        let mut receipt = LoweringReceipt {
            schema: LOWERING_RECEIPT_SCHEMA,
            assembly_name: spec.name.clone(),
            assembly_hash,
            scenario_ir_hash: assembly_hash,
            plan_hash: ContentHash(plan.plan_hash),
            receipt_hash: ContentHash([0_u8; 32]),
            components: Vec::new(),
            interfaces: Vec::new(),
            joints: Vec::new(),
            gear_meshes: Vec::new(),
            sources: Vec::new(),
            acoustic_members: acoustic_receipts,
        };
        receipt.verify_completeness()?;
        receipt.finalize_hash();

        Ok(LoweredSystem {
            system,
            plan,
            causalization_audit,
            receipt,
            node_map,
            entity_nodes,
            part_ports,
            observers,
            #[cfg(feature = "plate-slices")]
            radiating_surfaces,
        })
    }

    fn select_part_constructor<'a>(
        &'a self,
        part: &'a DraftPartDecl,
        policy: FidelitySelectionPolicy,
    ) -> Result<(&'a FidelityRung, String, &'a PartConstructor), LoweringError> {
        let mut tried = Vec::with_capacity(part.fidelity.rungs.len());
        let mut matches: Vec<(
            usize,
            &'a FidelityRung,
            FidelityRungKind,
            &'a PartConstructor,
        )> = Vec::new();
        for (idx, rung) in part.fidelity.rungs.iter().enumerate() {
            let rung_kind = FidelityRungKind::from(rung);
            tried.push(rung_kind);
            let key = PartLoweringKey {
                kind: part.kind,
                physics: part.physics.clone(),
                rung: rung_kind,
            };
            if let Some(ctor) = self.parts.get(&key) {
                matches.push((idx, rung, rung_kind, ctor));
            }
        }
        let chosen = match policy {
            FidelitySelectionPolicy::FirstRegistered => matches.first().copied(),
            FidelitySelectionPolicy::HighestRegistered => matches
                .iter()
                .max_by_key(|(_, rung, _, _)| rung_complexity_key(rung))
                .copied(),
            FidelitySelectionPolicy::LowestRegistered => matches
                .iter()
                .min_by_key(|(_, rung, _, _)| rung_complexity_key(rung))
                .copied(),
            FidelitySelectionPolicy::LadderIndex(idx) => matches
                .get(idx.min(matches.len().saturating_sub(1)))
                .copied(),
        };
        let Some((chosen_idx, chosen_rung, chosen_kind, ctor)) = chosen else {
            return Err(LoweringError::MissingPartConstructor {
                part: part.name.clone(),
                kind: part.kind,
                physics: part.physics.clone(),
                tried_rungs: tried,
            });
        };
        let ladder: Vec<&'static str> = tried.iter().map(|r| r.as_str()).collect();
        let rationale = format!(
            "selected ladder[{chosen_idx}] ({chosen_kind}) via {} from [{}]; relative_tol={:.3e}",
            policy.as_str(),
            ladder.join(", "),
            part.fidelity.error_budget.relative_tol
        );
        Ok((chosen_rung, rationale, ctor))
    }
}

// ============================================================================
// Source Lowering
// ============================================================================

fn lower_source(
    src: &SourceDecl,
    catalog: &EntityCatalog,
    graph: &mut LoweringGraph,
    boundary_backed: bool,
) -> Result<SourceLoweringReceipt, LoweringError> {
    let scope = format!("source:{}", src.name);
    let mut recorder = ProvenanceRecorder::default();
    let (entity, port_name) = match &src.target {
        SourceTarget::Port { entity, port } => (*entity, port.as_str()),
        SourceTarget::Parameter(path) => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "parameter-target source on {}.{} requires a parameter-modulating component; target a port instead",
                    path.entity.token(),
                    path.parameter.name
                ),
            });
        }
    };
    let target_port = graph
        .resolve_entity_port(catalog, entity, port_name)
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity,
            port: port_name.to_owned(),
        })?;
    let (carrier, role, width) =
        graph
            .port_meta
            .get(&target_port)
            .copied()
            .ok_or_else(|| LoweringError::Invalid {
                item: scope.clone(),
                detail: format!("target port '{port_name}' has no registered carrier metadata"),
            })?;
    let target_description = format!("{}.{}", entity.token(), port_name);

    // Record every numeric source parameter explicitly.
    let history_dims = record_time_history_provenance(&scope, &src.history, &mut recorder);
    if carrier == Carrier::Stream {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "scalar source cannot drive stream port '{port_name}': mass, enthalpy and carried quantities require a stream component with explicit coordinate units"
            ),
        });
    }
    if width != 1 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "scalar source cannot drive {width}-coefficient port '{port_name}'; declare a component with the required field or signal shape"
            ),
        });
    }
    let expected_dims = match (carrier, role) {
        (Carrier::Power(kind), PortRole::EffortIn) => kind.canonical_effort_dimensions(),
        (Carrier::Power(kind), PortRole::FlowIn) => kind.canonical_flow_dimensions(),
        (Carrier::Heat, PortRole::EffortIn) => TEMPERATURE_DIMS,
        (Carrier::Heat, PortRole::FlowIn) => POWER_DIMS,
        // Signal ports currently carry no physical-unit declaration. Only a
        // dimensionless source can enter without discarding authored units.
        (Carrier::Signal, PortRole::SignalIn) => Dims::NONE,
        (_, PortRole::SignalOut) => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("cannot drive output-only signal port '{port_name}' with a source"),
            });
        }
        _ => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("port '{port_name}' has no supported scalar source input"),
            });
        }
    };
    if history_dims != expected_dims {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "source history dimensions {:?} do not match port '{port_name}' input dimensions {:?}",
                history_dims.0, expected_dims.0
            ),
        });
    }

    match (carrier, role) {
        (Carrier::Power(kind), PortRole::EffortIn)
            if boundary_backed && matches!(src.history, TimeHistory::Constant(_)) =>
        {
            let node_name = format!("source.{}", src.name);
            let node = graph.add_with_tangent_and_residual(
                &node_name,
                None,
                crate::elements::ControlledSource::effort(kind),
                SourceAccount::default(),
            )?;
            let src_port = graph.port(node, "p")?;
            let cmd_port = graph.port(node, "command")?;
            let (boundary_fn, events) = time_history_to_boundary(&src.history);
            graph
                .builder_mut()
                .scheduled_boundary(cmd_port, boundary_fn, events)?;
            graph.attach_common_flow(target_port, src_port, 1.0);
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: vec![node_name],
                parameter_sources,
            })
        }
        (Carrier::Power(kind), PortRole::EffortIn) => {
            // Attach a Force (effort source) to the target's common_flow hub.
            let waveform = time_history_to_waveform(&scope, &src.history)?;
            let node_name = format!("source.{}", src.name);
            let node = graph.add_with_tangent_and_residual(
                &node_name,
                None,
                Force::in_domain(kind, waveform),
                SourceAccount::default(),
            )?;
            let src_port = graph.port(node, "p")?;
            graph.attach_common_flow(target_port, src_port, 1.0);
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: vec![node_name],
                parameter_sources,
            })
        }
        (Carrier::Heat, PortRole::FlowIn)
            if boundary_backed && matches!(src.history, TimeHistory::Constant(_)) =>
        {
            let node_name = format!("source.{}", src.name);
            let node = graph.add_with_tangent_and_residual(
                &node_name,
                None,
                Heater::commanded(),
                SourceAccount::default(),
            )?;
            let src_port = graph.port(node, "heat")?;
            let cmd_port = graph.port(node, "command")?;
            let (boundary_fn, events) = time_history_to_boundary(&src.history);
            graph
                .builder_mut()
                .scheduled_boundary(cmd_port, boundary_fn, events)?;
            attach_source_heat(graph, catalog, entity, target_port, src_port);
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: vec![node_name],
                parameter_sources,
            })
        }
        (Carrier::Heat, PortRole::FlowIn) => {
            // A prescribed heater joins the body's existing thermal connections.
            let waveform = time_history_to_waveform(&scope, &src.history)?;
            let heater = Heater::new(waveform).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
            let node_name = format!("source.{}", src.name);
            let node = graph.add_with_tangent_and_residual(
                &node_name,
                None,
                heater,
                SourceAccount::default(),
            )?;
            let src_port = graph.port(node, "heat")?;
            attach_source_heat(graph, catalog, entity, target_port, src_port);
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: vec![node_name],
                parameter_sources,
            })
        }
        (_, PortRole::EffortIn | PortRole::FlowIn | PortRole::SignalIn) => {
            // Prescribe direct scheduled boundary on the target port.
            let (boundary_fn, events) = time_history_to_boundary(&src.history);
            graph
                .builder_mut()
                .scheduled_boundary(target_port, boundary_fn, events)?;
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: Vec::new(),
                parameter_sources,
            })
        }
        (_, PortRole::SignalOut) => Err(LoweringError::Invalid {
            item: scope,
            detail: format!("cannot drive output-only signal port '{port_name}' with a source"),
        }),
    }
}

/// Owner cells share an additive heat route with contacts, dissipative losses
/// and controlled heaters. Lumped heat capacities retain their effort junction.
fn attach_source_heat(
    graph: &mut LoweringGraph,
    catalog: &EntityCatalog,
    entity: EntityId,
    target: PortRef,
    source: PortRef,
) {
    if graph.resolve_entity_port(catalog, entity, "heat") == Some(target) {
        graph.add_heat_route(
            source,
            vec![(target, 1.0)],
            None,
            RouteTemperature::SinkEquivalent,
        );
    } else {
        graph.attach_common_effort(target, source, 1.0);
    }
}

fn record_time_history_provenance(
    scope: &str,
    history: &TimeHistory,
    recorder: &mut ProvenanceRecorder,
) -> Dims {
    match history {
        TimeHistory::Constant(v) => {
            recorder.record_declared_field("value", v.value, v.dims, scope, "history.constant");
            v.dims
        }
        TimeHistory::Harmonic {
            amplitude,
            frequency,
            phase,
            offset,
        } => {
            recorder.record_declared_field(
                "amplitude",
                amplitude.value,
                amplitude.dims,
                scope,
                "history.harmonic.amplitude",
            );
            recorder.record_declared_field(
                "frequency",
                frequency.value,
                FREQUENCY_DIMS,
                scope,
                "history.harmonic.frequency",
            );
            recorder.record_declared_field(
                "phase",
                phase.value,
                Dims::NONE,
                scope,
                "history.harmonic.phase",
            );
            recorder.record_declared_field(
                "offset",
                offset.value,
                offset.dims,
                scope,
                "history.harmonic.offset",
            );
            amplitude.dims
        }
        TimeHistory::PiecewiseLinear { knots } => {
            let dims = knots.first().map_or(Dims::NONE, |(_, v)| v.dims);
            for (idx, (t, v)) in knots.iter().enumerate() {
                recorder.record_declared_field(
                    format!("knot[{idx}].t"),
                    t.value,
                    TIME_DIMS,
                    scope,
                    format!("history.piecewise_linear.knots[{idx}].t"),
                );
                recorder.record_declared_field(
                    format!("knot[{idx}].v"),
                    v.value,
                    v.dims,
                    scope,
                    format!("history.piecewise_linear.knots[{idx}].v"),
                );
            }
            dims
        }
        TimeHistory::Step {
            t_switch,
            before,
            after,
        } => {
            recorder.record_declared_field(
                "t_switch",
                t_switch.value,
                TIME_DIMS,
                scope,
                "history.step.t_switch",
            );
            recorder.record_declared_field(
                "before",
                before.value,
                before.dims,
                scope,
                "history.step.before",
            );
            recorder.record_declared_field(
                "after",
                after.value,
                after.dims,
                scope,
                "history.step.after",
            );
            before.dims
        }
    }
}

fn time_history_to_waveform(scope: &str, history: &TimeHistory) -> Result<Waveform, LoweringError> {
    let err = |source| LoweringError::Element {
        item: scope.to_owned(),
        source,
    };
    match history {
        TimeHistory::Constant(v) => Waveform::constant(v.value).map_err(err),
        TimeHistory::Harmonic {
            amplitude,
            frequency,
            phase,
            offset,
        } => {
            Waveform::sine(amplitude.value, frequency.value, phase.value, offset.value).map_err(err)
        }
        TimeHistory::PiecewiseLinear { knots } => {
            let table: Vec<(f64, f64)> = knots.iter().map(|(t, v)| (t.value, v.value)).collect();
            Waveform::table(table).map_err(err)
        }
        TimeHistory::Step {
            t_switch,
            before,
            after,
        } => {
            // The run starts at zero. A switch at zero has already happened;
            // otherwise the held waveform preserves the declared jump and lets
            // the source's ordinary event negotiation end a step at its time.
            if t_switch.value == 0.0 {
                Waveform::constant(after.value).map_err(err)
            } else {
                Waveform::held_table(vec![(0.0, before.value), (t_switch.value, after.value)])
                    .map_err(err)
            }
        }
    }
}

fn time_history_to_boundary(history: &TimeHistory) -> (crate::BoundaryFn, Vec<f64>) {
    let cloned = history.clone();
    let events = match &cloned {
        TimeHistory::Constant(_) | TimeHistory::Harmonic { .. } => Vec::new(),
        TimeHistory::PiecewiseLinear { knots } => knots.iter().map(|(t, _)| t.value).collect(),
        TimeHistory::Step { t_switch, .. } => vec![t_switch.value],
    };
    let func: crate::BoundaryFn = Box::new(move |t_s: f64, dt_s: f64, out: &mut [f64]| {
        let val = evaluate_time_history(&cloned, t_s + 0.5 * dt_s);
        out.fill(val);
    });
    (func, events)
}

fn evaluate_time_history(history: &TimeHistory, t_s: f64) -> f64 {
    match history {
        TimeHistory::Constant(v) => v.value,
        TimeHistory::Harmonic {
            amplitude,
            frequency,
            phase,
            offset,
        } => {
            offset.value + amplitude.value * (2.0 * PI * frequency.value * t_s + phase.value).sin()
        }
        TimeHistory::PiecewiseLinear { knots } => {
            if t_s <= knots[0].0.value {
                return knots[0].1.value;
            }
            let last = knots.len() - 1;
            if t_s >= knots[last].0.value {
                return knots[last].1.value;
            }
            for pair in knots.windows(2) {
                let (t0, v0) = (pair[0].0.value, pair[0].1.value);
                let (t1, v1) = (pair[1].0.value, pair[1].1.value);
                if t_s <= t1 {
                    let frac = (t_s - t0) / (t1 - t0);
                    return v0 + frac * (v1 - v0);
                }
            }
            knots[last].1.value
        }
        TimeHistory::Step {
            t_switch,
            before,
            after,
        } => {
            if t_s < t_switch.value {
                before.value
            } else {
                after.value
            }
        }
    }
}

// ============================================================================
// Built-In Kernel Defaults (Lumped Mechanics, Thermal, Contacts, Joints, Acoustic)
// ============================================================================

/// Populate `registry` with the composition kernel's default lumped constructors
/// and acoustic family adapters, failing if any underlying Component lacks a
/// validated row in `registry.oracle_table()`.
///
/// # Errors
/// Returns [`LoweringError::MissingOracleRow`] if any default kernel Component
/// is absent from the oracle table or marked non-validatable.
#[allow(clippy::too_many_lines)] // Declarative table of default kernel constructors.
pub fn try_register_kernel_defaults(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    const MASS: &str = "fs_system::elements::Mass";
    const HEAT_CAP: &str = "fs_system::elements::HeatCapacity";
    const COND: &str = "fs_system::elements::Conductance";
    const COND_MAT: &str = "fs_system::elements::conductance_matrix::ConductanceMatrix";
    const SPRING: &str = "fs_system::elements::Spring";
    const DAMPER: &str = "fs_system::elements::Damper";
    const SLIDER: &str = "fs_system::elements::slider::Slider";
    const FORCE: &str = "fs_system::elements::Force";
    const HEATER: &str = "fs_system::elements::Heater";
    const FLOW_SRC: &str = "fs_system::elements::FlowSource";
    const STORAGE: &str = "fs_system::elements::Storage";
    const CTRL: &str = "fs_system::elements::sampled_controller::SampledController";
    const LIMITER: &str = "fs_system::elements::signal_limiter::SignalLimiter";
    const LOOKUP: &str = "fs_system::elements::lookup_signal::LookupSignal";
    const CTRL_SRC: &str = "fs_system::elements::controlled_source::ControlledSource";

    // Pre-check all kernel Components before mutating `registry` so a refusal
    // leaves the registry completely unchanged, and record direct builtins for
    // subsequent `verify_registered_oracles()` audits.
    for required in [
        MASS, HEAT_CAP, COND, COND_MAT, SPRING, DAMPER, SLIDER, FORCE, HEATER, FLOW_SRC, STORAGE,
        CTRL, LIMITER, LOOKUP, CTRL_SRC,
    ] {
        registry.oracle_table().require_validated(required)?;
    }
    registry.check_and_record_components(
        "builtins:kernel".to_owned(),
        &[FORCE, HEATER, FLOW_SRC, CTRL, LIMITER, LOOKUP, CTRL_SRC],
    )?;

    // 1. RigidBody + {Mechanics} + Lumped (translational mass or gear inertia).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::RigidBody,
            [PhysicsDomain::Mechanics],
            FidelityRungKind::Lumped,
        ),
        &[MASS],
        lower_lumped_rigid_body,
    )?;

    // 2. RigidBody + {Mechanics, Thermal} + Lumped (coupled mass + heat capacity).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::RigidBody,
            [PhysicsDomain::Mechanics, PhysicsDomain::Thermal],
            FidelityRungKind::Lumped,
        ),
        &[MASS, HEAT_CAP],
        lower_lumped_rigid_thermal_body,
    )?;

    // 3. Solid + {Thermal} + Lumped (lumped thermal body).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::Solid,
            [PhysicsDomain::Thermal],
            FidelityRungKind::Lumped,
        ),
        &[HEAT_CAP],
        lower_lumped_thermal_solid,
    )?;

    // 3b. Solid + {Thermal} + OneDField (1-cell 1-D steady conductance).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::Solid,
            [PhysicsDomain::Thermal],
            FidelityRungKind::OneDField,
        ),
        &[COND],
        lower_one_d_thermal_conductance,
    )?;

    // 4. SpringBeam + {Mechanics} + Lumped (axial or spiral torsional spring).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::SpringBeam,
            [PhysicsDomain::Mechanics],
            FidelityRungKind::Lumped,
        ),
        &[SPRING],
        lower_lumped_spring_beam,
    )?;

    // 4b. DrivenBody + {Mechanics} + Lumped (stationary chassis or velocity-driven FlowSource).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::DrivenBody,
            [PhysicsDomain::Mechanics],
            FidelityRungKind::Lumped,
        ),
        &[FLOW_SRC],
        lower_lumped_driven_frame,
    )?;

    // 5. Joints: Prismatic, Revolute, Fixed.
    registry.register_joint_verified(
        JointKind::Prismatic,
        &[SPRING, DAMPER, FORCE],
        lower_prismatic_joint,
    )?;
    registry.register_joint_verified(
        JointKind::Revolute,
        &[SPRING, DAMPER, FORCE],
        lower_revolute_joint,
    )?;
    registry.register_joint_verified(
        JointKind::Fixed,
        &[SPRING, DAMPER, FORCE],
        lower_fixed_joint,
    )?;

    // 6. Gear mesh: involute-gear-mesh.
    registry.register_gear_mesh_verified(
        "involute-gear-mesh",
        &[SPRING],
        lower_involute_gear_mesh,
    )?;

    // 7. Card-bound interfaces.
    let tc = InterfaceKindTag::ThermalContact;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(tc, "thermal-conductance"),
        &[COND, COND_MAT],
        |c, g| lower_thermal_interface(c, g, false),
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(tc, "thermal-contact-resistance"),
        &[COND, COND_MAT],
        |c, g| lower_thermal_interface(c, g, true),
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(tc, THERMAL_RADIATION_FAMILY),
        &[COND_MAT],
        radiation::lower,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, "viscous-damper"),
        &[DAMPER],
        lower_viscous_damper_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, SHEAR_FILM_FAMILY),
        &[DAMPER],
        lower_lumped_shear_film_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, "kelvin-voigt"),
        &[SPRING, DAMPER],
        lower_kelvin_voigt_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, "dry-friction"),
        &[SLIDER],
        lower_dry_friction_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::Glue, "elastic-glue"),
        &[SPRING],
        lower_elastic_glue_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::PowerPort, "power-bond"),
        &[],
        lower_power_bond_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::NormalLoad, NORMAL_LOAD_FAMILY),
        &[],
        lower_normal_load,
    )?;

    // 8. AcousticAssembly family entries (Do 5).
    registry.register_acoustic_family_verified(
        "string",
        &[MASS, SPRING, DAMPER],
        lower_acoustic_string_family,
    )?;
    registry.register_acoustic_family_verified(
        "plate",
        &[MASS, SPRING, DAMPER],
        lower_acoustic_plate_family,
    )?;
    registry.register_acoustic_family_verified(
        "duct",
        &[MASS, DAMPER],
        lower_acoustic_duct_family,
    )?;
    registry.register_acoustic_family_verified(
        "cavity",
        &[STORAGE],
        lower_acoustic_cavity_family,
    )?;
    Ok(())
}

/// Populate `registry` with the composition kernel's default lumped constructors
/// and acoustic family adapters.
///
/// # Panics
/// Panics if `registry.oracle_table()` is missing a validated row for any
/// default kernel Component. Use [`try_register_kernel_defaults`] to handle
/// oracle refusals fallibly.
pub fn register_kernel_defaults(registry: &mut LoweringRegistry) {
    try_register_kernel_defaults(registry)
        .expect("tracked component oracle table must cover all kernel default components");
}

fn lumped_initial_motion(
    part: &DraftPartDecl,
    scope: &str,
    rot: bool,
    rec: &mut ProvenanceRecorder,
) -> Result<Motion, LoweringError> {
    let Some(init) = &part.initial else {
        return Ok(Motion {
            position_m: 0.0,
            velocity_m_s: 0.0,
        });
    };
    let refuse = |field: &str, val: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!("lumped 1-DOF rigid body refuses non-zero {field} = {val}"),
    };
    let q = init.orientation;
    if !q[0].is_finite() || (q[0].abs() - 1.0).abs() > 1.0e-12 || q[1..].iter().any(|c| *c != 0.0) {
        return Err(refuse("initial.orientation", format!("{q:?}")));
    }
    let zero = |name: &str, vals: &[QtyAny], skip: Option<usize>| -> Result<(), LoweringError> {
        for (ax, qty) in vals.iter().enumerate() {
            if skip != Some(ax) && qty.value != 0.0 {
                return Err(refuse(
                    &format!("initial.{name}[{ax}]"),
                    qty.value.to_string(),
                ));
            }
        }
        Ok(())
    };
    if rot {
        zero("position", &init.position, None)?;
        zero("linear_velocity", &init.linear_velocity, None)?;
        zero("angular_velocity", &init.angular_velocity, Some(2))?;
        let wz = init.angular_velocity[2].value;
        rec.record_declared_field(
            "initial_angular_velocity_rad_s",
            wz,
            FREQUENCY_DIMS,
            scope,
            "initial.angular_velocity[2]",
        );
        return Ok(Motion {
            position_m: 0.0,
            velocity_m_s: wz,
        });
    }
    zero("position", &init.position, Some(0))?;
    zero("linear_velocity", &init.linear_velocity, Some(0))?;
    zero("angular_velocity", &init.angular_velocity, None)?;
    let (x, vx) = (init.position[0].value, init.linear_velocity[0].value);
    rec.record_declared_field(
        "initial_position_m",
        x,
        LENGTH_DIMS,
        scope,
        "initial.position[0]",
    );
    rec.record_declared_field(
        "initial_velocity_m_s",
        vx,
        VELOCITY_DIMS,
        scope,
        "initial.linear_velocity[0]",
    );
    Ok(Motion {
        position_m: x,
        velocity_m_s: vx,
    })
}

/// The unit axis and scope of the revolute joint whose child the part is, if
/// one is. A child of a second joint is refused by name: a lumped body has one
/// coordinate.
fn revolute_axis(
    ctx: &PartLoweringContext<'_>,
    scope: &str,
) -> Result<Option<([f64; 3], String)>, LoweringError> {
    let all = &ctx.draft.input().joints;
    let mut joints = all.iter().filter(|j| j.child == ctx.part.entity);
    let Some(first) = joints.clone().find(|j| j.kind == JointKind::Revolute) else {
        return Ok(None);
    };
    if let Some(other) = joints.find(|j| j.name != first.name) {
        let detail = format!(
            "the child of revolute joint `{}` is also the child of {} joint `{}`: a lumped \
             body has one coordinate",
            first.name,
            JointLoweringKey(other.kind).as_str(),
            other.name,
        );
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail,
        });
    }
    let length = first.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
    let n = first.axis.map(|a| a / length);
    Ok(Some((n, format!("joint:{}", first.name))))
}

/// The rotational `Mass` `rho n^T J n` of a revolute child of density and volume
const EXPANSION_RELATIVE_293K_PROPS: [&str; 2] = [
    "linear-expansion-relative-to-293k",
    "linear_expansion_relative_to_293k",
];
const YOUNG_MODULUS_PROPS: [&str; 2] = ["young-modulus", "young_modulus"];
const EXPANSION_REFERENCE_TEMP_K: f64 = 293.0;

fn resolve_card_property<'a>(card: &MaterialCard, names: &'a [&'a str]) -> Option<&'a str> {
    names
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

fn expansion_temperature_axis(card: &MaterialCard, prop: &str) -> Option<&'static str> {
    let list = card.claims().claims_for(prop);
    if list
        .iter()
        .any(|(_, c)| c.validity.bound("temperature").is_some())
    {
        Some("temperature")
    } else if list.iter().any(|(_, c)| c.validity.bound("T").is_some()) {
        Some("T")
    } else {
        None
    }
}

fn expansion_ref_at_293k(exp_ref: &MaterialRef, temp_axis: &str) -> MaterialRef {
    let mut ref_mat = exp_ref.clone();
    let ref_qty = fs_qty::QtyAny::new(EXPANSION_REFERENCE_TEMP_K, TEMPERATURE_DIMS);
    if let Some((_, q)) = ref_mat
        .query_point
        .iter_mut()
        .find(|(k, _)| k.name == temp_axis)
    {
        *q = ref_qty;
    } else {
        ref_mat.query_point.push((
            fs_scenario::assembly::ParameterKey::new(temp_axis, TEMPERATURE_DIMS),
            ref_qty,
        ));
    }
    ref_mat
}

/// Resolves the isotropic thermal length scale `lambda = (1 + eps(T)) / (1 + eps(293 K))`
/// from an explicit expansion material reference (`materials[1]`, `layer = Some(1)`) or from
/// `materials[0]` when its card carries a `linear-expansion-relative-to-293k` claim.
fn resolve_linear_expansion_scale(
    ctx: &PartLoweringContext<'_>,
    recorder: &mut ProvenanceRecorder,
    scope: &str,
    gen_label: &str,
) -> Result<Option<f64>, LoweringError> {
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail,
    };
    let (exp_ref, explicit) = match ctx.part.materials.as_slice() {
        [] => return Ok(None),
        [primary] => (primary, false),
        [_, exp] if exp.layer == Some(1) => (exp, true),
        [_, exp] => {
            return Err(inv(format!(
                "secondary material reference must declare expansion layer 1, got {:?}",
                exp.layer
            )));
        }
        other => {
            return Err(inv(format!(
                "lumped part accepts at most two material references (primary and expansion), \
                 got {}",
                other.len()
            )));
        }
    };
    let card = ctx
        .cards
        .material(&exp_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: scope.to_owned(),
            card_kind: "material",
            card_hash: exp_ref.card,
        })?;
    let Some(prop) = resolve_card_property(card, &EXPANSION_RELATIVE_293K_PROPS) else {
        if explicit {
            return Err(inv("declared :expansion-material card carries no finite \
                 `linear-expansion-relative-to-293k` claim"
                .to_owned()));
        }
        return Ok(None);
    };
    let temp_axis = expansion_temperature_axis(card, prop).ok_or_else(|| {
        inv(format!(
            "`{prop}` claim must declare a `temperature` or `T` validity axis"
        ))
    })?;
    let (eps_t, _) = recorder.query_material_property(
        scope,
        ctx.cards,
        exp_ref,
        prop,
        "linear_expansion",
        ctx.query_env(),
    )?;
    let ref_mat = expansion_ref_at_293k(exp_ref, temp_axis);
    let mut ref_env = ctx.query_env();
    ref_env.ambient_temp_k = EXPANSION_REFERENCE_TEMP_K;
    let (eps_ref, _) = recorder.query_material_property(
        scope,
        ctx.cards,
        &ref_mat,
        prop,
        "linear_expansion_reference",
        ref_env,
    )?;
    if eps_t.dims != Dims::NONE || eps_ref.dims != Dims::NONE {
        return Err(inv(format!(
            "`{prop}` must be dimensionless, got {:?} and {:?}",
            eps_t.dims.0, eps_ref.dims.0
        )));
    }
    let (num, den) = (1.0 + eps_t.value, 1.0 + eps_ref.value);
    if !num.is_finite() || !den.is_finite() || num <= 0.0 || den <= 0.0 {
        return Err(inv(format!(
            "`{prop}` yields non-positive length ratio (1 + {}) / (1 + {})",
            eps_t.value, eps_ref.value
        )));
    }
    let lambda = num / den;
    recorder.record_geometry_derived(
        "thermal_expansion_scale",
        lambda,
        Dims::NONE,
        ctx.geometry_fingerprint,
        gen_label,
        "lambda = (1 + linear_expansion(T)) / (1 + linear_expansion(293 K))",
    );
    Ok(Some(lambda))
}

/// `[rho, vol]` about the unit axis `n` of its joint `joint`: a primitive
/// solid (`Box`, `Cylinder`, or `Sphere`) whose principal inertia tensor `J`
/// about its centroidal pivot is closed-form along its body axes.
fn revolute_mass(
    ctx: &PartLoweringContext<'_>,
    [rho, vol]: [f64; 2],
    n: [f64; 3],
    scale: Option<f64>,
    joint: &str,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<Mass, LoweringError> {
    let (j, j_formula, j_scaled_formula) = match &ctx.part.geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            let [x, y, z] = [lx.value, ly.value, lz.value].map(|l| l * l);
            (
                [y + z, x + z, x + y].map(|s| vol * s / 12.0),
                "I = density * n^T J n, J = V diag(ly^2 + lz^2, lx^2 + lz^2, lx^2 + ly^2) / 12",
                "I = lambda^2 * density * n^T J n, J = V diag(ly^2 + lz^2, lx^2 + lz^2, lx^2 + ly^2) / 12",
            )
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
            let r2 = radius.value * radius.value;
            let h2 = height.value * height.value;
            let j_trans = vol * (3.0 * r2 + h2) / 12.0;
            let j_axial = 0.5 * vol * r2;
            (
                [j_trans, j_trans, j_axial],
                "I = density * n^T J n, J = V diag((3 r^2 + h^2)/12, (3 r^2 + h^2)/12, r^2/2)",
                "I = lambda^2 * density * n^T J n, J = V diag((3 r^2 + h^2)/12, (3 r^2 + h^2)/12, r^2/2)",
            )
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius }) => {
            let j_iso = 0.4 * vol * radius.value * radius.value;
            (
                [j_iso, j_iso, j_iso],
                "I = density * (2/5) V r^2",
                "I = lambda^2 * density * (2/5) V r^2",
            )
        }
        _ => {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: "a revolute child needs a box, cylinder, or sphere whose inertia about \
                         its centroid, its pivot, is closed-form"
                    .to_owned(),
            });
        }
    };
    for (i, n_i) in n.iter().enumerate() {
        let (name, field) = (format!("axis_unit[{i}]"), format!("axis[{i}]"));
        recorder.record_declared_field(name, *n_i, Dims::NONE, joint, field);
    }
    let base_inertia = rho * j.iter().zip(n).map(|(j, n)| j * n * n).sum::<f64>();
    let (inertia, inertia_formula) = match scale {
        Some(lambda) => (base_inertia * lambda * lambda, j_scaled_formula),
        None => (base_inertia, j_formula),
    };
    recorder.record_geometry_derived(
        "moment_of_inertia",
        inertia,
        INERTIA_DIMS,
        ctx.geometry_fingerprint,
        geometry_generator_label(&ctx.part.geometry),
        inertia_formula,
    );
    Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia).map_err(|source| {
        LoweringError::Element {
            item: scope.to_owned(),
            source,
        }
    })
}

/// Refuses a revolute joint whose parent turns: it is lowered only on a parent
/// that translates, which does not turn, or on the ground.
fn refuse_turning_parent(
    ctx: &JointLoweringContext<'_>,
    graph: &LoweringGraph,
    scope: &str,
) -> Result<(), LoweringError> {
    if graph.entity_port(ctx.joint.parent, "rotation").is_none() {
        return Ok(());
    }
    Err(LoweringError::Invalid {
        item: scope.to_owned(),
        detail: "its parent turns; a revolute joint is lowered only on a parent that \
                 translates or on the ground"
            .to_owned(),
    })
}

/// The start of a revolute child about its unit axis `n`: its orientation must
/// be a turn about `n`, `2 atan2(v . n, w)`, and its angular velocity must lie
/// along `n`. Its position is the pivot's place, not a coordinate, and it may
/// not translate.
/// The turn about the unit axis `n` of the start orientation `q` (`[w, x, y, z]`).
fn start_turn(q: [f64; 4], n: [f64; 3]) -> f64 {
    let v = [q[1], q[2], q[3]];
    let half = v.iter().zip(n).map(|(v, n)| v * n).sum::<f64>();
    2.0 * half.atan2(q[0])
}

fn revolute_initial_motion(
    init: &fs_scenario::assembly::draft::DraftInitialState,
    scope: &str,
    n: [f64; 3],
    rec: &mut ProvenanceRecorder,
) -> Result<Motion, LoweringError> {
    let refuse = |field: &str, val: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!(
            "a revolute child turns about its joint's axis only; it refuses {field} = {val}"
        ),
    };
    let along = |v: [f64; 3]| v.iter().zip(n).map(|(v, n)| v * n).sum::<f64>();
    let off = |v: [f64; 3], a: f64| v.iter().zip(n).any(|(v, n)| (v - a * n).abs() > 1.0e-12);
    let q = init.orientation;
    let half = along([q[1], q[2], q[3]]);
    if off([q[1], q[2], q[3]], half) {
        return Err(refuse("initial.orientation", format!("{q:?}")));
    }
    let omega = init.angular_velocity.map(|w| w.value);
    let spin = along(omega);
    if off(omega, spin) {
        return Err(refuse("initial.angular_velocity", format!("{omega:?}")));
    }
    if init.linear_velocity.iter().any(|v| v.value != 0.0) {
        let v = init.linear_velocity.map(|v| v.value);
        return Err(refuse("initial.linear_velocity", format!("{v:?}")));
    }
    let turn = start_turn(q, n);
    let (name, field) = ("initial_turn_rad", "initial.orientation");
    rec.record_declared_field(name, turn, Dims::NONE, scope, field);
    let (name, field) = ("initial_angular_velocity_rad_s", "initial.angular_velocity");
    rec.record_declared_field(name, spin, FREQUENCY_DIMS, scope, field);
    Ok(Motion {
        position_m: turn,
        velocity_m_s: spin,
    })
}

pub(crate) fn lumped_initial_temp(
    ctx: &PartLoweringContext<'_>,
    scope: &str,
    rec: &mut ProvenanceRecorder,
) -> f64 {
    let (t, src, field) = match ctx.part.initial.as_ref().and_then(|i| i.temperature) {
        Some(t) => (t.value, scope, "initial.temperature"),
        None => (
            ctx.ambient_temperature_k(),
            "environment",
            "ambient_temperature",
        ),
    };
    rec.record_declared_field("initial_temperature_k", t, TEMPERATURE_DIMS, src, field);
    t
}

fn gear_mass(
    ctx: &PartLoweringContext<'_>,
    rho: f64,
    scale: Option<f64>,
    scope: &str,
    gen_label: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<Mass, LoweringError> {
    let (i_over_rho, formula) =
        geometry_polar_inertia_over_rho(&ctx.part.geometry).ok_or_else(|| {
            LoweringError::Invalid {
                item: scope.to_owned(),
                detail: "cannot compute rotational inertia for gear geometry".to_owned(),
            }
        })?;
    let base = rho * i_over_rho;
    let (inertia, inertia_formula) = scale.map_or_else(
        || (base, formula.to_owned()),
        |lambda| (base * lambda * lambda, format!("({formula}) * lambda^2")),
    );
    recorder.record_geometry_derived(
        "moment_of_inertia",
        inertia,
        INERTIA_DIMS,
        ctx.geometry_fingerprint,
        gen_label,
        inertia_formula,
    );
    Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, inertia).map_err(|source| {
        LoweringError::Element {
            item: scope.to_owned(),
            source,
        }
    })
}

fn lower_lumped_rigid_body(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();
    let (rho, _) = ctx.query_material(&mut recorder, 0, "density", "density")?;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    let scale = resolve_linear_expansion_scale(ctx, &mut recorder, &scope, &gen_label)?;

    let mut turn_axis = None;
    let (component, node_name, port_name) = if let DraftGeometrySource::Gear(_) = &ctx.part.geometry
    {
        let comp = gear_mass(ctx, rho.value, scale, &scope, &gen_label, &mut recorder)?;
        (comp, ctx.part.name.clone(), "rotation")
    } else {
        let (vol, vol_formula) =
            geometry_volume_m3(&ctx.part.geometry).ok_or_else(|| LoweringError::Invalid {
                item: scope.clone(),
                detail: "lumped rigid body requires closed-form volume geometry".to_owned(),
            })?;
        let mass_kg = rho.value * vol;
        recorder.record_geometry_derived(
            "volume",
            vol,
            VOLUME_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            vol_formula,
        );
        let revolute = revolute_axis(ctx, &scope)?;
        let mass_formula = if revolute.is_some() {
            "mass = density * volume; it turns only, its parent does not carry it"
        } else {
            "mass = density * volume"
        };
        recorder.record_geometry_derived(
            "mass",
            mass_kg,
            MASS_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            mass_formula,
        );
        if let Some((n, joint)) = revolute {
            let comp = revolute_mass(
                ctx,
                [rho.value, vol],
                n,
                scale,
                &joint,
                &scope,
                &mut recorder,
            )?;
            turn_axis = Some(n);
            (comp, ctx.part.name.clone(), "rotation")
        } else {
            graph.record_mass(ctx, mass_kg);
            let comp = Mass::new(mass_kg).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
            (comp, ctx.part.name.clone(), "mechanics")
        }
    };

    let init = match (turn_axis, &ctx.part.initial) {
        (Some(n), Some(init)) => revolute_initial_motion(init, &scope, n, &mut recorder)?,
        _ => lumped_initial_motion(ctx.part, &scope, port_name == "rotation", &mut recorder)?,
    };
    let component = control::publish_if_sensed(ctx, component);
    let node =
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.part.entity), component, init)?;
    let p = graph.port(node, "p")?;
    graph.expose_port(ctx.part.entity, port_name, p);
    control::expose_signals(graph, ctx.part.entity, node);
    if port_name == "rotation" {
        graph.expose_port(ctx.part.entity, "mechanics", p);
    }

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_lumped_rigid_thermal_body(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();
    let (rho, _) = ctx.query_material(&mut recorder, 0, "density", "density")?;
    let (cp, _) = ctx.query_material(
        &mut recorder,
        0,
        "specific_heat_capacity",
        "specific_heat_capacity",
    )?;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    let _ = resolve_linear_expansion_scale(ctx, &mut recorder, &scope, &gen_label)?;
    let (vol, vol_formula) =
        geometry_volume_m3(&ctx.part.geometry).ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "lumped thermo-mechanical rigid body requires closed-form volume geometry"
                .to_owned(),
        })?;
    let mass_kg = rho.value * vol;
    let capacity_j_k = mass_kg * cp.value;

    recorder.record_geometry_derived(
        "volume",
        vol,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        vol_formula,
    );
    recorder.record_geometry_derived(
        "mass",
        mass_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "mass = density * volume",
    );
    recorder.record_geometry_derived(
        "heat_capacity",
        capacity_j_k,
        HEAT_CAPACITY_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "heat_capacity = mass * specific_heat_capacity",
    );
    graph.record_mass(ctx, mass_kg);
    let init = lumped_initial_motion(ctx.part, &scope, false, &mut recorder)?;
    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);

    let mech_name = format!("{}.mechanics", ctx.part.name);
    let therm_name = format!("{}.thermal", ctx.part.name);
    let mass = Mass::new(mass_kg).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let mass = control::publish_if_sensed(ctx, mass);
    let cap = HeatCapacity::new(capacity_j_k).map_err(|source| LoweringError::Element {
        item: scope,
        source,
    })?;
    let cap = control::publish_heat_if_sensed(ctx, cap);

    let mech_node =
        graph.add_with_tangent_and_residual(&mech_name, Some(ctx.part.entity), mass, init)?;
    let therm_node =
        graph.add_with_tangent_and_residual(&therm_name, Some(ctx.part.entity), cap, t_init)?;

    let mech_port = graph.port(mech_node, "p")?;
    let therm_port = graph.port(therm_node, "heat")?;
    graph.expose_port(ctx.part.entity, "mechanics", mech_port);
    graph.expose_port(ctx.part.entity, "thermal", therm_port);
    control::expose_signals(graph, ctx.part.entity, mech_node);
    control::expose_signals(graph, ctx.part.entity, therm_node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![mech_name, therm_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_lumped_thermal_solid(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();
    let (rho, _) = ctx.query_material(&mut recorder, 0, "density", "density")?;
    let (cp, _) = ctx.query_material(
        &mut recorder,
        0,
        "specific_heat_capacity",
        "specific_heat_capacity",
    )?;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    let (vol, vol_formula) =
        geometry_volume_m3(&ctx.part.geometry).ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "lumped thermal solid requires closed-form volume geometry".to_owned(),
        })?;
    let capacity_j_k = rho.value * vol * cp.value;

    recorder.record_geometry_derived(
        "volume",
        vol,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        vol_formula,
    );
    recorder.record_geometry_derived(
        "heat_capacity",
        capacity_j_k,
        HEAT_CAPACITY_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "heat_capacity = density * volume * specific_heat_capacity",
    );
    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);

    let cap = HeatCapacity::new(capacity_j_k).map_err(|source| LoweringError::Element {
        item: scope,
        source,
    })?;
    let cap = control::publish_heat_if_sensed(ctx, cap);
    let node =
        graph.add_with_tangent_and_residual(&ctx.part.name, Some(ctx.part.entity), cap, t_init)?;
    let port = graph.port(node, "heat")?;
    graph.expose_port(ctx.part.entity, "thermal", port);
    control::expose_signals(graph, ctx.part.entity, node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}

fn lower_one_d_thermal_conductance(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let inv = |detail| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    if *ctx.chosen_rung != (FidelityRung::OneDField { cells: 1 }) {
        return Err(inv(format!(
            "requires (one-d-field 1), got {:?}",
            ctx.chosen_rung
        )));
    }
    let DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) = &ctx.part.geometry
    else {
        let g = geometry_generator_label(&ctx.part.geometry);
        return Err(inv(format!("requires box geometry, got `{g}`")));
    };
    let prop = ctx
        .part
        .materials
        .first()
        .and_then(|m| ctx.cards.material(&m.card))
        .filter(|c| !c.claims().claims_for("thermal-conductivity").is_empty())
        .map_or("thermal_conductivity", |_| "thermal-conductivity");
    let mut rec = ProvenanceRecorder::default();
    let (k, _) = ctx.query_material(&mut rec, 0, prop, "thermal_conductivity")?;
    if k.dims != THERMAL_CONDUCTIVITY_DIMS {
        return Err(inv(format!(
            "conductivity needs W/(m*K), got {:?}",
            k.dims.0
        )));
    }
    let (aol, gf, gl) = (
        (ly.value * lz.value) / lx.value,
        ctx.geometry_fingerprint,
        "Primitive.Box.draft.v1",
    );
    let g_w_k = k.value * aol;
    rec.record_geometry_derived("area_over_length", aol, LENGTH_DIMS, gf, gl, "(ly*lz)/lx");
    rec.record_geometry_derived(
        "thermal_conductance",
        g_w_k,
        CONDUCTANCE_DIMS,
        gf,
        gl,
        "k*A/L",
    );
    let cond = Conductance::new(g_w_k).map_err(|source| LoweringError::Element {
        item: scope,
        source,
    })?;
    let node =
        graph.add_with_tangent_and_residual(&ctx.part.name, Some(ctx.part.entity), cond, ())?;
    let (pa, pb) = (graph.port(node, "a")?, graph.port(node, "b")?);
    graph.expose_port(ctx.part.entity, "a", pa);
    graph.expose_port(ctx.part.entity, "b", pb);
    graph.observers.insert(
        ctx.part.entity,
        Box::new(move |sys| sys.last_output(pa).first().copied().map(Observed::HeatRate)),
    );
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}

fn lower_lumped_spring_beam(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();
    let young_prop = ctx
        .part
        .materials
        .first()
        .and_then(|m| ctx.cards.material(&m.card))
        .and_then(|c| resolve_card_property(c, &YOUNG_MODULUS_PROPS))
        .unwrap_or("young_modulus");
    let (modulus, _) = ctx.query_material(&mut recorder, 0, young_prop, "young_modulus")?;
    if modulus.dims != PRESSURE_DIMS {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "`{young_prop}` requires Pa (kg/(m*s^2)), got {:?}",
                modulus.dims.0
            ),
        });
    }
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    let scale = resolve_linear_expansion_scale(ctx, &mut recorder, &scope, &gen_label)?;

    let spring = if let DraftGeometrySource::SpiralSpring(s) = &ctx.part.geometry {
        let factor = spiral_spring_stiffness_factor_m3(s);
        let (k_theta, formula) = match scale {
            Some(lambda) => (
                modulus.value * factor * lambda.powi(3),
                "k_theta = E * lambda^3 * blade_height * blade_thickness^3 / \
                 (12 * 2 * pi * r_mean * turns)",
            ),
            None => (
                modulus.value * factor,
                "k_theta = E * blade_height * blade_thickness^3 / (12 * 2 * pi * r_mean * turns)",
            ),
        };
        recorder.record_geometry_derived(
            "torsional_stiffness",
            k_theta,
            TORSIONAL_STIFFNESS_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            formula,
        );
        Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, k_theta, 0.0).map_err(
            |source| LoweringError::Element {
                item: scope.clone(),
                source,
            },
        )?
    } else {
        let (area_over_len, formula) = geometry_axial_area_over_length_m(&ctx.part.geometry)
            .ok_or_else(|| LoweringError::Invalid {
                item: scope.clone(),
                detail: "lumped spring_beam requires Box, Cylinder, Tube, or SpiralSpring geometry"
                    .to_owned(),
            })?;
        let (k, k_formula) = match scale {
            Some(lambda) => (
                modulus.value * area_over_len * lambda,
                format!("({formula}) * lambda"),
            ),
            None => (modulus.value * area_over_len, formula.to_owned()),
        };
        recorder.record_geometry_derived(
            "stiffness",
            k,
            STIFFNESS_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            k_formula,
        );
        Spring::new(k, 0.0).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?
    };

    let node =
        graph.add_with_tangent_and_residual(&ctx.part.name, Some(ctx.part.entity), spring, 0.0)?;
    let port_a = graph.port(node, "a")?;
    let port_b = graph.port(node, "b")?;
    graph.expose_port(ctx.part.entity, "a", port_a);
    graph.expose_port(ctx.part.entity, "b", port_b);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}

fn lower_lumped_driven_frame(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let (scope, mut rec) = (
        format!("part:{}", ctx.part.name),
        ProvenanceRecorder::default(),
    );
    let drives: Vec<_> = ctx.draft.input().sources.iter().enumerate().filter(|(_, s)| {
        matches!(&s.target, SourceTarget::Port { entity, port } if *entity == ctx.part.entity && port == "mechanics")
    }).collect();
    if drives.is_empty() {
        rec.record_declared_field(
            "prescribed_velocity_m_s",
            0.0,
            VELOCITY_DIMS,
            &scope,
            "driven_body.stationary_frame",
        );
        graph.mark_ground_entity(ctx.part.entity);
        let (property_receipts, parameter_sources) = rec.finish();
        return Ok(LoweredPartOutput {
            created_nodes: vec![],
            property_receipts,
            parameter_sources,
        });
    }
    if drives.len() > 1 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "driven body accepts at most one mechanics velocity source".into(),
        });
    }
    let (src_idx, src) = drives[0];
    let (src_scope, mut src_rec) = (
        format!("source:{}", src.name),
        ProvenanceRecorder::default(),
    );
    let dims = record_time_history_provenance(&src_scope, &src.history, &mut src_rec);
    if dims != VELOCITY_DIMS {
        return Err(LoweringError::Invalid {
            item: src_scope,
            detail: format!(
                "driven body velocity source needs dims [1,0,-1,0,0,0], got {:?}",
                dims.0
            ),
        });
    }
    let wf = time_history_to_waveform(&src_scope, &src.history)?;
    let v0 = evaluate_time_history(&src.history, 0.0);
    rec.record_declared_field(
        "initial_velocity_m_s",
        v0,
        VELOCITY_DIMS,
        &src_scope,
        "driven_body.velocity_t0",
    );
    let node = graph.add_with_tangent_and_residual(
        &ctx.part.name,
        Some(ctx.part.entity),
        FlowSource::new(wf).publishing(),
        SourceAccount::default(),
    )?;
    graph.expose_port(ctx.part.entity, "mechanics", graph.port(node, "p")?);
    graph.expose_port(ctx.part.entity, "span", graph.port(node, "span")?);
    let (_, src_params) = src_rec.finish();
    graph.consumed_sources.insert(
        src_idx,
        SourceLoweringReceipt {
            source_name: src.name.clone(),
            target_description: format!("{}.mechanics", ctx.part.entity.token()),
            created_nodes: vec![ctx.part.name.clone()],
            parameter_sources: src_params,
        },
    );
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}

fn lower_prismatic_joint(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredJointOutput, LoweringError> {
    lower_1dof_joint(
        ctx,
        graph,
        PortKind::MechanicalForceVelocity,
        "mechanics",
        STIFFNESS_DIMS,
        DAMPING_DIMS,
    )
}

fn lower_revolute_joint(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredJointOutput, LoweringError> {
    lower_1dof_joint(
        ctx,
        graph,
        PortKind::RotationalTorqueAngularVelocity,
        "rotation",
        TORSIONAL_STIFFNESS_DIMS,
        TORSIONAL_DAMPING_DIMS,
    )
}

fn lower_fixed_joint(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredJointOutput, LoweringError> {
    let scope = format!("joint:{}", ctx.joint.name);
    let stiffness = ctx.joint.stiffness.ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail:
            "lumped fixed joint requires explicit finite stiffness to realize as a compliant tie"
                .to_owned(),
    })?;
    if stiffness.value <= 0.0 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "lumped fixed joint requires positive stiffness to realize as a compliant tie"
                .to_owned(),
        });
    }
    lower_1dof_joint(
        ctx,
        graph,
        PortKind::MechanicalForceVelocity,
        "mechanics",
        STIFFNESS_DIMS,
        DAMPING_DIMS,
    )
}

/// The extension a joint's spring starts at: zero, unloaded at the child's start, unless the
/// joint declares a `rest`, where it is the rest less the child's start turn (the extension
/// falls as the child turns on). The draft admits a rest on a revolute joint with a positive
/// stiffness only.
fn spring_start(ctx: &JointLoweringContext<'_>, scope: &str, rec: &mut ProvenanceRecorder) -> f64 {
    let Some(rest) = ctx.joint.rest else {
        return 0.0;
    };
    rec.record_declared_field("rest", rest.value, Dims::NONE, scope, "rest");
    let parts = &ctx.draft.input().parts;
    let child = parts.iter().find(|p| p.entity == ctx.joint.child);
    let length = ctx.joint.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
    let n = ctx.joint.axis.map(|a| a / length);
    let start = child.and_then(|p| p.initial.as_ref());
    rest.value - start.map_or(0.0, |init| start_turn(init.orientation, n))
}

fn lower_1dof_joint(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
    domain: PortKind,
    preferred_port: &str,
    stiffness_dims: Dims,
    damping_dims: Dims,
) -> Result<LoweredJointOutput, LoweringError> {
    let scope = format!("joint:{}", ctx.joint.name);
    if ctx.joint.limits.is_some() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "joint travel limits require a contact/stop law; the lumped joint does not implement them"
                .to_owned(),
        });
    }
    for (field, value, expected) in [
        ("stiffness", ctx.joint.stiffness, stiffness_dims),
        ("damping", ctx.joint.damping, damping_dims),
    ] {
        if let Some(value) = value
            && value.dims != expected
        {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "{field} dimensions {:?} do not match {} joint dimensions {:?}",
                    value.dims.0,
                    JointLoweringKey(ctx.joint.kind).as_str(),
                    expected.0,
                ),
            });
        }
    }
    if ctx.joint.kind == JointKind::Prismatic {
        let unit = |joint: &JointDecl| {
            let length = joint.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
            joint.axis.map(|a| a / length)
        };
        let axis = unit(ctx.joint);
        for other in
            ctx.draft.input().joints.iter().filter(|joint| {
                joint.child == ctx.joint.child && joint.kind == JointKind::Prismatic
            })
        {
            if other.frame != ctx.joint.frame
                || axis
                    .iter()
                    .zip(unit(other))
                    .any(|(a, b)| (a - b).abs() > 8.0 * f64::EPSILON)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "another prismatic joint `{}` of this child has a different oriented axis or frame; a lumped body moves along one axis",
                        other.name,
                    ),
                });
            }
        }
    }
    let mut recorder = ProvenanceRecorder::default();
    let mut created_nodes = Vec::new();
    let root = ctx.draft.input().root;

    let child_port = graph
        .entity_port(ctx.joint.child, preferred_port)
        .or_else(|| graph.entity_port(ctx.joint.child, "mechanics"))
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.joint.child,
            port: preferred_port.to_owned(),
        })?;
    let mut parent_port = if ctx.joint.parent == root {
        None
    } else {
        Some(
            graph
                .entity_port(ctx.joint.parent, preferred_port)
                .or_else(|| graph.entity_port(ctx.joint.parent, "mechanics"))
                .ok_or_else(|| LoweringError::MissingPort {
                    item: scope.clone(),
                    entity: ctx.joint.parent,
                    port: preferred_port.to_owned(),
                })?,
        )
    };
    if ctx.joint.kind == JointKind::Revolute {
        // A parent that translates does not turn: the far end is the ground.
        refuse_turning_parent(ctx, graph, &scope)?;
        parent_port = None;
    }

    if let Some(k) = ctx.joint.stiffness
        && k.value > 0.0
    {
        recorder.record_declared_field("stiffness", k.value, stiffness_dims, &scope, "stiffness");
        let spring =
            Spring::in_domain(domain, k.value, 0.0).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
        let suffix = if ctx.joint.kind == JointKind::Fixed {
            "tie"
        } else {
            "spring"
        };
        let name = format!("joint.{}.{suffix}", ctx.joint.name);
        let stretch = spring_start(ctx, &scope, &mut recorder);
        let node = graph.add_with_tangent_and_residual(&name, None, spring, stretch)?;
        let a = graph.port(node, "a")?;
        let b = graph.port(node, "b")?;
        graph.attach_common_flow(child_port, a, 1.0);
        match parent_port {
            Some(p) => graph.attach_common_flow(p, b, 1.0),
            None => graph.bind_zero_boundary(b),
        }
        created_nodes.push(name);
    }

    if let Some(c) = ctx.joint.damping
        && c.value > 0.0
    {
        recorder.record_declared_field("damping", c.value, damping_dims, &scope, "damping");
        let damper =
            Damper::in_domain(domain, c.value).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
        let name = format!("joint.{}.damper", ctx.joint.name);
        let node = graph.add_with_tangent_and_residual(&name, None, damper, ())?;
        let a = graph.port(node, "a")?;
        let b = graph.port(node, "b")?;
        let heat = graph.port(node, "heat")?;
        graph.attach_common_flow(child_port, a, 1.0);
        match parent_port {
            Some(p) => graph.attach_common_flow(p, b, 1.0),
            None => graph.bind_zero_boundary(b),
        }
        route_dissipated_heat(
            graph,
            &ctx.draft.input().catalog,
            root,
            heat,
            ctx.joint.child,
            (ctx.joint.parent != root).then_some(ctx.joint.parent),
            ctx.draft.input().environment.base.ambient_temperature.value,
            &scope,
            &mut recorder,
        )?;
        created_nodes.push(name);
    }

    mount_spring(ctx, graph, child_port, parent_port, &scope, &mut recorder)?;

    if ctx.joint.kind == JointKind::Prismatic
        && let Some(name) = lower_weight(ctx, graph, child_port, &scope, &mut recorder)?
    {
        created_nodes.push(name);
    }

    if created_nodes.is_empty() && ctx.joint.spring.is_none() {
        // The free coordinate still needs a terminated effort input when no
        // source or interface drives it. A zero-effort member is additive, so
        // later declared sources join the same hub without being overwritten.
        let value = Waveform::constant(0.0).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let name = format!("joint.{}.free", ctx.joint.name);
        let node = graph.add_with_tangent_and_residual(
            &name,
            None,
            Force::in_domain(domain, value),
            SourceAccount::default(),
        )?;
        let port = graph.port(node, "p")?;
        graph.attach_common_flow(child_port, port, 1.0);
        recorder.record_declared_field(
            "free_effort",
            0.0,
            domain.canonical_effort_dimensions(),
            &scope,
            "unconstrained coordinate: no spring, damping or weight",
        );
        created_nodes.push(name);
    }

    let (_, parameter_sources) = recorder.finish();
    Ok(LoweredJointOutput {
        created_nodes,
        parameter_sources,
    })
}

/// Binds the spring part a joint mounts, if any: its end `a` to the child's port and its
/// end `b` to the parent's, or to the ground. The part's own lowering made the spring.
fn mount_spring(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
    child_port: PortRef,
    parent_port: Option<PortRef>,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<(), LoweringError> {
    let Some(spring) = ctx.joint.spring else {
        return Ok(());
    };
    recorder.record_declared_field("mounted_spring", 1.0, Dims::NONE, scope, "spring");
    let end = |p: &str| {
        graph
            .entity_port(spring, p)
            .ok_or_else(|| LoweringError::MissingPort {
                item: scope.to_owned(),
                entity: spring,
                port: p.to_owned(),
            })
    };
    let (sa, sb) = (end("a")?, end("b")?);
    graph.attach_common_flow(child_port, sa, 1.0);
    match parent_port {
        Some(p) => graph.attach_common_flow(p, sb, 1.0),
        None => graph.bind_zero_boundary(sb),
    }
    Ok(())
}

/// The weight of a prismatic joint's child: the constant force `m (g . n)` on
/// its port, `m` its recorded mass, `g` the environment's gravity and `n` the
/// joint's unit axis. `None` when `g . n = 0`, or when an earlier prismatic
/// joint gave the child the same `g . n`: a child is weighed once.
fn lower_weight(
    ctx: &JointLoweringContext<'_>,
    graph: &mut LoweringGraph,
    child_port: PortRef,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<Option<String>, LoweringError> {
    let gravity = &ctx.draft.input().environment.base.gravity;
    let length = ctx.joint.axis.iter().map(|a| a * a).sum::<f64>().sqrt();
    let unit = ctx.joint.axis.map(|a| a / length);
    let along: f64 = gravity.iter().zip(unit).map(|(g, n)| g.value * n).sum();
    let refuse = |detail: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail,
    };
    if let Some(&earlier) = graph.weighed.get(&ctx.joint.child) {
        // Two scalings of one axis may round their unit vectors apart.
        if (earlier - along).abs() <= 4.0 * f64::EPSILON * earlier.abs().max(along.abs()) {
            return Ok(None);
        }
        return Err(refuse(format!(
            "another prismatic joint of this child has g . n = {earlier} m/s^2 and this one \
             {along} m/s^2: a lumped body moves along one axis; give its joints one axis"
        )));
    }
    graph.weighed.insert(ctx.joint.child, along);
    if along == 0.0 {
        return Ok(None);
    }
    let Some((mass_kg, fingerprint, generator)) = graph.masses.get(&ctx.joint.child).cloned()
    else {
        return Err(refuse(format!(
            "gravity has {along} m/s^2 along this joint's axis, but the child's constructor \
             recorded no translational mass to weigh; turn the axis normal to gravity or \
             lower the child as a translational lumped rigid body"
        )));
    };
    for (axis, (g, n)) in gravity.iter().zip(unit).enumerate() {
        let g_name = format!("gravity[{axis}]");
        recorder.record_declared_field(&g_name, g.value, g.dims, "environment", &g_name);
        let n_name = format!("axis_unit[{axis}]");
        recorder.record_declared_field(n_name, n, Dims::NONE, scope, format!("axis[{axis}]"));
    }
    let weight_n = mass_kg * along;
    let mass_formula = "mass = density * volume";
    let formula = "weight = mass * dot(gravity, axis_unit), axis_unit = axis / |axis|";
    let record = |r: &mut ProvenanceRecorder, name: &str, value, dims, formula: &str| {
        r.record_geometry_derived(name, value, dims, fingerprint, &generator, formula);
    };
    record(recorder, "mass", mass_kg, MASS_DIMS, mass_formula);
    record(recorder, "weight", weight_n, FORCE_DIMS, formula);
    let force = Waveform::constant(weight_n).map_err(|source| LoweringError::Element {
        item: scope.to_owned(),
        source,
    })?;
    let name = format!("joint.{}.weight", ctx.joint.name);
    let account = SourceAccount::default();
    let node = graph.add_with_tangent_and_residual(&name, None, Force::new(force), account)?;
    let p = graph.port(node, "p")?;
    graph.attach_common_flow(child_port, p, 1.0);
    Ok(Some(name))
}

/// An involute mesh between two gear rotors: a torsional spring with the
/// card's `mesh_stiffness` [N m/rad], referred to the driver's shaft. The
/// driver joins it at one and the driven gear at `1 / ratio = -z_driven /
/// z_driver`, so with a stiff mesh the driven gear turns at `ratio =
/// -z_driver / z_driven` of the driver's speed (the receipt's ratio) and
/// takes `z_driven / z_driver` of its torque.
fn lower_involute_gear_mesh(
    ctx: &GearMeshLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredGearMeshOutput, LoweringError> {
    let scope = format!("gear_mesh:{}", ctx.mesh.name);
    let mut recorder = ProvenanceRecorder::default();
    let ratio = -(f64::from(ctx.mesh.teeth_driver) / f64::from(ctx.mesh.teeth_driven));
    recorder.record_declared_field(
        "teeth_driver",
        f64::from(ctx.mesh.teeth_driver),
        Dims::NONE,
        &scope,
        "teeth_driver",
    );
    recorder.record_declared_field(
        "teeth_driven",
        f64::from(ctx.mesh.teeth_driven),
        Dims::NONE,
        &scope,
        "teeth_driven",
    );
    recorder.record_declared_field(
        "center_distance",
        ctx.mesh.center_distance.value,
        LENGTH_DIMS,
        &scope,
        "center_distance",
    );

    let driver_port = graph
        .entity_port(ctx.mesh.driver, "rotation")
        .or_else(|| graph.entity_port(ctx.mesh.driver, "mechanics"))
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.mesh.driver,
            port: "rotation".to_owned(),
        })?;
    let driven_port = graph
        .entity_port(ctx.mesh.driven, "rotation")
        .or_else(|| graph.entity_port(ctx.mesh.driven, "mechanics"))
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.mesh.driven,
            port: "rotation".to_owned(),
        })?;

    let (k_mesh, _) = recorder.query_interface_property(
        &scope,
        ctx.card,
        &[],
        "mesh_stiffness",
        "mesh_stiffness",
        MatDbQueryEnv {
            ambient_temp_k: ctx.draft.input().environment.base.ambient_temperature.value,
            ambient_pressure_pa: ctx.draft.input().environment.base.ambient_pressure.value,
            policy: ctx.selection_policy,
        },
    )?;
    if k_mesh.dims != TORSIONAL_STIFFNESS_DIMS {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "mesh_stiffness must be torsional, referred to the driver's shaft [N m/rad]; \
                 the card states dims {:?}",
                k_mesh.dims
            ),
        });
    }

    // Compliant gear mesh, power cancelling across the teeth: the driven
    // gear's speed is referred to the driver's shaft by 1 / ratio.
    let spring = Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, k_mesh.value, 0.0)
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
    let name = format!("gear_mesh.{}.compliance", ctx.mesh.name);
    let node = graph.add_with_tangent_and_residual(&name, None, spring, 0.0)?;
    let a = graph.port(node, "a")?;
    let b = graph.port(node, "b")?;
    graph.attach_common_flow(driver_port, a, 1.0);
    graph.attach_common_flow(driven_port, b, 1.0 / ratio);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredGearMeshOutput {
        ratio,
        created_nodes: vec![name],
        property_receipts,
        parameter_sources,
    })
}

/// A `thermal-conductance` card's G [W/K], or `A/R''` of a resistance card at
/// `:area`, recorded in `rec`: the kernel's card-only lumped contact.
pub(crate) fn query_thermal_conductance(
    scope: &str,
    rec: &mut ProvenanceRecorder,
    entry: &InterfaceCardEntry,
    state: &[(fs_scenario::assembly::ParameterKey, fs_qty::QtyAny)],
    resistance_law: bool,
    env: MatDbQueryEnv,
) -> Result<(f64, PropertyUsageReceipt), LoweringError> {
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d.to_owned(),
    };
    let (area, prop) = if resistance_law {
        let a = state
            .iter()
            .find(|(k, _)| k.name == "area")
            .filter(|(_, q)| q.dims == AREA_DIMS && q.value.is_finite() && q.value > 0.0)
            .ok_or_else(|| inv("thermal-contact-resistance requires positive :area [m^2]"))?;
        (Some(a.1.value), "area-specific-thermal-contact-resistance")
    } else {
        (None, "thermal_conductance")
    };
    let (s, receipt) = rec.query_interface_property(scope, entry, state, prop, prop, env)?;
    let Some(a) = area else {
        if s.dims != CONDUCTANCE_DIMS {
            return Err(inv("thermal_conductance must have dimensions [W/K]"));
        }
        return Ok((s.value, receipt));
    };
    let g = a / s.value;
    if s.dims != CONTACT_RESISTANCE_DIMS || s.value <= 0.0 || !g.is_finite() {
        return Err(inv("contact resistance must be positive [m^2*K/W]"));
    }
    rec.record_declared_field("area", a, AREA_DIMS, scope, "state.area");
    rec.record_declared_field("thermal_conductance", g, CONDUCTANCE_DIMS, scope, "A/R''");
    Ok((g, receipt))
}

fn wire_thermal_ends(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
    recorder: &mut ProvenanceRecorder,
    ports: [PortRef; 2],
    scope: &str,
) -> Result<(), LoweringError> {
    let (cat, root, t_amb) = (
        &ctx.draft.input().catalog,
        ctx.draft.input().root,
        ctx.ambient_temperature_k(),
    );
    let resolve = |feat| {
        if let Some(p) = graph.resolve_entity_port(cat, feat, "thermal") {
            Ok(Some((p, false)))
        } else if let Some(p) = graph.resolve_entity_port(cat, feat, "heat") {
            // Owner cells receive summed heat through routes. Keeping this
            // connection a route lets contacts share a cell with dissipation
            // already delivered by a bushing's declared HeatRoute.
            Ok(Some((p, true)))
        } else if graph.is_ground_feature(cat, feat, root) {
            Ok(None)
        } else {
            Err(LoweringError::MissingPort {
                item: scope.to_owned(),
                entity: feat,
                port: "thermal".to_owned(),
            })
        }
    };
    let (pa, pb) = (
        resolve(ctx.interface.feature_a)?,
        resolve(ctx.interface.feature_b)?,
    );
    if pa.is_none() && pb.is_none() {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "thermal interface cannot connect two ground features".to_owned(),
        });
    }
    for (target, port) in [(pa, ports[0]), (pb, ports[1])] {
        if let Some((t, routed)) = target {
            if routed {
                graph.add_heat_route(port, vec![(t, 1.0)], None, RouteTemperature::SinkEquivalent);
            } else {
                graph.attach_common_effort(t, port, 1.0);
            }
        } else {
            recorder.record_declared_field(
                "ambient_bath_temperature_k",
                t_amb,
                TEMPERATURE_DIMS,
                "environment",
                "ambient_temperature",
            );
            graph.add_heat_route(
                port,
                Vec::new(),
                Some(ambient_heat_sink(scope, t_amb)?),
                RouteTemperature::Fixed(t_amb),
            );
        }
    }
    Ok(())
}

fn lower_thermal_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
    resistance_law: bool,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "thermal-conductance requires an InterfaceSystemCard".to_owned(),
        });
    };
    let (state, third_body) = match &ctx.interface.kind {
        DraftInterfaceKind::ThermalContact {
            state, third_body, ..
        } => (state.as_slice(), third_body.as_ref()),
        _ => (&[][..], None),
    };
    let (mut recorder, env) = (ProvenanceRecorder::default(), ctx.query_env());
    let (mut g_eff, reference) =
        query_thermal_conductance(&scope, &mut recorder, entry, state, resistance_law, env)?;
    let live = thermal_contact::bind(ctx, entry, &reference, resistance_law, &mut recorder)?;
    let mut series_conductance = None;
    if let Some(tb) = third_body {
        // Optional third-body TIM contributes series thermal resistance when
        // thermal_conductivity is present on the third-body card.
        let (k_tim, _) = recorder.query_third_body_property(
            &scope,
            ctx.cards,
            tb,
            "thermal_conductivity",
            "third_body_thermal_conductivity",
            ctx.query_env(),
        )?;
        recorder.record_declared_field(
            "third_body_film_thickness",
            tb.film_thickness.value,
            LENGTH_DIMS,
            &scope,
            "third_body.film_thickness",
        );
        // A live film uses the explicitly declared contact_area, or the
        // contact's area when no separate film area is authored. Only the
        // legacy constant path retains its nominal 1 m^2 fallback.
        let area_decl = state
            .iter()
            .find(|(k, _)| k.name == "contact_area")
            .or_else(|| {
                if live.is_some() {
                    state.iter().find(|(k, _)| k.name == "area")
                } else {
                    None
                }
            });
        let invalid_area = || {
            LoweringError::Invalid {
            item: scope.clone(),
            detail: "live thermal contact requires an explicit positive contact_area or area [m^2] for the third-body film".into(),
        }
        };
        let area = if let Some((key, q)) = area_decl {
            if live.is_some()
                && !(key.dims == AREA_DIMS
                    && q.dims == AREA_DIMS
                    && q.value.is_finite()
                    && q.value > 0.0)
            {
                return Err(invalid_area());
            }
            let field = if key.name == "contact_area" {
                "state.contact_area"
            } else {
                "state.area"
            };
            recorder.record_declared_field("contact_area", q.value, q.dims, &scope, field);
            q.value
        } else if live.is_some() {
            return Err(invalid_area());
        } else {
            1.0
        };
        let g_tim = k_tim.value * area / tb.film_thickness.value;
        series_conductance = Some(g_tim);
        if live.is_some() {
            if k_tim.dims != THERMAL_CONDUCTIVITY_DIMS
                || tb.film_thickness.dims != LENGTH_DIMS
                || !(area.is_finite()
                    && area > 0.0
                    && k_tim.value > 0.0
                    && tb.film_thickness.value > 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "live thermal contact requires positive dimensioned third-body conductivity, thickness and contact area".into(),
                });
            }
            let (small, large) = (g_eff.min(g_tim), g_eff.max(g_tim));
            g_eff = small / (1.0 + small / large);
        } else {
            g_eff = (g_eff * g_tim) / (g_eff + g_tim);
        }
        recorder.record_declared_field(
            "effective_thermal_conductance",
            g_eff,
            CONDUCTANCE_DIMS,
            &scope,
            "series_combination(thermal_conductance, k_tim * A / t)",
        );
    }

    let node_name = format!("interface.{}", ctx.interface.name);
    let element_error = |source| LoweringError::Element {
        item: scope.clone(),
        source,
    };
    let node = if let Some(law) = live {
        let cond = law.element(series_conductance).map_err(element_error)?;
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), cond, ())?
    } else {
        let cond = Conductance::new(g_eff).map_err(element_error)?;
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), cond, ())?
    };
    let ports = [graph.port(node, "a")?, graph.port(node, "b")?];
    wire_thermal_ends(ctx, graph, &mut recorder, ports, &scope)?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_viscous_damper_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "viscous-damper requires an InterfaceSystemCard".to_owned(),
        });
    };
    let state = match &ctx.interface.kind {
        DraftInterfaceKind::MechanicalContact { state, .. } => state.as_slice(),
        _ => &[],
    };
    let mut recorder = ProvenanceRecorder::default();
    let (c_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "damping_coefficient",
        "damping_coefficient",
        ctx.query_env(),
    )?;

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let damper = Damper::new(c_sample.value).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let node_name = format!("interface.{}", ctx.interface.name);
    let node =
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), damper, ())?;
    let a = graph.port(node, "a")?;
    let b = graph.port(node, "b")?;
    let heat = graph.port(node, "heat")?;

    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, a, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, b, &scope)?;
    route_dissipated_heat(
        graph,
        catalog,
        root,
        heat,
        ctx.interface.feature_a,
        Some(ctx.interface.feature_b),
        ctx.ambient_temperature_k(),
        &scope,
        &mut recorder,
    )?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

const DYNAMIC_VISCOSITY_PROPS: [&str; 2] = ["dynamic_viscosity", "dynamic-viscosity"];
const KINEMATIC_VISCOSITY_PROPS: [&str; 2] = ["kinematic_viscosity", "kinematic-viscosity"];
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const DYNAMIC_VISCOSITY_DIMS: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const KINEMATIC_VISCOSITY_DIMS: Dims = Dims([2, 0, -1, 0, 0, 0]);
const POLAR_MOMENT_DIMS: Dims = Dims([4, 0, 0, 0, 0, 0]);

fn resolve_fluid_dynamic_viscosity(
    ctx: &InterfaceLoweringContext<'_>,
    third_body: &ThirdBodyDecl,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<f64, LoweringError> {
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail,
    };
    let card = ctx
        .cards
        .material(&third_body.material_card)
        .ok_or(LoweringError::MissingCard {
            item: scope.to_owned(),
            card_kind: "material",
            card_hash: third_body.material_card,
        })?;
    if let Some(prop) = resolve_card_property(card, &DYNAMIC_VISCOSITY_PROPS) {
        let (mu, _) = recorder.query_third_body_property(
            scope,
            ctx.cards,
            third_body,
            prop,
            "dynamic_viscosity",
            ctx.query_env(),
        )?;
        if mu.dims != DYNAMIC_VISCOSITY_DIMS {
            return Err(inv(format!("`{prop}` requires Pa*s, got {:?}", mu.dims.0)));
        }
        if !mu.value.is_finite() || mu.value <= 0.0 {
            return Err(inv(format!("`{prop}` must be positive, got {}", mu.value)));
        }
        return Ok(mu.value);
    }
    let Some(nu_prop) = resolve_card_property(card, &KINEMATIC_VISCOSITY_PROPS) else {
        return Err(inv(
            "shear-film fluid card must declare `dynamic_viscosity` or both \
             `density` and `kinematic_viscosity`"
                .to_owned(),
        ));
    };
    if card.claims().claims_for("density").is_empty() {
        return Err(inv(format!(
            "shear-film fluid card carries `{nu_prop}` without `density` at the same query point"
        )));
    }
    let (rho, _) = recorder.query_third_body_property(
        scope,
        ctx.cards,
        third_body,
        "density",
        "fluid_density",
        ctx.query_env(),
    )?;
    let (nu, _) = recorder.query_third_body_property(
        scope,
        ctx.cards,
        third_body,
        nu_prop,
        "fluid_kinematic_viscosity",
        ctx.query_env(),
    )?;
    if rho.dims != DENSITY_DIMS || nu.dims != KINEMATIC_VISCOSITY_DIMS {
        return Err(inv(format!(
            "`density` and `{nu_prop}` require kg/m^3 and m^2/s, got {:?} and {:?}",
            rho.dims.0, nu.dims.0
        )));
    }
    let mu = rho.value * nu.value;
    if !mu.is_finite() || mu <= 0.0 {
        return Err(inv(format!(
            "derived dynamic viscosity density * {nu_prop} must be positive, got {mu}"
        )));
    }
    recorder.record_declared_field(
        "dynamic_viscosity",
        mu,
        DYNAMIC_VISCOSITY_DIMS,
        scope,
        "mu = density * kinematic_viscosity at the resolved fluid query point",
    );
    Ok(mu)
}

fn shear_film_damping_coeff(
    mu: f64,
    area: f64,
    gap: f64,
    rotational: bool,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> (PortKind, f64) {
    if rotational {
        let j = area * area / (2.0 * std::f64::consts::PI);
        let c_theta = mu * j / gap;
        recorder.record_declared_field(
            "polar_moment",
            j,
            POLAR_MOMENT_DIMS,
            scope,
            "disk: J = A^2 / (2 pi)",
        );
        recorder.record_declared_field(
            "torsional_damping",
            c_theta,
            TORSIONAL_DAMPING_DIMS,
            scope,
            "mu J / h",
        );
        (PortKind::RotationalTorqueAngularVelocity, c_theta)
    } else {
        let c_lin = mu * area / gap;
        recorder.record_declared_field("damping", c_lin, DAMPING_DIMS, scope, "mu A / h");
        (PortKind::MechanicalForceVelocity, c_lin)
    }
}

fn lower_lumped_shear_film_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: &str| LoweringError::Invalid {
        item: scope.clone(),
        detail: detail.to_owned(),
    };
    let DraftInterfaceKind::ShearFilm { third_body, state } = &ctx.interface.kind else {
        return Err(inv("shear-film constructor requires ShearFilm interface"));
    };
    let mut recorder = ProvenanceRecorder::default();
    let mu = resolve_fluid_dynamic_viscosity(ctx, third_body, &scope, &mut recorder)?;
    for (key, q) in &third_body.query_point {
        let held = (q.dims == TEMPERATURE_DIMS)
            .then_some("held: mu does not follow the film's temperature (one-way)");
        let why = held.unwrap_or(&key.name);
        recorder.record_declared_field(&key.name, q.value, q.dims, &scope, why);
    }
    let h = third_body.film_thickness;
    if h.dims != LENGTH_DIMS || !h.value.is_finite() || h.value <= 0.0 {
        return Err(inv("shear-film `film_thickness` must be a positive length"));
    }
    recorder.record_declared_field(
        "film_thickness",
        h.value,
        h.dims,
        &scope,
        "third_body.film_thickness",
    );
    let wetted = fs_scenario::assembly::ParameterKey::new("area", AREA_DIMS);
    let area = state
        .iter()
        .find(|(k, _)| *k == wetted)
        .map(|&(_, q)| q)
        .ok_or_else(|| inv("shear-film requires positive wetted `area`"))?;
    if !area.value.is_finite() || area.value <= 0.0 {
        return Err(inv("shear-film `area` must be positive"));
    }
    recorder.record_declared_field("area", area.value, area.dims, &scope, "state.area");

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let ground_a = graph.is_ground_feature(catalog, ctx.interface.feature_a, root);
    let ground_b = graph.is_ground_feature(catalog, ctx.interface.feature_b, root);
    if ground_a && ground_b {
        return Err(inv("shear-film requires at least one moving part"));
    }
    let rot_a = graph.resolve_entity_port(catalog, ctx.interface.feature_a, "rotation");
    let rot_b = graph.resolve_entity_port(catalog, ctx.interface.feature_b, "rotation");
    let rotational = rot_a.is_some() || rot_b.is_some();
    if rotational && ((!ground_a && rot_a.is_none()) || (!ground_b && rot_b.is_none())) {
        return Err(inv(
            "rotational shear-film cannot mix a turning body with a translating body",
        ));
    }
    let (domain, c) =
        shear_film_damping_coeff(mu, area.value, h.value, rotational, &scope, &mut recorder);
    let damper = Damper::in_domain(domain, c).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let node_name = format!("interface.{}", ctx.interface.name);
    let node =
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), damper, ())?;
    let pa = graph.port(node, "a")?;
    let pb = graph.port(node, "b")?;
    let heat = graph.port(node, "heat")?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, pa, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, pb, &scope)?;
    route_dissipated_heat(
        graph,
        catalog,
        root,
        heat,
        ctx.interface.feature_a,
        Some(ctx.interface.feature_b),
        ctx.ambient_temperature_k(),
        &scope,
        &mut recorder,
    )?;
    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_kelvin_voigt_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "kelvin-voigt requires an InterfaceSystemCard".to_owned(),
        });
    };
    let state = match &ctx.interface.kind {
        DraftInterfaceKind::MechanicalContact { state, .. } => state.as_slice(),
        _ => &[],
    };
    let mut recorder = ProvenanceRecorder::default();
    let (k_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "contact_stiffness",
        "contact_stiffness",
        ctx.query_env(),
    )?;
    let (c_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "damping_coefficient",
        "damping_coefficient",
        ctx.query_env(),
    )?;

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let spring = Spring::new(k_sample.value, 0.0).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let damper = Damper::new(c_sample.value).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let s_name = format!("interface.{}.spring", ctx.interface.name);
    let d_name = format!("interface.{}.damper", ctx.interface.name);
    let s_node =
        graph.add_with_tangent_and_residual(&s_name, Some(ctx.interface.entity), spring, 0.0)?;
    let d_node =
        graph.add_with_tangent_and_residual(&d_name, Some(ctx.interface.entity), damper, ())?;

    let (sa, sb) = (graph.port(s_node, "a")?, graph.port(s_node, "b")?);
    let (da, db, d_heat) = (
        graph.port(d_node, "a")?,
        graph.port(d_node, "b")?,
        graph.port(d_node, "heat")?,
    );
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, sa, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, sb, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, da, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, db, &scope)?;
    route_dissipated_heat(
        graph,
        catalog,
        root,
        d_heat,
        ctx.interface.feature_a,
        Some(ctx.interface.feature_b),
        ctx.ambient_temperature_k(),
        &scope,
        &mut recorder,
    )?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![s_name, d_name],
        property_receipts,
        parameter_sources,
    })
}

fn owning_part_decl(
    input: &fs_scenario::assembly::draft::DraftAssemblyInput,
    entity: EntityId,
) -> Option<&DraftPartDecl> {
    let mut cur = Some(entity);
    for _ in 0..=input.catalog.entities().len() {
        let id = cur?;
        if let Some(p) = input.parts.iter().find(|p| p.entity == id) {
            return Some(p);
        }
        cur = input.catalog.get(id).and_then(Entity::parent);
    }
    None
}

const EFFUSIVITY_MODEL_SOURCE: &str = "model: effusivity partition beta_a = e_a/(e_a+e_b) (Carslaw & Jaeger 1959 / Blok 1937 stationary semi-infinite contact; valid for t << L^2/alpha and Pe << 1; lumped bodies take as declared split)";

fn dry_friction_heat_mode(
    state: &[(ParameterKey, QtyAny)],
    scope: &str,
) -> Result<(Option<f64>, bool), LoweringError> {
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d.to_owned(),
    };
    let find = |n: &str| state.iter().find(|(k, _)| k.name == n).map(|(_, q)| *q);
    let beta = match find("heat_partition_a") {
        Some(q) if q.dims == Dims::NONE && (0.0..=1.0).contains(&q.value) => Some(q.value),
        Some(_) => return Err(inv("heat_partition_a must be dimensionless in [0, 1]")),
        None => None,
    };
    let use_eff = match find("heat_partition_effusivity") {
        Some(q) if q.dims == Dims::NONE && (q.value - 1.0).abs() == 0.0 => true,
        Some(_) => return Err(inv("heat_partition_effusivity must be dimensionless 1")),
        None => false,
    };
    if beta.is_some() && use_eff {
        return Err(inv(
            "cannot set both heat_partition_a and heat_partition_effusivity",
        ));
    }
    Ok((beta, use_eff))
}

fn route_effusivity_heat(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
    rec: &mut ProvenanceRecorder,
    heat: PortRef,
    (ta, tb): (Option<PortRef>, Option<PortRef>),
    scope: &str,
) -> Result<(), LoweringError> {
    let inv = |d: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d,
    };
    let (Some(pa), Some(pb)) = (ta, tb) else {
        return Err(inv(
            "heat_partition_effusivity requires thermal physics on both sides".into(),
        ));
    };
    let (inp, env) = (ctx.draft.input(), ctx.query_env());
    let mut eff = |feat: EntityId, side: &str| -> Result<f64, LoweringError> {
        let part = owning_part_decl(inp, feat).ok_or_else(|| inv(format!("{side} has no part")))?;
        let mr = part
            .materials
            .first()
            .ok_or_else(|| inv(format!("{side} has no material")))?;
        let kp = ctx
            .cards
            .material(&mr.card)
            .filter(|c| !c.claims().claims_for("thermal-conductivity").is_empty())
            .map_or("thermal_conductivity", |_| "thermal-conductivity");
        let props = [
            ("density", Dims([-3, 1, 0, 0, 0, 0])),
            ("specific_heat_capacity", Dims([2, 0, -2, -1, 0, 0])),
            (kp, THERMAL_CONDUCTIVITY_DIMS),
        ];
        let mut prod = 1.0_f64;
        for (p, dims) in props {
            let lbl = format!("{side}.{p}");
            let (s, _) = rec.query_material_property(scope, ctx.cards, mr, p, &lbl, env)?;
            if s.dims != dims || !(s.value.is_finite() && s.value > 0.0) {
                return Err(inv(format!("{lbl} invalid")));
            }
            prod *= s.value;
        }
        let e = prod.sqrt();
        if !(e.is_finite() && e > 0.0) {
            return Err(inv(format!("{side} effusivity invalid")));
        }
        Ok(e)
    };
    let ea = eff(ctx.interface.feature_a, "side_a")?;
    let eb = eff(ctx.interface.feature_b, "side_b")?;
    let beta = ea / (ea + eb);
    if !(beta.is_finite() && beta > 0.0 && beta < 1.0) {
        return Err(inv("effusivity partition must lie in (0, 1)".into()));
    }
    let m = EFFUSIVITY_MODEL_SOURCE;
    rec.record_declared_field("heat_partition_a", beta, Dims::NONE, scope, m);
    rec.record_declared_field("heat_partition_b", 1.0 - beta, Dims::NONE, scope, m);
    let rt = RouteTemperature::SinkEquivalent;
    graph.add_heat_route(heat, vec![(pa, beta), (pb, 1.0 - beta)], None, rt);
    Ok(())
}

fn route_friction_heat(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
    rec: &mut ProvenanceRecorder,
    heat: PortRef,
    (beta, use_eff): (Option<f64>, bool),
    scope: &str,
) -> Result<(), LoweringError> {
    let (cat, root, t_amb) = (
        &ctx.draft.input().catalog,
        ctx.draft.input().root,
        ctx.ambient_temperature_k(),
    );
    let therm = |e| {
        (!graph.is_ground_feature(cat, e, root))
            .then(|| graph.resolve_entity_port(cat, e, "thermal"))
            .flatten()
    };
    let (ta, tb) = (
        therm(ctx.interface.feature_a),
        therm(ctx.interface.feature_b),
    );
    if use_eff {
        return route_effusivity_heat(ctx, graph, rec, heat, (ta, tb), scope);
    }
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d.to_owned(),
    };
    let prec =
        |r: &mut ProvenanceRecorder, k, v, d| r.record_declared_field(k, v, Dims::NONE, scope, d);
    let mut amb = |r: &mut ProvenanceRecorder, sinks, temp| -> Result<(), LoweringError> {
        let (k, d) = ("ambient_sink_temperature_k", TEMPERATURE_DIMS);
        r.record_declared_field(k, t_amb, d, "environment", "ambient_temperature");
        graph.add_heat_route(heat, sinks, Some(ambient_heat_sink(scope, t_amb)?), temp);
        Ok(())
    };
    match (ta, tb, beta) {
        (Some(_), Some(_), None) => Err(inv(
            "dry-friction between two thermal bodies requires explicit heat_partition_a in [0, 1]",
        )),
        (None, None, Some(_)) => Err(inv(
            "heat_partition_a given, but neither side has thermal physics",
        )),
        (Some(pa), Some(pb), Some(b)) => {
            prec(rec, "heat_partition_a", b, "declared: side_a thermal");
            prec(rec, "heat_partition_b", 1.0 - b, "declared: side_b thermal");
            if b >= 1.0 {
                graph.attach_common_effort(pa, heat, 1.0);
            } else if b <= 0.0 {
                graph.attach_common_effort(pb, heat, 1.0);
            } else {
                graph.add_heat_route(
                    heat,
                    vec![(pa, b), (pb, 1.0 - b)],
                    None,
                    RouteTemperature::SinkEquivalent,
                );
            }
            Ok(())
        }
        (Some(p), None, None) | (None, Some(p), None) => {
            let k = if ta.is_some() {
                "heat_partition_a"
            } else {
                "heat_partition_b"
            };
            prec(
                rec,
                k,
                1.0,
                "default: the only thermal side takes all the heat",
            );
            graph.attach_common_effort(p, heat, 1.0);
            Ok(())
        }
        (Some(p), None, Some(b)) | (None, Some(p), Some(b)) => {
            let (share, k) = if ta.is_some() {
                (b, "heat_partition_a")
            } else {
                (1.0 - b, "heat_partition_b")
            };
            prec(rec, k, share, "declared: thermal side");
            prec(
                rec,
                "heat_partition_ambient",
                1.0 - share,
                "declared: ambient sink",
            );
            if share >= 1.0 {
                graph.attach_common_effort(p, heat, 1.0);
                Ok(())
            } else if share <= 0.0 {
                amb(rec, Vec::new(), RouteTemperature::Fixed(t_amb))
            } else {
                amb(rec, vec![(p, share)], RouteTemperature::SinkEquivalent)
            }
        }
        (None, None, None) => {
            prec(
                rec,
                "heat_partition_ambient",
                1.0,
                "default: no thermal side; all heat to ambient",
            );
            amb(rec, Vec::new(), RouteTemperature::Fixed(t_amb))
        }
    }
}

fn dry_friction_query_mu(
    ctx: &InterfaceLoweringContext<'_>,
    entry: &InterfaceCardEntry,
    state: &[(ParameterKey, QtyAny)],
    (normal_n, v_rel0, t_init, live_normal): (f64, f64, f64, bool),
    (scope, rec): (&str, &mut ProvenanceRecorder),
) -> Result<(f64, f64), LoweringError> {
    let inv = |d: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d,
    };
    let find = |n: &str| state.iter().find(|(k, _)| k.name == n).map(|(_, q)| *q);
    let v_query = match find("sliding_speed") {
        Some(q) if q.dims == VELOCITY_DIMS && q.value.is_finite() && q.value >= 0.0 => q.value,
        Some(_) => {
            return Err(inv(
                "sliding_speed must be a finite non-negative velocity [m/s]".into(),
            ));
        }
        None => v_rel0.abs(),
    };
    let mut q_state: Vec<_> = state
        .iter()
        .filter(|(k, _)| {
            !matches!(
                k.name.as_str(),
                "heat_partition_a"
                    | "heat_partition_effusivity"
                    | "initial_slip"
                    | "reference_normal_force"
            )
        })
        .cloned()
        .collect();
    if live_normal {
        let key = ParameterKey::new("normal_force", FORCE_DIMS);
        q_state.push((key, QtyAny::new(normal_n, FORCE_DIMS)));
    }
    let (s_prop, k_prop) = (
        "static-friction-coefficient",
        "kinetic-friction-coefficient",
    );
    let claims = entry.card.claims();
    let has_ax = |ax: &str| {
        claims
            .claims_for(s_prop)
            .iter()
            .chain(claims.claims_for(k_prop).iter())
            .any(|(_, c)| c.validity.bound(ax).is_some())
    };
    let p_amb = ctx.ambient_pressure_pa();
    for (ax, d, v, always) in [
        ("sliding_speed", VELOCITY_DIMS, v_query, true),
        ("temperature", TEMPERATURE_DIMS, t_init, false),
        ("ambient_pressure", PRESSURE_DIMS, p_amb, false),
    ] {
        if find(ax).is_none() && (always || has_ax(ax)) {
            q_state.push((ParameterKey::new(ax, d), QtyAny::new(v, d)));
        }
    }
    let held = "held: mu does not follow the interface's live state (one-way)";
    let (n_key, n_src) = if live_normal {
        (
            "reference_normal_force",
            "held: mu queried at reference_normal_force; live normal load comes from Hertz contact and can leave card normal_force validity",
        )
    } else {
        ("normal_force", "state.normal_force")
    };
    for (k, v, d, f) in [
        (n_key, normal_n, FORCE_DIMS, n_src),
        (
            "initial_relative_velocity_m_s",
            v_rel0,
            VELOCITY_DIMS,
            "initial_end_velocities",
        ),
        ("query_temperature_k", t_init, TEMPERATURE_DIMS, held),
        ("query_sliding_speed_m_s", v_query, VELOCITY_DIMS, held),
    ] {
        rec.record_declared_field(k, v, d, scope, f);
    }
    let mut env = ctx.query_env();
    env.ambient_temp_k = t_init;
    let qm = |r: &mut ProvenanceRecorder, p, lbl| {
        r.query_interface_property(scope, entry, &q_state, p, lbl, env)
    };
    let (mu_s, _) = qm(rec, s_prop, "static-friction-coefficient.held")?;
    let (mu_k, _) = qm(rec, k_prop, "kinetic-friction-coefficient.held")?;
    if mu_s.dims != Dims::NONE
        || mu_k.dims != Dims::NONE
        || !(mu_k.value > 0.0 && mu_s.value.is_finite() && mu_s.value >= mu_k.value)
    {
        return Err(inv(format!(
            "dry-friction requires 0 < {k_prop} ({}) <= {s_prop} ({})",
            mu_k.value, mu_s.value
        )));
    }
    Ok((mu_s.value, mu_k.value))
}

fn dry_friction_end_state(
    ctx: &InterfaceLoweringContext<'_>,
    state: &[(ParameterKey, QtyAny)],
    scope: &str,
) -> Result<(f64, f64, Slip), LoweringError> {
    let input = ctx.draft.input();
    let (fa, fb) = (ctx.interface.feature_a, ctx.interface.feature_b);
    let part_t = |feat| {
        owning_part_decl(input, feat)
            .filter(|p| p.physics.contains(&PhysicsDomain::Thermal))
            .map(|p| {
                p.initial
                    .as_ref()
                    .and_then(|i| i.temperature)
                    .map_or(ctx.ambient_temperature_k(), |t| t.value)
            })
    };
    let t_init = match (part_t(fa), part_t(fb)) {
        (Some(a), Some(b)) => f64::midpoint(a, b),
        (Some(t), None) | (None, Some(t)) => t,
        (None, None) => ctx.ambient_temperature_k(),
    };
    let part_v0 = |feat| {
        let Some(p) = owning_part_decl(input, feat) else {
            return 0.0;
        };
        if p.kind == DraftPartKind::DrivenBody {
            input.sources.iter()
                .find(|s| matches!(&s.target, SourceTarget::Port { entity, port } if *entity == p.entity && port == "mechanics"))
                .map_or(0.0, |s| evaluate_time_history(&s.history, 0.0))
        } else {
            p.initial
                .as_ref()
                .map_or(0.0, |i| i.linear_velocity[0].value)
        }
    };
    let (va0, vb0) = (part_v0(fa), part_v0(fb));
    let v_rel0 = va0 - vb0;
    if let Some((_, q)) = state.iter().find(|(k, _)| k.name == "initial_slip") {
        let inv = |d: String| LoweringError::Invalid {
            item: scope.to_owned(),
            detail: d,
        };
        if q.dims != VELOCITY_DIMS || !q.value.is_finite() {
            return Err(inv("initial_slip must be a finite velocity [m/s]".into()));
        }
        if (q.value - v_rel0).abs() > 1.0e-12 {
            return Err(inv(format!(
                "initial_slip ({}) contradicts initial end velocities ({va0} - {vb0})",
                q.value
            )));
        }
    }
    let slip = if v_rel0.abs() <= 1.0e-15 {
        Slip::stuck()
    } else {
        Slip::sliding(-v_rel0)
    };
    Ok((t_init, v_rel0, slip))
}

fn iface_for_feature(
    inp: &fs_scenario::assembly::draft::DraftAssemblyInput,
    feat: EntityId,
    pred: impl Fn(&DraftInterfaceDecl) -> bool,
) -> Option<EntityId> {
    let mut d = inp
        .interfaces
        .iter()
        .filter(|i| pred(i) && (i.feature_a == feat || i.feature_b == feat));
    match (d.next(), d.next()) {
        (Some(one), None) => return Some(one.entity),
        (Some(_), Some(_)) => return None,
        _ => {}
    }
    let part = owning_part_decl(inp, feat)?.entity;
    let on = |e| owning_part_decl(inp, e).map(|p| p.entity) == Some(part);
    let mut b = inp
        .interfaces
        .iter()
        .filter(|i| pred(i) && (on(i.feature_a) || on(i.feature_b)));
    match (b.next(), b.next()) {
        (Some(one), None) => Some(one.entity),
        _ => None,
    }
}

fn dry_friction_normal(
    ctx: &InterfaceLoweringContext<'_>,
    state: &[(ParameterKey, QtyAny)],
    scope: &str,
) -> Result<(f64, bool), LoweringError> {
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d.to_owned(),
    };
    let find = |n: &str| state.iter().find(|(k, _)| k.name == n).map(|(_, q)| *q);
    let inp = ctx.draft.input();
    let is_mc =
        |i: &DraftInterfaceDecl| matches!(i.kind, DraftInterfaceKind::MechanicalContact { .. });
    let nl = inp
        .interfaces
        .iter()
        .filter(|i| {
            i.kind == DraftInterfaceKind::NormalLoad
                && iface_for_feature(inp, i.feature_a, is_mc) == Some(ctx.interface.entity)
        })
        .count();
    if nl > 1 {
        return Err(inv("dry-friction accepts at most one NormalLoad"));
    }
    let live = nl == 1;
    let qn = match (find("normal_force"), find("reference_normal_force"), live) {
        (Some(_), _, true) => return Err(inv("both normal_force and NormalLoad given")),
        (None, _, false) => return Err(inv("requires normal_force [N] or NormalLoad")),
        (Some(_), Some(_), false) => return Err(inv("reference_normal_force needs NormalLoad")),
        (None, None, true) => return Err(inv("NormalLoad requires reference_normal_force [N]")),
        (Some(q), None, false) | (None, Some(q), true) => q,
    };
    if !(qn.dims == FORCE_DIMS && qn.value.is_finite() && qn.value > 0.0) {
        return Err(inv(
            "normal_force / reference_normal_force must be positive [N]",
        ));
    }
    Ok((qn.value, live))
}

fn lower_dry_friction_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.clone(),
        detail: d.to_owned(),
    };
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(inv("dry-friction requires an InterfaceSystemCard"));
    };
    let DraftInterfaceKind::MechanicalContact {
        third_body, state, ..
    } = &ctx.interface.kind
    else {
        return Err(inv("dry-friction requires a mechanical-contact interface"));
    };
    if third_body.is_some() {
        return Err(inv("dry-friction refuses a third-body lubricant film"));
    }
    let (normal_n, live_normal) = dry_friction_normal(ctx, state, &scope)?;
    let (beta, use_eff) = dry_friction_heat_mode(state, &scope)?;
    let (t_init, v_rel0, slip) = dry_friction_end_state(ctx, state, &scope)?;
    let mut rec = ProvenanceRecorder::default();
    let (mu_s, mu_k) = dry_friction_query_mu(
        ctx,
        entry,
        state,
        (normal_n, v_rel0, t_init, live_normal),
        (&scope, &mut rec),
    )?;
    let mut slider = if live_normal {
        Slider::loaded_by_signal(mu_s, mu_k)
    } else {
        Slider::new(normal_n, mu_s, mu_k)
    }
    .map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let input = ctx.draft.input();
    let (cat, root, fa, fb) = (
        &input.catalog,
        input.root,
        ctx.interface.feature_a,
        ctx.interface.feature_b,
    );
    let ends = [
        (
            fa,
            "a",
            SliderEnd::A,
            "span_a",
            graph.resolve_entity_port(cat, fa, "span"),
        ),
        (
            fb,
            "b",
            SliderEnd::B,
            "span_b",
            graph.resolve_entity_port(cat, fb, "span"),
        ),
    ];
    for (_, _, end, _, sp) in ends {
        if sp.is_some() {
            slider = slider.told(end);
        }
    }
    let node_name = format!("interface.{}", ctx.interface.name);
    let node = graph.add_on_line(&node_name, Some(ctx.interface.entity), slider, slip)?;
    if live_normal {
        graph.expose_port(
            ctx.interface.entity,
            "normal_n",
            graph.port(node, "normal_n")?,
        );
    }
    for (feat, mport, _, sport, sp) in ends {
        attach_mech_endpoint(graph, cat, feat, root, graph.port(node, mport)?, &scope)?;
        if let Some(src) = sp {
            graph.connect_signal(src, graph.port(node, sport)?)?;
        }
    }
    let heat = graph.port(node, "heat")?;
    route_friction_heat(ctx, graph, &mut rec, heat, (beta, use_eff), &scope)?;
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_normal_load(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inp = ctx.draft.input();
    let dst = iface_for_feature(inp, ctx.interface.feature_a, |i| {
        matches!(i.kind, DraftInterfaceKind::MechanicalContact { .. })
    });
    let src = iface_for_feature(inp, ctx.interface.feature_b, |i| {
        matches!(i.kind, DraftInterfaceKind::HertzContact { .. })
    });
    let (Some(dst), Some(src)) = (dst, src) else {
        let detail = "NormalLoad needs one dry-friction (a) and one HertzContact (b)".into();
        return Err(LoweringError::Invalid {
            item: scope,
            detail,
        });
    };
    graph.connect_entity_signal((src, "reaction_n"), (dst, "normal_n"), &scope);
    let mut rec = ProvenanceRecorder::default();
    let src_tag = "signal: hertz reaction_n -> dry-friction normal_n";
    rec.record_declared_field("normal_load_signal", 1.0, Dims::NONE, &scope, src_tag);
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: Vec::new(),
        property_receipts,
        parameter_sources,
    })
}

fn lower_elastic_glue_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "elastic-glue requires an InterfaceSystemCard".to_owned(),
        });
    };
    let mut recorder = ProvenanceRecorder::default();
    let (k_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        &[],
        "bond_stiffness",
        "bond_stiffness",
        ctx.query_env(),
    )?;

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let spring = Spring::new(k_sample.value, 0.0).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let node_name = format!("interface.{}", ctx.interface.name);
    let node =
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), spring, 0.0)?;
    let a = graph.port(node, "a")?;
    let b = graph.port(node, "b")?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, a, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, b, &scope)?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_power_bond_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::PowerPort(schema) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "power-bond requires a PowerPortSchemaCard".to_owned(),
        });
    };
    let mut recorder = ProvenanceRecorder::default();
    recorder.record_declared_field(
        "bond_ratio",
        1.0,
        Dims::NONE,
        format!("power_port_schema:{}", schema.schema_name),
        "unit_power_bond",
    );

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let port_a = first_power_port(graph, catalog, ctx.interface.feature_a).ok_or_else(|| {
        LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_a,
            port: "mechanics|a".to_owned(),
        }
    })?;
    if graph.is_ground_feature(catalog, ctx.interface.feature_b, root) {
        graph.bind_zero_boundary(port_a);
    } else {
        let port_b =
            first_power_port(graph, catalog, ctx.interface.feature_b).ok_or_else(|| {
                LoweringError::MissingPort {
                    item: scope.clone(),
                    entity: ctx.interface.feature_b,
                    port: "mechanics|b".to_owned(),
                }
            })?;
        match (graph.port_meta(port_a), graph.port_meta(port_b)) {
            (Some((_, PortRole::EffortIn)), Some((_, PortRole::FlowIn))) => {
                graph.attach_common_flow(port_a, port_b, 1.0);
            }
            (Some((_, PortRole::FlowIn)), Some((_, PortRole::EffortIn))) => {
                graph.attach_common_flow(port_b, port_a, 1.0);
            }
            _ => {
                graph.builder_mut().bond(port_a, port_b)?;
            }
        }
    }

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: Vec::new(),
        property_receipts,
        parameter_sources,
    })
}

fn first_power_port(
    graph: &LoweringGraph,
    catalog: &EntityCatalog,
    entity: EntityId,
) -> Option<PortRef> {
    graph
        .resolve_entity_port(catalog, entity, "mechanics")
        .or_else(|| graph.resolve_entity_port(catalog, entity, "rotation"))
        .or_else(|| graph.resolve_entity_port(catalog, entity, "a"))
        .or_else(|| graph.resolve_entity_port(catalog, entity, "b"))
}

pub(crate) fn attach_mech_endpoint(
    graph: &mut LoweringGraph,
    catalog: &EntityCatalog,
    entity: EntityId,
    root: EntityId,
    member_port: PortRef,
    scope: &str,
) -> Result<(), LoweringError> {
    if graph.is_ground_feature(catalog, entity, root) {
        graph.bind_zero_boundary(member_port);
        return Ok(());
    }
    let target = graph
        .resolve_entity_port(catalog, entity, "mechanics")
        .or_else(|| graph.resolve_entity_port(catalog, entity, "rotation"))
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.to_owned(),
            entity,
            port: "mechanics".to_owned(),
        })?;
    graph.attach_common_flow(target, member_port, 1.0);
    Ok(())
}

fn ambient_heat_sink(scope: &str, kelvin: f64) -> Result<HeatSink, LoweringError> {
    heat_sink("ambient", kelvin).map_err(|err| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!("invalid ambient heat sink temperature {kelvin} K: {err:?}"),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn route_dissipated_heat(
    graph: &mut LoweringGraph,
    catalog: &EntityCatalog,
    root: EntityId,
    heat_source: PortRef,
    entity_a: EntityId,
    entity_b: Option<EntityId>,
    ambient_temp_k: f64,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<(), LoweringError> {
    let therm_a = if graph.is_ground_feature(catalog, entity_a, root) {
        None
    } else {
        graph.resolve_entity_port(catalog, entity_a, "thermal")
    };
    let therm_b = entity_b
        .filter(|&e| !graph.is_ground_feature(catalog, e, root))
        .and_then(|e| graph.resolve_entity_port(catalog, e, "thermal"));
    match (therm_a, therm_b) {
        (Some(ta), None) => {
            // Single thermal body: attach via common_effort so it composes
            // cleanly with any Conductances/Heaters on the same body.
            graph.attach_common_effort(ta, heat_source, 1.0);
        }
        (None, Some(tb)) => {
            graph.attach_common_effort(tb, heat_source, 1.0);
        }
        (Some(ta), Some(tb)) => {
            // Two thermal bodies: split 50/50 via explicit heat_route.
            recorder.record_declared_field(
                "heat_partition_a",
                0.5,
                Dims::NONE,
                "lowering.heat_route",
                "symmetric_two_body_split",
            );
            graph.add_heat_route(
                heat_source,
                vec![(ta, 0.5), (tb, 0.5)],
                None,
                RouteTemperature::SinkEquivalent,
            );
        }
        (None, None) => {
            // No thermal body on either side: route explicitly to named ambient
            // HeatSink so entropy and energy close without silent drops.
            recorder.record_declared_field(
                "ambient_sink_temperature_k",
                ambient_temp_k,
                TEMPERATURE_DIMS,
                "environment",
                "ambient_temperature",
            );
            graph.add_heat_route(
                heat_source,
                Vec::new(),
                Some(ambient_heat_sink(scope, ambient_temp_k)?),
                RouteTemperature::Fixed(ambient_temp_k),
            );
        }
    }
    Ok(())
}

// ============================================================================
// AcousticAssembly Family Constructors (Do 5)
// ============================================================================

fn acoustic_param(
    member: &AcousticMemberSpec,
    name: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<f64, LoweringError> {
    let scope = format!("acoustic:{}", member.name);
    let &(value, dims) = member
        .parameters
        .get(name)
        .ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!(
                "acoustic member '{}' (family '{}') requires parameter '{name}'",
                member.name, member.family
            ),
        })?;
    recorder.record_declared_field(name, value, dims, &scope, name);
    Ok(value)
}

fn acoustic_optional_unit_fraction(
    member: &AcousticMemberSpec,
    name: &str,
    default: f64,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<f64, LoweringError> {
    match member.parameters.get(name) {
        Some(&(val, dims)) => {
            if !(val.is_finite() && val > 0.0 && val < 1.0) {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: format!("{name} must lie strictly in (0, 1), got {val}"),
                });
            }
            recorder.record_declared_field(name, val, dims, scope, name);
            Ok(val)
        }
        None => Ok(default),
    }
}

fn acoustic_mode_count(
    member: &AcousticMemberSpec,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<Option<usize>, LoweringError> {
    let Some(&(count_f, dims)) = member.parameters.get("mode_count") else {
        return Ok(None);
    };
    if !(count_f.is_finite()
        && count_f >= 1.0
        && count_f <= 512.0
        && (count_f - count_f.round()).abs() <= 1.0e-12)
    {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("mode_count must be an integer in 1..=512, got {count_f}"),
        });
    }
    recorder.record_declared_field("mode_count", count_f, dims, scope, "mode_count");
    Ok(Some(count_f.round() as usize))
}

fn lower_acoustic_string_family(
    ctx: &AcousticFamilyContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredAcousticMemberOutput, LoweringError> {
    let scope = format!("acoustic:{}", ctx.member.name);
    let mut recorder = ProvenanceRecorder::default();
    let length_m = acoustic_param(ctx.member, "length_m", &mut recorder)?;
    let tension_n = acoustic_param(ctx.member, "tension_n", &mut recorder)?;
    let linear_density = acoustic_param(ctx.member, "linear_density_kg_m", &mut recorder)?;
    let damping = acoustic_param(ctx.member, "modal_damping_n_s_m", &mut recorder)?;

    // Multi-mode SoA ModalBank fusion when `mode_count >= 2` is declared on a
    // string member, supporting both uncoupled (1-port) and bridge-coupled
    // (2-port) strings (bead frankensim-rc-1109-root-3gc12.15.8).
    if let Some(mode_count) = acoustic_mode_count(ctx.member, &scope, &mut recorder)?
        && mode_count >= 2
    {
        let pluck_fraction =
            acoustic_optional_unit_fraction(ctx.member, "pluck_fraction", 0.5, &scope, &mut recorder)?;
        let is_coupled = ctx.member.coupled_to.is_some();
        let bridge_fraction = if is_coupled {
            Some(acoustic_optional_unit_fraction(
                ctx.member,
                "bridge_fraction",
                0.1,
                &scope,
                &mut recorder,
            )?)
        } else {
            None
        };
        let m_mode = 0.5 * linear_density * length_m;
        let k1 = 0.5 * PI * PI * tension_n / length_m;
        let mut masses = Vec::with_capacity(mode_count);
        let mut stiffnesses = Vec::with_capacity(mode_count);
        let mut dampings = Vec::with_capacity(mode_count);
        let mut participation = Vec::with_capacity(mode_count * if is_coupled { 2 } else { 1 });
        for n in 1..=mode_count {
            let nf = n as f64;
            masses.push(m_mode);
            stiffnesses.push(nf * nf * k1);
            dampings.push(damping);
            participation.push((nf * PI * pluck_fraction).sin());
        }
        if let Some(bf) = bridge_fraction {
            for n in 1..=mode_count {
                let nf = n as f64;
                participation.push((nf * PI * bf).sin());
            }
        }
        let bank = crate::elements::ModalBank::new(
            PortKind::MechanicalForceVelocity,
            masses,
            stiffnesses,
            dampings,
            participation,
        )
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let state = bank.zero_state();
        let has_heat = bank.has_heat();
        let bank_name = format!("{}.modal_bank", ctx.member.name);
        let bank_node = graph.add_with_tangent_and_residual(&bank_name, None, bank, state)?;
        let bank_p0 = graph.port(bank_node, "p0")?;
        let is_coupled_target = ctx
            .spec
            .members
            .iter()
            .any(|other| other.coupled_to.as_deref() == Some(ctx.member.name.as_str()));
        let mut created_nodes = vec![bank_name];
        if let Some(target_name) = &ctx.member.coupled_to {
            let target_port =
                ctx.member_ports
                    .get(target_name)
                    .copied()
                    .ok_or_else(|| LoweringError::Invalid {
                        item: scope.clone(),
                        detail: format!(
                            "coupled acoustic member '{target_name}' has not been lowered yet"
                        ),
                    })?;
            let k_bridge = match ctx.member.parameters.get("bridge_stiffness_n_m") {
                Some(&(val, dims)) => {
                    if !(val.is_finite() && val > 0.0) {
                        return Err(LoweringError::Invalid {
                            item: scope,
                            detail: format!(
                                "bridge_stiffness_n_m must be positive finite, got {val}"
                            ),
                        });
                    }
                    recorder.record_declared_field(
                        "bridge_stiffness_n_m",
                        val,
                        dims,
                        &scope,
                        "bridge_stiffness_n_m",
                    );
                    val
                }
                None => k1,
            };
            let bank_p1 = graph.port(bank_node, "p1")?;
            let b_name = format!("{}.bridge_spring", ctx.member.name);
            let b_node = graph.add_with_tangent_and_residual(
                &b_name,
                None,
                Spring::new(k_bridge, 0.0).map_err(|source| LoweringError::Element {
                    item: scope.clone(),
                    source,
                })?,
                0.0,
            )?;
            let (ba, bb) = (graph.port(b_node, "a")?, graph.port(b_node, "b")?);
            graph.attach_common_flow(bank_p1, ba, 1.0);
            graph.attach_common_flow(target_port, bb, 1.0);
            created_nodes.push(b_name);
        }
        if !is_coupled_target {
            graph.bind_zero_boundary(bank_p0);
        }
        if has_heat {
            let b_heat = graph.port(bank_node, "heat")?;
            graph.add_heat_route(
                b_heat,
                Vec::new(),
                Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
                RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
            );
        }
        let (property_receipts, parameter_sources) = recorder.finish();
        return Ok(LoweredAcousticMemberOutput {
            created_nodes,
            exposed_port: Some(bank_p0),
            property_receipts,
            parameter_sources,
        });
    }

    // Fundamental pinned-string modal mass (0.5 * mu * L) and stiffness (pi^2 * T / (2 * L)).
    let m_eff = 0.5 * linear_density * length_m;
    let k_eff = 0.5 * PI * PI * tension_n / length_m;
    recorder.record_declared_field(
        "modal_mass",
        m_eff,
        MASS_DIMS,
        &scope,
        "0.5 * linear_density_kg_m * length_m",
    );
    recorder.record_declared_field(
        "modal_stiffness",
        k_eff,
        STIFFNESS_DIMS,
        &scope,
        "0.5 * pi^2 * tension_n / length_m",
    );

    let m_name = format!("{}.mass", ctx.member.name);
    let s_name = format!("{}.spring", ctx.member.name);
    let d_name = format!("{}.damper", ctx.member.name);
    let m_node = graph.add_with_tangent_and_residual(
        &m_name,
        None,
        Mass::new(m_eff).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        Motion {
            position_m: 0.0,
            velocity_m_s: 0.0,
        },
    )?;
    let s_node = graph.add_with_tangent_and_residual(
        &s_name,
        None,
        Spring::new(k_eff, 0.0).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        0.0,
    )?;
    let d_node = graph.add_with_tangent_and_residual(
        &d_name,
        None,
        Damper::new(damping).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        (),
    )?;

    let m_p = graph.port(m_node, "p")?;
    let (sa, sb) = (graph.port(s_node, "a")?, graph.port(s_node, "b")?);
    let (da, db, d_heat) = (
        graph.port(d_node, "a")?,
        graph.port(d_node, "b")?,
        graph.port(d_node, "heat")?,
    );
    graph.attach_common_flow(m_p, sa, 1.0);
    graph.attach_common_flow(m_p, da, 1.0);
    if let Some(target_name) = &ctx.member.coupled_to {
        let target_port =
            ctx.member_ports
                .get(target_name)
                .copied()
                .ok_or_else(|| LoweringError::Invalid {
                    item: scope.clone(),
                    detail: format!(
                        "coupled acoustic member '{target_name}' has not been lowered yet"
                    ),
                })?;
        graph.attach_common_flow(target_port, sb, 1.0);
        graph.attach_common_flow(target_port, db, 1.0);
    } else {
        graph.bind_zero_boundary(sb);
        graph.bind_zero_boundary(db);
    }
    graph.add_heat_route(
        d_heat,
        Vec::new(),
        Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
        RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
    );

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredAcousticMemberOutput {
        created_nodes: vec![m_name, s_name, d_name],
        exposed_port: Some(m_p),
        property_receipts,
        parameter_sources,
    })
}

fn lower_acoustic_plate_family(
    ctx: &AcousticFamilyContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredAcousticMemberOutput, LoweringError> {
    let scope = format!("acoustic:{}", ctx.member.name);
    let mut recorder = ProvenanceRecorder::default();
    let modal_mass = acoustic_param(ctx.member, "modal_mass_kg", &mut recorder)?;
    let modal_freq = acoustic_param(ctx.member, "modal_frequency_hz", &mut recorder)?;
    let modal_damping = acoustic_param(ctx.member, "modal_damping_n_s_m", &mut recorder)?;
    let omega = 2.0 * PI * modal_freq;
    let k_modal = modal_mass * omega * omega;
    recorder.record_declared_field(
        "modal_stiffness",
        k_modal,
        STIFFNESS_DIMS,
        &scope,
        "modal_mass_kg * (2 * pi * modal_frequency_hz)^2",
    );

    // Multi-mode SoA ModalBank fusion for simply-supported rectangular
    // Kirchhoff plates when `mode_count >= 2` (bead frankensim-rc-1109-root-3gc12.15.8).
    if let Some(mode_count) = acoustic_mode_count(ctx.member, &scope, &mut recorder)?
        && mode_count >= 2
    {
        let aspect = match ctx.member.parameters.get("aspect_ratio") {
            Some(&(val, dims)) => {
                if !(val.is_finite() && val > 0.0) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!("aspect_ratio must be positive finite, got {val}"),
                    });
                }
                recorder.record_declared_field("aspect_ratio", val, dims, &scope, "aspect_ratio");
                val
            }
            None => 1.0,
        };
        let strike_x = acoustic_optional_unit_fraction(
            ctx.member,
            "strike_x_fraction",
            0.5,
            &scope,
            &mut recorder,
        )?;
        let strike_y = acoustic_optional_unit_fraction(
            ctx.member,
            "strike_y_fraction",
            0.5,
            &scope,
            &mut recorder,
        )?;
        let is_coupled = ctx.member.coupled_to.is_some();
        let bridge_xy = if is_coupled {
            let bx = acoustic_optional_unit_fraction(
                ctx.member,
                "bridge_x_fraction",
                0.25,
                &scope,
                &mut recorder,
            )?;
            let by = acoustic_optional_unit_fraction(
                ctx.member,
                "bridge_y_fraction",
                0.25,
                &scope,
                &mut recorder,
            )?;
            Some((bx, by))
        } else {
            None
        };
        // Enumerate candidate (p, q) pairs in ascending Kirchhoff frequency order
        // f_{p,q} = f_1 * (p^2 + aspect^2 * q^2) / (1 + aspect^2).
        let aspect2 = aspect * aspect;
        let norm = 1.0 + aspect2;
        let max_idx = ((mode_count as f64).sqrt().ceil() as usize + 4).max(8);
        let mut pairs: Vec<(f64, usize, usize)> = Vec::with_capacity(max_idx * max_idx);
        for p in 1..=max_idx {
            let pf = p as f64;
            for q in 1..=max_idx {
                let qf = q as f64;
                pairs.push(((pf * pf + aspect2 * qf * qf) / norm, p, q));
            }
        }
        pairs.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        pairs.truncate(mode_count);

        let mut masses = Vec::with_capacity(mode_count);
        let mut stiffnesses = Vec::with_capacity(mode_count);
        let mut dampings = Vec::with_capacity(mode_count);
        let mut participation = Vec::with_capacity(mode_count * if is_coupled { 2 } else { 1 });
        for &(ratio, p, q) in &pairs {
            let f_pq = modal_freq * ratio;
            let w_pq = 2.0 * PI * f_pq;
            masses.push(modal_mass);
            stiffnesses.push(modal_mass * w_pq * w_pq);
            dampings.push(modal_damping);
            participation
                .push((p as f64 * PI * strike_x).sin() * (q as f64 * PI * strike_y).sin());
        }
        if let Some((bx, by)) = bridge_xy {
            for &(_, p, q) in &pairs {
                participation.push((p as f64 * PI * bx).sin() * (q as f64 * PI * by).sin());
            }
        }
        let bank = crate::elements::ModalBank::new(
            PortKind::MechanicalForceVelocity,
            masses,
            stiffnesses,
            dampings,
            participation,
        )
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let state = bank.zero_state();
        let has_heat = bank.has_heat();
        let bank_name = format!("{}.modal_bank", ctx.member.name);
        let bank_node = graph.add_with_tangent_and_residual(&bank_name, None, bank, state)?;
        let bank_p0 = graph.port(bank_node, "p0")?;
        let is_coupled_target = ctx
            .spec
            .members
            .iter()
            .any(|other| other.coupled_to.as_deref() == Some(ctx.member.name.as_str()));
        let mut created_nodes = vec![bank_name];
        if let Some(target_name) = &ctx.member.coupled_to {
            let target_port =
                ctx.member_ports
                    .get(target_name)
                    .copied()
                    .ok_or_else(|| LoweringError::Invalid {
                        item: scope.clone(),
                        detail: format!(
                            "coupled acoustic member '{target_name}' has not been lowered yet"
                        ),
                    })?;
            let k_bridge = match ctx.member.parameters.get("coupling_stiffness_n_m") {
                Some(&(val, dims)) => {
                    if !(val.is_finite() && val > 0.0) {
                        return Err(LoweringError::Invalid {
                            item: scope,
                            detail: format!(
                                "coupling_stiffness_n_m must be positive finite, got {val}"
                            ),
                        });
                    }
                    recorder.record_declared_field(
                        "coupling_stiffness_n_m",
                        val,
                        dims,
                        &scope,
                        "coupling_stiffness_n_m",
                    );
                    val
                }
                None => k_modal,
            };
            let bank_p1 = graph.port(bank_node, "p1")?;
            let b_name = format!("{}.bridge_spring", ctx.member.name);
            let b_node = graph.add_with_tangent_and_residual(
                &b_name,
                None,
                Spring::new(k_bridge, 0.0).map_err(|source| LoweringError::Element {
                    item: scope.clone(),
                    source,
                })?,
                0.0,
            )?;
            let (ba, bb) = (graph.port(b_node, "a")?, graph.port(b_node, "b")?);
            graph.attach_common_flow(bank_p1, ba, 1.0);
            graph.attach_common_flow(target_port, bb, 1.0);
            created_nodes.push(b_name);
        }
        if !is_coupled_target {
            graph.bind_zero_boundary(bank_p0);
        }
        if has_heat {
            let b_heat = graph.port(bank_node, "heat")?;
            graph.add_heat_route(
                b_heat,
                Vec::new(),
                Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
                RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
            );
        }
        let (property_receipts, parameter_sources) = recorder.finish();
        return Ok(LoweredAcousticMemberOutput {
            created_nodes,
            exposed_port: Some(bank_p0),
            property_receipts,
            parameter_sources,
        });
    }

    let m_name = format!("{}.modal_mass", ctx.member.name);
    let s_name = format!("{}.modal_spring", ctx.member.name);
    let d_name = format!("{}.modal_damper", ctx.member.name);
    let m_node = graph.add_with_tangent_and_residual(
        &m_name,
        None,
        Mass::new(modal_mass).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        Motion {
            position_m: 0.0,
            velocity_m_s: 0.0,
        },
    )?;
    let s_node = graph.add_with_tangent_and_residual(
        &s_name,
        None,
        Spring::new(k_modal, 0.0).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        0.0,
    )?;
    let d_node = graph.add_with_tangent_and_residual(
        &d_name,
        None,
        Damper::new(modal_damping).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?,
        (),
    )?;

    let m_p = graph.port(m_node, "p")?;
    let (sa, sb) = (graph.port(s_node, "a")?, graph.port(s_node, "b")?);
    let (da, db, d_heat) = (
        graph.port(d_node, "a")?,
        graph.port(d_node, "b")?,
        graph.port(d_node, "heat")?,
    );
    graph.attach_common_flow(m_p, sa, 1.0);
    graph.attach_common_flow(m_p, da, 1.0);
    graph.bind_zero_boundary(sb);
    graph.bind_zero_boundary(db);
    graph.add_heat_route(
        d_heat,
        Vec::new(),
        Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
        RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
    );

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredAcousticMemberOutput {
        created_nodes: vec![m_name, s_name, d_name],
        exposed_port: Some(m_p),
        property_receipts,
        parameter_sources,
    })
}

fn lower_acoustic_duct_family(
    ctx: &AcousticFamilyContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredAcousticMemberOutput, LoweringError> {
    let scope = format!("acoustic:{}", ctx.member.name);
    let mut recorder = ProvenanceRecorder::default();
    let inertance = acoustic_param(ctx.member, "acoustic_inertance_kg_m4", &mut recorder)?;
    let resistance = acoustic_param(ctx.member, "viscothermal_resistance", &mut recorder)?;

    let l_name = format!("{}.inertance", ctx.member.name);
    let r_name = format!("{}.resistance", ctx.member.name);
    let l_node = graph.add_with_tangent_and_residual(
        &l_name,
        None,
        Mass::in_domain(PortKind::FluidPressureFlux, inertance).map_err(|source| {
            LoweringError::Element {
                item: scope.clone(),
                source,
            }
        })?,
        Motion {
            position_m: 0.0,
            velocity_m_s: 0.0,
        },
    )?;
    let r_node = graph.add_with_tangent_and_residual(
        &r_name,
        None,
        Damper::in_domain(PortKind::FluidPressureFlux, resistance).map_err(|source| {
            LoweringError::Element {
                item: scope.clone(),
                source,
            }
        })?,
        (),
    )?;
    let l_p = graph.port(l_node, "p")?;
    let (ra, rb, r_heat) = (
        graph.port(r_node, "a")?,
        graph.port(r_node, "b")?,
        graph.port(r_node, "heat")?,
    );
    graph.attach_common_flow(l_p, ra, 1.0);
    graph.bind_zero_boundary(rb);
    graph.add_heat_route(
        r_heat,
        Vec::new(),
        Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
        RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
    );
    if let Some(target_name) = &ctx.member.coupled_to {
        let target_port =
            ctx.member_ports
                .get(target_name)
                .copied()
                .ok_or_else(|| LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "coupled acoustic member '{target_name}' has not been lowered yet"
                    ),
                })?;
        // Duct inertance `l_p` (EffortIn) joins series FlowIn compliance/cavity
        // and resistance ports on one common_flow junction.
        graph.attach_common_flow(l_p, target_port, 1.0);
    }

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredAcousticMemberOutput {
        created_nodes: vec![l_name, r_name],
        exposed_port: Some(l_p),
        property_receipts,
        parameter_sources,
    })
}

fn lower_acoustic_cavity_family(
    ctx: &AcousticFamilyContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredAcousticMemberOutput, LoweringError> {
    let scope = format!("acoustic:{}", ctx.member.name);
    let mut recorder = ProvenanceRecorder::default();
    let compliance = acoustic_param(ctx.member, "acoustic_compliance_m5_n", &mut recorder)?;

    // Multi-mode standing-wave ModalBank fusion in FluidPressureFlux domain
    // when `mode_count >= 2` is declared on a cavity member.
    if let Some(mode_count) = acoustic_mode_count(ctx.member, &scope, &mut recorder)?
        && mode_count >= 2
    {
        let targeted_by_duct = ctx.spec.members.iter().any(|other| {
            other.family == "duct" && other.coupled_to.as_deref() == Some(ctx.member.name.as_str())
        });
        if targeted_by_duct {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "multi-mode ModalBank cavity exposes an EffortIn port and cannot be directly targeted by a duct EffortIn common-flow junction".to_owned(),
            });
        }
        let fundamental_hz = acoustic_param(ctx.member, "fundamental_frequency_hz", &mut recorder)?;
        if !(fundamental_hz.is_finite() && fundamental_hz > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "fundamental_frequency_hz must be positive finite, got {fundamental_hz}"
                ),
            });
        }
        if !(compliance.is_finite() && compliance > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "acoustic_compliance_m5_n must be positive finite, got {compliance}"
                ),
            });
        }
        let modal_damping = match ctx.member.parameters.get("modal_damping") {
            Some(&(val, dims)) => {
                if !(val.is_finite() && val >= 0.0) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!("modal_damping must be non-negative finite, got {val}"),
                    });
                }
                recorder.record_declared_field("modal_damping", val, dims, &scope, "modal_damping");
                val
            }
            None => 0.0,
        };
        let k1 = 1.0 / compliance;
        let omega1 = 2.0 * PI * fundamental_hz;
        let inertance = k1 / (omega1 * omega1);
        let mut masses = Vec::with_capacity(mode_count);
        let mut stiffnesses = Vec::with_capacity(mode_count);
        let mut dampings = Vec::with_capacity(mode_count);
        let mut participation = Vec::with_capacity(mode_count);
        for n in 1..=mode_count {
            let nf = n as f64;
            masses.push(inertance);
            stiffnesses.push(nf * nf * k1);
            dampings.push(modal_damping);
            participation.push(1.0);
        }
        let bank = crate::elements::ModalBank::new(
            PortKind::FluidPressureFlux,
            masses,
            stiffnesses,
            dampings,
            participation,
        )
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let state = bank.zero_state();
        let has_heat = bank.has_heat();
        let bank_name = format!("{}.modal_bank", ctx.member.name);
        let bank_node = graph.add_with_tangent_and_residual(&bank_name, None, bank, state)?;
        let bank_p0 = graph.port(bank_node, "p0")?;
        let is_coupled_target = ctx
            .spec
            .members
            .iter()
            .any(|other| other.coupled_to.as_deref() == Some(ctx.member.name.as_str()));
        if !is_coupled_target {
            graph.bind_zero_boundary(bank_p0);
        }
        if has_heat {
            let b_heat = graph.port(bank_node, "heat")?;
            graph.add_heat_route(
                b_heat,
                Vec::new(),
                Some(ambient_heat_sink(&scope, ctx.spec.ambient_temperature_k)?),
                RouteTemperature::Fixed(ctx.spec.ambient_temperature_k),
            );
        }
        let (property_receipts, parameter_sources) = recorder.finish();
        return Ok(LoweredAcousticMemberOutput {
            created_nodes: vec![bank_name],
            exposed_port: Some(bank_p0),
            property_receipts,
            parameter_sources,
        });
    }

    let c_name = format!("{}.compliance", ctx.member.name);
    let c_node = graph.add_with_tangent_and_residual(
        &c_name,
        None,
        Storage::in_domain(PortKind::FluidPressureFlux, compliance).map_err(|source| {
            LoweringError::Element {
                item: scope,
                source,
            }
        })?,
        0.0,
    )?;
    let c_p = graph.port(c_node, "p")?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredAcousticMemberOutput {
        created_nodes: vec![c_name],
        exposed_port: Some(c_p),
        property_receipts,
        parameter_sources,
    })
}

// ============================================================================
// Canonical JSON & Hashing Helpers (Zero External Dependencies)
// ============================================================================

fn push_len_prefixed(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f64(out: &mut String, v: f64) {
    use std::fmt::Write;
    if v.is_finite() {
        let _ = write!(out, "{v:.17e}");
    } else {
        out.push_str("null");
    }
}

fn push_json_str_slice(out: &mut String, items: &[String]) {
    out.push('[');
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_str(out, item);
    }
    out.push(']');
}

fn push_json_dims(out: &mut String, dims: Dims) {
    use std::fmt::Write;
    out.push('[');
    for (idx, d) in dims.0.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{d}");
    }
    out.push(']');
}

fn push_json_fidelity(out: &mut String, rung: &FidelityRung) {
    use std::fmt::Write;
    out.push_str("{\"kind\":");
    push_json_str(out, FidelityRungKind::from(rung).as_str());
    match rung {
        FidelityRung::Lumped => {}
        FidelityRung::Modal { mode_count } => {
            let _ = write!(out, ",\"mode_count\":{mode_count}");
        }
        FidelityRung::ReducedOrder { basis_dim } => {
            let _ = write!(out, ",\"basis_dim\":{basis_dim}");
        }
        FidelityRung::OneDField { cells } => {
            let _ = write!(out, ",\"cells\":{cells}");
        }
        FidelityRung::FiniteElement { order, h_target } => {
            let _ = write!(out, ",\"order\":{order},\"h_target_m\":");
            push_json_f64(out, h_target.value);
        }
        FidelityRung::LatticeBoltzmann { dx } => {
            out.push_str(",\"dx_m\":");
            push_json_f64(out, dx.value);
        }
        FidelityRung::BoundaryElement { panels } => {
            let _ = write!(out, ",\"panels\":{panels}");
        }
    }
    out.push('}');
}

fn push_json_property_receipts(out: &mut String, receipts: &[PropertyUsageReceipt]) {
    use std::fmt::Write;
    out.push('[');
    for (idx, r) in receipts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"receipt_hash\":");
        push_json_str(out, &r.content_hash().to_hex());
        out.push_str(",\"property\":");
        push_json_str(out, &r.property);
        out.push_str(",\"selected_claim\":");
        push_json_str(out, &r.selected.0.to_hex());
        out.push_str(",\"policy\":");
        push_json_str(out, r.policy);
        let _ = write!(
            out,
            ",\"observation_backed\":{},\"evaluator_version\":{},\"considered_count\":{},\"in_domain_count\":{},\"query_point\":{{",
            r.observation_backed,
            r.evaluator_version,
            r.considered.len(),
            r.in_domain.len()
        );
        for (q_idx, (axis, val)) in r.query_point.iter().enumerate() {
            if q_idx > 0 {
                out.push(',');
            }
            push_json_str(out, axis);
            out.push(':');
            push_json_f64(out, *val);
        }
        out.push_str("}}");
    }
    out.push(']');
}

fn push_json_param_sources(out: &mut String, params: &[ParameterProvenance]) {
    use std::fmt::Write;
    out.push('[');
    for (idx, p) in params.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"parameter\":");
        push_json_str(out, &p.parameter);
        out.push_str(",\"value\":");
        push_json_f64(out, p.value);
        out.push_str(",\"dims\":");
        push_json_dims(out, p.dims);
        out.push_str(",\"source\":");
        match &p.source {
            ParameterSource::MatDbClaim {
                card_hash,
                property,
                receipt_hash,
                selected_claim,
                observation_backed,
            } => {
                out.push_str("{\"kind\":\"matdb_claim\",\"card_hash\":");
                push_json_str(out, &card_hash.to_hex());
                out.push_str(",\"property\":");
                push_json_str(out, property);
                out.push_str(",\"receipt_hash\":");
                push_json_str(out, &receipt_hash.to_hex());
                out.push_str(",\"selected_claim\":");
                push_json_str(out, &selected_claim.to_hex());
                let _ = write!(out, ",\"observation_backed\":{observation_backed}}}");
            }
            ParameterSource::ConstitutiveModelParam {
                card_hash,
                model_hash,
                law,
                law_version,
                parameter,
            } => {
                out.push_str("{\"kind\":\"constitutive_model_param\",\"card_hash\":");
                push_json_str(out, &card_hash.to_hex());
                out.push_str(",\"model_hash\":");
                push_json_str(out, &model_hash.to_hex());
                out.push_str(",\"law\":");
                push_json_str(out, law);
                let _ = write!(out, ",\"law_version\":{law_version},\"parameter\":");
                push_json_str(out, parameter);
                out.push('}');
            }
            ParameterSource::GeometryDerived {
                geometry_fingerprint,
                generator,
                formula,
            } => {
                out.push_str("{\"kind\":\"geometry_derived\",\"geometry_fingerprint\":");
                push_json_str(out, &geometry_fingerprint.to_hex());
                out.push_str(",\"generator\":");
                push_json_str(out, generator);
                out.push_str(",\"formula\":");
                push_json_str(out, formula);
                out.push('}');
            }
            ParameterSource::DeclaredAssemblyField { item, field } => {
                out.push_str("{\"kind\":\"declared_assembly_field\",\"item\":");
                push_json_str(out, item);
                out.push_str(",\"field\":");
                push_json_str(out, field);
                out.push('}');
            }
        }
        out.push('}');
    }
    out.push(']');
}

#[cfg(test)]
mod source_admission_tests {
    use super::*;
    use crate::elements::{GasVolume, SignalLimiter};
    use fs_qty::QtyAny;
    use fs_scenario::EntityDeclaration;

    #[test]
    fn scalar_sources_preserve_signal_units_and_refuse_vector_or_stream_broadcast() {
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("sources"))
            .unwrap();
        let entity = catalog
            .declare(EntityDeclaration::part(root, "receiver"))
            .unwrap();
        let mut graph = LoweringGraph::new();
        for (name, width) in [("scalar", 1), ("vector", 2)] {
            let node = graph
                .add_with_tangent(
                    name,
                    Some(entity),
                    SignalLimiter::new(vec![0.0; width], vec![1.0; width]).unwrap(),
                    (),
                )
                .unwrap();
            let port = graph.port(node, "input").unwrap();
            graph.expose_port(entity, name, port);
        }
        let gas = GasVolume::new(287.0, 1.4, 0).unwrap();
        let contents = gas.contents(101_325.0, 300.0, 1.0, &[]).unwrap();
        let node = graph
            .add_with_tangent("gas", Some(entity), gas, contents)
            .unwrap();
        let port = graph.port(node, "stream").unwrap();
        graph.expose_port(entity, "stream", port);

        for (port, dims, reason) in [
            ("scalar", TEMPERATURE_DIMS, "dimensions"),
            ("vector", Dims::NONE, "2-coefficient"),
            ("stream", Dims([0, 1, -1, 0, 0, 0]), "stream component"),
        ] {
            let source = SourceDecl {
                name: "drive".to_owned(),
                target: SourceTarget::Port {
                    entity,
                    port: port.to_owned(),
                },
                history: TimeHistory::Constant(QtyAny::new(0.5, dims)),
            };
            let error = lower_source(&source, &catalog, &mut graph, false)
                .expect_err("scalar source cannot discard dimensions or invent a vector shape");
            assert!(
                matches!(error, LoweringError::Invalid { ref item, ref detail }
                if item == "source:drive" && detail.contains(port) && detail.contains(reason))
            );
        }
        let source = SourceDecl {
            name: "dimensionless".to_owned(),
            target: SourceTarget::Port {
                entity,
                port: "scalar".to_owned(),
            },
            history: TimeHistory::Constant(QtyAny::dimensionless(0.5)),
        };
        lower_source(&source, &catalog, &mut graph, false)
            .expect("dimensionless scalar signal remains supported");
    }

    #[cfg(all(
        feature = "slices",
        feature = "plate-slices",
        feature = "conduction-slices",
        feature = "cht-slices"
    ))]
    #[test]
    fn assembly_reference_generated_tables_match_live_registry() {
        const BEGIN: &str = "<!-- BEGIN GENERATED: lowering-registry -->\n";
        const END: &str = "<!-- END GENERATED: lowering-registry -->";

        let mut reg = LoweringRegistry::with_kernel_defaults();
        owners::register_owner_defaults(&mut reg);
        let generated = reg.render_reference_tables_markdown();

        let doc_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/ASSEMBLY_REFERENCE.md");
        let doc = std::fs::read_to_string(&doc_path)
            .expect("docs/ASSEMBLY_REFERENCE.md must exist");
        let start = doc
            .find(BEGIN)
            .expect("docs/ASSEMBLY_REFERENCE.md missing BEGIN GENERATED: lowering-registry marker")
            + BEGIN.len();
        let stop = doc[start..]
            .find(END)
            .map(|offset| start + offset)
            .expect("docs/ASSEMBLY_REFERENCE.md missing END GENERATED: lowering-registry marker");

        if std::env::var_os("FRANKENSIM_UPDATE_ASSEMBLY_REFERENCE").is_some() {
            let mut updated = String::with_capacity(doc.len() + generated.len());
            updated.push_str(&doc[..start]);
            updated.push_str(&generated);
            updated.push_str(&doc[stop..]);
            std::fs::write(&doc_path, updated).expect("write updated docs/ASSEMBLY_REFERENCE.md");
            return;
        }

        assert_eq!(
            &doc[start..stop],
            generated,
            "docs/ASSEMBLY_REFERENCE.md generated LoweringRegistry tables are out of sync with the live registry; regenerate with FRANKENSIM_UPDATE_ASSEMBLY_REFERENCE=1 cargo ltest --offline -p fs-system --lib --features slices,plate-slices,conduction-slices,cht-slices assembly_reference_generated_tables_match_live_registry"
        );
    }
}
