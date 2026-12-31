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
use fs_scenario::assembly::{AssemblyError, GeometrySource, MaterialRef, ParameterKey};
use fs_scenario::entity::{Entity, EntityCatalog, EntityId, EntityKind};

use crate::elements::{
    Conductance, Damper, ElementError, FlowSource, Force, Heater, Mass, Motion, Slider, SliderEnd,
    Slip, SourceAccount, Spring, Storage, Waveform,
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

/// A card's property along its temperature axis, and the heat stores built on one.
mod card_line;
/// Controllers from the description, lowered onto held sampled laws.
mod control;

/// Tracked Component oracle table and registration-time validation gate.
pub mod oracle_table;

/// Card-bound diffuse-gray surface exchange on the shared thermal ports.
mod radiation;
mod slab;
mod thermal_contact;

pub use oracle_table::{
    COMPONENT_ORACLE_SCHEMA, ComponentOracleRow, ComponentOracleTable, OracleKind,
    TRACKED_COMPONENT_ORACLES_JSON, canonical_component_name, canonicalize_type_name,
};

/// Acoustic family lowering constructors (string, plate, duct, cavity).
mod acoustic;
/// Built-in kernel default part, source, and interface lowering constructors.
mod builtins;
/// Kinematic joint, weight, and involute gear-mesh lowering constructors.
mod gear;
/// Owner-extensible `LoweringRegistry` orchestration and table rendering.
mod registry;
/// Canonical JSON/byte serialization and provenance verification for `LoweringReceipt`.
mod serialization;

pub use builtins::{register_kernel_defaults, try_register_kernel_defaults};
#[allow(unused_imports)] // Re-exported for owner slices under `--features slices`.
pub(crate) use builtins::{
    attach_mech_endpoint, lumped_initial_temp, query_thermal_conductance,
    record_time_history_provenance, route_dissipated_heat, time_history_to_waveform,
};
use builtins::{ambient_heat_sink, owning_part_decl, wire_thermal_ends};
pub use registry::LoweringRegistry;
use serialization::{push_json_f64, push_json_str, push_len_prefixed};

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
pub(crate) const TORQUE_DIMS: Dims = Dims([2, 1, -2, 0, 0, 0]);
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
            JointKind::Free => "free",
            JointKind::Ball => "ball",
        }
    }

    const fn discriminant(self) -> u8 {
        match self.0 {
            JointKind::Fixed => 0,
            JointKind::Revolute => 1,
            JointKind::Prismatic => 2,
            JointKind::Helical => 3,
            JointKind::Free => 4,
            JointKind::Ball => 5,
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
    /// Mesh card content hash (`None` when stiffness is computed from tooth geometry).
    pub mesh_card: Option<ContentHash>,
    /// Mesh card family dispatched.
    pub card_family: String,
    /// Kinematic transmission ratio applied.
    pub ratio: f64,
    /// Named involute geometric checks passed (`equal_base_pitch`, `contact_ratio_gt_1`, `no_interference`).
    pub geometry_checks_passed: Vec<String>,
    /// Status of validating the stiffness card against declared gear geometry.
    pub card_geometry_status: String,
    /// Non-fatal warnings recorded during gear-mesh lowering (e.g., rack undercut, unchecked card).
    pub warnings: Vec<String>,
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
        DraftGeometrySource::Frame2d(f) => hash_parametric_geometry(&f.to_geometry_source()),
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
        DraftGeometrySource::Frame2d(_) => "Frame2d.draft.v1".to_owned(),
        DraftGeometrySource::Primitive(p) => match p {
            PrimitiveShape::Box { .. } => "Primitive.Box.draft.v1".to_owned(),
            PrimitiveShape::Cylinder { .. } => "Primitive.Cylinder.draft.v1".to_owned(),
            PrimitiveShape::Sphere { .. } => "Primitive.Sphere.draft.v1".to_owned(),
            PrimitiveShape::Tube { .. } => "Primitive.Tube.draft.v1".to_owned(),
            PrimitiveShape::Planform { .. } => "Primitive.Planform.draft.v1".to_owned(),
            PrimitiveShape::Rotor { .. } => "Primitive.Rotor.draft.v1".to_owned(),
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
        DraftGeometrySource::Primitive(PrimitiveShape::Planform { .. } | PrimitiveShape::Rotor { .. })
        | DraftGeometrySource::Frame2d(_)
        | DraftGeometrySource::Standard(_) => None,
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
    probe_observers: BTreeMap<String, Observer>,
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
    fallback_boundary_values: BTreeMap<PortRef, f64>,
    ground_entities: BTreeSet<EntityId>,
    initial_guesses: BTreeMap<PortRef, Vec<f64>>,
    deferred_signals: Vec<(EntityId, &'static str, EntityId, &'static str, String)>,
    observers: BTreeMap<EntityId, Observer>,
    probe_observers: BTreeMap<String, Observer>,
    #[cfg(feature = "plate-slices")]
    radiating_surfaces: BTreeMap<EntityId, crate::acoustic::RadiatingModalSurface>,
    consumed_sources: BTreeMap<usize, SourceLoweringReceipt>,
    consumed_joints: BTreeMap<usize, LoweredJointOutput>,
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
            fallback_boundary_values: BTreeMap::new(),
            ground_entities: BTreeSet::new(),
            initial_guesses: BTreeMap::new(),
            deferred_signals: Vec::new(),
            observers: BTreeMap::new(),
            probe_observers: BTreeMap::new(),
            #[cfg(feature = "plate-slices")]
            radiating_surfaces: BTreeMap::new(),
            consumed_sources: BTreeMap::new(),
            consumed_joints: BTreeMap::new(),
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

    /// Mark a declared joint index as consumed natively by an owner group
    /// constructor so the per-joint fallback pass skips it and emits the
    /// recorded receipt instead.
    #[cfg_attr(not(feature = "slices"), allow(dead_code))]
    pub(crate) fn consume_joint(
        &mut self,
        index: usize,
        joint_name: &str,
        group_name: &str,
        output: LoweredJointOutput,
    ) -> Result<(), LoweringError> {
        if self.consumed_joints.contains_key(&index) {
            return Err(LoweringError::Invalid {
                item: format!("joint:{joint_name}"),
                detail: format!("already lowered by another owner group before '{group_name}'"),
            });
        }
        self.consumed_joints.insert(index, output);
        Ok(())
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
        self.fallback_boundary_values.insert(port, 0.0);
    }

    /// Supply a constant scalar input only if no declared connection or
    /// boundary uses this port once lowering finishes.
    pub fn bind_constant_boundary_if_unconnected(&mut self, port: PortRef, value: f64) {
        self.fallback_boundary_values.insert(port, value);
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
        for (port, value) in self.fallback_boundary_values {
            match self.builder.boundary(
                port,
                Box::new(move |_t_s: f64, _dt_s: f64, out: &mut [f64]| out.fill(value)),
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
            probe_observers: self.probe_observers,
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
        if let Err(AssemblyError::UnknownPropertyDefaulted { property }) =
            mat_ref.require_known(property)
        {
            return Err(LoweringError::UnknownPropertyDefaulted {
                item: item_scope.to_owned(),
                property,
            });
        }
        let card = cards
            .material(&mat_ref.card)
            .ok_or(LoweringError::MissingCard {
                item: item_scope.to_owned(),
                card_kind: "material",
                card_hash: mat_ref.card,
            })?;
        require_mentioned(item_scope, &mat_ref.query_point, card)?;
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
        require_mentioned(item_scope, &third_body.query_point, card)?;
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

/// A query ignores a condition that the selected claim never mentions. So a
/// declared condition that no source on the card mentions is refused here: it is
/// misspelled, or it describes another material, and the values would come back
/// as if it had been checked. Temperature and pressure describe the surroundings,
/// which every query carries, so a card may leave them out.
pub(crate) fn require_mentioned(
    item_scope: &str,
    declared: &[(ParameterKey, QtyAny)],
    card: &MaterialCard,
) -> Result<(), LoweringError> {
    const SURROUNDINGS: [&str; 4] = ["T", "temperature", "P", "pressure"];
    let mentioned = |axis: &str| {
        card.claims()
            .claims_ordered()
            .any(|(_, claim)| claim.declares_axis(axis))
            || card
                .models()
                .iter()
                .any(|model| model.validity.bound(axis).is_some())
    };
    let unknown: Vec<String> = declared
        .iter()
        .map(|(key, _)| key.name.as_str())
        .filter(|name| !SURROUNDINGS.contains(name) && !mentioned(name))
        .map(|name| {
            // A card's table may write `temper_state` where the compiled card writes `temper-state`.
            let twin = [name.replace('_', "-"), name.replace('-', "_")];
            match twin.iter().find(|other| mentioned(other)) {
                Some(other) => format!("`{name}` (this card writes `{other}`)"),
                None => format!("`{name}`"),
            }
        })
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    Err(LoweringError::Invalid {
        item: item_scope.to_owned(),
        detail: format!(
            "no source on this card mentions {}; remove it or use a card that states it",
            unknown.join(", ")
        ),
    })
}

pub(crate) fn build_query_point(
    item_scope: &str,
    declared: &[(fs_scenario::assembly::ParameterKey, fs_qty::QtyAny)],
    ambient_temp_k: f64,
    ambient_pressure_pa: f64,
    (claims, property): (&ClaimSet, &str),
) -> Result<QueryPoint, LoweringError> {
    let abs_t = QuantitySpec::semantic(SemanticType::new(AbsTemp, ValueForm::Static));
    let press_q = QuantitySpec::semantic(SemanticType::new(
        fs_qty::semantic::QuantityKind::Pressure,
        ValueForm::Static,
    ));
    let list = claims.claims_for(property);
    let typed_t = !list.is_empty()
        && list
            .iter()
            .all(|(_, c)| c.validity.axis_quantities().get("T") == Some(&abs_t));
    // A declared key takes the one spec its bounding claims agree on; never a guess. A bare
    // quantity has dims alone, so the semantic kinds it takes are absolute temperature
    // (kelvin), pressure and moisture (a plain number in the basis that the card names);
    // under another it stays untyped and the query refuses the axis.
    let moisture = |s: QuantitySpec| {
        s.semantic_type().is_some_and(|kind| {
            kind.form() == ValueForm::Static
                && matches!(kind.kind(), fs_qty::semantic::QuantityKind::Moisture(_))
        })
    };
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
            Some(s) if s.semantic_type().is_none() || s == abs_t || s == press_q || moisture(s) => {
                Ok(Some(s))
            }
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
    /// The caller's gate for numerical setup. During component inspection
    /// there is no gate and the constructor must stop before any solve.
    pub setup_gate: Option<&'a fs_exec::CancelGate>,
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
    /// Resolved mesh card entry (`None` when `:stiffness-model tooth` derives stiffness from teeth).
    pub card: Option<&'a InterfaceCardEntry>,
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
    /// Named involute geometric checks passed.
    pub geometry_checks_passed: Vec<String>,
    /// Status of validating the stiffness card against declared gear geometry.
    pub card_geometry_status: String,
    /// Non-fatal warnings recorded during gear-mesh lowering.
    pub warnings: Vec<String>,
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
    /// Optional per-probe readers keyed by declared probe name (for example,
    /// positioned thermocouples sampling a 3-D finite-element field at an
    /// interior coordinate rather than the part's volume mean).
    pub probe_observers: BTreeMap<String, Observer>,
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
    /// A voxel channel with a prescribed base temperature and a heat-rate probe.
    VoxelCht {
        /// Maximum cell-centre temperature across the solid and fluid [K].
        peak_temperature_k: f64,
        /// Heat entering the modeled domain through the base [W].
        base_heat_w: f64,
    },
    /// A rotor's accepted aerodynamic blade loads from its `loads` signal port.
    RotorLoads {
        /// Axial thrust along the joint axis, N.
        thrust_n: f64,
        /// Aerodynamic resisting torque about the joint axis, N*m.
        torque_nm: f64,
        /// Axial induced velocity at the rotor disk, m/s.
        induced_velocity_m_s: f64,
    },
    /// A planar structural frame/truss's accepted stress, deflection, drift, and strain energy.
    Frame2d {
        /// Peak member axial stress `max |N/A|`, Pa.
        max_axial_stress_pa: f64,
        /// Peak combined axial + bending outer-fiber stress, Pa.
        max_combined_stress_pa: f64,
        /// Peak utilization ratio `combined_stress / allowable`, 1.
        max_stress_ratio: f64,
        /// Peak nodal translational displacement, m.
        max_displacement_m: f64,
        /// Peak member transverse chord drift ratio, 1.
        max_drift_ratio: f64,
        /// Elastic strain energy, J.
        strain_energy_j: f64,
    },
}

/// Reads one part's [`Observed`] value from a state of its lowered system.
pub type Observer = Box<dyn Fn(&System) -> Option<Observed>>;

/// A live scalar value held for a declared constant source during a step.
///
/// The caller must keep the returned value finite and unchanged throughout a
/// kernel step, including its proposal retries. Runtime bindings latch their
/// input before stepping. The closure's external state is not a System checkpoint.
pub type ConstantSourceBinding = Arc<dyn Fn() -> f64 + Send + Sync>;


#[cfg(test)]
mod source_admission_tests {
    use super::builtins::lower_source;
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
        feature = "cht-slices",
        feature = "nuclear-slices",
        feature = "aero-slices",
        feature = "machine-slices",
        feature = "solid-slices"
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
            "docs/ASSEMBLY_REFERENCE.md generated LoweringRegistry tables are out of sync with the live registry; regenerate with FRANKENSIM_UPDATE_ASSEMBLY_REFERENCE=1 cargo ltest --offline -p fs-system --lib --features slices,plate-slices,conduction-slices,cht-slices,nuclear-slices,aero-slices,machine-slices,solid-slices assembly_reference_generated_tables_match_live_registry"
        );
    }
}
