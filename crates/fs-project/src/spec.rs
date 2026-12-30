//! The `.fsim` semantic model for the ratified thermal-design-assurance
//! vertical (record `frankensim-vertical-ratification-v1`), with the Five
//! Explicits mandatory and every remaining mandatory section named by a typed
//! violation when absent.
//!
//! Sections are `Option`s so recognition can be lenient and validation can
//! name every omission instead of refusing at the first; an ADMISSIBLE
//! project is exactly one whose [`ProjectSpec::validate`] returns no
//! violations. Declared-empty collections are deliberately distinct from
//! omitted sections: `(cooling (fans) (vents))` states "no fans" as a fact,
//! while a missing `cooling` section is a violation.

use std::collections::{BTreeMap, BTreeSet};

use fs_io::MeshSelector;
use fs_qty::{Dims, QtyAny};
use fs_scenario::{EntityDeclaration, EntityId, EntityKind, InterfacePair, Violation};

#[path = "spec/enclosure.rs"]
mod enclosure;
#[path = "spec/scenario_assembly.rs"]
mod scenario_assembly;
pub use enclosure::{ConductionEnclosure, EnclosureRadiatingSurface, EnclosureViewFactorEvidence};
pub use scenario_assembly::{
    ACCELERATION_DIMS, LoweredProjectAssembly, ProjectConfigurationState, ProjectNoteBinding,
    ProjectParameterAssignment, ProjectPerformanceSection, ScenarioAssemblySection,
    parse_reference_state, reference_state_slug,
};

/// SI dimension vectors this schema checks against.
pub mod dims {
    use fs_qty::Dims;

    /// Kelvin.
    pub const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
    /// Watt.
    pub const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
    /// Watt per square metre.
    pub const HEAT_FLUX: Dims = Dims([0, 1, -3, 0, 0, 0]);
    /// Watt per square metre-kelvin.
    pub const HEAT_TRANSFER_COEFFICIENT: Dims = Dims([0, 1, -3, -1, 0, 0]);
    /// Pascal.
    pub const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
    /// Torque.
    pub const TORQUE: Dims = Dims([2, 1, -2, 0, 0, 0]);
    /// Metre.
    pub const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
    /// Second.
    pub const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
    /// Cubic metre per second.
    pub const VOLUMETRIC_FLOW: Dims = Dims([3, 0, -1, 0, 0, 0]);
    /// Square metre.
    pub const AREA: Dims = Dims([2, 0, 0, 0, 0, 0]);
    /// Joule.
    pub const ENERGY: Dims = Dims([2, 1, -2, 0, 0, 0]);
    /// Volumetric heat capacity, J/(m³ K).
    pub const VOLUMETRIC_HEAT_CAPACITY: Dims = Dims([-1, 1, -2, -1, 0, 0]);
    /// Areal heat capacity, J/(m² K).
    pub const AREAL_HEAT_CAPACITY: Dims = Dims([0, 1, -2, -1, 0, 0]);
    /// Specific enthalpy, J/kg.
    pub const SPECIFIC_ENTHALPY: Dims = Dims([2, 0, -2, 0, 0, 0]);
    /// Reference mass density, kg/m³.
    pub const DENSITY: Dims = Dims([-3, 1, 0, 0, 0, 0]);
}

/// Project metadata: who the study is for and what decision it feeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Metadata {
    /// Project name.
    pub name: String,
    /// Creation date (ISO-8601 day).
    pub created: String,
    /// Context of use: where the answer will be relied on.
    pub context_of_use: String,
    /// The engineering decision the result is intended to inform.
    pub intended_decision: String,
    /// Decision gate controlling whether an indeterminate result may be used.
    pub decision_gate: DecisionGate,
    /// Consequence framing for a wrong or unsupported decision.
    pub consequence: ConsequenceClass,
}

impl Metadata {
    /// Whether this context may proceed with an explicitly indeterminate
    /// assessment. Safety-significant contexts always require a determinate
    /// result even when the intended use is nominally exploratory.
    #[must_use]
    pub const fn permits_indeterminate(&self) -> bool {
        matches!(self.decision_gate, DecisionGate::ScopingEstimate)
            && !matches!(self.consequence, ConsequenceClass::SafetyCritical)
    }
}

/// Intended decision gate for one project context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DecisionGate {
    /// Early scoping may retain an explicit Indeterminate result.
    ScopingEstimate,
    /// A design choice requires a determinate comparison.
    DesignSelection,
    /// Compliance sign-off requires a determinate, fully sourced verdict.
    ComplianceSignoff,
}

impl DecisionGate {
    /// Stable schema/report slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ScopingEstimate => "scoping-estimate",
            Self::DesignSelection => "design-selection",
            Self::ComplianceSignoff => "compliance-signoff",
        }
    }
}

/// Consequence framing for the intended decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConsequenceClass {
    /// Advisory exploration with no direct release authority.
    Advisory,
    /// Reliability or service-life decision.
    Reliability,
    /// Damage, personnel, or regulatory safety consequence.
    SafetyCritical,
}

impl ConsequenceClass {
    /// Stable schema/report slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Advisory => "advisory",
            Self::Reliability => "reliability",
            Self::SafetyCritical => "safety-critical",
        }
    }
}

/// The versions pillar of the Five Explicits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Versions {
    /// `.fsim` schema version (must equal [`crate::FSIM_VERSION`]).
    pub schema: u32,
    /// Constellation lock digest the project was authored against.
    pub constellation: String,
    /// Workspace revision the project was authored against.
    pub workspace: String,
}

/// The seeds pillar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seeds {
    /// Root seed; every derived stream is keyed from it by logical
    /// identity, never by scheduling.
    pub root: u64,
}

/// The budgets pillar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Budgets {
    /// Wall-clock solve budget (seconds).
    pub solve_time: QtyAny,
    /// Peak memory budget in bytes.
    pub memory_bytes: u64,
    /// Relative accuracy target for the primary quantity of interest.
    pub accuracy_rel: f64,
}

/// The units pillar: an explicit acknowledgment that stored quantities are
/// coherent SI base values, plus the preferred display family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitsDoctrine {
    /// Storage convention; the only admitted value is `"si-base"`.
    pub storage: String,
    /// Display preference recorded for report rendering.
    pub display: String,
}

/// One imported geometry artifact, referenced through its quarantine
/// receipt — geometry lives in artifacts, never inline in the project.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryArtifact {
    /// Role in the assembly ("enclosure", "board", "heatsink", ...).
    pub role: String,
    /// Declared source format from the import receipt.
    pub format: String,
    /// Content hash of the raw source bytes from `fs_io::ImportReceipt`.
    pub source_hash: u64,
    /// Parser version that produced the receipt.
    pub parser_version: String,
    /// Optional declared uniform surface-offset band (schema v7): the as-built
    /// surface lies within +/- this distance of the declared one, along its
    /// outward normal. The solve stage propagates it into the Geometry budget
    /// term. Absent means undeclared, never exact.
    pub surface_offset: Option<SurfaceOffset>,
}

/// A declared symmetric normal-offset band on an artifact's surface, with the
/// basis and source that justify it; an engineering declaration, not a
/// measured as-built deviation.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceOffset {
    /// Offset half-width, metres, strictly positive.
    pub offset_m: f64,
    /// Why the band has this width (for example `drawing-general-tolerance`).
    pub basis: String,
    /// Where the width comes from.
    pub source: String,
}

/// One mesh-index-free assignment declared in the project file.
///
/// `target` is a project-local declared entity name. The L6 assignment
/// adapter resolves it to the actual [`EntityId`] and gives fs-io only that
/// persistent token; a raw mesh ordinal is never an identity.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryAssignment {
    /// Geometry artifact role this selector operates on.
    pub artifact: String,
    /// Declared region or interface name to bind.
    pub target: String,
    /// Explicit coordinate unit carried into the fs-io receipt.
    pub length_unit: String,
    /// Deterministic named/geometric selector.
    pub selector: MeshSelector,
    /// Whether overlap with other overlap-enabled assignments is intentional.
    pub allow_overlap: bool,
}

/// One entity declaration with a persistent identity. Names are the
/// project-local namespace; identities are recomputed from the declarations
/// through `fs-scenario`'s entity machinery, and an optional expected token
/// pins the identity so silent drift is caught on load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntityDecl {
    /// Root assembly.
    Assembly {
        /// Declared (identity-bearing) name.
        name: String,
        /// Display name (never part of the identity).
        display: String,
        /// Expected identity token (`kind:hex`), verified when present.
        expect_id: Option<String>,
    },
    /// Part under an assembly.
    Part {
        /// Parent assembly's declared name.
        parent: String,
        /// Declared name.
        name: String,
        /// Display name.
        display: String,
        /// Expected identity token.
        expect_id: Option<String>,
    },
    /// Region under a part.
    Region {
        /// Parent part's declared name.
        parent: String,
        /// Declared name.
        name: String,
        /// Display name.
        display: String,
        /// Expected identity token.
        expect_id: Option<String>,
    },
    /// A boundary patch of a part (fsim v8): a named set of exterior faces,
    /// selected by one geometry assignment. It has no volume, seed or
    /// material. A `power` row naming a surface is heat entering uniformly
    /// through it (for example a chip footprint), and its faces take
    /// precedence over the enclosing region's thermal boundary rows.
    Surface {
        /// Parent part's declared name.
        parent: String,
        /// Declared name.
        name: String,
        /// Display name.
        display: String,
        /// Expected identity token.
        expect_id: Option<String>,
    },
    /// Interface between two regions.
    Interface {
        /// Parent assembly's declared name.
        parent: String,
        /// Declared name.
        name: String,
        /// Display name.
        display: String,
        /// Region name on the `from` side.
        from: String,
        /// Region name on the `to` side.
        to: String,
        /// Expected identity token.
        expect_id: Option<String>,
    },
}

impl EntityDecl {
    /// The declared (identity-bearing) name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            EntityDecl::Assembly { name, .. }
            | EntityDecl::Part { name, .. }
            | EntityDecl::Region { name, .. }
            | EntityDecl::Surface { name, .. }
            | EntityDecl::Interface { name, .. } => name,
        }
    }

    fn expect_id(&self) -> Option<&str> {
        match self {
            EntityDecl::Assembly { expect_id, .. }
            | EntityDecl::Part { expect_id, .. }
            | EntityDecl::Region { expect_id, .. }
            | EntityDecl::Surface { expect_id, .. }
            | EntityDecl::Interface { expect_id, .. } => expect_id.as_deref(),
        }
    }
}

/// One material binding: a matdb card reference with state, admitted
/// temperature range, and source channel.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialBinding {
    /// Region (or part) declared name the card is bound to.
    pub region: String,
    /// Hex digest of the matdb card's content hash.
    pub card: String,
    /// Explicit claim pin (hex digest of a claim content hash) selecting
    /// between coexisting conflicting claims on the card. Optional: a card
    /// without conflicts needs no pin, and a conflict without a pin is a
    /// validation refusal — the system never auto-picks between sources.
    pub claim: Option<String>,
    /// Exact manufactured-state identifier on the card. It must be nonempty,
    /// trim-canonical, and control-free; a bulk material name is not a state.
    pub state: String,
    /// Lower bound of the admitted temperature range.
    pub temp_lo: QtyAny,
    /// Upper bound of the admitted temperature range.
    pub temp_hi: QtyAny,
    /// Source channel the card came from. This is visible project provenance,
    /// not a substitute for the selected claim's own source authority.
    pub source: String,
    /// Optional declared symmetric relative interval on the card's thermal
    /// conductivity (schema v6). The solve stage propagates it by re-solving
    /// at both bounds for the Parameters budget term. Absent means undeclared,
    /// never zero uncertainty.
    pub conductivity_tolerance: Option<MaterialTolerance>,
    /// The conditions besides temperature under which the card states its
    /// conductivity, by the card's own names, each at one value. Empty when
    /// the card asks for none; a condition left out is refused, not assumed.
    pub query_at: Vec<(String, QtyAny)>,
}

/// A declared symmetric relative interval on a bound card's property, with the
/// basis and the source that justify it. The interval is an engineering
/// declaration carried as provenance, not a validated statistical bound.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialTolerance {
    /// Relative half-width in (0, 1).
    pub rel: f64,
    /// Why the interval has this width (for example `source-discrepancy`).
    pub basis: String,
    /// Where the width comes from, specific enough to re-derive it.
    pub source: String,
}

/// Class-specific manufactured state of a thermal interface.
///
/// Continuous parameters carry explicit symmetric half-widths. Categorical
/// parameters and the discrete bolt count are exact declarations rather than
/// silently inferred solver inputs.
#[derive(Debug, Clone, PartialEq)]
pub enum InterfaceState {
    /// Bolted joint with an explicit fastener pattern and torque class.
    BoltedWithPattern {
        /// Number of fasteners participating in the declared pattern.
        bolt_count: u32,
        /// Nominal tightening torque.
        torque: QtyAny,
        /// Symmetric torque half-width.
        torque_half_width: QtyAny,
        /// Project-local pattern identity.
        pattern: String,
    },
    /// Adhesive bondline with manufactured thickness.
    Adhesive {
        /// Nominal cured thickness.
        thickness: QtyAny,
        /// Symmetric thickness half-width.
        thickness_half_width: QtyAny,
    },
    /// Thermal-interface-material bondline with manufactured thickness.
    Tim {
        /// Nominal installed thickness.
        thickness: QtyAny,
        /// Symmetric thickness half-width.
        thickness_half_width: QtyAny,
    },
    /// Dry contact governed by clamping pressure and surface finish.
    DryContact {
        /// Nominal contact pressure.
        pressure: QtyAny,
        /// Symmetric pressure half-width.
        pressure_half_width: QtyAny,
        /// Exact surface-finish class used by the card.
        finish: String,
    },
    /// Fluid-filled gap with manufactured separation.
    GapWithFluid {
        /// Nominal gap.
        gap: QtyAny,
        /// Symmetric gap half-width.
        gap_half_width: QtyAny,
        /// Exact fluid identity used by the card.
        fluid: String,
    },
}

impl InterfaceState {
    /// Stable wire spelling of the interface class.
    #[must_use]
    pub const fn class_name(&self) -> &'static str {
        match self {
            Self::BoltedWithPattern { .. } => "bolted-with-pattern",
            Self::Adhesive { .. } => "adhesive",
            Self::Tim { .. } => "tim",
            Self::DryContact { .. } => "dry-contact",
            Self::GapWithFluid { .. } => "gap-with-fluid",
        }
    }

    /// Deterministic human rendering retained in binding tables.
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::BoltedWithPattern {
                bolt_count,
                torque,
                torque_half_width,
                pattern,
            } => format!(
                "{}(count={bolt_count}, torque={}±{} {}, pattern={pattern})",
                self.class_name(),
                torque.value,
                torque_half_width.value,
                torque.dims.unit_string()
            ),
            Self::Adhesive {
                thickness,
                thickness_half_width,
            }
            | Self::Tim {
                thickness,
                thickness_half_width,
            } => format!(
                "{}(thickness={}±{} {})",
                self.class_name(),
                thickness.value,
                thickness_half_width.value,
                thickness.dims.unit_string()
            ),
            Self::DryContact {
                pressure,
                pressure_half_width,
                finish,
            } => format!(
                "{}(pressure={}±{} {}, finish={finish})",
                self.class_name(),
                pressure.value,
                pressure_half_width.value,
                pressure.dims.unit_string()
            ),
            Self::GapWithFluid {
                gap,
                gap_half_width,
                fluid,
            } => format!(
                "{}(gap={}±{} {}, fluid={fluid})",
                self.class_name(),
                gap.value,
                gap_half_width.value,
                gap.dims.unit_string()
            ),
        }
    }
}

/// One interface-card binding: a TIM/contact system card plus its explicit
/// manufactured joint state, bound to a declared interface entity.
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceCardBinding {
    /// Interface declared name the card is bound to.
    pub interface: String,
    /// Hex digest of the matdb interface-system card's content hash.
    pub card: String,
    /// Explicit claim pin (hex digest of a claim content hash) selecting
    /// between coexisting conflicting claims on the card; same semantics as
    /// [`MaterialBinding::claim`].
    pub claim: Option<String>,
    /// Source channel the card came from.
    pub source: String,
    /// Class-specific manufactured state selecting how the card applies.
    pub state: InterfaceState,
}

/// One deliberate perfect-contact declaration, separate from card-backed
/// finite-resistance interface laws.
///
/// This records project intent only. It does not fabricate an
/// `InterfaceSystemCard`, a zero-resistance property receipt, or solver
/// authority that the current conduction layer does not provide.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerfectContactBinding {
    /// Interface declared name the perfect-contact intent applies to.
    pub interface: String,
    /// Versioned policy, design record, or user authority for the deliberate
    /// idealization. This is recorded provenance, not authenticated here.
    pub authority: String,
    /// Human-auditable reason the idealization was chosen.
    pub rationale: String,
}

/// One power dissipation row of the power map.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerDissipation {
    /// Region declared name that dissipates.
    pub region: String,
    /// Dissipated power (W).
    pub watts: QtyAny,
    /// Duty factor in `0.0..=1.0`. Omission in the lenient wire spelling is
    /// a receipted power default (`1.0`); the only other receipted default
    /// is a declared fan curve's omitted `min-flow`.
    pub duty: f64,
}

/// One fan declaration (correlation-rung operating point).
#[derive(Debug, Clone, PartialEq)]
pub struct Fan {
    /// Fan name.
    pub name: String,
    /// Volumetric flow at the operating point (m^3/s).
    pub flow: QtyAny,
    /// Static pressure at the operating point (Pa).
    pub static_pressure: QtyAny,
    /// Optional declared pressure-flow curve. The single operating point
    /// above serves the correlation rung; a network operating-point solve
    /// needs a curve, and absence of one is a declaration the flow-network
    /// stage must refuse rather than repair.
    pub curve: Option<FanCurveDecl>,
}

/// Authority classification for a declared fan-curve pressure tolerance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanToleranceBasis {
    /// Published by the named manufacturer or retained dataset.
    Manufacturer,
    /// A caller-declared engineering allowance, not source-published data.
    Engineering,
    /// An analytic curve with no empirical tolerance contribution.
    Analytic,
}

/// One declared fan-curve sample point.
#[derive(Debug, Clone, PartialEq)]
pub struct FanCurvePoint {
    /// Volumetric flow (m^3/s).
    pub flow: QtyAny,
    /// Static pressure (Pa).
    pub static_pressure: QtyAny,
}

/// A declared fan pressure-flow curve: the data a network operating-point
/// solve needs that a single rated point cannot provide.
#[derive(Debug, Clone, PartialEq)]
pub struct FanCurveDecl {
    /// Declared sample points: at least two, flow strictly increasing,
    /// pressure non-increasing.
    pub points: Vec<FanCurvePoint>,
    /// Declared relative pressure tolerance in `0.0..1.0`.
    pub pressure_tolerance_rel: f64,
    /// Authority behind the declared tolerance.
    pub tolerance_basis: FanToleranceBasis,
    /// Human-readable source citation for the curve data.
    pub source: String,
    /// Stable source identifier.
    pub source_id: String,
    /// Lowest admissible flow (declared stall boundary). Omission in the
    /// lenient wire spelling defaults, with a receipt, to the first point's
    /// flow (no declared stall margin).
    pub min_flow: QtyAny,
}

/// One vent declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct Vent {
    /// Surface/region declared name the vent occupies.
    pub region: String,
    /// Open area (m^2).
    pub area: QtyAny,
}

/// The declared airflow leakage path. Distinct from the thermal `leakage`
/// watts sink: this is the effective open seam area the flow network's
/// mandatory leakage branch is lowered from.
#[derive(Debug, Clone, PartialEq)]
pub struct AirflowLeakage {
    /// Effective open leakage area (m^2).
    pub area: QtyAny,
}

/// One explicitly seeded volumetric region in the conduction domain.
///
/// The seed must lie strictly inside the closed surface selected by the
/// region's [`GeometryAssignment`]. It is declared rather than guessed: a
/// surface centroid is not generally interior for non-convex geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionRegion {
    /// Declared region entity and geometry-assignment target.
    pub region: String,
    /// Strictly interior point, in coherent SI length quantities.
    pub seed: [QtyAny; 3],
}

/// An existing catalog card or a bank whose admitted geometry selects its card.
/// Catalog strings stay intact until validation can report an unknown name.
#[derive(Debug, Clone, PartialEq)]
pub enum AirflowCorrelation {
    /// Original named correlation, with its own characteristic length.
    Catalog(String),
    /// Bare circular tubes in crossflow. Flow area is the unobstructed area
    /// upstream of the bank. The card computes the maximum inter-tube speed.
    TubeBank(fs_convection::tube_bank::TubeBankGeometry),
    /// A catalog card for a rectangular channel with the shape it needs. The hydraulic diameter and
    /// the flow area of the boundary cannot tell a narrow slot from a square duct.
    RectangularChannel {
        /// `fs-convection` card name.
        card: String,
        /// Short side over long side, above 0 and at most 1.
        aspect_ratio: f64,
    },
}

impl From<&str> for AirflowCorrelation {
    fn from(name: &str) -> Self {
        Self::Catalog(name.to_owned())
    }
}

impl From<String> for AirflowCorrelation {
    fn from(name: String) -> Self {
        Self::Catalog(name)
    }
}

impl AirflowCorrelation {
    /// Canonical card identity for the project and conduction receipt.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Catalog(name) | Self::RectangularChannel { card: name, .. } => name,
            Self::TubeBank(geometry) => geometry.card_name(),
        }
    }

    /// Only catalog cards accept the single-body or duct input groups.
    #[must_use]
    pub fn catalog_id(&self) -> Option<fs_convection::CorrelationId> {
        let (Self::Catalog(name) | Self::RectangularChannel { card: name, .. }) = self else {
            return None;
        };
        fs_convection::CorrelationId::ALL
            .iter()
            .copied()
            .find(|id| id.name() == name)
    }
}

/// Physical law applied to one selected exterior boundary.
#[derive(Debug, Clone, PartialEq)]
pub enum ThermalBoundaryCondition {
    /// Prescribed absolute temperature.
    FixedTemperature {
        /// Boundary temperature (K).
        temperature: QtyAny,
    },
    /// Prescribed outward heat flux.
    HeatFlux {
        /// Outward flux (W/m^2); a negative value injects heat.
        outward_flux: QtyAny,
    },
    /// Linear convection to a declared reference temperature.
    Convection {
        /// Heat-transfer coefficient (W/(m^2 K)).
        coefficient: QtyAny,
        /// Reference-fluid absolute temperature (K).
        reference_temperature: QtyAny,
    },
    /// Conjugate forced convection fed by the solved flow network (schema
    /// v4): the coefficient is DERIVED from a named `fs-convection` card at
    /// the branch's solved operating point, and the reference temperature is
    /// the air's own marched temperature along the branch, iterated to a
    /// solid/air fixed point. Nothing here is a coefficient or a reference
    /// temperature; every field is a geometric or inlet declaration the
    /// derivation needs and cannot invent.
    AirflowConvection {
        /// Flow-network branch (a declared vent region) whose solved volumetric
        /// flow carries the air over this boundary. The leakage branch is not
        /// a cooling path and refuses.
        branch: String,
        /// Stream-wise position of this boundary along `branch` (0 = first
        /// segment the inlet air meets). Unique per branch.
        order: u32,
        /// Air temperature entering the branch (K); must lie inside the
        /// operating envelope's ambient range.
        inlet_temperature: QtyAny,
        /// Channel hydraulic diameter over this boundary (m).
        hydraulic_diameter: QtyAny,
        /// Channel free-flow cross-section carrying the branch flow (m^2).
        /// For a tube bank this is the unobstructed approach section.
        flow_area: QtyAny,
        /// Stream-wise channel length over this boundary (m); with the
        /// hydraulic diameter it fixes the developing-flow ratio the card
        /// domain may require.
        channel_length: QtyAny,
        /// Named catalog card or geometry-selected bank. The card's domain
        /// gates the derivation at the solved branch flow.
        correlation: AirflowCorrelation,
    },
    /// Buoyancy-driven convection to still ambient air (schema v10): the
    /// coefficient is DERIVED at solve time from the named natural-convection
    /// card (for example `convection.churchill-chu-vertical-plate`) at the
    /// solved mean wall-to-ambient difference, by fixed-point iteration. The
    /// card's own validity domain (Rayleigh range) gates the derivation.
    NaturalConvection {
        /// Card characteristic length (vertical-plate height) (m).
        characteristic_length: QtyAny,
        /// Quiescent ambient air temperature (K); must lie inside the
        /// operating envelope's ambient range.
        ambient_temperature: QtyAny,
        /// `fs-convection` natural-convection card name.
        correlation: String,
    },
}

impl ThermalBoundaryCondition {
    /// Whether this original law can share a trace with ambient radiation.
    /// A zero outward heat flux explicitly declares no nonradiative exchange;
    /// it does not imply a convection coefficient or a fluid reservoir.
    /// This checks law compatibility only. Project/card/mesh admission still
    /// validates quantities, constitutive data, ownership and nonempty area.
    #[must_use]
    pub fn supports_ambient_radiation(&self) -> bool {
        match self {
            Self::Convection { .. }
            | Self::AirflowConvection { .. }
            | Self::NaturalConvection { .. } => true,
            Self::HeatFlux { outward_flux } => {
                outward_flux.dims == dims::HEAT_FLUX && outward_flux.value == 0.0
            }
            Self::FixedTemperature { .. } => false,
        }
    }
}

/// One thermal boundary, keyed by an existing geometry-assignment target.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalBoundary {
    /// Region or interface whose exact finite-face selector defines the
    /// boundary. Assignment targets are unique in an admissible project.
    pub target: String,
    /// Declared boundary law.
    pub condition: ThermalBoundaryCondition,
}

/// How far off the author expects a stated convection coefficient to be
/// (schema v19). It is the author's word, not a measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct CoefficientError {
    /// Target of the [`ThermalBoundaryCondition::Convection`] boundary.
    pub target: String,
    /// Largest relative error either way, above 0 and below 1.
    pub relative: f64,
}

/// One exterior surface radiating to a declared isothermal reservoir.
///
/// The immutable material card owns the manufactured surface state and the
/// emissivity claim. A query temperature selects that claim; it is not the
/// solved surface temperature, which drives the radiative heat exchange. When
/// local-temperature response is explicit, the selected source is re-queried
/// at each surface node and its card must also own that node's enthalpy chart.
#[derive(Debug, Clone, PartialEq)]
pub struct RadiatingSurface {
    /// Unique surface name retained in radiation results and material receipts.
    pub name: String,
    /// Existing convection or explicit zero-flux geometry-assignment target.
    pub target: String,
    /// Full hexadecimal content hash of the surface-finish material card.
    /// Local-temperature response requires the original storage-material card.
    pub card: String,
    /// Optional exact emissivity claim pin; conflicts without a pin refuse.
    pub claim: Option<String>,
    /// Explicit material-card query temperature (K).
    pub query_temperature: QtyAny,
    /// Absolute temperature of the surrounding radiative reservoir (K).
    pub reservoir_temperature: QtyAny,
}

/// Spatial discretization of radiation emission on each declared surface patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadiationSpatialModel {
    /// Evaluate emission at the patch mean temperature.
    PatchMean,
    /// Integrate the fourth power of the native P1 surface temperature.
    Pointwise,
}

impl RadiationSpatialModel {
    /// Stable project/report spelling of this physical model choice.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::PatchMean => "patch-mean",
            Self::Pointwise => "pointwise",
        }
    }
}

/// State coordinate used to refresh a selected surface emissivity source.
/// This choice is independent of the spatial emission discretization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadiationEmissivityResponse {
    /// Re-query the pinned static scalar or linear temperature curve at each
    /// original enthalpy node's temperature, retaining the complete h tangent.
    LocalTemperature,
}

impl RadiationEmissivityResponse {
    /// Stable project/report spelling of the explicitly selected response.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::LocalTemperature => "local-temperature",
        }
    }
}

/// Explicit controls for ambient surface-radiation coupling (schema v5).
///
/// Each declared surface sees its own isothermal reservoir with view factor
/// one. This declaration does not model mutual irradiation or occlusion.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionRadiation {
    /// Explicit spatial model. Absence retains the historical patch-mean law
    /// and its canonical spelling; solver support is admitted by the consumer.
    pub spatial_model: Option<RadiationSpatialModel>,
    /// Explicit source response. Absence preserves the fixed emissivity sampled
    /// at query-temperature, including its historical canonical spelling.
    /// Local-temperature requires pointwise radiation and primary enthalpy.
    pub emissivity_response: Option<RadiationEmissivityResponse>,
    /// Nonempty, uniquely named exterior surface declarations.
    pub surfaces: Vec<RadiatingSurface>,
    /// Positive, finite outer-iteration budget.
    pub max_iterations: u32,
    /// Positive absolute surface-temperature convergence tolerance (K).
    pub temperature_tolerance: QtyAny,
    /// Positive absolute radiative-heat convergence tolerance (W).
    pub heat_tolerance: QtyAny,
    /// Temperature under-relaxation in `(0, 1]`.
    pub relaxation: f64,
}

/// One sourced, temperature-independent capacity for a declared solid region.
/// This is an explicit engineering input; it does not manufacture a material
/// card receipt or infer density and specific heat from conductivity.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientRegionCapacity {
    /// Declared conduction region, independent of mesh element numbering.
    pub region: String,
    /// Positive volumetric heat capacity in J/(m³ K).
    pub volumetric_heat_capacity: QtyAny,
    /// Nonempty source or engineering basis for the declared value.
    pub source: String,
}

/// Storage of a thermally thin, perfectly bonded boundary coating (schema v17).
///
/// The coating shares the original solid boundary temperature and adds no
/// contact resistance, tangential conduction or new thermal degree of freedom.
/// Its volume must not also be represented by a meshed region's capacity.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientSurfaceCapacity {
    /// Exact target of one declared exterior thermal boundary law.
    pub target: String,
    /// Uniform, temperature-independent areal capacity in J/(m² K).
    /// Zero explicitly declares no added storage.
    pub areal_heat_capacity: QtyAny,
    /// Nonempty source or engineering basis; this is not a material receipt.
    pub source: String,
}

/// One explicitly supplied point on a stationary-domain enthalpy chart.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientEnthalpyKnot {
    /// Specific thermodynamic enthalpy in J/kg, including latent heat once.
    pub specific_enthalpy: QtyAny,
    /// Positive absolute temperature in K. Equal adjacent temperatures retain
    /// an isothermal latent plateau without apparent-capacity smoothing.
    pub temperature: QtyAny,
    /// Equilibrium liquid mass fraction in `[0, 1]`.
    pub liquid_mass_fraction: f64,
}

/// Explicit conductivity multiplier linear in liquid mass fraction (schema v14).
/// This phenomenological law scales the existing sourced conductivity tensor;
/// it does not infer a volume-fraction mixture or authenticate material data.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientPhaseConductivity {
    /// Positive finite dimensionless multiplier at zero liquid mass fraction.
    pub solid_multiplier: f64,
    /// Positive finite dimensionless multiplier at unit liquid mass fraction.
    pub liquid_multiplier: f64,
    /// Nonempty engineering basis or source for this explicit scaling law.
    pub source: String,
}

/// Sourced equilibrium enthalpy data for one conduction region (schema v13).
/// This is an explicit model declaration; the cited card identity does not
/// authenticate the supplied knots or create material-database receipts.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientRegionEnthalpy {
    /// Declared conduction region, independent of mesh element numbering.
    pub region: String,
    /// Nonzero immutable card identity attributed by the model's author.
    pub material_card_identity: fs_blake3::ContentHash,
    /// Nonempty source or engineering basis for this declared model.
    pub source: String,
    /// Positive reference density in kg/m³, fixed for this stationary domain.
    pub reference_density: QtyAny,
    /// Uniform initial specific enthalpy in this region, in J/kg. With a
    /// uniform initial temperature it must resolve to that declared value.
    /// Regional initialization derives temperature and plateau fraction from
    /// this value, never from another region or a scalar temperature alone.
    pub initial_specific_enthalpy: QtyAny,
    /// Between 2 and 4096 knots with strictly increasing enthalpy and
    /// nondecreasing temperature/fraction. A single-phase chart is all solid
    /// or all liquid with strictly increasing temperature; a melting chart
    /// spans fully solid through fully liquid.
    pub knots: Vec<TransientEnthalpyKnot>,
    /// Optional declared scaling by the mean nodal liquid mass fraction.
    /// Absence preserves the existing base conductivity and its temperature
    /// dependence; no phase effect is inferred from the enthalpy chart.
    pub phase_conductivity: Option<TransientPhaseConductivity>,
}

/// Nonlinear total-enthalpy storage controls for stationary conduction.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientEnthalpy {
    /// Exactly one explicit enthalpy declaration per conduction region.
    pub materials: Vec<TransientRegionEnthalpy>,
    /// Per-step Newton iteration cap in `1..=1000`.
    pub max_newton_iterations: u32,
    /// Per-iteration line-search halving cap in `0..=64`; zero tries only
    /// the full Newton step.
    pub max_backtracks: u32,
}

/// One constant delivered-power interval, ending at the declared physical time.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientPowerStep {
    /// Strictly increasing endpoint in seconds; the final endpoint is the horizon.
    pub until: QtyAny,
    /// Absolute nonnegative power in watts during this interval. No duty factor
    /// is applied to this value.
    pub watts: QtyAny,
}

/// A sourced piecewise-constant power history for one seeded volume (schema v12).
#[derive(Debug, Clone, PartialEq)]
pub struct TransientRegionPower {
    /// Named conduction region. Surface power schedules are not admitted.
    pub region: String,
    /// Nonempty engineering basis or source for this workload.
    pub source: String,
    /// Nonempty intervals covering physical time zero through the horizon.
    /// These absolute watts replace the static power rows for this region;
    /// unscheduled regions retain their static watts multiplied by duty.
    pub steps: Vec<TransientPowerStep>,
}

/// The original prescribed boundary coordinate replaced by a held history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransientBoundaryTarget {
    /// Absolute prescribed temperature, K.
    FixedTemperature,
    /// Signed outward heat flux, W/m².
    HeatFlux,
    /// Absolute reference temperature of an existing prescribed Robin law, K.
    ConvectionTemperature,
}

impl TransientBoundaryTarget {
    /// Canonical declaration name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::FixedTemperature => "fixed-temperature",
            Self::HeatFlux => "heat-flux",
            Self::ConvectionTemperature => "convection-temperature",
        }
    }

    /// Dimensions of every value in this history.
    pub const fn dims(self) -> Dims {
        match self {
            Self::FixedTemperature | Self::ConvectionTemperature => dims::TEMPERATURE,
            Self::HeatFlux => dims::HEAT_FLUX,
        }
    }
}

/// One held boundary interval, with the same physical endpoint convention as power.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientBoundaryStep {
    /// Strictly increasing seconds; the final endpoint equals the horizon.
    pub until: QtyAny,
    /// Absolute temperature or signed outward flux, according to the owner.
    pub value: QtyAny,
}

/// Sourced held values on one original boundary. Geometry and boundary kind stay fixed.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientBoundarySchedule {
    /// Exact name of one original prescribed boundary.
    pub target: String,
    /// Physical coordinate replaced by this history; the law kind stays fixed.
    pub kind: TransientBoundaryTarget,
    /// Engineering basis retained in canonical project identity.
    pub source: String,
    /// Values apply from the preceding endpoint through this interval. Both
    /// time grids land on every switch; no new value is backdated across it.
    pub steps: Vec<TransientBoundaryStep>,
}

/// Physical initial-temperature declaration for transient conduction (schema v15).
///
/// A uniform quantity remains an assertion that every regional initial enthalpy
/// resolves to that temperature. The explicit regional mode derives temperature
/// from each region's declared initial enthalpy and is admitted only with
/// total-enthalpy storage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TransientInitialTemperature {
    /// One positive finite absolute temperature in kelvin for the entire mesh.
    Uniform(QtyAny),
    /// Use each region's initial enthalpy and phase chart, including distinct
    /// body temperatures and different latent-plateau phase fractions.
    FromRegionalEnthalpy,
}

/// Fixed-horizon backward-Euler cooling (schema v11).
///
/// The producer executes a grid bounded by `max_step`, then its nested half
/// grid. `max_steps` bounds their COMBINED work; only the fine final field is
/// published. Their final-QoI difference is a temporal estimate, not a bound
/// on spatial error, unsampled peaks, or missing physical uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionTransient {
    /// Explicit uniform temperature or temperature from each regional
    /// enthalpy state. Constant-capacity storage requires a uniform quantity.
    pub initial_temperature: TransientInitialTemperature,
    /// Positive final physical time, s.
    pub horizon: QtyAny,
    /// Largest coarse-grid step, s.
    pub max_step: QtyAny,
    /// Maximum combined coarse and fine steps, between 3 and 10,000.
    pub max_steps: u32,
    /// Absolute discrete storage-minus-net-input tolerance per step, J.
    pub energy_tolerance: QtyAny,
    /// Exactly one explicitly sourced capacity per conduction region for the
    /// constant-capacity model. Must be empty when `enthalpy` is declared.
    pub capacities: Vec<TransientRegionCapacity>,
    /// Optional perfectly bonded coating storage on named thermal boundaries.
    /// Admitted with constant regional capacities; omission adds no storage.
    pub surface_capacities: Vec<TransientSurfaceCapacity>,
    /// Optional total-enthalpy model (schema v13), replacing constant
    /// capacities. No phase curve or reference density is inferred.
    pub enthalpy: Option<TransientEnthalpy>,
    /// Optional sourced power histories (schema v12). Empty preserves the
    /// static workload. Every switch is a coarse and fine time-grid boundary.
    pub power_schedules: Vec<TransientRegionPower>,
    /// Optional prescribed boundary histories. Empty retains static values.
    pub boundary_schedules: Vec<TransientBoundarySchedule>,
}

/// Explicit inputs required to lower project geometry into a conduction
/// problem without inventing an interior point or a thermal boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionSetup {
    /// One seed for every declared volumetric region.
    pub regions: Vec<ConductionRegion>,
    /// Boundary laws over selected exterior faces.
    pub boundaries: Vec<ThermalBoundary>,
    /// Stated errors of convection coefficients. A boundary without one has
    /// a coefficient whose error nobody states.
    pub coefficient_errors: Vec<CoefficientError>,
    /// Whether exterior faces not selected above are deliberately adiabatic.
    /// When false, the execution stage must refuse any uncovered face.
    pub adiabatic_remainder: bool,
    /// Optional surface radiation on declared convection or zero-flux boundaries.
    /// Absence preserves the non-radiating model; no emissivity or ambient
    /// reservoir is inferred from a bulk conductivity card or the envelope.
    pub radiation: Option<ConductionRadiation>,
    /// Optional closed surface-to-surface irradiation (schema v16), distinct
    /// from external reservoirs. It does not anchor absolute temperature.
    pub enclosure_radiation: Option<ConductionEnclosure>,
    /// Optional finite-time solve. Absence retains the steady model.
    pub transient: Option<ConductionTransient>,
}

impl ConductionSetup {
    /// The stated relative error of the convection coefficient on `target`.
    #[must_use]
    pub fn coefficient_error(&self, target: &str) -> Option<f64> {
        let stated = |row: &&CoefficientError| row.target == target;
        self.coefficient_errors
            .iter()
            .find(stated)
            .map(|row| row.relative)
    }
}

/// The cooling section: declared-empty lists are facts, not omissions.
#[derive(Debug, Clone, PartialEq)]
pub struct Cooling {
    /// Fans (may be empty: "no fans" is a declaration).
    pub fans: Vec<Fan>,
    /// Vents (may be empty).
    pub vents: Vec<Vent>,
    /// Non-modeled leakage/background dissipation (W).
    pub leakage: QtyAny,
    /// Optional declared airflow leakage area. Absence is a declaration:
    /// the flow-network stage refuses rather than inventing a leakage
    /// branch.
    pub airflow_leakage: Option<AirflowLeakage>,
    /// Optional versioned fan-system declaration (bead frn2i.1, schema
    /// v2). Absence declares that no fan-system evidence is carried.
    pub fan_system: Option<crate::fansystem::FanSystemDecl>,
    /// Optional explicit conduction-domain declaration. Absence remains
    /// loadable for older projects but makes the conduction solve stage a
    /// typed gap; no seed or boundary condition is inferred.
    pub conduction: Option<ConductionSetup>,
    /// Optional cited fan mechanical-efficiency interval (schema v9). A
    /// `fan-power` output needs it; absence is a declaration, never 100 %.
    pub fan_efficiency: Option<FanEfficiency>,
}

/// Pressure convention of a cited fan mechanical efficiency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanEfficiencyBasis {
    /// Fan static air power divided by shaft input.
    Static,
    /// Fan total air power divided by shaft input; outlet kinetic power is
    /// required in addition to the native static-pressure operating point.
    Total,
}

/// A cited mechanical fan efficiency `nominal +/- half_width`, inside `(0, 1]`.
/// Both bases return shaft input, not electrical input or deposited heat.
#[derive(Debug, Clone, PartialEq)]
pub struct FanEfficiency {
    /// Nominal efficiency under the explicit pressure basis.
    pub nominal: f64,
    /// Static or total pressure convention of the cited efficiency.
    pub basis: FanEfficiencyBasis,
    /// Absolute half-width of the declared interval.
    pub half_width: f64,
    /// Physical outlet area of each identical fan, required for total-basis
    /// power extraction. Historical total-efficiency declarations without it
    /// remain readable, but cannot produce a shaft-power result. Static-basis
    /// declarations must omit it. The efficiency citation owns this geometry.
    pub outlet_area_per_fan: Option<QtyAny>,
    /// Human-readable citation.
    pub source: String,
    /// Stable citation identifier.
    pub source_id: String,
}

/// The operating envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    /// Lowest ambient temperature the answer must cover (K).
    pub ambient_lo: QtyAny,
    /// Highest ambient temperature the answer must cover (K).
    pub ambient_hi: QtyAny,
    /// Ambient pressure (Pa).
    pub pressure: QtyAny,
}

/// Kind of retained requirement authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RequirementSourceKind {
    /// Published standard or code clause.
    Standard,
    /// Manufacturer datasheet or product specification.
    Datasheet,
    /// Versioned internal engineering policy.
    InternalPolicy,
    /// Explicit user declaration with no external-document authority.
    UserDeclaration,
}

impl RequirementSourceKind {
    /// Stable schema/report slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Datasheet => "datasheet",
            Self::InternalPolicy => "internal-policy",
            Self::UserDeclaration => "user-declaration",
        }
    }
}

/// Versioned document and exact locator supporting a requirement or policy.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RequirementSource {
    /// Authority family.
    pub kind: RequirementSourceKind,
    /// Stable document, dataset, or policy identity.
    pub document: String,
    /// Exact edition, revision, or semantic version.
    pub version: String,
    /// Clause, table, section, or declaration locator.
    pub locator: String,
}

/// Direction of a scalar requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RequirementDirection {
    /// The effective quantity must not exceed the limit.
    AtMost,
    /// The effective quantity must not fall below the limit.
    AtLeast,
}

/// Engineering meaning of violating a requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RequirementSeverity {
    /// Preferred derating or reliability margin.
    ReliabilityDerating,
    /// Component or assembly damage limit.
    DamageLimit,
    /// Safety or regulatory limit.
    SafetyCritical,
}

/// Safety-factor authority already reflected in the effective limit.
///
/// No universal multiply/divide rule is inferred. The source owns how the
/// finite factor was applied, and [`ThermalLimit::limit`] stores the effective
/// value consumed by compliance evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct SafetyFactorPolicy {
    /// Applied factor, finite and at least one.
    pub factor: f64,
    /// Versioned policy defining the application rule.
    pub source: RequirementSource,
}

/// One sourced thermal requirement with explicit decision semantics.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalLimit {
    /// Quantity-of-interest identity consumed by the decision layer.
    pub qoi: String,
    /// Component class the limit applies to ("junction", "case", ...).
    pub class: String,
    /// Region declared name the limit is evaluated on.
    pub region: String,
    /// Comparison direction.
    pub direction: RequirementDirection,
    /// Effective limit temperature (K), after the retained factor policy.
    pub limit: QtyAny,
    /// Required margin below the limit (K).
    pub margin: QtyAny,
    /// Versioned authority for the base requirement.
    pub source: RequirementSource,
    /// Already-applied safety-factor authority.
    pub safety_factor: SafetyFactorPolicy,
    /// Consequence of violating this requirement.
    pub severity: RequirementSeverity,
}

/// Requirement-source version change requiring human review.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RequirementSourceReview {
    /// Quantity whose authority changed.
    pub qoi: String,
    /// Region whose requirement changed.
    pub region: String,
    /// `requirement` or `safety-factor`.
    pub role: &'static str,
    /// Stable source document identity.
    pub document: String,
    /// Exact source locator.
    pub locator: String,
    /// Previously reviewed version.
    pub previous_version: String,
    /// Newly declared version.
    pub current_version: String,
}

/// Compare two admitted requirement sets and name every source-version change.
///
/// Matching is by QoI, region, authority role, source kind, document, and
/// locator. New/deleted requirements and entirely different authorities are
/// not mislabeled as version bumps; those belong to ordinary project diff
/// review.
#[must_use]
pub fn requirement_source_reviews(
    previous: &[ThermalLimit],
    current: &[ThermalLimit],
) -> Vec<RequirementSourceReview> {
    type SourceKey = (
        String,
        String,
        &'static str,
        RequirementSourceKind,
        String,
        String,
    );

    fn sources(limit: &ThermalLimit) -> [(&'static str, &RequirementSource); 2] {
        [
            ("requirement", &limit.source),
            ("safety-factor", &limit.safety_factor.source),
        ]
    }

    let mut previous_versions = BTreeMap::<SourceKey, String>::new();
    for limit in previous {
        for (role, source) in sources(limit) {
            previous_versions.insert(
                (
                    limit.qoi.clone(),
                    limit.region.clone(),
                    role,
                    source.kind,
                    source.document.clone(),
                    source.locator.clone(),
                ),
                source.version.clone(),
            );
        }
    }

    let mut reviews = Vec::new();
    for limit in current {
        for (role, source) in sources(limit) {
            let key = (
                limit.qoi.clone(),
                limit.region.clone(),
                role,
                source.kind,
                source.document.clone(),
                source.locator.clone(),
            );
            if let Some(previous_version) = previous_versions.get(&key)
                && previous_version != &source.version
            {
                reviews.push(RequirementSourceReview {
                    qoi: limit.qoi.clone(),
                    region: limit.region.clone(),
                    role,
                    document: source.document.clone(),
                    locator: source.locator.clone(),
                    previous_version: previous_version.clone(),
                    current_version: source.version.clone(),
                });
            }
        }
    }
    reviews.sort();
    reviews
}

/// Solver settings: fidelity selection and the stop rule.
#[derive(Debug, Clone, PartialEq)]
pub struct SolverSettings {
    /// `"auto"` or an explicit registered capability id.
    pub fidelity: String,
    /// Relative stop-rule tolerance.
    pub tolerance_rel: f64,
}

/// One output request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputRequest {
    /// Output name.
    pub name: String,
    /// Kind: `"scalar"`, `"field"`, or `"report"`.
    pub kind: String,
    /// Optional scope (schema v9): a declared `(surface ...)` entity for the
    /// surface temperature family.
    pub region: Option<String>,
}

/// One receipted default: the lenient wire spelling applied a documented
/// default and says so in the validation output (no silent defaults).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefaultReceipt {
    /// Dotted path of the defaulted field.
    pub field: String,
    /// The applied value, spelled canonically.
    pub value: String,
    /// Why this default is admissible at all.
    pub rationale: &'static str,
}

/// One declared entry in the closed no-silent-defaults policy registry
/// (bead `frankensim-extreal-program-f85xj.17.7`).
///
/// Any omitted field not covered by an entry in [`ADMITTED_DEFAULTS`] MUST
/// refuse with a typed [`Violation`] rather than applying a silent fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefaultPolicyEntry {
    /// Exact field-path prefix before the wildcard identifier segment (inclusive of `[`).
    pub field_prefix: &'static str,
    /// Exact field-path suffix after the wildcard identifier segment (inclusive of `]`).
    pub field_suffix: &'static str,
    /// Human-readable canonical pattern (for example `power.dissipation[*].duty`).
    pub field_pattern: &'static str,
    /// Canonical default value spelling or derivation rule.
    pub default_value: &'static str,
    /// SI unit of the defaulted value (`"1"` for dimensionless).
    pub unit: &'static str,
    /// Where this default is admissible (lenient wire path only; strict refuses).
    pub applicability: &'static str,
    /// Evidence class attached to the defaulted assumption.
    pub evidence_class: &'static str,
    /// Documented rationale explaining why this fallback is conservative.
    pub rationale: &'static str,
    /// Schema version in which this entry is defined.
    pub schema_version: u32,
}

impl DefaultPolicyEntry {
    /// Return true iff `field` matches `<field_prefix><non-empty-segment><field_suffix>`
    /// without nested brackets or leading/trailing whitespace.
    #[must_use]
    pub fn matches_field(&self, field: &str) -> bool {
        let Some(rest) = field.strip_prefix(self.field_prefix) else {
            return false;
        };
        let Some(segment) = rest.strip_suffix(self.field_suffix) else {
            return false;
        };
        !segment.trim().is_empty()
            && segment == segment.trim()
            && !segment.contains('[')
            && !segment.contains(']')
    }
}

/// Exhaustive closed set of project fields eligible for a receipted default
/// under the lenient parser. Strict parsing (`parse_sexpr` / `parse_json`)
/// refuses every entry with `fsim-default-in-strict-mode`.
pub const ADMITTED_DEFAULTS: &[DefaultPolicyEntry] = &[
    DefaultPolicyEntry {
        field_prefix: "power.dissipation[",
        field_suffix: "].duty",
        field_pattern: "power.dissipation[*].duty",
        default_value: "1.0",
        unit: "1",
        applicability: "lenient s-expression parser only; strict parsing refuses",
        evidence_class: "ConservativeAssumedDefault",
        rationale: "continuous dissipation is the conservative thermal assumption; \
                    any other duty must be stated",
        schema_version: crate::FSIM_VERSION,
    },
    DefaultPolicyEntry {
        field_prefix: "cooling.fans[",
        field_suffix: "].curve.min-flow",
        field_pattern: "cooling.fans[*].curve.min-flow",
        default_value: "<first declared curve point> m^3/s",
        unit: "m^3/s",
        applicability: "lenient s-expression parser only; strict parsing refuses",
        evidence_class: "ConservativeDataBoundDefault",
        rationale: "an undeclared stall boundary defaults to the curve's first point: \
                    no stall margin is claimed beyond the declared data",
        schema_version: crate::FSIM_VERSION,
    },
];

/// Look up the closed default-policy entry admitting `field`, if any.
#[must_use]
pub fn lookup_default_policy(field: &str) -> Option<&'static DefaultPolicyEntry> {
    ADMITTED_DEFAULTS
        .iter()
        .find(|entry| entry.matches_field(field))
}

/// Audit a collection of [`DefaultReceipt`]s against [`ADMITTED_DEFAULTS`],
/// failing closed on any unregistered field or blank receipt content.
///
/// # Errors
/// Returns every policy violation in deterministic input order.
pub fn audit_default_receipts(defaults: &[DefaultReceipt]) -> Result<(), Vec<Violation>> {
    let mut violations = Vec::new();
    for receipt in defaults {
        let Some(policy) = lookup_default_policy(&receipt.field) else {
            violations.push(Violation {
                code: "project-unregistered-default",
                what: format!(
                    "default receipt for `{}` is not in ADMITTED_DEFAULTS",
                    receipt.field
                ),
                fix: "declare the field explicitly in the project; unregistered defaults are forbidden"
                    .to_string(),
            });
            continue;
        };
        if receipt.value.trim().is_empty() {
            violations.push(Violation {
                code: "project-malformed-default-receipt",
                what: format!(
                    "default receipt for `{}` carries an empty value",
                    receipt.field
                ),
                fix: "retain the canonical applied default value or declare the field explicitly"
                    .to_string(),
            });
        }
        if receipt.rationale.trim().is_empty() || receipt.rationale != policy.rationale {
            violations.push(Violation {
                code: "project-malformed-default-receipt",
                what: format!(
                    "default receipt for `{}` rationale does not match ADMITTED_DEFAULTS policy `{}`",
                    receipt.field, policy.field_pattern
                ),
                fix: "preserve the canonical policy rationale or declare the field explicitly"
                    .to_string(),
            });
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

/// The `.fsim` project: every section of the cooling vertical's user-facing
/// contract, with omissions representable so validation can name them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProjectSpec {
    /// Project metadata + context of use + intended decision.
    pub metadata: Option<Metadata>,
    /// Five Explicits: versions.
    pub versions: Option<Versions>,
    /// Five Explicits: seeds.
    pub seeds: Option<Seeds>,
    /// Five Explicits: budgets.
    pub budgets: Option<Budgets>,
    /// Five Explicits: capabilities (required, at least one).
    pub capabilities: Option<Vec<String>>,
    /// Five Explicits: units doctrine.
    pub units: Option<UnitsDoctrine>,
    /// Imported geometry artifact references.
    pub geometry: Option<Vec<GeometryArtifact>>,
    /// Mesh-index-free region/interface assignments.
    pub assignments: Option<Vec<GeometryAssignment>>,
    /// Assembly/part/region/interface declarations.
    pub assembly: Option<Vec<EntityDecl>>,
    /// Material bindings.
    pub materials: Option<Vec<MaterialBinding>>,
    /// Interface (TIM/contact) card bindings.
    pub interface_cards: Option<Vec<InterfaceCardBinding>>,
    /// Deliberate perfect-contact declarations. Absence means none; these are
    /// mutually exclusive with card-backed laws for the same interface.
    pub perfect_contacts: Option<Vec<PerfectContactBinding>>,
    /// Power map.
    pub power: Option<Vec<PowerDissipation>>,
    /// Fans, vents, leakage.
    pub cooling: Option<Cooling>,
    /// Operating envelope.
    pub envelope: Option<Envelope>,
    /// Requirements with margins.
    pub requirements: Option<Vec<ThermalLimit>>,
    /// Solver settings.
    pub solver: Option<SolverSettings>,
    /// Output requests.
    pub outputs: Option<Vec<OutputRequest>>,
    /// Optional `.fsim` v18 scenario-assembly binding lowering to `Scenario`,
    /// `AssemblyInput` / frozen v2 `AssemblyDescription`, and optional `Performance`.
    pub scenario_assembly: Option<ScenarioAssemblySection>,
}

#[allow(clippy::too_many_arguments)]
fn interface_declaration(
    ids: &BTreeMap<String, EntityId>,
    kinds: &BTreeMap<String, &'static str>,
    parent: &str,
    name: &str,
    display: &str,
    from: &str,
    to: &str,
    out: &mut Vec<Violation>,
) -> Option<(EntityDeclaration, &'static str)> {
    let parent_ok = matches!(kinds.get(parent), Some(&"assembly"));
    let from_ok = matches!(kinds.get(from), Some(&"region"));
    let to_ok = matches!(kinds.get(to), Some(&"region"));
    if parent_ok && from_ok && to_ok {
        let pair = InterfacePair::ordered(ids[from], ids[to]);
        Some((
            EntityDeclaration::interface(ids[parent], name, pair).with_display_name(display),
            "interface",
        ))
    } else {
        out.push(violation(
            "project-entity-parent-unknown",
            format!("interface `{name}` references `{parent}`/`{from}`/`{to}`, not all declared above it with the right kinds"),
            "declare the parent assembly and both regions before the interface",
        ));
        None
    }
}

/// A 64-char lowercase-or-uppercase hex content digest, the only admitted
/// spelling for card and claim references.
fn is_hex_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn is_canonical_binding_text(text: &str) -> bool {
    !text.is_empty() && text.trim() == text && !text.chars().any(char::is_control)
}

fn violation(code: &'static str, what: impl Into<String>, fix: impl Into<String>) -> Violation {
    Violation {
        code,
        what: what.into(),
        fix: fix.into(),
    }
}

fn check_dims(
    out: &mut Vec<Violation>,
    code: &'static str,
    context: &str,
    got: QtyAny,
    expected: Dims,
) {
    if got.dims != expected {
        out.push(violation(
            code,
            format!(
                "{context} has dimensions {:?}, expected {:?}",
                got.dims, expected
            ),
            format!("spell {context} as a quantity with dimensions {expected:?}"),
        ));
    }
}

fn check_positive_band(
    out: &mut Vec<Violation>,
    context: &str,
    nominal: QtyAny,
    half_width: QtyAny,
    expected: Dims,
) {
    check_dims(
        out,
        "project-interface-state-dims",
        &format!("{context} nominal"),
        nominal,
        expected,
    );
    check_dims(
        out,
        "project-interface-state-dims",
        &format!("{context} half-width"),
        half_width,
        expected,
    );
    if nominal.dims == expected
        && half_width.dims == expected
        && !(nominal.value.is_finite()
            && half_width.value.is_finite()
            && nominal.value > 0.0
            && half_width.value >= 0.0
            && half_width.value < nominal.value)
    {
        out.push(violation(
            "project-interface-state-range",
            format!(
                "{context} has nominal {} and half-width {}",
                nominal.value, half_width.value
            ),
            "state a finite positive nominal and a finite nonnegative half-width smaller than the nominal",
        ));
    }
}

fn check_interface_state(binding: &InterfaceCardBinding, out: &mut Vec<Violation>) {
    match &binding.state {
        InterfaceState::BoltedWithPattern {
            bolt_count,
            torque,
            torque_half_width,
            pattern,
        } => {
            if *bolt_count == 0 {
                out.push(violation(
                    "project-interface-bolt-count",
                    format!(
                        "bolted interface `{}` declares zero fasteners",
                        binding.interface
                    ),
                    "state the positive number of fasteners participating in the declared pattern",
                ));
            }
            check_positive_band(
                out,
                &format!("bolted interface `{}` torque", binding.interface),
                *torque,
                *torque_half_width,
                dims::TORQUE,
            );
            if !is_canonical_binding_text(pattern) {
                out.push(violation(
                    "project-interface-state-label",
                    format!(
                        "bolted interface `{}` has an empty or noncanonical pattern identity",
                        binding.interface
                    ),
                    "state a nonempty, trim-canonical, control-free fastener-pattern identity",
                ));
            }
        }
        InterfaceState::Adhesive {
            thickness,
            thickness_half_width,
        }
        | InterfaceState::Tim {
            thickness,
            thickness_half_width,
        } => check_positive_band(
            out,
            &format!(
                "{} interface `{}` thickness",
                binding.state.class_name(),
                binding.interface
            ),
            *thickness,
            *thickness_half_width,
            dims::LENGTH,
        ),
        InterfaceState::DryContact {
            pressure,
            pressure_half_width,
            finish,
        } => {
            check_positive_band(
                out,
                &format!("dry-contact interface `{}` pressure", binding.interface),
                *pressure,
                *pressure_half_width,
                dims::PRESSURE,
            );
            if !is_canonical_binding_text(finish) {
                out.push(violation(
                    "project-interface-state-label",
                    format!(
                        "dry-contact interface `{}` has an empty or noncanonical finish identity",
                        binding.interface
                    ),
                    "state a nonempty, trim-canonical, control-free surface-finish identity",
                ));
            }
        }
        InterfaceState::GapWithFluid {
            gap,
            gap_half_width,
            fluid,
        } => {
            check_positive_band(
                out,
                &format!("gap interface `{}` separation", binding.interface),
                *gap,
                *gap_half_width,
                dims::LENGTH,
            );
            if !is_canonical_binding_text(fluid) {
                out.push(violation(
                    "project-interface-state-label",
                    format!(
                        "gap interface `{}` has an empty or noncanonical fluid identity",
                        binding.interface
                    ),
                    "state a nonempty, trim-canonical, control-free fluid identity",
                ));
            }
        }
    }
}

impl ProjectSpec {
    /// Validate the project, naming every omission and inconsistency as a
    /// typed violation. Empty output means the project is admissible.
    #[must_use]
    pub fn validate(&self) -> Vec<Violation> {
        let mut out = self.validate_fields();
        // A well-formed chart can still refer to different notes than the SMF.
        // Only lower after all entity references and dimensions have been checked.
        if out.is_empty()
            && self.scenario_assembly.is_some()
            && let Err(error) = scenario_assembly::lower_validated(self)
        {
            out.push(violation(error.code, error.detail, error.hint));
        }
        out
    }

    fn validate_fields(&self) -> Vec<Violation> {
        let mut out = Vec::new();
        self.check_sections(&mut out);
        self.check_quantities(&mut out);
        self.check_interface_law_conflicts(&mut out);
        let ids = self.resolve_entities(&mut out);
        self.check_references(&ids, &mut out);
        self.check_assignment_coverage(&ids, &mut out);
        if let Some(section) = &self.scenario_assembly {
            scenario_assembly::validate_section(section, &ids, &mut out);
        }
        out
    }

    /// Lower a validated `.fsim` v18 project declaring `(scenario-assembly ...)`
    /// into canonical `fs-scenario` objects (`Scenario`, `AssemblyInput`, frozen
    /// `AssemblyDescription` v2, and optional `Performance`).
    pub fn lower_to_scenario_assembly(
        &self,
    ) -> Result<LoweredProjectAssembly, crate::wire::ProjectError> {
        scenario_assembly::lower_project(self)
    }

    fn check_sections(&self, out: &mut Vec<Violation>) {
        let mandatory: [(&'static str, bool, &str); 17] = [
            (
                "project-metadata-missing",
                self.metadata.is_some(),
                "metadata",
            ),
            (
                "project-versions-missing",
                self.versions.is_some(),
                "versions",
            ),
            ("project-seeds-missing", self.seeds.is_some(), "seeds"),
            ("project-budgets-missing", self.budgets.is_some(), "budgets"),
            (
                "project-capabilities-missing",
                self.capabilities.is_some(),
                "capabilities",
            ),
            ("project-units-missing", self.units.is_some(), "units"),
            (
                "project-geometry-missing",
                self.geometry.is_some(),
                "geometry",
            ),
            (
                "project-assignments-missing",
                self.assignments.is_some(),
                "assignments",
            ),
            (
                "project-assembly-missing",
                self.assembly.is_some(),
                "assembly",
            ),
            (
                "project-materials-missing",
                self.materials.is_some(),
                "materials",
            ),
            (
                "project-interface-cards-missing",
                self.interface_cards.is_some(),
                "interface-cards",
            ),
            ("project-power-missing", self.power.is_some(), "power"),
            ("project-cooling-missing", self.cooling.is_some(), "cooling"),
            (
                "project-envelope-missing",
                self.envelope.is_some(),
                "envelope",
            ),
            (
                "project-requirements-missing",
                self.requirements.is_some(),
                "requirements",
            ),
            ("project-solver-missing", self.solver.is_some(), "solver"),
            ("project-outputs-missing", self.outputs.is_some(), "outputs"),
        ];
        for (code, present, section) in mandatory {
            if !present {
                out.push(violation(
                    code,
                    format!("mandatory section `{section}` is absent"),
                    format!("declare `({section} ...)`; the Five Explicits and every cooling section are required, never defaulted"),
                ));
            }
        }

        self.check_nonempty_sections(out);
        self.check_field_content(out);
    }

    fn check_nonempty_sections(&self, out: &mut Vec<Violation>) {
        let nonempty: [(&'static str, Option<usize>, &str); 7] = [
            (
                "project-capabilities-empty",
                self.capabilities.as_ref().map(Vec::len),
                "capabilities",
            ),
            (
                "project-geometry-empty",
                self.geometry.as_ref().map(Vec::len),
                "geometry",
            ),
            (
                "project-assignments-empty",
                self.assignments.as_ref().map(Vec::len),
                "assignments",
            ),
            (
                "project-assembly-empty",
                self.assembly.as_ref().map(Vec::len),
                "assembly",
            ),
            (
                "project-power-empty",
                self.power.as_ref().map(Vec::len),
                "power",
            ),
            (
                "project-requirements-empty",
                self.requirements.as_ref().map(Vec::len),
                "requirements",
            ),
            (
                "project-outputs-empty",
                self.outputs.as_ref().map(Vec::len),
                "outputs",
            ),
        ];
        for (code, len, section) in nonempty {
            if len == Some(0) {
                out.push(violation(
                    code,
                    format!("section `{section}` is declared but empty"),
                    format!("a cooling project needs at least one `{section}` row; an intentionally empty list is only meaningful for cooling fans/vents"),
                ));
            }
        }
    }

    fn check_field_content(&self, out: &mut Vec<Violation>) {
        if let Some(metadata) = &self.metadata {
            for (field, value) in [
                ("metadata.name", &metadata.name),
                ("metadata.created", &metadata.created),
                ("metadata.context-of-use", &metadata.context_of_use),
                ("metadata.intended-decision", &metadata.intended_decision),
            ] {
                if value.trim().is_empty() {
                    out.push(violation(
                        "project-metadata-field-empty",
                        format!("`{field}` is empty"),
                        format!(
                            "state `{field}`: the record of why this study exists is mandatory"
                        ),
                    ));
                }
            }
        }
        if let Some(requirements) = &self.requirements {
            for limit in requirements {
                for (field, value) in [
                    ("qoi", limit.qoi.as_str()),
                    ("class", limit.class.as_str()),
                    ("region", limit.region.as_str()),
                    ("source.document", limit.source.document.as_str()),
                    ("source.version", limit.source.version.as_str()),
                    ("source.locator", limit.source.locator.as_str()),
                    (
                        "safety-factor.source.document",
                        limit.safety_factor.source.document.as_str(),
                    ),
                    (
                        "safety-factor.source.version",
                        limit.safety_factor.source.version.as_str(),
                    ),
                    (
                        "safety-factor.source.locator",
                        limit.safety_factor.source.locator.as_str(),
                    ),
                ] {
                    if value.is_empty()
                        || value.trim() != value
                        || value.chars().any(char::is_control)
                    {
                        out.push(violation(
                            "project-requirement-source-invalid",
                            format!(
                                "requirement `{}` field `{field}` is not a canonical nonempty identity",
                                limit.qoi
                            ),
                            format!(
                                "state a nonempty, trim-canonical, control-free `{field}` value"
                            ),
                        ));
                    }
                }
                if !(limit.safety_factor.factor.is_finite() && limit.safety_factor.factor >= 1.0) {
                    out.push(violation(
                        "project-requirement-safety-factor",
                        format!(
                            "requirement `{}` has safety factor {}",
                            limit.qoi, limit.safety_factor.factor
                        ),
                        "state the finite factor of at least one already reflected in the effective limit",
                    ));
                }
            }
        }
        if let Some(versions) = &self.versions {
            if versions.schema != crate::FSIM_VERSION {
                out.push(violation(
                    "project-schema-version-mismatch",
                    format!(
                        "versions.schema is {} but this reader admits only {}",
                        versions.schema,
                        crate::FSIM_VERSION
                    ),
                    "run the explicit migration path; version semantics are never rewritten implicitly",
                ));
            }
            if versions.constellation.trim().is_empty() || versions.workspace.trim().is_empty() {
                out.push(violation(
                    "project-versions-field-empty",
                    "versions.constellation or versions.workspace is empty",
                    "pin both digests; replay without pins is not replay",
                ));
            }
        }
        if let Some(units) = &self.units
            && units.storage != "si-base"
        {
            out.push(violation(
                "project-units-storage",
                format!("units.storage is `{}`", units.storage),
                "the only admitted storage convention is `si-base`; quantities are stored in coherent SI base units",
            ));
        }
        if let Some(solver) = &self.solver {
            if !(solver.tolerance_rel.is_finite() && solver.tolerance_rel > 0.0) {
                out.push(violation(
                    "project-solver-tolerance",
                    format!("solver.tolerance-rel is {}", solver.tolerance_rel),
                    "state a finite positive relative tolerance",
                ));
            }
            if solver.fidelity.trim().is_empty() {
                out.push(violation(
                    "project-solver-fidelity",
                    "solver.fidelity is empty",
                    "state `auto` or an explicit registered capability id",
                ));
            }
        }
        if let Some(outputs) = &self.outputs {
            for output in outputs {
                if !matches!(output.kind.as_str(), "scalar" | "field" | "report") {
                    out.push(violation(
                        "project-output-kind",
                        format!("output `{}` has kind `{}`", output.name, output.kind),
                        "use one of `scalar`, `field`, `report`",
                    ));
                }
            }
        }
        if let Some(efficiency) = self
            .cooling
            .as_ref()
            .and_then(|cooling| cooling.fan_efficiency.as_ref())
        {
            let low = efficiency.nominal - efficiency.half_width;
            let high = efficiency.nominal + efficiency.half_width;
            if !(efficiency.nominal.is_finite()
                && efficiency.half_width.is_finite()
                && efficiency.half_width >= 0.0
                && low > 0.0
                && high <= 1.0)
            {
                out.push(violation(
                    "project-fan-efficiency-range",
                    format!(
                        "fan efficiency {} +/- {} leaves (0, 1]",
                        efficiency.nominal, efficiency.half_width
                    ),
                    "declare a static or total efficiency whose whole interval lies inside (0, 1]",
                ));
            }
            if let Some(area) = efficiency.outlet_area_per_fan {
                if efficiency.basis != FanEfficiencyBasis::Total {
                    out.push(violation(
                        "project-fan-efficiency-basis",
                        "static efficiency already includes the static/total pressure ratio",
                        "omit :outlet-area-per-fan for :static efficiency; do not count outlet power twice",
                    ));
                }
                if area.dims != dims::AREA || !area.value.is_finite() || area.value <= 0.0 {
                    out.push(violation(
                        "project-fan-outlet-area",
                        "fan outlet area must be a positive finite area",
                        "declare :outlet-area-per-fan in m^2 from the original fan geometry",
                    ));
                }
            }
            if efficiency.source.trim().is_empty() || efficiency.source_id.trim().is_empty() {
                out.push(violation(
                    "project-fan-efficiency-source",
                    "fan efficiency carries no citation",
                    "cite the efficiency with a non-empty `:source` and `:source-id`",
                ));
            }
        }
        if let Some(budgets) = &self.budgets
            && !(budgets.accuracy_rel.is_finite() && budgets.accuracy_rel > 0.0)
        {
            out.push(violation(
                "project-budget-accuracy",
                format!("budgets.accuracy-rel is {}", budgets.accuracy_rel),
                "state a finite positive relative accuracy target",
            ));
        }
        if let Some(assignments) = &self.assignments {
            for assignment in assignments {
                for (field, value) in [
                    ("artifact", assignment.artifact.as_str()),
                    ("target", assignment.target.as_str()),
                    ("length-unit", assignment.length_unit.as_str()),
                ] {
                    if value.is_empty()
                        || value.trim() != value
                        || value.chars().any(char::is_control)
                    {
                        out.push(violation(
                            "project-assignment-field-invalid",
                            format!(
                                "assignment field `{field}` value {value:?} is not a canonical nonempty label"
                            ),
                            format!(
                                "state a nonempty, trim-canonical, control-free `{field}` value"
                            ),
                        ));
                    }
                }
            }
        }
    }

    fn check_quantities(&self, out: &mut Vec<Violation>) {
        if let Some(budgets) = &self.budgets {
            check_dims(
                out,
                "project-budget-dims",
                "budgets.solve-time",
                budgets.solve_time,
                dims::TIME,
            );
        }
        if let Some(power) = &self.power {
            for row in power {
                check_dims(
                    out,
                    "project-power-dims",
                    &format!("power for `{}`", row.region),
                    row.watts,
                    dims::POWER,
                );
                if !(row.duty.is_finite() && (0.0..=1.0).contains(&row.duty)) {
                    out.push(violation(
                        "project-duty-range",
                        format!("duty for `{}` is {}", row.region, row.duty),
                        "duty must lie in 0.0..=1.0",
                    ));
                }
            }
        }
        if let Some(cooling) = &self.cooling {
            for fan in &cooling.fans {
                check_dims(
                    out,
                    "project-fan-dims",
                    &format!("fan `{}` flow", fan.name),
                    fan.flow,
                    dims::VOLUMETRIC_FLOW,
                );
                check_dims(
                    out,
                    "project-fan-dims",
                    &format!("fan `{}` static pressure", fan.name),
                    fan.static_pressure,
                    dims::PRESSURE,
                );
                if let Some(curve) = &fan.curve {
                    Self::check_fan_curve(out, &fan.name, curve);
                }
            }
            for vent in &cooling.vents {
                check_dims(
                    out,
                    "project-vent-dims",
                    &format!("vent on `{}`", vent.region),
                    vent.area,
                    dims::AREA,
                );
            }
            check_dims(
                out,
                "project-leakage-dims",
                "cooling.leakage",
                cooling.leakage,
                dims::POWER,
            );
            if let Some(airflow_leakage) = &cooling.airflow_leakage {
                check_dims(
                    out,
                    "project-airflow-leakage-dims",
                    "cooling.airflow-leakage.area",
                    airflow_leakage.area,
                    dims::AREA,
                );
            }
            if let Some(conduction) = &cooling.conduction {
                if conduction.regions.is_empty() {
                    out.push(violation(
                        "project-conduction-regions-empty",
                        "cooling.conduction declares no volumetric regions",
                        "declare one strictly interior seed for every assembly region",
                    ));
                }
                for region in &conduction.regions {
                    for (axis, coordinate) in region.seed.iter().enumerate() {
                        check_dims(
                            out,
                            "project-conduction-seed-dims",
                            &format!("conduction seed `{}` axis {axis}", region.region),
                            *coordinate,
                            dims::LENGTH,
                        );
                        if !coordinate.value.is_finite() {
                            out.push(violation(
                                "project-conduction-seed-finite",
                                format!(
                                    "conduction seed `{}` axis {axis} is {}",
                                    region.region, coordinate.value
                                ),
                                "declare a finite strictly interior coordinate",
                            ));
                        }
                    }
                }
                if conduction.boundaries.is_empty() {
                    out.push(violation(
                        "project-conduction-boundaries-empty",
                        "cooling.conduction declares no thermal boundary laws",
                        "declare exterior thermal laws, including an explicit zero heat flux for a radiation-only target",
                    ));
                }
                let mut with_error = BTreeSet::new();
                for row in &conduction.coefficient_errors {
                    let stated = conduction.boundaries.iter().any(|boundary| {
                        boundary.target == row.target
                            && matches!(
                                boundary.condition,
                                ThermalBoundaryCondition::Convection { .. }
                            )
                    });
                    if !stated || !with_error.insert(row.target.as_str()) {
                        out.push(violation(
                            "project-conduction-coefficient-error",
                            format!(
                                "the coefficient error on `{}` does not belong to one convection boundary",
                                row.target
                            ),
                            "state `:coefficient-error` once, in the `(convection ...)` clause it belongs to",
                        ));
                    }
                    if !(row.relative > 0.0 && row.relative < 1.0) {
                        out.push(violation(
                            "project-conduction-coefficient-error",
                            format!(
                                "the coefficient error on `{}` is {}",
                                row.target, row.relative
                            ),
                            "write the largest relative error, above 0 and below 1: `:coefficient-error 0.1` for 10 %",
                        ));
                    }
                }
                let mut has_anchor = false;
                let mut airflow_orders: BTreeSet<(String, u32)> = BTreeSet::new();
                for boundary in &conduction.boundaries {
                    match &boundary.condition {
                        ThermalBoundaryCondition::FixedTemperature { temperature } => {
                            has_anchor = true;
                            check_dims(
                                out,
                                "project-conduction-boundary-dims",
                                &format!("fixed temperature on `{}`", boundary.target),
                                *temperature,
                                dims::TEMPERATURE,
                            );
                            if !(temperature.value.is_finite() && temperature.value > 0.0) {
                                out.push(violation(
                                    "project-conduction-temperature-range",
                                    format!(
                                        "fixed temperature on `{}` is {} K",
                                        boundary.target, temperature.value
                                    ),
                                    "declare a finite absolute temperature greater than zero",
                                ));
                            }
                        }
                        ThermalBoundaryCondition::HeatFlux { outward_flux } => {
                            check_dims(
                                out,
                                "project-conduction-boundary-dims",
                                &format!("outward heat flux on `{}`", boundary.target),
                                *outward_flux,
                                dims::HEAT_FLUX,
                            );
                            if !outward_flux.value.is_finite() {
                                out.push(violation(
                                    "project-conduction-flux-finite",
                                    format!(
                                        "outward heat flux on `{}` is {}",
                                        boundary.target, outward_flux.value
                                    ),
                                    "declare a finite outward heat flux",
                                ));
                            }
                        }
                        ThermalBoundaryCondition::Convection {
                            coefficient,
                            reference_temperature,
                        } => {
                            has_anchor = true;
                            check_dims(
                                out,
                                "project-conduction-boundary-dims",
                                &format!("convection coefficient on `{}`", boundary.target),
                                *coefficient,
                                dims::HEAT_TRANSFER_COEFFICIENT,
                            );
                            check_dims(
                                out,
                                "project-conduction-boundary-dims",
                                &format!(
                                    "convection reference temperature on `{}`",
                                    boundary.target
                                ),
                                *reference_temperature,
                                dims::TEMPERATURE,
                            );
                            if !(coefficient.value.is_finite() && coefficient.value > 0.0) {
                                out.push(violation(
                                    "project-conduction-coefficient-range",
                                    format!(
                                        "convection coefficient on `{}` is {}",
                                        boundary.target, coefficient.value
                                    ),
                                    "declare a finite heat-transfer coefficient greater than zero",
                                ));
                            }
                            if !(reference_temperature.value.is_finite()
                                && reference_temperature.value > 0.0)
                            {
                                out.push(violation(
                                    "project-conduction-temperature-range",
                                    format!(
                                        "convection reference temperature on `{}` is {} K",
                                        boundary.target, reference_temperature.value
                                    ),
                                    "declare a finite absolute temperature greater than zero",
                                ));
                            }
                        }
                        ThermalBoundaryCondition::NaturalConvection {
                            characteristic_length,
                            ambient_temperature,
                            correlation,
                        } => {
                            has_anchor = true;
                            let target = &boundary.target;
                            for (what, qty, dims) in [
                                ("characteristic length", characteristic_length, dims::LENGTH),
                                (
                                    "ambient temperature",
                                    ambient_temperature,
                                    dims::TEMPERATURE,
                                ),
                            ] {
                                check_dims(
                                    out,
                                    "project-conduction-boundary-dims",
                                    &format!("natural convection {what} on `{target}`"),
                                    *qty,
                                    dims,
                                );
                                if !(qty.value.is_finite() && qty.value > 0.0) {
                                    out.push(violation(
                                        "project-conduction-natural-range",
                                        format!(
                                            "natural convection {what} on `{target}` is {}",
                                            qty.value
                                        ),
                                        "declare a finite positive quantity",
                                    ));
                                }
                            }
                            if let Some(envelope) = &self.envelope
                                && ambient_temperature.value.is_finite()
                                && !(envelope.ambient_lo.value..=envelope.ambient_hi.value)
                                    .contains(&ambient_temperature.value)
                            {
                                out.push(violation(
                                    "project-conduction-natural-ambient-envelope",
                                    format!(
                                        "natural convection ambient {} K on `{target}` lies outside the operating envelope",
                                        ambient_temperature.value
                                    ),
                                    "declare an ambient temperature inside the envelope's ambient range",
                                ));
                            }
                            if correlation.is_empty() {
                                out.push(violation(
                                    "project-conduction-natural-correlation",
                                    format!(
                                        "natural convection on `{target}` names no correlation card"
                                    ),
                                    "name an fs-convection natural-convection card",
                                ));
                            }
                        }
                        ThermalBoundaryCondition::AirflowConvection {
                            branch,
                            order,
                            inlet_temperature,
                            hydraulic_diameter,
                            flow_area,
                            channel_length,
                            correlation,
                        } => {
                            has_anchor = true;
                            let target = &boundary.target;
                            if branch.is_empty()
                                || !cooling.vents.iter().any(|vent| vent.region == *branch)
                            {
                                out.push(violation(
                                    "project-conduction-airflow-branch",
                                    format!(
                                        "airflow convection on `{target}` names branch `{branch}`, which is not a declared vent region"
                                    ),
                                    "name a declared cooling vent region; the leakage branch is not a cooling path",
                                ));
                            }
                            if !airflow_orders.insert((branch.clone(), *order)) {
                                out.push(violation(
                                    "project-conduction-airflow-order",
                                    format!(
                                        "airflow convection on `{target}` repeats stream-wise order {order} on branch `{branch}`"
                                    ),
                                    "give every boundary on one branch a distinct stream-wise order",
                                ));
                            }
                            for (what, qty, dims) in [
                                ("inlet temperature", inlet_temperature, dims::TEMPERATURE),
                                ("hydraulic diameter", hydraulic_diameter, dims::LENGTH),
                                ("flow area", flow_area, dims::AREA),
                                ("channel length", channel_length, dims::LENGTH),
                            ] {
                                check_dims(
                                    out,
                                    "project-conduction-boundary-dims",
                                    &format!("airflow convection {what} on `{target}`"),
                                    *qty,
                                    dims,
                                );
                                if !(qty.value.is_finite() && qty.value > 0.0) {
                                    out.push(violation(
                                        "project-conduction-airflow-range",
                                        format!(
                                            "airflow convection {what} on `{target}` is {}",
                                            qty.value
                                        ),
                                        "declare a finite positive quantity",
                                    ));
                                }
                            }
                            if let Some(envelope) = &self.envelope
                                && inlet_temperature.dims == dims::TEMPERATURE
                                && envelope.ambient_lo.dims == dims::TEMPERATURE
                                && envelope.ambient_hi.dims == dims::TEMPERATURE
                                && inlet_temperature.value.is_finite()
                                && !(envelope.ambient_lo.value..=envelope.ambient_hi.value)
                                    .contains(&inlet_temperature.value)
                            {
                                out.push(violation(
                                    "project-conduction-airflow-inlet-envelope",
                                    format!(
                                        "airflow convection inlet on `{target}` is {} K, outside the envelope ambient range [{}, {}] K",
                                        inlet_temperature.value,
                                        envelope.ambient_lo.value,
                                        envelope.ambient_hi.value
                                    ),
                                    "declare an inlet temperature the operating envelope covers",
                                ));
                            }
                            if let AirflowCorrelation::RectangularChannel { aspect_ratio, .. } =
                                correlation
                                && !(*aspect_ratio > 0.0 && *aspect_ratio <= 1.0)
                            {
                                out.push(violation(
                                    "project-conduction-airflow-channel-shape",
                                    format!(
                                        "the rectangular channel on `{target}` has aspect ratio {aspect_ratio}"
                                    ),
                                    "state the short side over the long side, above 0 and at most 1",
                                ));
                            }
                            if !matches!(correlation, AirflowCorrelation::TubeBank(_))
                                && correlation.catalog_id().is_none()
                            {
                                let correlation = correlation.name();
                                out.push(violation(
                                    "project-conduction-airflow-correlation",
                                    format!(
                                        "airflow convection on `{target}` names correlation `{correlation}`, which is not an fs-convection card"
                                    ),
                                    "name one card from the fs-convection catalog by its `convection.*` id",
                                ));
                            }
                        }
                    }
                }
                // A radiative reservoir supplies the positive secant that
                // anchors an otherwise Neumann-only steady problem. Merely
                // declaring an empty/unmatched radiation block is not enough.
                has_anchor |= conduction.radiation.as_ref().is_some_and(|radiation| {
                    radiation.surfaces.iter().any(|surface| {
                        conduction.boundaries.iter().any(|boundary| {
                            boundary.target == surface.target
                                && boundary.condition.supports_ambient_radiation()
                        })
                    })
                });
                if !has_anchor && conduction.transient.is_none() {
                    out.push(violation(
                        "project-conduction-boundary-unanchored",
                        "cooling.conduction carries only heat-flux boundaries without a matched radiative reservoir",
                        "declare fixed temperature, convection, or sourced radiation on an explicit zero-flux target; each disconnected component still needs a thermal anchor",
                    ));
                }
                if let Some(radiation) = &conduction.radiation {
                    Self::check_radiation(conduction, radiation, out);
                }
                if let Some(enclosure) = &conduction.enclosure_radiation {
                    enclosure::validate(conduction, enclosure, out);
                }
                if let Some(transient) = &conduction.transient {
                    Self::check_transient(conduction, transient, self.envelope.as_ref(), out);
                }
            }
        }
        self.check_range_quantities(out);
    }

    fn check_transient(
        conduction: &ConductionSetup,
        transient: &ConductionTransient,
        envelope: Option<&Envelope>,
        out: &mut Vec<Violation>,
    ) {
        match transient.initial_temperature {
            TransientInitialTemperature::Uniform(temperature) => {
                if temperature.dims != dims::TEMPERATURE
                    || !temperature.value.is_finite()
                    || temperature.value <= 0.0
                {
                    out.push(violation(
                        "project-conduction-transient-quantity",
                        "transient.initial-temperature must be a positive finite absolute temperature in K",
                        "declare a physical uniform temperature or explicitly derive it from regional enthalpy",
                    ));
                }
            }
            TransientInitialTemperature::FromRegionalEnthalpy => {
                if transient.enthalpy.is_none() {
                    out.push(violation(
                        "project-conduction-transient-initial-temperature-mode",
                        "from-regional-enthalpy requires explicitly declared total-enthalpy storage",
                        "declare one initial enthalpy and phase chart per region, or use a uniform temperature with constant capacities",
                    ));
                }
            }
        }
        for (name, quantity, dimension) in [
            ("horizon", transient.horizon, dims::TIME),
            ("max-step", transient.max_step, dims::TIME),
            ("energy-tolerance", transient.energy_tolerance, dims::ENERGY),
        ] {
            if quantity.dims != dimension || !quantity.value.is_finite() || quantity.value <= 0.0 {
                out.push(violation(
                    "project-conduction-transient-quantity",
                    format!("transient.{name} must be a positive finite quantity with dimensions {dimension:?}"),
                    "declare physical initial temperature, time controls and discrete energy tolerance in coherent SI units",
                ));
            }
        }
        if let Err(finding) = transient.coarse_step_ends_s() {
            out.push(finding);
        }
        let regions: BTreeSet<_> = conduction
            .regions
            .iter()
            .map(|row| row.region.as_str())
            .collect();
        let mut seen = BTreeSet::new();
        for capacity in &transient.capacities {
            if !regions.contains(capacity.region.as_str()) || !seen.insert(capacity.region.as_str())
            {
                out.push(violation(
                    "project-conduction-transient-capacity-region",
                    format!(
                        "capacity region `{}` is unknown or repeated",
                        capacity.region
                    ),
                    "declare exactly one capacity for each conduction region",
                ));
            }
            if capacity.volumetric_heat_capacity.dims != dims::VOLUMETRIC_HEAT_CAPACITY
                || !capacity.volumetric_heat_capacity.value.is_finite()
                || capacity.volumetric_heat_capacity.value <= 0.0
                || capacity.source.trim().is_empty()
            {
                out.push(violation(
                    "project-conduction-transient-capacity",
                    format!("capacity for `{}` requires positive finite J/(m³ K) and a source", capacity.region),
                    "supply the sourced volumetric capacity; conductivity does not determine heat storage",
                ));
            }
        }
        if transient.enthalpy.is_none() && regions != seen {
            out.push(violation(
                "project-conduction-transient-capacity-coverage",
                "transient capacity declarations do not exactly cover conduction regions",
                "declare one sourced heat capacity for every region",
            ));
        }
        let mut surface_targets = BTreeSet::new();
        for capacity in &transient.surface_capacities {
            if conduction
                .boundaries
                .iter()
                .filter(|boundary| boundary.target == capacity.target)
                .count()
                != 1
                || !surface_targets.insert(capacity.target.as_str())
            {
                out.push(violation(
                    "project-conduction-transient-surface-capacity-target",
                    format!("surface capacity target `{}` is unknown or repeated", capacity.target),
                    "name one original exterior thermal boundary per coating; combine coincident layers explicitly",
                ));
            }
            if capacity.areal_heat_capacity.dims != dims::AREAL_HEAT_CAPACITY
                || !capacity.areal_heat_capacity.value.is_finite()
                || capacity.areal_heat_capacity.value < 0.0
                || capacity.source.trim().is_empty()
            {
                out.push(violation(
                    "project-conduction-transient-surface-capacity",
                    format!("surface capacity for `{}` requires nonnegative finite J/(m² K) and a source", capacity.target),
                    "declare the coating's fixed areal capacity without double-counting a meshed layer",
                ));
            }
        }
        if !transient.surface_capacities.is_empty() && transient.enthalpy.is_some() {
            out.push(violation(
                "project-conduction-transient-surface-storage-model",
                "surface capacities require the constant regional capacity model",
                "use explicit regional capacities; total-enthalpy surface storage needs its own native adapter",
            ));
        }
        if let Some(enthalpy) = &transient.enthalpy {
            if !transient.capacities.is_empty() {
                out.push(violation(
                    "project-conduction-transient-storage-conflict",
                    "transient declares both constant heat capacities and total-enthalpy storage",
                    "leave capacities empty when declaring enthalpy; latent heat belongs to the enthalpy potential and must not be counted again",
                ));
            }
            if !(1..=1000).contains(&enthalpy.max_newton_iterations) || enthalpy.max_backtracks > 64
            {
                out.push(violation(
                    "project-conduction-transient-enthalpy-budget",
                    "enthalpy requires 1..=1000 Newton iterations and 0..=64 line-search halvings",
                    "declare explicit bounded nonlinear controls; zero backtracks permits only a full Newton step",
                ));
            }
            let mut enthalpy_regions = BTreeSet::new();
            for material in &enthalpy.materials {
                if let Some(law) = &material.phase_conductivity
                    && let Err(finding) = law.model()
                {
                    out.push(finding);
                }
                if !regions.contains(material.region.as_str())
                    || !enthalpy_regions.insert(material.region.as_str())
                {
                    out.push(violation(
                        "project-conduction-transient-enthalpy-region",
                        format!(
                            "enthalpy region `{}` is unknown or repeated",
                            material.region
                        ),
                        "declare exactly one enthalpy model for each conduction region",
                    ));
                }
                match material.phase_curve() {
                    Ok(curve) => {
                        let initial = material.initial_specific_enthalpy;
                        let state = curve.state_at_specific_enthalpy(initial.value);
                        if initial.dims != dims::SPECIFIC_ENTHALPY
                            || !initial.value.is_finite()
                            || !state.as_ref().is_ok_and(|state| {
                                let temperature = state.temperature_k();
                                temperature.is_finite()
                                    && temperature > 0.0
                                    && match transient.initial_temperature {
                                        TransientInitialTemperature::Uniform(declared) => {
                                            (temperature - declared.value).abs()
                                                <= 64.0
                                                    * f64::EPSILON
                                                    * declared.value.abs().max(1.0)
                                        }
                                        TransientInitialTemperature::FromRegionalEnthalpy => true,
                                    }
                            })
                        {
                            out.push(violation(
                                "project-conduction-transient-enthalpy-initial-state",
                                format!("initial enthalpy for `{}` must be finite J/kg inside its chart, resolve to a positive temperature, and match any declared uniform initial temperature", material.region),
                                "declare each region's initial enthalpy explicitly; use from-regional-enthalpy for distinct body temperatures",
                            ));
                        }
                    }
                    Err(finding) => out.push(finding),
                }
            }
            if regions != enthalpy_regions {
                out.push(violation(
                    "project-conduction-transient-enthalpy-coverage",
                    "transient enthalpy declarations do not exactly cover conduction regions",
                    "declare one sourced enthalpy model for every conduction region",
                ));
            }
        }
        let mut boundary_targets = BTreeSet::new();
        for schedule in &transient.boundary_schedules {
            let mut matches = conduction
                .boundaries
                .iter()
                .filter(|boundary| boundary.target == schedule.target);
            let boundary = matches.next();
            let admitted = boundary.is_some_and(|boundary| {
                matches!(
                    (schedule.kind, &boundary.condition),
                    (
                        TransientBoundaryTarget::FixedTemperature,
                        ThermalBoundaryCondition::FixedTemperature { .. }
                    ) | (
                        TransientBoundaryTarget::HeatFlux,
                        ThermalBoundaryCondition::HeatFlux { .. }
                    ) | (
                        TransientBoundaryTarget::ConvectionTemperature,
                        ThermalBoundaryCondition::Convection { .. }
                    )
                )
            });
            if !admitted
                || matches.next().is_some()
                || !boundary_targets.insert(schedule.target.as_str())
            {
                out.push(violation(
                    "project-conduction-transient-boundary-target",
                    format!("boundary schedule for `{}` is repeated, unknown or changes the original law", schedule.target),
                    "schedule one coordinate on each original prescribed temperature, heat-flux or convection boundary",
                ));
            }
            if schedule.source.trim().is_empty() {
                out.push(violation(
                    "project-conduction-transient-boundary-source",
                    format!("boundary schedule for `{}` has no source", schedule.target),
                    "retain the engineering basis of the prescribed boundary history",
                ));
            }
            if schedule.kind == TransientBoundaryTarget::ConvectionTemperature
                && envelope.is_some_and(|envelope| {
                    schedule.steps.iter().any(|step| {
                        step.value.value < envelope.ambient_lo.value
                            || step.value.value > envelope.ambient_hi.value
                    })
                })
            {
                out.push(violation(
                    "project-conduction-transient-boundary-envelope",
                    format!(
                        "convection history for `{}` leaves the declared ambient envelope",
                        schedule.target
                    ),
                    "declare an ambient envelope that covers every prescribed reservoir state",
                ));
            }
        }
        let mut scheduled = BTreeSet::new();
        for schedule in &transient.power_schedules {
            if !regions.contains(schedule.region.as_str())
                || !scheduled.insert(schedule.region.as_str())
            {
                out.push(violation(
                    "project-conduction-transient-power-region",
                    format!("power schedule region `{}` is unknown, unseeded or repeated", schedule.region),
                    "declare at most one schedule per seeded conduction region; surface schedules are not admitted",
                ));
            }
            if schedule.source.trim().is_empty() {
                out.push(violation(
                    "project-conduction-transient-power-source",
                    format!("power schedule for `{}` has no source", schedule.region),
                    "provide the engineering basis or source of the delivered-power history",
                ));
            }
        }
    }

    fn check_radiation(
        conduction: &ConductionSetup,
        radiation: &ConductionRadiation,
        out: &mut Vec<Violation>,
    ) {
        if radiation.emissivity_response.is_some()
            && (radiation.spatial_model != Some(RadiationSpatialModel::Pointwise)
                || !conduction
                    .transient
                    .as_ref()
                    .is_some_and(|time| time.enthalpy.is_some() && time.capacities.is_empty()))
        {
            out.push(violation(
                "project-radiation-emissivity-response",
                "local-temperature emissivity requires pointwise radiation with primary total-enthalpy storage",
                "declare spatial-model pointwise and transient enthalpy, or omit emissivity-response to retain the fixed source sample",
            ));
        }
        if radiation.surfaces.is_empty() {
            out.push(violation(
                "project-radiation-surfaces-empty",
                "cooling.conduction.radiation declares no surfaces",
                "declare a radiating exterior surface or omit the radiation block",
            ));
        }
        if radiation.max_iterations == 0 {
            out.push(violation(
                "project-radiation-iterations",
                "radiation max-iterations is zero",
                "declare a positive outer-iteration budget fitting u32",
            ));
        }
        if !(radiation.relaxation.is_finite()
            && radiation.relaxation > 0.0
            && radiation.relaxation <= 1.0)
        {
            out.push(violation(
                "project-radiation-relaxation",
                format!("radiation relaxation is {}", radiation.relaxation),
                "declare a finite relaxation factor in (0, 1]",
            ));
        }
        for (name, value, expected) in [
            (
                "temperature-tolerance",
                radiation.temperature_tolerance,
                dims::TEMPERATURE,
            ),
            ("heat-tolerance", radiation.heat_tolerance, dims::POWER),
        ] {
            check_dims(out, "project-radiation-dims", name, value, expected);
            if !(value.value.is_finite() && value.value > 0.0) {
                out.push(violation(
                    "project-radiation-tolerance",
                    format!("radiation {name} is {}", value.value),
                    "declare a finite positive convergence tolerance with its physical unit",
                ));
            }
        }
        let mut names = BTreeSet::new();
        let mut targets = BTreeSet::new();
        for surface in &radiation.surfaces {
            if !is_canonical_binding_text(&surface.name) || !names.insert(&surface.name) {
                out.push(violation(
                    "project-radiation-surface-name",
                    format!("radiating surface name `{}` is invalid or repeated", surface.name),
                    "give each surface a unique nonempty, trim-canonical name without control characters",
                ));
            }
            if !targets.insert(&surface.target) {
                out.push(violation(
                    "project-radiation-target-duplicate",
                    format!(
                        "radiation target `{}` is declared more than once",
                        surface.target
                    ),
                    "declare at most one radiating surface per exterior assignment target",
                ));
            }
            if !conduction.boundaries.iter().any(|boundary| {
                boundary.target == surface.target && boundary.condition.supports_ambient_radiation()
            }) {
                out.push(violation(
                    "project-radiation-target-boundary",
                    format!(
                        "radiating surface `{}` targets `{}` without convection or an explicit zero-flux law",
                        surface.name, surface.target
                    ),
                    "declare convection or exactly zero outward heat flux on the radiating exterior target; fixed temperature and nonzero prescribed flux remain unsupported",
                ));
            }
            if !is_hex_digest(&surface.card) {
                out.push(violation(
                    "project-radiation-card",
                    format!("surface `{}` has an invalid material-card hash", surface.name),
                    "reference the immutable surface-finish material card by its full 64-hex content hash",
                ));
            }
            if let Some(claim) = &surface.claim
                && !is_hex_digest(claim)
            {
                out.push(violation(
                    "project-radiation-claim",
                    format!("surface `{}` has an invalid emissivity claim pin", surface.name),
                    "pin the exact claim by its full 64-hex content hash, or omit the pin when no conflict exists",
                ));
            }
            for (name, value) in [
                ("query-temperature", surface.query_temperature),
                ("reservoir-temperature", surface.reservoir_temperature),
            ] {
                check_dims(
                    out,
                    "project-radiation-dims",
                    name,
                    value,
                    dims::TEMPERATURE,
                );
                if !(value.value.is_finite() && value.value > 0.0) {
                    out.push(violation(
                        "project-radiation-temperature",
                        format!("surface `{}` {name} is {}", surface.name, value.value),
                        "declare a finite absolute temperature greater than zero kelvin",
                    ));
                }
            }
        }
    }

    fn check_fan_curve(out: &mut Vec<Violation>, fan: &str, curve: &FanCurveDecl) {
        for (index, point) in curve.points.iter().enumerate() {
            check_dims(
                out,
                "project-fan-curve-dims",
                &format!("fan `{fan}` curve point {index} flow"),
                point.flow,
                dims::VOLUMETRIC_FLOW,
            );
            check_dims(
                out,
                "project-fan-curve-dims",
                &format!("fan `{fan}` curve point {index} static pressure"),
                point.static_pressure,
                dims::PRESSURE,
            );
        }
        check_dims(
            out,
            "project-fan-curve-dims",
            &format!("fan `{fan}` curve min-flow"),
            curve.min_flow,
            dims::VOLUMETRIC_FLOW,
        );
        if curve.points.len() < 2 {
            out.push(violation(
                "project-fan-curve-shape",
                format!("fan `{fan}` curve has {} point(s)", curve.points.len()),
                "a declared curve needs at least two points; a single rated point \
                 belongs in the fan's own :flow/:static-pressure fields",
            ));
        }
        for (index, pair) in curve.points.windows(2).enumerate() {
            let flow_increases = pair[1].flow.value > pair[0].flow.value;
            if !flow_increases {
                out.push(violation(
                    "project-fan-curve-shape",
                    format!(
                        "fan `{fan}` curve flow does not strictly increase at point {}",
                        index + 1
                    ),
                    "declare curve points in strictly increasing flow order",
                ));
            }
            if pair[1].static_pressure.value > pair[0].static_pressure.value {
                out.push(violation(
                    "project-fan-curve-shape",
                    format!("fan `{fan}` curve pressure rises at point {}", index + 1),
                    "a declared fan curve must be non-increasing in pressure; a rising \
                     branch is the unstable stall region and cannot be declared as \
                     admissible data",
                ));
            }
        }
        if let (Some(first), Some(last)) = (curve.points.first(), curve.points.last())
            && curve.points.len() >= 2
            && !(curve.min_flow.value >= first.flow.value && curve.min_flow.value < last.flow.value)
        {
            out.push(violation(
                "project-fan-curve-shape",
                format!(
                    "fan `{fan}` curve min-flow {} is outside [first point, last point)",
                    curve.min_flow.value
                ),
                "the stall boundary must lie inside the declared curve's flow span",
            ));
        }
        if !(curve.pressure_tolerance_rel.is_finite()
            && (0.0..1.0).contains(&curve.pressure_tolerance_rel))
        {
            out.push(violation(
                "project-fan-curve-tolerance",
                format!(
                    "fan `{fan}` curve pressure tolerance is {}",
                    curve.pressure_tolerance_rel
                ),
                "declare a finite relative tolerance in 0.0..1.0",
            ));
        }
        if curve.source.trim().is_empty() || curve.source_id.trim().is_empty() {
            out.push(violation(
                "project-fan-curve-source",
                format!("fan `{fan}` curve lacks a source citation or identifier"),
                "a declared curve carries its authority: state both :source and :source-id",
            ));
        }
    }

    fn check_range_quantities(&self, out: &mut Vec<Violation>) {
        if let Some(envelope) = &self.envelope {
            check_dims(
                out,
                "project-envelope-dims",
                "envelope.ambient-lo",
                envelope.ambient_lo,
                dims::TEMPERATURE,
            );
            check_dims(
                out,
                "project-envelope-dims",
                "envelope.ambient-hi",
                envelope.ambient_hi,
                dims::TEMPERATURE,
            );
            check_dims(
                out,
                "project-envelope-dims",
                "envelope.pressure",
                envelope.pressure,
                dims::PRESSURE,
            );
            if envelope.ambient_lo.dims == dims::TEMPERATURE
                && envelope.ambient_hi.dims == dims::TEMPERATURE
                && envelope.ambient_lo.value > envelope.ambient_hi.value
            {
                out.push(violation(
                    "project-envelope-range",
                    "envelope.ambient-lo exceeds envelope.ambient-hi",
                    "state the ambient range low..high",
                ));
            }
        }
        if let Some(requirements) = &self.requirements {
            for limit in requirements {
                check_dims(
                    out,
                    "project-limit-dims",
                    &format!("limit for `{}`", limit.region),
                    limit.limit,
                    dims::TEMPERATURE,
                );
                check_dims(
                    out,
                    "project-limit-dims",
                    &format!("margin for `{}`", limit.region),
                    limit.margin,
                    dims::TEMPERATURE,
                );
                if !limit.limit.value.is_finite()
                    || !limit.margin.value.is_finite()
                    || limit.margin.value < 0.0
                {
                    out.push(violation(
                        "project-limit-range",
                        format!(
                            "requirement `{}` has effective limit {} and margin {}",
                            limit.qoi, limit.limit.value, limit.margin.value
                        ),
                        "state a finite effective limit and a finite nonnegative guard margin",
                    ));
                }
            }
        }
        self.check_card_bindings(out);
        self.check_surface_offsets(out);
    }

    fn check_surface_offsets(&self, out: &mut Vec<Violation>) {
        for artifact in self.geometry.iter().flatten() {
            let Some(offset) = &artifact.surface_offset else {
                continue;
            };
            if !(offset.offset_m.is_finite() && offset.offset_m > 0.0 && offset.offset_m < 1.0) {
                out.push(violation(
                    "project-geometry-offset-invalid",
                    format!(
                        "geometry artifact `{}` declares surface offset {} m outside (0, 1)",
                        artifact.role, offset.offset_m
                    ),
                    "declare a finite positive offset half-width in metres, or omit it",
                ));
            }
            if !is_canonical_binding_text(&offset.basis)
                || !is_canonical_binding_text(&offset.source)
            {
                out.push(violation(
                    "project-geometry-offset-source-invalid",
                    format!(
                        "geometry artifact `{}` declares a surface offset without a canonical basis and source",
                        artifact.role
                    ),
                    "state why the band has its width and where that width comes from",
                ));
            }
        }
    }

    fn check_card_bindings(&self, out: &mut Vec<Violation>) {
        if let Some(materials) = &self.materials {
            for binding in materials {
                if !is_canonical_binding_text(&binding.state) {
                    out.push(violation(
                        "project-material-state-invalid",
                        format!(
                            "material binding for `{}` has an empty or noncanonical manufactured state",
                            binding.region
                        ),
                        "copy the exact manufactured-state identity from the referenced card; a material name alone is not a state",
                    ));
                }
                if !is_canonical_binding_text(&binding.source) {
                    out.push(violation(
                        "project-material-source-invalid",
                        format!(
                            "material binding for `{}` has an empty or noncanonical source channel",
                            binding.region
                        ),
                        "state the pack, registry, or custody channel that supplied the referenced card",
                    ));
                }
                if let Some(tolerance) = &binding.conductivity_tolerance {
                    if !(tolerance.rel.is_finite() && tolerance.rel > 0.0 && tolerance.rel < 1.0) {
                        out.push(violation(
                            "project-material-tolerance-invalid",
                            format!(
                                "material binding for `{}` declares conductivity tolerance {} outside (0, 1)",
                                binding.region, tolerance.rel
                            ),
                            "declare a finite relative half-width strictly between 0 and 1, or omit it",
                        ));
                    }
                    if !is_canonical_binding_text(&tolerance.basis)
                        || !is_canonical_binding_text(&tolerance.source)
                    {
                        out.push(violation(
                            "project-material-tolerance-source-invalid",
                            format!(
                                "material binding for `{}` declares a conductivity tolerance without a canonical basis and source",
                                binding.region
                            ),
                            "state why the interval has its width and where that width comes from",
                        ));
                    }
                }
                for (index, (axis, value)) in binding.query_at.iter().enumerate() {
                    if !value.value.is_finite()
                        || binding.query_at[..index]
                            .iter()
                            .any(|(seen, _)| seen == axis)
                    {
                        out.push(violation(
                            "project-material-conditions",
                            format!(
                                "material binding for `{}` states `{axis}` twice or without a finite value",
                                binding.region
                            ),
                            "state each condition of the card once, with one finite value",
                        ));
                    }
                }
                check_dims(
                    out,
                    "project-material-dims",
                    &format!("temp-lo for `{}`", binding.region),
                    binding.temp_lo,
                    dims::TEMPERATURE,
                );
                check_dims(
                    out,
                    "project-material-dims",
                    &format!("temp-hi for `{}`", binding.region),
                    binding.temp_hi,
                    dims::TEMPERATURE,
                );
                if binding.temp_lo.dims == dims::TEMPERATURE
                    && binding.temp_hi.dims == dims::TEMPERATURE
                    && binding.temp_lo.value > binding.temp_hi.value
                {
                    out.push(violation(
                        "project-material-range",
                        format!("material range for `{}` is inverted", binding.region),
                        "state the admitted temperature range low..high",
                    ));
                }
                if !is_hex_digest(&binding.card) {
                    out.push(violation(
                        "project-material-card",
                        format!(
                            "card reference for `{}` is not a 64-hex content hash",
                            binding.region
                        ),
                        "reference the matdb card by its full content hash",
                    ));
                }
                if let Some(claim) = &binding.claim
                    && !is_hex_digest(claim)
                {
                    out.push(violation(
                        "project-material-claim",
                        format!(
                            "claim pin for `{}` is not a 64-hex claim content hash",
                            binding.region
                        ),
                        "pin the exact claim by its full content hash, or drop the pin if the card has no conflicting claims",
                    ));
                }
            }
        }
        if let Some(interface_cards) = &self.interface_cards {
            for binding in interface_cards {
                check_interface_state(binding, out);
                if !is_canonical_binding_text(&binding.source) {
                    out.push(violation(
                        "project-interface-source-invalid",
                        format!(
                            "interface-card binding for `{}` has an empty or noncanonical source channel",
                            binding.interface
                        ),
                        "state the pack, registry, or custody channel that supplied the referenced interface card",
                    ));
                }
                if !is_hex_digest(&binding.card) {
                    out.push(violation(
                        "project-interface-card",
                        format!(
                            "interface card for `{}` is not a 64-hex content hash",
                            binding.interface
                        ),
                        "reference the matdb interface-system card by its full content hash",
                    ));
                }
                if let Some(claim) = &binding.claim
                    && !is_hex_digest(claim)
                {
                    out.push(violation(
                        "project-interface-claim",
                        format!(
                            "claim pin for `{}` is not a 64-hex claim content hash",
                            binding.interface
                        ),
                        "pin the exact claim by its full content hash, or drop the pin if the card has no conflicting claims",
                    ));
                }
            }
        }
        if let Some(perfect_contacts) = &self.perfect_contacts {
            for binding in perfect_contacts {
                if !is_canonical_binding_text(&binding.authority) {
                    out.push(violation(
                        "project-perfect-contact-authority-invalid",
                        format!(
                            "perfect-contact declaration for `{}` has an empty or noncanonical authority",
                            binding.interface
                        ),
                        "state a nonempty, trim-canonical, control-free versioned policy, design record, or user authority",
                    ));
                }
                if !is_canonical_binding_text(&binding.rationale) {
                    out.push(violation(
                        "project-perfect-contact-rationale-invalid",
                        format!(
                            "perfect-contact declaration for `{}` has an empty or noncanonical rationale",
                            binding.interface
                        ),
                        "state a nonempty, trim-canonical, control-free reason for the deliberate idealization",
                    ));
                }
            }
        }
    }

    fn check_interface_law_conflicts(&self, out: &mut Vec<Violation>) {
        let mut laws: BTreeMap<&str, &'static str> = BTreeMap::new();
        for binding in self.interface_cards.as_deref().unwrap_or_default() {
            if let Some(previous) = laws.insert(binding.interface.as_str(), "card-backed") {
                out.push(violation(
                    "project-interface-law-conflict",
                    format!(
                        "interface `{}` declares both {previous} and card-backed interface laws",
                        binding.interface
                    ),
                    "declare exactly one interface law: one interface-system card or one deliberate perfect-contact declaration",
                ));
            }
        }
        for binding in self.perfect_contacts.as_deref().unwrap_or_default() {
            if let Some(previous) = laws.insert(binding.interface.as_str(), "perfect-contact") {
                out.push(violation(
                    "project-interface-law-conflict",
                    format!(
                        "interface `{}` declares both {previous} and perfect-contact interface laws",
                        binding.interface
                    ),
                    "declare exactly one interface law: one interface-system card or one deliberate perfect-contact declaration",
                ));
            }
        }
        if self.interface_cards.is_some()
            && let Some(assembly) = &self.assembly
        {
            for decl in assembly {
                if let EntityDecl::Interface { name, .. } = decl
                    && !laws.contains_key(name.as_str())
                {
                    out.push(violation(
                        "project-interface-law-missing",
                        format!(
                            "declared interface `{name}` has neither an interface-card binding nor a deliberate perfect-contact declaration"
                        ),
                        "bind an interface-system card under `(interface-cards ...)` or explicitly declare `(perfect-contacts ...)` with authority and rationale; zero contact resistance is never implied",
                    ));
                }
            }
        }
    }

    /// Recompute persistent identities from the declarations, verifying any
    /// expected tokens. Returned map is declared-name -> identity.
    pub fn resolve_entities(&self, out: &mut Vec<Violation>) -> BTreeMap<String, EntityId> {
        let mut ids: BTreeMap<String, EntityId> = BTreeMap::new();
        let mut kinds: BTreeMap<String, &'static str> = BTreeMap::new();
        let Some(assembly) = &self.assembly else {
            return ids;
        };
        for decl in assembly {
            if ids.contains_key(decl.name()) {
                out.push(violation(
                    "project-entity-duplicate",
                    format!("entity name `{}` is declared twice", decl.name()),
                    "declared names are the project-local namespace and must be unique",
                ));
                continue;
            }
            let declaration = match decl {
                EntityDecl::Assembly { name, display, .. } => Some((
                    EntityDeclaration::assembly(name).with_display_name(display),
                    "assembly",
                )),
                EntityDecl::Part {
                    parent,
                    name,
                    display,
                    ..
                } => {
                    if let (Some(parent_id), Some(&"assembly")) =
                        (ids.get(parent), kinds.get(parent))
                    {
                        Some((
                            EntityDeclaration::part(*parent_id, name).with_display_name(display),
                            "part",
                        ))
                    } else {
                        out.push(violation(
                            "project-entity-parent-unknown",
                            format!("part `{name}` names parent assembly `{parent}`, which is not declared above it"),
                            "declare parents before children; a part's parent must be an assembly",
                        ));
                        None
                    }
                }
                EntityDecl::Region {
                    parent,
                    name,
                    display,
                    ..
                } => {
                    if let (Some(parent_id), Some(&"part")) = (ids.get(parent), kinds.get(parent)) {
                        Some((
                            EntityDeclaration::region(*parent_id, name).with_display_name(display),
                            "region",
                        ))
                    } else {
                        out.push(violation(
                            "project-entity-parent-unknown",
                            format!("region `{name}` names parent part `{parent}`, which is not declared above it"),
                            "declare parents before children; a region's parent must be a part",
                        ));
                        None
                    }
                }
                EntityDecl::Surface {
                    parent,
                    name,
                    display,
                    ..
                } => {
                    if let (Some(parent_id), Some(&"part")) = (ids.get(parent), kinds.get(parent)) {
                        Some((
                            EntityDeclaration::surface(*parent_id, name).with_display_name(display),
                            "surface",
                        ))
                    } else {
                        out.push(violation(
                            "project-entity-parent-unknown",
                            format!("surface `{name}` names parent part `{parent}`, which is not declared above it"),
                            "declare parents before children; a surface's parent must be a part",
                        ));
                        None
                    }
                }
                EntityDecl::Interface {
                    parent,
                    name,
                    display,
                    from,
                    to,
                    ..
                } => interface_declaration(&ids, &kinds, parent, name, display, from, to, out),
            };
            if let Some((declaration, kind)) = declaration {
                let id = declaration.identity();
                if let Some(expected) = decl.expect_id() {
                    let token = id.token();
                    if token != expected {
                        out.push(violation(
                            "project-entity-id-mismatch",
                            format!(
                                "entity `{}` recomputes identity `{token}` but the project pins `{expected}`",
                                decl.name()
                            ),
                            "an identity pin proves byte-equal derivation inputs; if the rename/re-import was intentional, record the rebind and update the pin",
                        ));
                    }
                }
                ids.insert(decl.name().to_string(), id);
                kinds.insert(decl.name().to_string(), kind);
            }
        }
        ids
    }

    fn check_references(&self, ids: &BTreeMap<String, EntityId>, out: &mut Vec<Violation>) {
        for output in self.outputs.iter().flatten() {
            if let Some(region) = &output.region
                && !ids
                    .get(region)
                    .is_some_and(|id| id.kind() == EntityKind::Surface)
            {
                out.push(violation(
                    "project-output-region",
                    format!(
                        "output `{}` names region `{region}`, which is not a declared surface",
                        output.name
                    ),
                    "declare `(surface :parent <part> :name ...)` in the assembly and name it here",
                ));
            }
        }
        if self.assembly.is_none() {
            return;
        }
        fn check_ref(
            ids: &BTreeMap<String, EntityId>,
            out: &mut Vec<Violation>,
            context: String,
            name: &str,
        ) {
            if !ids.contains_key(name) {
                out.push(violation(
                    "project-ref-unknown",
                    format!("{context} references `{name}`, which resolves to no declared entity"),
                    "reference entities by their declared names from the assembly section",
                ));
            }
        }
        if let Some(materials) = &self.materials {
            for binding in materials {
                check_ref(
                    ids,
                    out,
                    format!("material binding `{}`", binding.card),
                    &binding.region,
                );
            }
        }
        if let Some(power) = &self.power {
            for row in power {
                check_ref(ids, out, "power map row".to_string(), &row.region);
            }
        }
        if let Some(cooling) = &self.cooling {
            for vent in &cooling.vents {
                check_ref(
                    ids,
                    out,
                    format!("vent (area {})", vent.area.value),
                    &vent.region,
                );
            }
            if let Some(conduction) = &cooling.conduction {
                let declared_regions: BTreeSet<&str> = ids
                    .iter()
                    .filter_map(|(name, id)| {
                        (id.kind() == EntityKind::Region).then_some(name.as_str())
                    })
                    .collect();
                let mut seeded_regions = BTreeSet::new();
                for region in &conduction.regions {
                    check_ref(
                        ids,
                        out,
                        "conduction region seed".to_string(),
                        &region.region,
                    );
                    if let Some(id) = ids.get(&region.region)
                        && id.kind() != EntityKind::Region
                    {
                        out.push(violation(
                            "project-conduction-seed-target-kind",
                            format!(
                                "conduction seed target `{}` is a {}, not a region",
                                region.region,
                                id.kind().label()
                            ),
                            "attach each conduction seed to a declared assembly region",
                        ));
                    }
                    if !seeded_regions.insert(region.region.as_str()) {
                        out.push(violation(
                            "project-conduction-seed-duplicate",
                            format!(
                                "region `{}` has more than one conduction seed",
                                region.region
                            ),
                            "declare exactly one strictly interior seed for each region",
                        ));
                    }
                }
                for missing in declared_regions.difference(&seeded_regions) {
                    out.push(violation(
                        "project-conduction-seed-missing",
                        format!("region `{missing}` has no conduction seed"),
                        "declare one strictly interior seed for every assembly region",
                    ));
                }

                let mut boundary_targets = BTreeSet::new();
                for boundary in &conduction.boundaries {
                    check_ref(ids, out, "thermal boundary".to_string(), &boundary.target);
                    if let Some(id) = ids.get(&boundary.target)
                        && !matches!(
                            id.kind(),
                            EntityKind::Region | EntityKind::Interface | EntityKind::Surface
                        )
                    {
                        out.push(violation(
                            "project-conduction-boundary-target-kind",
                            format!(
                                "thermal boundary target `{}` is a {}, not a region, surface or interface",
                                boundary.target,
                                id.kind().label()
                            ),
                            "attach each thermal law to the target of one region or interface geometry assignment",
                        ));
                    }
                    if !boundary_targets.insert(boundary.target.as_str()) {
                        out.push(violation(
                            "project-conduction-boundary-duplicate",
                            format!(
                                "assignment target `{}` has more than one thermal boundary law",
                                boundary.target
                            ),
                            "declare exactly one boundary law for each selected face set",
                        ));
                    }
                }
            }
        }
        if let Some(requirements) = &self.requirements {
            for limit in requirements {
                check_ref(
                    ids,
                    out,
                    format!("requirement `{}`", limit.class),
                    &limit.region,
                );
            }
        }
        if let Some(interface_cards) = &self.interface_cards {
            for binding in interface_cards {
                check_ref(
                    ids,
                    out,
                    format!("interface card `{}`", binding.card),
                    &binding.interface,
                );
            }
        }
        if let Some(perfect_contacts) = &self.perfect_contacts {
            for binding in perfect_contacts {
                check_ref(
                    ids,
                    out,
                    "perfect-contact declaration".to_string(),
                    &binding.interface,
                );
            }
        }
        if let Some(assignments) = &self.assignments {
            let geometry_roles: BTreeSet<&str> = self
                .geometry
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|artifact| artifact.role.as_str())
                .collect();
            for assignment in assignments {
                check_ref(
                    ids,
                    out,
                    format!("geometry assignment on `{}`", assignment.artifact),
                    &assignment.target,
                );
                if !geometry_roles.contains(assignment.artifact.as_str()) {
                    out.push(violation(
                        "project-assignment-artifact-unknown",
                        format!(
                            "assignment for `{}` references geometry role `{}`, which is not declared",
                            assignment.target, assignment.artifact
                        ),
                        "reference the exact role of one declared geometry artifact",
                    ));
                }
                if let Some(id) = ids.get(&assignment.target)
                    && !matches!(
                        id.kind(),
                        EntityKind::Region | EntityKind::Interface | EntityKind::Surface
                    )
                {
                    out.push(violation(
                        "project-assignment-target-kind",
                        format!(
                            "assignment target `{}` is a {}, not a region or interface",
                            assignment.target,
                            id.kind().label()
                        ),
                        "assign finite mesh faces only to declared regions or interfaces",
                    ));
                }
            }
        }
    }

    fn check_assignment_coverage(
        &self,
        ids: &BTreeMap<String, EntityId>,
        out: &mut Vec<Violation>,
    ) {
        let Some(assignments) = &self.assignments else {
            return;
        };
        let mut targets = BTreeSet::new();
        let mut artifacts = BTreeSet::new();
        for assignment in assignments {
            if !targets.insert(assignment.target.as_str()) {
                out.push(violation(
                    "project-assignment-target-duplicate",
                    format!(
                        "entity `{}` has more than one geometry assignment",
                        assignment.target
                    ),
                    "declare exactly one artifact and selector for each region or interface",
                ));
            }
            artifacts.insert(assignment.artifact.as_str());
        }
        for (name, id) in ids {
            if matches!(
                id.kind(),
                EntityKind::Region | EntityKind::Interface | EntityKind::Surface
            ) && !targets.contains(name.as_str())
            {
                out.push(violation(
                    "project-assignment-target-unbound",
                    format!("{} `{name}` has no geometry assignment", id.kind().label()),
                    "declare one mesh-index-free named or geometric selector for this entity",
                ));
            }
        }
        if let Some(geometry) = &self.geometry {
            let mut roles = BTreeSet::new();
            for artifact in geometry {
                if !roles.insert(artifact.role.as_str()) {
                    out.push(violation(
                        "project-geometry-role-duplicate",
                        format!(
                            "geometry role `{}` is declared more than once",
                            artifact.role
                        ),
                        "give each imported geometry artifact a unique project role",
                    ));
                }
                if !artifacts.contains(artifact.role.as_str()) {
                    out.push(violation(
                        "project-assignment-artifact-unassigned",
                        format!(
                            "geometry role `{}` has no region/interface assignments",
                            artifact.role
                        ),
                        "declare at least one selector for every imported geometry artifact, or remove the unused artifact",
                    ));
                }
            }
        }
    }
}
