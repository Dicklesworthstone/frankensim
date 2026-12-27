//! fs-matdb: the L1 immutable cross-physics materials data layer (bead
//! frankensim-ext-matdb-core-5hmy, PR-1 of 5).
//!
//! "Real material properties" means a NAMED CONDITION with uncertainty,
//! not a marketing-grade label. Every downstream physics claim inherits
//! its weakest load-bearing material datum through the evidence system,
//! which only works if material data is TYPED (dims-checked at
//! insertion), IMMUTABLE (claims are never overwritten — conflicting
//! observations stay separate), PROVENANCE-COMPLETE (source, license,
//! and content addresses are load-bearing fields, not comments), and
//! queried through receipts (PR-4).
//!
//! PR-1 scope: [`ObservationDataset`], [`PropertyClaim`] with
//! `fs_evidence::ValidityDomain` integration (THE single validity type —
//! a competing type is forbidden), the [`PropertyKey`] dimension
//! registry, and the dims-checked, license-gated, fail-closed
//! [`ClaimSet`] insertion path. MaterialCard/ConstitutiveModelCard
//! (PR-2), InterfaceSystemCard (PR-3), the query/receipt path (PR-4) and
//! the receipt mutation battery (PR-5) follow.
//!
//! Layer: L1. Deps: fs-qty, fs-evidence, fs-blake3, fs-ivl. This crate owns
//! NO executable closures and NO per-run state; those belong to L3
//! adapters. It never imports L2 transforms, L3 state types, or L6
//! persistence.

use std::collections::BTreeMap;
use std::fmt;

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ValidityDomain;
use fs_qty::{Dims, QuantitySpec};

pub mod airfoil;
mod cards;
#[cfg(feature = "source-compiler")]
pub mod compiler;
mod contact_pack;
mod grades;
mod hardness;
mod interface;
mod interface_pack;
mod material_pack;
mod model_pack;
mod names;
pub mod nuclear;
mod pack;
mod pcb;
pub mod performance;
mod query;
mod species_pack;
mod surface;
mod tensor;

pub use surface::{
    MAX_SURFACE_SAMPLES, MAX_SURFACE_TRIANGLES, PreparedSurfaceResponse, SurfaceDifferential,
};

pub use tensor::{
    ElasticTensorBasis, ElasticTensorComponent, ElasticTensorNotation, ElasticTensorOrder,
    ElasticTensorSymmetry, StrainTensorBasis, StrainTensorComponent, StrainTensorNotation,
    StressTensorBasis, StressTensorComponent, StressTensorNotation,
};

pub use cards::{
    CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN,
    CANONICAL_PARAMETER_BLOCK_IDENTITY_SCHEMA_DECLARATION,
    CANONICAL_PARAMETER_BLOCK_IDENTITY_VERSION, ConstitutiveModelCard, InitialStatePolicy, LawId,
    LawParameter, MATDB_SCHEMA_VERSION, MaterialCard, MaterialStateId,
};
pub use contact_pack::{ContactLawCard, ContactPackError, ContactReceipt};
pub use grades::same_material;
pub use hardness::{HardnessLoadStep, HardnessTestContext};
pub use interface::{InterfaceSystemCard, SurfaceSpec, SystemContext};
pub use interface_pack::{
    INTERFACE_PACK_SCHEMA_VERSION, INTERFACE_PACK_TARGET_BASIS, NormalizedInterfacePack,
};
pub use material_pack::{
    MATERIAL_CARD_MODEL_PACK_SCHEMA_VERSION, MATERIAL_CARD_PACK_SCHEMA_VERSION,
    MATERIAL_CARD_PACK_TARGET_BASIS, NormalizedMaterialCardPack,
};
pub use model_pack::{
    MODEL_PACK_SCHEMA_VERSION, MODEL_PACK_TARGET_BASIS, ModelNormalizationReceipt,
    ModelNormalizationTarget, NormalizedModelPack,
};
pub use names::canonical_property_name;
pub use pack::{
    CorrelationUnknownReason, JOINT_USAGE_RECEIPT_IDENTITY_DOMAIN,
    JOINT_USAGE_RECEIPT_SCHEMA_VERSION, JointAnswer, JointCorrelation, JointStatistics,
    JointUsageReceipt, MATDB_HARDNESS_PACK_SCHEMA_VERSION, MATDB_PACK_SCHEMA_VERSION,
    MATDB_PACK_TARGET_BASIS, MATDB_STRAIN_PACK_SCHEMA_VERSION, MATDB_STRESS_PACK_SCHEMA_VERSION,
    MATDB_SURFACE_PACK_SCHEMA_VERSION, MATDB_TENSOR_PACK_SCHEMA_VERSION,
    MATDB_TYPED_AXIS_PACK_SCHEMA_VERSION, MATDB_TYPED_PACK_SCHEMA_VERSION,
    MATDB_VARIATION_PACK_SCHEMA_VERSION, NormalizationReceipt, NormalizationTarget, NormalizedPack,
    PackError, ProductField, StatisticComponent, StatisticMember, ValidityBoundSide,
};
pub use pcb::{
    CopperCoverage, PCB_HOMOGENIZATION_IDENTITY_DOMAIN, PCB_HOMOGENIZATION_SCHEMA_VERSION,
    PCB_THERMAL_CONDUCTIVITY_DIMS, PcbConductivityDatum, PcbCoverageInfluence,
    PcbHomogenizationError, PcbHomogenizedConductivity, PcbLayer, PcbPrincipalConductivity,
    PcbPrincipalFrame, PcbScaleSeparation, PcbStackup, PcbStructuralBounds, PcbViaCorrection,
};
pub use query::{
    ClaimSelection, EnvelopeAnswer, EvaluationDecision, MATDB_EVALUATOR_VERSION,
    MAX_PROPERTY_LINE_KNOTS, MAX_PROPERTY_USAGE_AXIS_BYTES, MAX_PROPERTY_USAGE_CLAIM_IDS,
    MAX_PROPERTY_USAGE_POLICY_BYTES, MAX_PROPERTY_USAGE_PROPERTY_BYTES,
    MAX_PROPERTY_USAGE_QUERY_AXES, MAX_PROPERTY_USAGE_RECEIPT_BYTES,
    MAX_PROPERTY_USAGE_SOURCE_HASHES, MaterialAnswer, PINNED_CLAIM_POLICY_TAG,
    PROPERTY_USAGE_RECEIPT_IDENTITY_DOMAIN, PROPERTY_USAGE_RECEIPT_IDENTITY_SCHEMA_DECLARATION,
    PROPERTY_USAGE_RECEIPT_IDENTITY_VERSION, PROPERTY_USAGE_RECEIPT_SCHEMA_VERSION,
    PropertyLineSlice, PropertyPathSlice, PropertySample, PropertySupportError, PropertyUsageReceipt,
    PropertyUsageReceiptError, QueryPoint, SURFACE_MATDB_EVALUATOR_VERSION,
    SURFACE_PROPERTY_USAGE_RECEIPT_IDENTITY_DOMAIN,
    SURFACE_PROPERTY_USAGE_RECEIPT_IDENTITY_VERSION, SelectionPolicy,
    TYPED_AXIS_PROPERTY_USAGE_RECEIPT_IDENTITY_DOMAIN,
    TYPED_AXIS_PROPERTY_USAGE_RECEIPT_IDENTITY_VERSION,
};
pub use species_pack::{
    NormalizedSpeciesPack, SPECIES_MOLAR_MASS_DIMS, SPECIES_PACK_SCHEMA_VERSION,
    SPECIES_PACK_TARGET_BASIS, SPECIES_REFERENCE_PRESSURE_DIMS, SpeciesAssociation,
    SpeciesNormalizationReceipt, SpeciesNormalizationTarget,
};

/// Hash domain for property-claim canonical identity.
const CLAIM_HASH_DOMAIN: &str = "org.frankensim.fs-matdb.property-claim.v1";
/// Hash domain for observation-dataset canonical identity.
const OBSERVATION_HASH_DOMAIN: &str = "org.frankensim.fs-matdb.observation-dataset.v1";

/// Everything that can go wrong at the immutable boundary. Total and
/// typed: refusals teach, and nothing inserts partially.
#[derive(Debug, Clone, PartialEq)]
pub enum MatDbError {
    /// An authored replacement is empty, ambiguous or outside the scalar API.
    InvalidAuthoredOverride {
        /// Required repair before deriving a research material card.
        reason: &'static str,
    },
    /// Missing or malformed source tensor coordinates.
    InvalidTensorContext {
        /// Required repair at the source/caller boundary.
        reason: &'static str,
    },
    /// No claim matches the complete requested tensor coefficient context.
    TensorContextMismatch {
        /// Requested property; a context-free query cannot select tensor data.
        property: String,
    },
    /// An incomplete or dimensionally invalid source-declared hardness test.
    InvalidHardnessContext {
        /// Required repair at the source or caller boundary.
        reason: &'static str,
    },
    /// A hardness query must name the complete test, not only its scale.
    MissingHardnessContext {
        /// Requested property.
        property: String,
    },
    /// No claim for this property declares the requested apparatus/test.
    HardnessContextMismatch {
        /// Requested property.
        property: String,
    },
    /// A claim's value dimensions disagree with its key's registered
    /// dimensions.
    DimsMismatch {
        /// The complete property key, allocated only on this refusal path.
        key: Box<PropertyKey>,
        /// The key's registered dimensions.
        expected: Dims,
        /// The offered value's dimensions.
        found: Dims,
    },
    /// A same-dimension property has a different meaning or convention.
    QuantityMismatch {
        /// Property whose schema disagrees.
        property: String,
        /// Required exact descriptor; dimension-only is not a wildcard.
        expected: QuantitySpec,
        /// Descriptor actually registered or supplied.
        found: QuantitySpec,
    },
    /// A coordinate's declared convention disagrees with a validity axis.
    AxisQuantityMismatch {
        /// Property being queried.
        property: String,
        /// Coordinate being compared.
        axis: String,
        /// Claim declaration; `None` means legacy untyped.
        expected: Option<QuantitySpec>,
        /// Caller declaration; `None` means legacy untyped.
        found: Option<QuantitySpec>,
    },
    /// A typed nominal value violates its kind's scalar domain or form policy.
    InvalidQuantityValue {
        /// Property being admitted.
        property: String,
        /// Scalar admission refusal from the shared quantity owner.
        error: fs_qty::semantic::SemanticError,
    },
    /// The provenance record has an empty license field. License is
    /// LOAD-BEARING: unlicensed data cannot enter the store.
    MissingLicense {
        /// The claim/observation source citation (may itself be empty).
        source: String,
    },
    /// The provenance record has an empty source citation.
    MissingSource,
    /// A numeric payload field is non-finite where finiteness is
    /// structural (values, uncertainty widths, curve knots).
    NonFinite {
        /// Which field refused.
        field: &'static str,
        /// The offending bits (exact, for the receipt).
        bits: u64,
    },
    /// A validity-domain axis carries a NaN endpoint: the domain is
    /// unusable and the claim would be dead on arrival.
    UnusableValidity {
        /// The axis whose bounds are unusable.
        axis: String,
    },
    /// An uncertainty model parameter is structurally invalid (negative
    /// half-width, confidence outside (0,1), or empty sample count).
    InvalidUncertainty {
        /// What is wrong.
        reason: &'static str,
    },
    /// A curve payload has fewer than two knots, unordered abscissae, or
    /// duplicated abscissae.
    MalformedCurve {
        /// What is wrong.
        reason: &'static str,
    },
    /// A sampled two-coordinate law has invalid coordinates or source cells.
    MalformedSurface {
        /// Repair required before admitting the source payload.
        reason: &'static str,
    },
    /// A referenced observation id is not present in the claim set's
    /// observation registry.
    UnknownObservation {
        /// The dangling reference.
        observation: ObservationId,
    },
    /// A constitutive model card has no parameters: an empty block is a
    /// name, not a model.
    EmptyParameterBlock {
        /// The law whose card is empty.
        law: LawId,
    },
    /// A law parameter is non-finite.
    NonFiniteParameter {
        /// The law whose parameter refused.
        law: LawId,
        /// The parameter name.
        parameter: String,
        /// The offending bits (exact, for the receipt).
        bits: u64,
    },
    /// A genesis material card claimed a nonzero revision: lineage
    /// starts at 0 and only supersession advances it.
    RevisionNotZero {
        /// The offered revision.
        offered: u32,
    },
    /// A supersession is structurally impossible (named-state mismatch
    /// or exhausted revision counter).
    SupersedesMismatch {
        /// What is wrong.
        reason: &'static str,
    },
    /// An interface surface has no texture-frame id: a claim against an
    /// unnamed surface state is unreproducible.
    MissingTextureFrame {
        /// The surface's bulk material state.
        material: MaterialStateId,
    },
    /// A required interface-system field (medium, environment, history,
    /// or a present-but-blank third body) is empty.
    MissingSystemField {
        /// Which field.
        field: &'static str,
    },
    /// A query coordinate is non-finite.
    NonFiniteQueryPoint {
        /// The axis.
        axis: String,
        /// The offending bits.
        bits: u64,
    },
    /// No claim carries the queried property name.
    UnknownProperty {
        /// The name.
        property: String,
    },
    /// The point lies outside every claim's validity: THE extrapolation
    /// refusal. Nothing is evaluated.
    NoClaimInDomain {
        /// The property.
        property: String,
        /// How many claims were considered (all out of domain).
        considered: usize,
    },
    /// The selection policy cannot narrow the in-domain candidates to
    /// one claim; fusion must be explicit, so ambiguity refuses.
    AmbiguousSelection {
        /// The property.
        property: String,
        /// The surviving candidates.
        candidates: Vec<ClaimId>,
    },
    /// A pinned-claim query names a claim id that no claim under the
    /// property carries; the pin is stale or points at another card.
    PinnedClaimUnknown {
        /// The property.
        property: String,
        /// The pin that matched nothing.
        pinned: ClaimId,
    },
    /// The pinned claim exists but the query point lies outside its
    /// validity: a pin never bypasses the extrapolation refusal.
    PinnedClaimOutOfDomain {
        /// The property.
        property: String,
        /// The pinned claim.
        pinned: ClaimId,
    },
    /// A curve claim's abscissa axis is missing from the query point.
    MissingQueryAxis {
        /// The required axis.
        axis: String,
    },
    /// The requested abscissa lies outside the curve's knot span
    /// (extrapolation beyond data refuses even inside validity).
    OutsideKnotSpan {
        /// The abscissa axis.
        axis: String,
        /// The requested coordinate.
        requested: f64,
        /// First knot.
        lo: f64,
        /// Last knot.
        hi: f64,
    },
    /// No declared sample or interpolation triangle covers this state.
    OutsideSurfaceSupport {
        /// Ordered source coordinates.
        axes: [String; 2],
        /// Requested coordinates, in the same order.
        requested: [f64; 2],
    },
    /// The claim's payload/policy combination cannot answer this query.
    UnsupportedEvaluation {
        /// What is wrong.
        reason: &'static str,
    },
    /// A receipt names a selection-policy tag no policy owns.
    UnknownPolicyTag {
        /// The foreign tag.
        tag: String,
    },
    /// A receipt names a portable schema this build cannot replay.
    ReceiptSchemaVersionDrift {
        /// The receipt's schema version.
        receipt: u32,
        /// This build's schema version.
        current: u32,
    },
    /// A produced or replayed usage receipt violates the closed portable profile.
    PropertyUsageReceiptNotPortable {
        /// Exact structural/resource refusal.
        error: PropertyUsageReceiptError,
    },
    /// A receipt was minted by a different evaluator version; it cannot
    /// be adjudicated by this one.
    EvaluatorVersionDrift {
        /// The receipt's evaluator version.
        receipt: u32,
        /// This evaluator's version.
        current: u32,
    },
    /// A replayed receipt field failed to reproduce: the receipt is
    /// incomplete, tampered, or stale against this claim set.
    ReceiptMismatch {
        /// The first divergent field.
        field: &'static str,
    },
}

impl fmt::Display for MatDbError {
    #[allow(clippy::too_many_lines)] // one arm per refusal: the exhaustive catalog is the point
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MatDbError::InvalidAuthoredOverride { reason } => {
                write!(f, "invalid authored material override: {reason}")
            }
            MatDbError::InvalidTensorContext { reason } => {
                write!(f, "invalid tensor context: {reason}")
            }
            MatDbError::TensorContextMismatch { property } => write!(
                f,
                "property '{property}' requires a matching tensor frame, convention, source identity and component"
            ),
            MatDbError::DimsMismatch {
                key,
                expected,
                found,
            } => write!(
                f,
                "property '{}': value dims {found:?} disagree with the registered dims \
                 {expected:?}",
                key.name()
            ),
            MatDbError::InvalidHardnessContext { reason } => {
                write!(f, "invalid hardness test: {reason}")
            }
            MatDbError::MissingHardnessContext { property } => write!(
                f,
                "hardness property '{property}' requires an indenter, loading history, protocol and observation context"
            ),
            MatDbError::HardnessContextMismatch { property } => write!(
                f,
                "hardness property '{property}' has no claim matching the requested test context"
            ),
            MatDbError::InvalidQuantityValue { property, error } => {
                write!(f, "property '{property}': {error}")
            }
            MatDbError::QuantityMismatch {
                property,
                expected,
                found,
            } => write!(
                f,
                "property '{property}': quantity {found:?} disagrees with required {expected:?}; convert explicitly before querying"
            ),
            MatDbError::AxisQuantityMismatch {
                property,
                axis,
                expected,
                found,
            } => write!(
                f,
                "property '{property}' axis '{axis}': coordinate quantity {found:?} disagrees with required {expected:?}; convert explicitly before querying"
            ),
            MatDbError::MissingLicense { source } => write!(
                f,
                "provenance for '{source}' has no license: unlicensed data cannot enter the store"
            ),
            MatDbError::MissingSource => {
                f.write_str("provenance has no source citation; a bare value is not a datum")
            }
            MatDbError::NonFinite { field, bits } => {
                write!(f, "field '{field}' is non-finite (bits {bits:#018x})")
            }
            MatDbError::UnusableValidity { axis } => {
                write!(
                    f,
                    "validity axis '{axis}' has NaN bounds: the domain is unusable"
                )
            }
            MatDbError::InvalidUncertainty { reason } => {
                write!(f, "uncertainty model invalid: {reason}")
            }
            MatDbError::MalformedCurve { reason } => write!(f, "curve payload invalid: {reason}"),
            MatDbError::MalformedSurface { reason } => {
                write!(f, "surface payload invalid: {reason}")
            }
            MatDbError::UnknownObservation { observation } => write!(
                f,
                "claim references unknown observation dataset {observation:?}"
            ),
            MatDbError::EmptyParameterBlock { law } => write!(
                f,
                "constitutive card for law '{}' has an empty parameter block",
                law.0
            ),
            MatDbError::NonFiniteParameter {
                law,
                parameter,
                bits,
            } => write!(
                f,
                "law '{}' parameter '{parameter}' is non-finite (bits {bits:#018x})",
                law.0
            ),
            MatDbError::RevisionNotZero { offered } => write!(
                f,
                "a genesis material card must be revision 0, not {offered}; use supersede"
            ),
            MatDbError::SupersedesMismatch { reason } => {
                write!(f, "supersession impossible: {reason}")
            }
            MatDbError::MissingTextureFrame { material } => write!(
                f,
                "surface of {material} has no texture-frame id; interface claims against an \
                 unnamed surface state are unreproducible"
            ),
            MatDbError::MissingSystemField { field } => write!(
                f,
                "interface system field '{field}' is blank; the system identity is incomplete"
            ),
            MatDbError::NonFiniteQueryPoint { axis, bits } => {
                write!(f, "query axis '{axis}' is non-finite (bits {bits:#018x})")
            }
            MatDbError::UnknownProperty { property } => {
                write!(f, "no claim carries property '{property}'")
            }
            MatDbError::NoClaimInDomain {
                property,
                considered,
            } => write!(
                f,
                "extrapolation refused: the query point is outside the validity of every one of \
                 the {considered} claim(s) for '{property}'"
            ),
            MatDbError::AmbiguousSelection {
                property,
                candidates,
            } => write!(
                f,
                "{} in-domain claims for '{property}' survive the policy; fusion must be an \
                 explicit policy, so ambiguity refuses",
                candidates.len()
            ),
            MatDbError::PinnedClaimUnknown { property, pinned } => write!(
                f,
                "pinned claim {} matches no claim under '{property}'; the pin is stale or \
                 belongs to another card",
                pinned.0.to_hex()
            ),
            MatDbError::PinnedClaimOutOfDomain { property, pinned } => write!(
                f,
                "pinned claim {} for '{property}' does not cover the query point; a pin never \
                 bypasses the extrapolation refusal",
                pinned.0.to_hex()
            ),
            MatDbError::MissingQueryAxis { axis } => {
                write!(f, "the query point lacks required abscissa axis '{axis}'")
            }
            MatDbError::OutsideKnotSpan {
                axis,
                requested,
                lo,
                hi,
            } => write!(
                f,
                "abscissa '{axis}' = {requested} is outside the knot span [{lo}, {hi}]; \
                 extrapolation beyond data refuses"
            ),
            MatDbError::OutsideSurfaceSupport { axes, requested } => write!(
                f,
                "state ({}, {}) = ({}, {}) is outside the declared sampled surface support",
                axes[0], axes[1], requested[0], requested[1]
            ),
            MatDbError::UnsupportedEvaluation { reason } => {
                write!(f, "unsupported evaluation: {reason}")
            }
            MatDbError::UnknownPolicyTag { tag } => {
                write!(f, "no selection policy owns receipt tag '{tag}'")
            }
            MatDbError::ReceiptSchemaVersionDrift { receipt, current } => write!(
                f,
                "property-usage receipt schema {receipt} cannot be replayed by schema {current}"
            ),
            MatDbError::PropertyUsageReceiptNotPortable { error } => {
                write!(f, "property-usage receipt is not portable: {error}")
            }
            MatDbError::EvaluatorVersionDrift { receipt, current } => write!(
                f,
                "receipt evaluator version {receipt} cannot be adjudicated by evaluator {current}"
            ),
            MatDbError::ReceiptMismatch { field } => write!(
                f,
                "receipt field '{field}' failed to reproduce under replay: incomplete, tampered, \
                 or stale"
            ),
        }
    }
}

impl std::error::Error for MatDbError {}

/// A property name plus its exact quantity schema. The registry checks both
/// dimensions and semantic kinds at insertion.
///
/// The name is free-form (the initial vocabulary in the bead is
/// expressible without a closed enum). A [`ClaimSet`] refuses to register the
/// same name with different dimensions, kinds, or conventions. [`Self::new`]
/// explicitly declares no kind; it is not a wildcard for typed properties.
#[derive(Debug, Clone, PartialEq)]
pub struct PropertyKey {
    name: String,
    quantity: QuantitySpec,
    hardness_test: Option<Box<HardnessTestContext>>,
    elastic_component: Option<ElasticTensorComponent>,
    strain_component: Option<StrainTensorComponent>,
    stress_component: Option<StressTensorComponent>,
}

impl PropertyKey {
    /// A key with its registered dimensions.
    #[must_use]
    pub fn new(name: impl Into<String>, dims: Dims) -> PropertyKey {
        PropertyKey {
            name: name.into(),
            quantity: QuantitySpec::dimensional(dims),
            hardness_test: None,
            elastic_component: None,
            strain_component: None,
            stress_component: None,
        }
    }

    /// A property with an exact quantity kind and convention, or an explicit
    /// dimension-only descriptor. No conversion or source-kind inference occurs.
    #[must_use]
    pub fn with_quantity(name: impl Into<String>, quantity: QuantitySpec) -> Self {
        Self {
            name: name.into(),
            quantity,
            hardness_test: None,
            elastic_component: None,
            strain_component: None,
            stress_component: None,
        }
    }

    /// Bind the exact test conditions to an explicitly declared hardness scale
    /// or pressure-valued indentation hardness.
    /// The same property name may retain several incompatible measured tests.
    pub fn with_hardness_test(mut self, context: HardnessTestContext) -> Result<Self, MatDbError> {
        if !self.is_hardness() {
            return Err(MatDbError::InvalidHardnessContext {
                reason: "test context requires an explicit hardness quantity kind",
            });
        }
        self.hardness_test = Some(Box::new(context));
        Ok(self)
    }

    /// Exact apparatus/protocol/specimen requirement, if explicitly declared.
    #[must_use]
    pub fn hardness_test(&self) -> Option<&HardnessTestContext> {
        self.hardness_test.as_deref()
    }

    /// Bind a stiffness coefficient to its complete source tensor coordinates.
    /// The tensor descriptor supplies meaning; the scalar must have pressure
    /// dimensions and no competing scalar quantity kind.
    pub fn with_elastic_component(
        mut self,
        component: ElasticTensorComponent,
    ) -> Result<Self, MatDbError> {
        if self.quantity != QuantitySpec::dimensional(fs_qty::Pressure::DIMS)
            || self.stress_component.is_some()
        {
            return Err(MatDbError::InvalidTensorContext {
                reason: "elastic coefficients require dimensional pressure values without stress context",
            });
        }
        self.elastic_component = Some(component);
        Ok(self)
    }

    /// Exact elastic coefficient context; absence is not a wildcard.
    #[must_use]
    pub const fn elastic_component(&self) -> Option<ElasticTensorComponent> {
        self.elastic_component
    }

    /// Bind a dimensionless symmetric strain coordinate. A thermal expansion
    /// coefficient [1/K] or another semantic dimensionless kind cannot enter
    /// this path as strain. Absence of this descriptor is never a wildcard.
    pub fn with_strain_component(
        mut self,
        component: StrainTensorComponent,
    ) -> Result<Self, MatDbError> {
        if self.quantity != QuantitySpec::dimensional(Dims([0; 6])) {
            return Err(MatDbError::InvalidTensorContext {
                reason: "strain components require dimensional dimensionless values",
            });
        }
        self.strain_component = Some(component);
        Ok(self)
    }

    /// Exact strain context; absence is not a wildcard.
    #[must_use]
    pub const fn strain_component(&self) -> Option<StrainTensorComponent> {
        self.strain_component
    }

    /// Bind a symmetric Cauchy stress coordinate. Equal pressure dimensions
    /// do not make a stiffness coefficient interchangeable with stress.
    pub fn with_stress_component(
        mut self,
        component: StressTensorComponent,
    ) -> Result<Self, MatDbError> {
        if self.quantity != QuantitySpec::dimensional(fs_qty::Pressure::DIMS)
            || self.elastic_component.is_some()
        {
            return Err(MatDbError::InvalidTensorContext {
                reason: "stress components require dimensional pressure values without stiffness context",
            });
        }
        self.stress_component = Some(component);
        Ok(self)
    }

    /// Exact stress context; absence is not a wildcard.
    #[must_use]
    pub const fn stress_component(&self) -> Option<StressTensorComponent> {
        self.stress_component
    }

    pub(crate) fn is_hardness(&self) -> bool {
        self.quantity.semantic_type().is_some_and(|semantic| {
            matches!(
                semantic.kind(),
                fs_qty::semantic::QuantityKind::Hardness(_)
                    | fs_qty::semantic::QuantityKind::IndentationHardness
            )
        })
    }

    /// Exact quantity schema. A dimension-only declaration is not a wildcard.
    #[must_use]
    pub const fn quantity(&self) -> QuantitySpec {
        self.quantity
    }

    /// The property name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The registered dimensions.
    #[must_use]
    pub fn dims(&self) -> Dims {
        self.quantity.dims()
    }
}

/// Provenance: WHERE a datum came from and under WHAT license. Both
/// fields are load-bearing; the content hash pins the exact acquired
/// artifact when one exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    /// Source citation (standard, paper, datasheet, lab notebook id).
    pub source: String,
    /// License / usage terms. EMPTY REFUSES: unlicensed data cannot
    /// enter the store, per the crate contract.
    pub license: String,
    /// Content address of the acquired artifact (report PDF, CSV,
    /// instrument export), when retained.
    pub artifact: Option<ContentHash>,
}

impl Provenance {
    pub(crate) fn validate(&self) -> Result<(), MatDbError> {
        if self.source.trim().is_empty() {
            return Err(MatDbError::MissingSource);
        }
        if self.license.trim().is_empty() {
            return Err(MatDbError::MissingLicense {
                source: self.source.clone(),
            });
        }
        Ok(())
    }
}

/// Identifier of a registered [`ObservationDataset`] (its content hash).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ObservationId(pub ContentHash);

/// Content identity of the inserted claim, including any product variation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ClaimId(pub ContentHash);

/// One observed dataset: the specimen/process context, the method, the
/// raw artifact, and its statistical caveats. Observations are the
/// ground truth CLAIMS point at — a claim without observations is
/// citation-only and can never be more than Estimated-class evidence
/// downstream (the query path enforces the color discipline in PR-4;
/// PR-1 stores the linkage).
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationDataset {
    /// Specimen and process record: alloy/temper, cure state, print
    /// orientation — the named condition the data is true OF.
    pub specimen: String,
    /// Method and instrument (standard designation where one exists,
    /// e.g. "ASTM E8 / frame X").
    pub method: String,
    /// Content address of the observation artifact (raw table, curve).
    pub artifact: ContentHash,
    /// Covariance/censoring notes: what was measured jointly, what was
    /// truncated or detection-limited. Free text in PR-1; typed in the
    /// PR-4 receipt path.
    pub caveats: String,
    /// Where the dataset came from and under what license.
    pub provenance: Provenance,
}

impl ObservationDataset {
    /// Canonical content identity over every field.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        let mut payload = Vec::new();
        for part in [
            self.specimen.as_bytes(),
            self.method.as_bytes(),
            &self.artifact.0,
            self.caveats.as_bytes(),
            self.provenance.source.as_bytes(),
            self.provenance.license.as_bytes(),
        ] {
            payload.extend_from_slice(&u64::try_from(part.len()).unwrap_or(u64::MAX).to_le_bytes());
            payload.extend_from_slice(part);
        }
        if let Some(artifact) = &self.provenance.artifact {
            payload.extend_from_slice(&artifact.0);
        }
        hash_domain(OBSERVATION_HASH_DOMAIN, &payload)
    }
}

/// The scalar response payload of a property claim. A response may depend on
/// zero, one, or two named state coordinates. Tensor component keys reuse these
/// same response forms without introducing a second evaluator.
#[derive(Debug, Clone, PartialEq)]
pub enum PropertyValue {
    /// A single SI value with its dimensions.
    Scalar {
        /// SI base-unit value.
        value: f64,
        /// The value's dimensions.
        dims: Dims,
    },
    /// A 1-D curve `property(abscissa)` — e.g. conductivity(T), BH
    /// curves, S-N data — with strictly increasing abscissae.
    Curve {
        /// The abscissa axis name (must match a validity axis name when
        /// the claim constrains it, e.g. "T").
        abscissa: String,
        /// The abscissa's dimensions.
        abscissa_dims: Dims,
        /// `(x, y)` knots, strictly increasing in `x`, all finite.
        knots: Vec<(f64, f64)>,
        /// The ordinate's dimensions.
        dims: Dims,
    },
    /// A scalar law of two simultaneous state coordinates. Only source-declared
    /// triangles provide interpolation support; samples outside cells remain
    /// usable at their exact coordinate pairs.
    Surface2D {
        /// Ordered source axis names, matching their validity coordinates.
        axes: [String; 2],
        /// Dimensions of the two source axes, in the same order.
        axis_dims: [Dims; 2],
        /// Finite `([axis_0, axis_1], ordinate)` source samples.
        samples: Vec<([f64; 2], f64)>,
        /// Explicit interpolation cells, each indexing three source samples.
        triangles: Vec<[u32; 3]>,
        /// The ordinate's dimensions.
        dims: Dims,
    },
}

impl PropertyValue {
    /// The payload's ordinate dimensions (what the dims check compares
    /// against the key's registration).
    #[must_use]
    pub fn dims(&self) -> Dims {
        match self {
            PropertyValue::Scalar { dims, .. }
            | PropertyValue::Curve { dims, .. }
            | PropertyValue::Surface2D { dims, .. } => *dims,
        }
    }

    /// Named source coordinates, preserving the source's declared order.
    pub fn axes(&self) -> impl Iterator<Item = (&str, Dims)> {
        match self {
            Self::Scalar { .. } => [None, None],
            Self::Curve {
                abscissa,
                abscissa_dims,
                ..
            } => [Some((abscissa.as_str(), *abscissa_dims)), None],
            Self::Surface2D {
                axes, axis_dims, ..
            } => [
                Some((axes[0].as_str(), axis_dims[0])),
                Some((axes[1].as_str(), axis_dims[1])),
            ],
        }
        .into_iter()
        .flatten()
    }

    fn validate(&self) -> Result<(), MatDbError> {
        match self {
            PropertyValue::Surface2D {
                axes,
                samples,
                triangles,
                ..
            } => surface::validate(axes, samples, triangles),
            PropertyValue::Scalar { value, .. } => {
                if !value.is_finite() {
                    return Err(MatDbError::NonFinite {
                        field: "scalar value",
                        bits: value.to_bits(),
                    });
                }
                Ok(())
            }
            PropertyValue::Curve { knots, .. } => {
                if knots.len() < 2 {
                    return Err(MatDbError::MalformedCurve {
                        reason: "a curve needs at least two knots",
                    });
                }
                for &(x, y) in knots {
                    if !x.is_finite() {
                        return Err(MatDbError::NonFinite {
                            field: "curve abscissa",
                            bits: x.to_bits(),
                        });
                    }
                    if !y.is_finite() {
                        return Err(MatDbError::NonFinite {
                            field: "curve ordinate",
                            bits: y.to_bits(),
                        });
                    }
                }
                if !knots.windows(2).all(|w| w[0].0 < w[1].0) {
                    return Err(MatDbError::MalformedCurve {
                        reason: "abscissae must be strictly increasing",
                    });
                }
                Ok(())
            }
        }
    }
}

/// The uncertainty model attached to a claim. Uncertainty is not
/// optional decoration: a claim with `Unstated` uncertainty is admitted
/// (honesty over refusal — the datum exists) but is marked, and the
/// PR-4 query path will never let it launder into a certified band.
#[derive(Debug, Clone, PartialEq)]
pub enum UncertaintyModel {
    /// The source states no uncertainty. Admitted and marked.
    Unstated,
    /// Symmetric absolute half-width at a stated confidence.
    HalfWidth {
        /// Half-width in the value's SI units (finite, `>= 0`).
        half_width: f64,
        /// Confidence level, strictly inside `(0, 1)`.
        confidence: f64,
    },
    /// Relative (fractional) half-width at a stated confidence.
    RelativeHalfWidth {
        /// Fractional half-width (finite, `>= 0`).
        fraction: f64,
        /// Confidence level, strictly inside `(0, 1)`.
        confidence: f64,
    },
    /// Symmetric half-width whose source gives no confidence level, as in a
    /// printed "2.12 +- 0.01". It reads as a range. No confidence or standard
    /// deviation follows from it.
    Range {
        /// Half-width (finite, `>= 0`): a fraction of the value when
        /// `relative`, otherwise in the value's SI units.
        half_width: f64,
        /// Whether `half_width` is a fraction of the value.
        relative: bool,
    },
}

impl UncertaintyModel {
    /// Half-width about `value` in its own units, or `None` when the source
    /// states no uncertainty.
    #[must_use]
    pub fn half_width_at(&self, value: f64) -> Option<f64> {
        match *self {
            UncertaintyModel::Unstated => None,
            UncertaintyModel::HalfWidth { half_width, .. }
            | UncertaintyModel::Range {
                half_width,
                relative: false,
            } => Some(half_width),
            UncertaintyModel::RelativeHalfWidth { fraction, .. }
            | UncertaintyModel::Range {
                half_width: fraction,
                relative: true,
            } => Some(fraction * value.abs()),
        }
    }

    /// Confidence level of the half-width, where the source gives one.
    #[must_use]
    pub const fn confidence(&self) -> Option<f64> {
        match *self {
            UncertaintyModel::HalfWidth { confidence, .. }
            | UncertaintyModel::RelativeHalfWidth { confidence, .. } => Some(confidence),
            UncertaintyModel::Unstated | UncertaintyModel::Range { .. } => None,
        }
    }

    fn validate(&self) -> Result<(), MatDbError> {
        match *self {
            UncertaintyModel::Unstated => Ok(()),
            UncertaintyModel::HalfWidth {
                half_width,
                confidence,
            } => {
                if !half_width.is_finite() || half_width < 0.0 {
                    return Err(MatDbError::InvalidUncertainty {
                        reason: "half-width must be finite and non-negative",
                    });
                }
                validate_confidence(confidence)
            }
            UncertaintyModel::RelativeHalfWidth {
                fraction,
                confidence,
            } => {
                if !fraction.is_finite() || fraction < 0.0 {
                    return Err(MatDbError::InvalidUncertainty {
                        reason: "relative half-width must be finite and non-negative",
                    });
                }
                validate_confidence(confidence)
            }
            UncertaintyModel::Range { half_width, .. } => {
                if half_width.is_finite() && half_width >= 0.0 {
                    Ok(())
                } else {
                    Err(MatDbError::InvalidUncertainty {
                        reason: "range half-width must be finite and non-negative",
                    })
                }
            }
        }
    }
}

fn validate_confidence(confidence: f64) -> Result<(), MatDbError> {
    if confidence.is_finite() && confidence > 0.0 && confidence < 1.0 {
        Ok(())
    } else {
        Err(MatDbError::InvalidUncertainty {
            reason: "confidence must be strictly between 0 and 1",
        })
    }
}

/// Observed scatter in the supplied product, in the property's SI units.
/// A sample standard deviation is neither a guarantee nor a confidence level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProductDeviation {
    /// Sample standard deviation.
    pub standard_deviation: f64,
    /// Number of tested specimens.
    pub specimens: u32,
    /// True for observations from several batches, false for one batch.
    pub multiple_batches: bool,
}

/// Optional statements about delivered pieces. Each absent field means
/// unstated, including on every legacy claim. No automatic combination with
/// the source's [`UncertaintyModel`] or conversion of scatter into bounds.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct ProductVariation {
    /// Symmetric absolute tolerance around the published value, in SI.
    pub tolerance: Option<f64>,
    /// Measured scatter, with its sampling scope.
    pub deviation: Option<ProductDeviation>,
    /// Guaranteed lower limit on every delivered piece, in SI.
    pub minimum: Option<f64>,
    /// Guaranteed upper limit on every delivered piece, in SI.
    pub maximum: Option<f64>,
}

impl ProductVariation {
    fn validate(self) -> Result<(), MatDbError> {
        let invalid = |reason| MatDbError::InvalidUncertainty { reason };
        let bad_width = |v: f64| !v.is_finite() || v.is_sign_negative();
        if self.tolerance.is_some_and(bad_width) {
            return Err(invalid("product tolerance must be finite and nonnegative"));
        }
        if let Some(sd) = self.deviation
            && (sd.specimens < 2 || bad_width(sd.standard_deviation))
        {
            return Err(invalid(
                "product deviation needs at least two specimens and finite nonnegative scatter",
            ));
        }
        if [self.minimum, self.maximum]
            .into_iter()
            .flatten()
            .any(|v| !v.is_finite() || v.to_bits() == (-0.0_f64).to_bits())
            || matches!((self.minimum, self.maximum), (Some(lo), Some(hi)) if lo > hi)
        {
            return Err(invalid("invalid product delivery limits"));
        }
        Ok(())
    }
}

/// How a consumer may evaluate the claim BETWEEN its knots or ACROSS its
/// validity box. Extrapolation is never implicit: the PR-4 query path
/// turns an out-of-domain evaluation into a typed refusal or an
/// explicit, receipt-recorded extrapolation decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpolationPolicy {
    /// Piecewise-linear between knots; refuse outside the knot span.
    LinearInside,
    /// The value holds across the whole validity box (a plateau claim).
    ConstantWithinValidity,
    /// No interpolation claim at all: exact tabulated points only.
    TabulatedOnly,
}

/// One immutable property claim: a value, where it is valid, how
/// uncertain it is, and where it came from. Conflicting claims for the
/// same key COEXIST — fusion is an explicit query-time policy (PR-4),
/// never a map overwrite that invents a canonical value.
#[derive(Debug, Clone, PartialEq)]
pub struct PropertyClaim {
    /// The property being claimed.
    pub key: PropertyKey,
    /// The value payload (dims must match the key's registration).
    pub value: PropertyValue,
    /// The region of condition space the claim is good for, over typed
    /// axes (T, p, frequency, field, strain rate, composition, history,
    /// named dimensionless groups). THE single validity type, reused
    /// from fs-evidence.
    pub validity: ValidityDomain,
    /// The claim's uncertainty model.
    pub uncertainty: UncertaintyModel,
    /// How the claim may be evaluated between/around its data.
    pub interpolation: InterpolationPolicy,
    /// Observation datasets backing the claim (may be empty: a
    /// citation-only claim is admitted but can never be Validated-class
    /// downstream — specimen/process match requires observations).
    pub observations: Vec<ObservationId>,
    /// Where the claim came from and under what license.
    pub provenance: Provenance,
}

impl PropertyClaim {
    /// Whether the source says anything about condition `axis`: it bounds the
    /// axis or tabulates its value over it. A query may carry axes a claim never
    /// mentions; the value is then not shown to hold under that condition.
    #[must_use]
    pub fn declares_axis(&self, axis: &str) -> bool {
        self.validity.bounds().contains_key(axis) || self.value.axes().any(|(name, _)| name == axis)
    }

    /// Canonical content identity over every semantic field.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        let mut payload = Vec::new();
        let mut push = |part: &[u8]| {
            payload.extend_from_slice(&u64::try_from(part.len()).unwrap_or(u64::MAX).to_le_bytes());
            payload.extend_from_slice(part);
        };
        push(self.key.name.as_bytes());
        push(&dims_bytes(self.key.dims()));
        match &self.value {
            PropertyValue::Scalar { value, dims } => {
                push(b"scalar");
                push(&value.to_bits().to_le_bytes());
                push(&dims_bytes(*dims));
            }
            PropertyValue::Curve {
                abscissa,
                abscissa_dims,
                knots,
                dims,
            } => {
                push(b"curve");
                push(abscissa.as_bytes());
                push(&dims_bytes(*abscissa_dims));
                for &(x, y) in knots {
                    push(&x.to_bits().to_le_bytes());
                    push(&y.to_bits().to_le_bytes());
                }
                push(&dims_bytes(*dims));
            }
            PropertyValue::Surface2D {
                axes,
                axis_dims,
                samples,
                triangles,
                dims,
            } => {
                push(b"surface-2d");
                for (axis, dims) in axes.iter().zip(axis_dims) {
                    push(axis.as_bytes());
                    push(&dims_bytes(*dims));
                }
                push(&(samples.len() as u64).to_le_bytes());
                for (point, value) in samples {
                    push(&point[0].to_bits().to_le_bytes());
                    push(&point[1].to_bits().to_le_bytes());
                    push(&value.to_bits().to_le_bytes());
                }
                push(&(triangles.len() as u64).to_le_bytes());
                for triangle in triangles {
                    for index in triangle {
                        push(&index.to_le_bytes());
                    }
                }
                push(&dims_bytes(*dims));
            }
        }
        for (axis, &(lo, hi)) in self.validity.bounds() {
            push(axis.as_bytes());
            push(&lo.to_bits().to_le_bytes());
            push(&hi.to_bits().to_le_bytes());
        }
        match self.uncertainty {
            UncertaintyModel::Unstated => push(b"unstated"),
            UncertaintyModel::HalfWidth {
                half_width,
                confidence,
            } => {
                push(b"half-width");
                push(&half_width.to_bits().to_le_bytes());
                push(&confidence.to_bits().to_le_bytes());
            }
            UncertaintyModel::RelativeHalfWidth {
                fraction,
                confidence,
            } => {
                push(b"relative-half-width");
                push(&fraction.to_bits().to_le_bytes());
                push(&confidence.to_bits().to_le_bytes());
            }
            UncertaintyModel::Range {
                half_width,
                relative,
            } => {
                push(if relative {
                    b"relative-range".as_slice()
                } else {
                    b"range".as_slice()
                });
                push(&half_width.to_bits().to_le_bytes());
            }
        }
        push(match self.interpolation {
            InterpolationPolicy::LinearInside => b"linear-inside".as_slice(),
            InterpolationPolicy::ConstantWithinValidity => b"constant-within-validity",
            InterpolationPolicy::TabulatedOnly => b"tabulated-only",
        });
        for observation in &self.observations {
            push(&observation.0.0);
        }
        push(self.provenance.source.as_bytes());
        push(self.provenance.license.as_bytes());
        if let Some(artifact) = &self.provenance.artifact {
            push(&artifact.0);
        }
        if self.validity.has_typed_axes()
            || self.key.hardness_test().is_some()
            || self.key.elastic_component().is_some()
            || self.key.strain_component().is_some()
            || self.key.stress_component().is_some()
        {
            push(&self.key.quantity().canonical_bytes());
            push(&(self.validity.axis_quantities().len() as u64).to_le_bytes());
            for (axis, quantity) in self.validity.axis_quantities() {
                push(axis.as_bytes());
                push(&quantity.canonical_bytes());
            }
            if let Some(component) = self.key.stress_component() {
                push(&component.canonical_bytes());
                hash_domain("org.frankensim.fs-matdb.property-claim.v7", &payload)
            } else if let Some(component) = self.key.strain_component() {
                push(&component.canonical_bytes());
                hash_domain("org.frankensim.fs-matdb.property-claim.v6", &payload)
            } else if let Some(component) = self.key.elastic_component() {
                push(&component.canonical_bytes());
                hash_domain("org.frankensim.fs-matdb.property-claim.v5", &payload)
            } else if let Some(context) = self.key.hardness_test() {
                push(&context.canonical_bytes());
                hash_domain("org.frankensim.fs-matdb.property-claim.v4", &payload)
            } else {
                hash_domain("org.frankensim.fs-matdb.property-claim.v3", &payload)
            }
        } else if self.key.quantity().semantic_type().is_some() {
            push(&self.key.quantity().canonical_bytes());
            hash_domain("org.frankensim.fs-matdb.property-claim.v2", &payload)
        } else {
            // Frozen dimension-only claims retain their exact v1 identity.
            hash_domain(CLAIM_HASH_DOMAIN, &payload)
        }
    }
}

pub(crate) fn dims_bytes(dims: Dims) -> Vec<u8> {
    dims.0.iter().map(|&e| e.cast_unsigned()).collect()
}

/// The PR-1 immutable container: registered observations plus property
/// claims, keyed by content identity. Insertion is the ONLY mutation,
/// and it is fail-closed and append-only:
///
/// - a key registers its dims on first use; a later claim reusing the
///   name with different dims refuses ([`MatDbError::DimsMismatch`]);
/// - claims referencing unregistered observations refuse;
/// - unlicensed or source-less provenance refuses;
/// - conflicting claims for one key ALL coexist under distinct
///   [`ClaimId`]s — nothing is overwritten, ever.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClaimSet {
    observations: BTreeMap<ObservationId, ObservationDataset>,
    claims: BTreeMap<ClaimId, PropertyClaim>,
    // Sparse, keyed by the full identity so two products with the same
    // nominal number and different tolerances can never overwrite one another.
    variation: BTreeMap<ClaimId, ProductVariation>,
    /// By published spelling.
    key_specs: BTreeMap<String, QuantitySpec>,
    /// By [`canonical_property_name`], so no spelling hides a claim.
    by_property: BTreeMap<String, Vec<ClaimId>>,
}

impl ClaimSet {
    /// Estimated retained payload, including this owner, ALL claims and
    /// observations, indexes, string/vector capacities and map entry payloads.
    /// Excludes allocator bookkeeping, tree-node slack and alignment overhead;
    /// this is a reproducible payload charge, not an RSS or allocation bound.
    #[must_use]
    pub fn estimated_retained_payload_bytes(&self) -> usize {
        let mut bytes = core::mem::size_of::<Self>()
            + self.variation.len() * core::mem::size_of::<(ClaimId, ProductVariation)>();
        for (id, observation) in &self.observations {
            bytes += core::mem::size_of_val(id)
                + core::mem::size_of_val(observation)
                + observation.specimen.capacity()
                + observation.method.capacity()
                + observation.caveats.capacity()
                + provenance_payload_bytes(&observation.provenance);
        }
        for (id, claim) in &self.claims {
            bytes += core::mem::size_of_val(id)
                + core::mem::size_of_val(claim)
                + claim.key.name.capacity()
                + validity_payload_bytes(&claim.validity)
                + claim.observations.capacity() * core::mem::size_of::<ObservationId>()
                + provenance_payload_bytes(&claim.provenance);
            if let Some(context) = &claim.key.hardness_test {
                bytes += context.estimated_retained_payload_bytes();
            }
            bytes += match &claim.value {
                PropertyValue::Scalar { .. } => 0,
                PropertyValue::Curve {
                    abscissa, knots, ..
                } => abscissa.capacity() + knots.capacity() * core::mem::size_of::<(f64, f64)>(),
                PropertyValue::Surface2D {
                    axes,
                    samples,
                    triangles,
                    ..
                } => {
                    axes[0].capacity()
                        + axes[1].capacity()
                        + samples.capacity() * core::mem::size_of::<([f64; 2], f64)>()
                        + triangles.capacity() * core::mem::size_of::<[u32; 3]>()
                }
            };
        }
        for (key, quantity) in &self.key_specs {
            bytes +=
                core::mem::size_of_val(key) + core::mem::size_of_val(quantity) + key.capacity();
        }
        for (key, claims) in &self.by_property {
            bytes += core::mem::size_of_val(key)
                + core::mem::size_of_val(claims)
                + key.capacity()
                + claims.capacity() * core::mem::size_of::<ClaimId>();
        }
        bytes
    }

    /// An empty set.
    #[must_use]
    pub fn new() -> ClaimSet {
        ClaimSet::default()
    }

    /// Register an observation dataset. Idempotent by content identity.
    ///
    /// # Errors
    /// Provenance refusals ([`MatDbError::MissingLicense`],
    /// [`MatDbError::MissingSource`]).
    pub fn register_observation(
        &mut self,
        dataset: ObservationDataset,
    ) -> Result<ObservationId, MatDbError> {
        dataset.provenance.validate()?;
        let id = ObservationId(dataset.content_hash());
        self.observations.entry(id).or_insert(dataset);
        Ok(id)
    }

    /// Insert a property claim. Append-only: the same content inserts
    /// idempotently, DIFFERENT content for the same key coexists.
    ///
    /// # Errors
    /// Every gate is typed: dims mismatch against the key registry,
    /// provenance refusals, non-finite payloads, malformed curves,
    /// invalid uncertainty, NaN validity axes, dangling observation
    /// references.
    pub fn insert_claim(&mut self, claim: PropertyClaim) -> Result<ClaimId, MatDbError> {
        self.insert_product_claim(claim, ProductVariation::default())
    }

    /// Insert a nominal claim and its independently stated delivery data.
    ///
    /// # Errors
    /// Refuses invalid variation and all ordinary claim admission errors.
    pub fn insert_product_claim(
        &mut self,
        claim: PropertyClaim,
        variation: ProductVariation,
    ) -> Result<ClaimId, MatDbError> {
        claim.provenance.validate()?;
        claim.value.validate()?;
        claim.uncertainty.validate()?;
        variation.validate()?;
        for (axis, &(lo, hi)) in claim.validity.bounds() {
            if lo.is_nan() || hi.is_nan() {
                return Err(MatDbError::UnusableValidity { axis: axis.clone() });
            }
        }
        if claim.validity.has_typed_axes() && claim.validity.is_empty() {
            return Err(MatDbError::UnusableValidity {
                axis: "typed validity domain".into(),
            });
        }
        for (axis, dims) in claim.value.axes() {
            if let Some(quantity) = claim.validity.axis_quantities().get(axis)
                && quantity.dims() != dims
            {
                return Err(MatDbError::AxisQuantityMismatch {
                    property: claim.key.name().to_owned(),
                    axis: axis.to_owned(),
                    expected: Some(*quantity),
                    found: Some(QuantitySpec::dimensional(dims)),
                });
            }
        }
        if let PropertyValue::Surface2D { axes, samples, .. } = &claim.value {
            for (index, axis) in axes.iter().enumerate() {
                let Some(&(lo, hi)) = claim.validity.bounds().get(axis) else {
                    return Err(MatDbError::MalformedSurface {
                        reason: "both surface axes require explicit validity bounds",
                    });
                };
                if !lo.is_finite()
                    || !hi.is_finite()
                    || samples
                        .iter()
                        .any(|(point, _)| point[index] < lo || point[index] > hi)
                {
                    return Err(MatDbError::MalformedSurface {
                        reason: "finite surface validity bounds must enclose every source sample",
                    });
                }
            }
        }
        let found = claim.value.dims();
        if found != claim.key.dims() {
            return Err(MatDbError::DimsMismatch {
                key: Box::new(claim.key.clone()),
                expected: claim.key.dims(),
                found,
            });
        }
        if let Some(semantic_type) = claim.key.quantity().semantic_type() {
            let validate = |value| {
                fs_qty::semantic::SemanticQty::new(fs_qty::QtyAny::new(value, found), semantic_type)
                    .map(|_| ())
                    .map_err(|error| MatDbError::InvalidQuantityValue {
                        property: claim.key.name().to_owned(),
                        error,
                    })
            };
            match &claim.value {
                PropertyValue::Scalar { value, .. } => validate(*value)?,
                PropertyValue::Curve { knots, .. } => {
                    for &(_, value) in knots {
                        validate(value)?;
                    }
                }
                PropertyValue::Surface2D { samples, .. } => {
                    for (_, value) in samples {
                        validate(*value)?;
                    }
                }
            }
        }
        if let Some(&registered) = self.key_specs.get(claim.key.name())
            && registered.dims() != claim.key.dims()
        {
            return Err(MatDbError::DimsMismatch {
                key: Box::new(claim.key.clone()),
                expected: registered.dims(),
                found,
            });
        }
        if let Some(&expected) = self.key_specs.get(claim.key.name())
            && expected != claim.key.quantity()
        {
            return Err(MatDbError::QuantityMismatch {
                property: claim.key.name().to_owned(),
                expected,
                found: claim.key.quantity(),
            });
        }
        for observation in &claim.observations {
            if !self.observations.contains_key(observation) {
                return Err(MatDbError::UnknownObservation {
                    observation: *observation,
                });
            }
        }
        if let Some(context) = claim.key.hardness_test() {
            let observation = self.observation(context.observation()).filter(|dataset| {
                claim.observations.contains(&context.observation())
                    && !dataset.specimen.trim().is_empty()
                    && !dataset.method.trim().is_empty()
            });
            if observation.is_none() {
                return Err(MatDbError::InvalidHardnessContext {
                    reason: "hardness test must reference a linked observation with specimen and method",
                });
            }
        }
        let id = variation.claim_id(claim.content_hash());
        self.key_specs
            .insert(claim.key.name().to_string(), claim.key.quantity());
        let name = canonical_property_name(claim.key.name()).into_owned();
        if let std::collections::btree_map::Entry::Vacant(slot) = self.claims.entry(id) {
            slot.insert(claim);
            if variation != ProductVariation::default() {
                self.variation.insert(id, variation);
            }
            self.by_property.entry(name).or_default().push(id);
        }
        Ok(id)
    }

    /// A registered observation by id.
    #[must_use]
    pub fn observation(&self, id: ObservationId) -> Option<&ObservationDataset> {
        self.observations.get(&id)
    }

    /// An inserted claim by id.
    #[must_use]
    pub fn claim(&self, id: ClaimId) -> Option<&PropertyClaim> {
        self.claims.get(&id)
    }

    /// Delivery data for the selected claim. A missing statement has no width.
    #[must_use]
    pub fn product_variation(&self, id: ClaimId) -> ProductVariation {
        self.variation.get(&id).copied().unwrap_or_default()
    }

    /// EVERY claim for a property, in insertion order, whichever accepted
    /// spelling `name` or the claim uses ([`canonical_property_name`]).
    /// Conflicting observations stay separate — this is the anti-laundering
    /// surface the PR-4 fusion policies will consume.
    #[must_use]
    pub fn claims_for(&self, name: &str) -> Vec<(ClaimId, &PropertyClaim)> {
        self.by_property
            .get(canonical_property_name(name).as_ref())
            .into_iter()
            .flatten()
            .filter_map(|id| self.claims.get(id).map(|claim| (*id, claim)))
            .collect()
    }

    /// The dims registered for a property name, if any claim used it.
    #[must_use]
    pub fn registered_dims(&self, name: &str) -> Option<Dims> {
        self.registered_quantity(name).map(QuantitySpec::dims)
    }

    /// Exact schema registered for a property; no kind is inferred from its
    /// name. The spelling as published wins; otherwise the first claim that
    /// [`Self::claims_for`] finds states it.
    #[must_use]
    pub fn registered_quantity(&self, name: &str) -> Option<QuantitySpec> {
        self.key_specs.get(name).copied().or_else(|| {
            let id = self
                .by_property
                .get(canonical_property_name(name).as_ref())?
                .first()?;
            Some(self.claims.get(id)?.key.quantity())
        })
    }

    /// Number of stored claims.
    #[must_use]
    pub fn claim_count(&self) -> usize {
        self.claims.len()
    }

    /// All claims in content-id order (the canonical order card hashes
    /// bind).
    pub fn claims_ordered(&self) -> impl Iterator<Item = (ClaimId, &PropertyClaim)> {
        self.claims.iter().map(|(id, claim)| (*id, claim))
    }

    /// All registered observation ids in content-id order.
    pub fn observation_ids(&self) -> impl Iterator<Item = ObservationId> + '_ {
        self.observations.keys().copied()
    }
}

pub(crate) fn provenance_payload_bytes(provenance: &Provenance) -> usize {
    provenance.source.capacity() + provenance.license.capacity()
}

pub(crate) fn validity_payload_bytes(validity: &ValidityDomain) -> usize {
    validity
        .bounds()
        .iter()
        .map(|(key, value)| {
            core::mem::size_of_val(key) + core::mem::size_of_val(value) + key.capacity()
        })
        .sum::<usize>()
        + validity
            .axis_quantities()
            .iter()
            .map(|(key, value)| {
                core::mem::size_of_val(key) + core::mem::size_of_val(value) + key.capacity()
            })
            .sum::<usize>()
}
