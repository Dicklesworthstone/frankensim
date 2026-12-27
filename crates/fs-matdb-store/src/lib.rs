//! FrankenSQLite-backed queryable material-property store
//! (bead frankensim-oecdy, owner directive 2026-08-08): a "little
//! database of material properties of all kinds for all common
//! materials", built over the fs-matdb pack corpus without ever
//! becoming a second source of truth.
//!
//! ARCHITECTURE — index for search, canonical bytes for evaluation:
//! SQL tables answer the discovery questions (which materials carry a
//! property, which properties a material carries, what is valid at a
//! given ambient point), while every actual property EVALUATION
//! decodes the stored pack bytes through the exact family's existing
//! hash-verified decoder and
//! delegates to the in-memory `ClaimSet::query` — the SAME evaluator,
//! receipts, and refusals as direct pack use. Parity with the
//! in-memory layer therefore holds by construction: there is exactly
//! one evaluator, and index tampering cannot poison an answer (it can
//! only misdirect discovery, which `verify_index` detects).
//!
//! STALENESS FAILS CLOSED: `seal_corpus` records a domain-separated
//! BLAKE3 digest folded over every pack's content hash and family in canonical
//! pack-id order. Every discovery/evaluation entry point recomputes
//! the digest from the stored packs and REFUSES
//! (`StoreError::CorpusChanged`) when it disagrees with the seal —
//! a store that drifted from its sealed corpus answers nothing.
//!
//! The pack corpus stays the provenance-bearing source of truth: this
//! crate never compiles TSV sources (that is `xtask matdb-pack`'s
//! fail-closed job) and never fabricates rows; absent data is a named
//! refusal, which is the demand signal of the population strategy in
//! `docs/MATERIAL_PROPERTY_TAXONOMY.md`.
//!
//! Determinism: canonical ingest order, deterministic DDL, and a
//! bitwise-identical rebuild (G5) are asserted in the tests.

use std::collections::BTreeSet;

use fs_blake3::{ContentHash, DomainHasher};
use fs_matdb::{
    ClaimId, ClaimSelection, ClaimSet, ConstitutiveModelCard, InterpolationPolicy, LawId,
    MatDbError, MaterialAnswer, MaterialStateId, NormalizedInterfacePack,
    NormalizedMaterialCardPack, NormalizedModelPack, NormalizedPack, NormalizedSpeciesPack,
    PackError, PropertyClaim, PropertyKey, PropertyValue, QueryPoint, SelectionPolicy,
};
use fs_material::graph::{GraphError, LawRegistry};
use fsqlite::{AsyncConnection, FrankenError, Row, SqliteValue};

/// Material-owned support refusals, shared with exact project binding.
pub use fs_matdb::PropertySupportError as DiscoveryGap;

/// Domain string for the corpus-staleness digest.
const CORPUS_DIGEST_DOMAIN: &str = "org.frankensim.fs-matdb-store.corpus.v2";

/// Store schema version recorded in `PRAGMA user_version`.
pub const STORE_SCHEMA_VERSION: i64 = 2;

/// Canonical pack family. Each family retains its own L1 wire version and decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackKind {
    /// Unbound property claims and their observations/statistics.
    Properties,
    /// Claims bound to a named material state.
    MaterialCard,
    /// Claims bound to two ordered surfaces and their environment/history.
    Interface,
    /// Constitutive model cards, without executable laws.
    Model,
    /// Thermochemical species association.
    Species,
}

impl PackKind {
    /// Stable store discriminator; wire schemas remain owned by `fs-matdb`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Properties => "properties",
            Self::MaterialCard => "material-card",
            Self::Interface => "interface",
            Self::Model => "model",
            Self::Species => "species",
        }
    }

    fn parse(value: &str) -> Result<Self, StoreError> {
        match value {
            "properties" => Ok(Self::Properties),
            "material-card" => Ok(Self::MaterialCard),
            "interface" => Ok(Self::Interface),
            "model" => Ok(Self::Model),
            "species" => Ok(Self::Species),
            _ => Err(StoreError::Malformed {
                context: "packs.kind",
            }),
        }
    }
}

/// An admitted canonical artifact. This enum dispatches to existing codecs;
/// it introduces no property codec, law evaluator, or inferred material binding.
#[derive(Debug, Clone, PartialEq)]
pub enum CatalogPack {
    /// Unbound property pack.
    Properties(NormalizedPack),
    /// Named material-state pack.
    MaterialCard(NormalizedMaterialCardPack),
    /// Ordered interface pack.
    Interface(NormalizedInterfacePack),
    /// Constitutive model pack.
    Model(NormalizedModelPack),
    /// Species association pack.
    Species(NormalizedSpeciesPack),
}

impl CatalogPack {
    /// Decode using the exact family's hash-verified, version-checked L1 codec.
    ///
    /// # Errors
    /// The family's original decoding/admission error, including hash, version,
    /// and noncanonical representation refusals.
    pub fn from_bytes_verified(
        kind: PackKind,
        expected: ContentHash,
        bytes: &[u8],
    ) -> Result<Self, PackError> {
        match kind {
            PackKind::Properties => {
                NormalizedPack::from_bytes_verified(expected, bytes).map(Self::Properties)
            }
            PackKind::MaterialCard => {
                NormalizedMaterialCardPack::from_bytes_verified(expected, bytes)
                    .map(Self::MaterialCard)
            }
            PackKind::Interface => {
                NormalizedInterfacePack::from_bytes_verified(expected, bytes).map(Self::Interface)
            }
            PackKind::Model => {
                NormalizedModelPack::from_bytes_verified(expected, bytes).map(Self::Model)
            }
            PackKind::Species => {
                NormalizedSpeciesPack::from_bytes_verified(expected, bytes).map(Self::Species)
            }
        }
    }

    /// Exact artifact family.
    #[must_use]
    pub const fn kind(&self) -> PackKind {
        match self {
            Self::Properties(_) => PackKind::Properties,
            Self::MaterialCard(_) => PackKind::MaterialCard,
            Self::Interface(_) => PackKind::Interface,
            Self::Model(_) => PackKind::Model,
            Self::Species(_) => PackKind::Species,
        }
    }

    /// Source-assigned pack id. Names never substitute for content identities.
    #[must_use]
    pub fn pack_id(&self) -> &str {
        match self {
            Self::Properties(p) => p.pack_id(),
            Self::MaterialCard(p) => p.pack_id(),
            Self::Interface(p) => p.pack_id(),
            Self::Model(p) => p.pack_id(),
            Self::Species(p) => p.pack_id(),
        }
    }

    /// Unmodified canonical artifact bytes, including the family's wire version.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Properties(p) => p.to_bytes(),
            Self::MaterialCard(p) => p.to_bytes(),
            Self::Interface(p) => p.to_bytes(),
            Self::Model(p) => p.to_bytes(),
            Self::Species(p) => p.to_bytes(),
        }
    }

    /// Domain-separated whole-artifact identity, not its nested card/claim id.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        match self {
            Self::Properties(p) => p.content_hash(),
            Self::MaterialCard(p) => p.content_hash(),
            Self::Interface(p) => p.content_hash(),
            Self::Model(p) => p.content_hash(),
            Self::Species(p) => p.content_hash(),
        }
    }

    /// The unchanged property/statistics payload when this family has one.
    /// Model parameters and species metadata are deliberately not scalar claims.
    #[must_use]
    pub fn claims_pack(&self) -> Option<&NormalizedPack> {
        match self {
            Self::Properties(p) => Some(p),
            Self::MaterialCard(p) => Some(p.claims_pack()),
            Self::Interface(p) => Some(p.claims_pack()),
            Self::Model(_) | Self::Species(_) => None,
        }
    }

    fn models(&self) -> &[ConstitutiveModelCard] {
        match self {
            Self::MaterialCard(pack) => pack.card().models(),
            Self::Interface(pack) => pack.card().models(),
            Self::Model(pack) => pack.models(),
            Self::Properties(_) | Self::Species(_) => &[],
        }
    }

    fn prepare(&self) -> PreparedPack<'_> {
        let (compiler, redistribution) = match self {
            Self::Properties(p) => (p.compiler(), p.redistribution_terms()),
            Self::MaterialCard(p) => (p.compiler(), p.redistribution_terms()),
            Self::Interface(p) => (p.compiler(), p.redistribution_terms()),
            Self::Model(p) => (p.compiler(), p.redistribution_terms()),
            Self::Species(p) => (p.compiler(), p.redistribution_terms()),
        };
        PreparedPack {
            pack_id: self.pack_id(),
            kind: self.kind(),
            hash: self.content_hash(),
            bytes: self.to_bytes(),
            compiler,
            redistribution,
            claims: self.claims_pack().map(NormalizedPack::claims),
        }
    }
}

struct PreparedPack<'a> {
    pack_id: &'a str,
    kind: PackKind,
    hash: ContentHash,
    bytes: Vec<u8>,
    compiler: &'a str,
    redistribution: &'a str,
    claims: Option<&'a ClaimSet>,
}

/// Discovery identity for one canonical artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackRow {
    /// Source-assigned name in the store's unique pack-id namespace.
    pub pack_id: String,
    /// Exact canonical family.
    pub kind: PackKind,
    /// Whole-artifact identity to pin in a scenario or bundle binding.
    pub content_hash: ContentHash,
}

/// A local query is conditional on this state. An envelope is the caller's
/// conservative box of possible states, not a predicted future trajectory.
#[derive(Debug, Clone, PartialEq)]
pub enum DiscoveryDomain {
    /// Only this state is checked; success makes no claim about later states.
    LocalState(QueryPoint),
    /// Both corners must carry the same axes and exact quantity descriptors.
    /// Every lower coordinate must be at most its upper coordinate.
    Envelope {
        /// Inclusive lower coordinates, in canonical declared quantities.
        lower: QueryPoint,
        /// Inclusive upper coordinates with identical coordinate schemas.
        upper: QueryPoint,
    },
}

impl DiscoveryDomain {
    fn points(&self) -> impl Iterator<Item = &QueryPoint> {
        let (lower, upper) = match self {
            Self::LocalState(point) => (point, None),
            Self::Envelope { lower, upper } => (lower, Some(upper)),
        };
        std::iter::once(lower).chain(upper)
    }

    /// Requested axis names a source does not declare. Both envelope corners
    /// carry the same names, so the first point lists them all.
    fn axes_outside(&self, declared: impl Fn(&str) -> bool) -> Vec<String> {
        self.points()
            .take(1)
            .flat_map(|point| point.axes().keys())
            .filter(|axis| !declared(axis))
            .cloned()
            .collect()
    }
}

/// The physical identity being searched. Interface order is significant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscoveryTarget {
    /// Named material conditions only; unbound property packs are excluded.
    Materials,
    /// Unbound property packs, for callers that explicitly need these.
    Properties,
    /// Ordered bulk states. Texture, medium and history remain on each returned
    /// card and must still be matched when binding an interface to a simulation.
    Interfaces {
        /// Material condition on the first surface.
        surface_a: MaterialStateId,
        /// Material condition on the counter-surface.
        surface_b: MaterialStateId,
    },
}

/// A compound data-coverage request. Property keys retain quantity kinds,
/// tensor frames/conventions and hardness protocols without name-only coercion.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveryRequest {
    /// Material, unbound property, or ordered interface identity filter.
    pub target: DiscoveryTarget,
    /// Duplicate-free property bundle; results preserve this order.
    pub properties: Vec<PropertyKey>,
    /// Exact law identities and optional source selections. At least one
    /// property or model is required; no model is inferred from a property.
    pub models: Vec<ModelRequirement>,
    /// State support the caller needs before solving.
    pub domain: DiscoveryDomain,
    /// Existing evaluator policy; discovery never invents source selection.
    pub selection: SelectionPolicy,
}

/// An executable law the simulation needs from this particular material/system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRequirement {
    /// Immutable law identity, without aliases or chemistry-name inference.
    pub law: LawId,
    /// Exact positive implementation version; newer is not an automatic match.
    pub law_version: u32,
    /// Optional exact member-card selection, never an out-of-domain waiver.
    pub pin: Option<ContentHash>,
}

/// Missing model data, unresolved source selection, or executable admission.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelDiscoveryGap {
    /// This candidate has no card of the requested law/version.
    Missing {
        /// Other versions of this same law actually associated with the card.
        available_versions: Vec<u32>,
    },
    /// The pinned model is not an exact member of this candidate.
    PinnedModelAbsent {
        /// Caller-supplied exact model-card identity.
        pin: ContentHash,
    },
    /// A member pin names a different law or version from the requirement.
    PinnedModelMismatch {
        /// Pinned card's declared law.
        law: LawId,
        /// Pinned card's declared version.
        law_version: u32,
    },
    /// More than one member covers the domain; source selection is required.
    Ambiguous {
        /// Competing member-card identities requiring source selection.
        models: Vec<ContentHash>,
    },
    /// No matching member covers the complete requested box and axis semantics.
    UnsupportedDomain {
        /// Each rejected card and its first unsupported requested corner.
        models: Vec<(ContentHash, QueryPoint)>,
    },
    /// The existing executable registry refused the selected card.
    Implementation {
        /// Exact selected material member.
        model: ContentHash,
        /// Original registry/factory/admission refusal, unchanged.
        error: GraphError,
    },
    /// The built node declares narrower or incompatible support than requested.
    ImplementationDomain {
        /// Exact selected material member.
        model: ContentHash,
        /// First unsupported requested corner, including exact axis quantities.
        point: QueryPoint,
    },
}

/// One requested law, retaining either its admitted source card or its gap.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveredModel {
    /// Exact requested identity and caller pin.
    pub requirement: ModelRequirement,
    /// Successful registry admission and declared-domain coverage. The card
    /// retains parameters, provenance and initial-state requirements. Consumers
    /// must instantiate again when binding; this is not a serialized executable.
    pub support: Result<ConstitutiveModelCard, ModelDiscoveryGap>,
    /// Requested axes the supporting card never mentions, in axis order. Empty
    /// for a gap, whose error already names what is missing.
    pub undeclared_axes: Vec<String>,
}

/// Coverage of the requested property/model bundle, independent of evidence strength.
/// `Complete` is relative to the report's local-state or envelope domain. It
/// includes registry admission for requested models, not an initialized solver,
/// connected constitutive graph, or physical qualification. Variants are ordered
/// best first, the order a report lists its candidates in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiscoveryStatus {
    /// Every requested property/model has support, every requested axis is
    /// declared by each of them, and requested models admit.
    Complete,
    /// Every requested property/model has a value, but a source behind at least
    /// one never mentions a requested axis. A grade or test condition a source
    /// does not state is unknown there, so this can be another material.
    UnprovenConditions,
    /// Some requirements have support and others have named gaps.
    Partial,
    /// No requested requirement has support over the requested domain.
    Unavailable,
}

/// Exact evaluated evidence at a local state or at both envelope corners.
/// Envelope coverage additionally checks continuous support and every competing
/// claim's intersection with the box; corners alone do not establish coverage.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoverySupport {
    /// Evaluated evidence at the local point or envelope's lower corner.
    pub lower: MaterialAnswer,
    /// `None` identifies a conditional local-state result.
    pub upper: Option<MaterialAnswer>,
    /// Requested axes the selected claim never mentions, in axis order. The
    /// value is the source's own; nothing says it holds under these conditions.
    pub undeclared_axes: Vec<String>,
}

/// One requested property, in caller order. All gaps are retained, even when
/// several requirements are absent from the entire corpus.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveredProperty {
    /// Complete property semantics supplied by the caller.
    pub property: PropertyKey,
    /// Evaluated support or the precise missing support/selection requirement.
    pub support: Result<DiscoverySupport, DiscoveryGap>,
}

/// One candidate, with a whole-artifact identity for subsequent exact binding.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveryCandidate {
    /// Immutable artifact to load for subsequent physical binding.
    pub pack: PackRow,
    /// Aggregate data coverage, not physical model qualification.
    pub status: DiscoveryStatus,
    /// One result for every requested property, including all missing ones.
    pub properties: Vec<DiscoveredProperty>,
    /// One result for every requested executable law, including missing ones.
    pub models: Vec<DiscoveredModel>,
}

/// Deterministic discovery results, never a substitute for solve-time queries.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveryReport {
    /// Exact request, retaining conditional-local versus envelope semantics.
    pub request: DiscoveryRequest,
    /// Names absent from every claims-bearing pack, distinct from known names
    /// that have no candidate for this target, quantity or state envelope.
    pub unknown_properties: Vec<PropertyKey>,
    /// For each unknown property, in the same order, the published names it
    /// may be short for: same dimensions, and every word of the requested name.
    /// `latent-heat` does not say whether fusion or vaporization is meant, so
    /// the caller chooses; discovery never picks one.
    pub possible_names: Vec<BTreeSet<String>>,
    /// Requested law/version identities absent from all model-bearing packs.
    /// A standalone model pack makes an identity known, but never associates it
    /// with a material. Pins are checked only against exact candidate members.
    pub unknown_models: Vec<ModelRequirement>,
    /// Best status first, then fewest undeclared axes, then canonical pack-id
    /// order; partial and unavailable candidates are included.
    pub candidates: Vec<DiscoveryCandidate>,
}

/// Typed store errors with stable `FS-MATDB-STORE-*` codes.
#[derive(Debug)]
pub enum StoreError {
    /// Empty/duplicate requirements or mismatched/reversed envelope corners.
    InvalidDiscoveryRequest {
        /// Concrete correction required in the caller's request.
        reason: &'static str,
    },
    /// A failed transaction could not complete its rollback.
    Rollback {
        /// The original operation or commit failure.
        operation: Box<StoreError>,
        /// The subsequent rollback failure.
        error: FrankenError,
    },
    /// Opening must never silently downgrade a newer store schema.
    UnsupportedSchema {
        /// Version found in the store header.
        version: i64,
    },
    /// A content-pinned dependency is absent.
    UnknownContent {
        /// Requested whole-artifact identity.
        content_hash: ContentHash,
    },
    /// The caller requested a different family from the stored artifact.
    WrongPackKind {
        /// Stored pack name.
        pack_id: String,
        /// Family requested by the caller.
        expected: PackKind,
        /// Family recorded by the store.
        actual: PackKind,
    },
    /// The family is data about models/species, not a property ClaimSet.
    NoPropertyClaims {
        /// Stored pack name.
        pack_id: String,
        /// Family without a property claim payload.
        kind: PackKind,
    },
    /// Underlying FrankenSQLite failure.
    Sql {
        /// What was being done.
        context: &'static str,
        /// Driver error.
        error: FrankenError,
    },
    /// The sealed corpus digest disagrees with the stored packs.
    CorpusChanged {
        /// Digest recorded by `seal_corpus`.
        sealed: String,
        /// Digest recomputed from the stored packs.
        live: String,
    },
    /// The store has packs but was never sealed (or vice versa).
    NotSealed,
    /// A stored pack failed hash-verified decoding.
    PackCorrupt {
        /// Which pack.
        pack_id: String,
    },
    /// No pack with this id.
    UnknownPack {
        /// Requested id.
        pack_id: String,
    },
    /// A duplicate pack id was ingested.
    DuplicatePack {
        /// Offending id.
        pack_id: String,
    },
    /// An index row disagrees with the decoded pack (tampering or a
    /// store bug) — found by [`MaterialStore::verify_index`].
    IndexMismatch {
        /// Which pack.
        pack_id: String,
        /// What disagreed.
        what: &'static str,
    },
    /// Pack-level admission failure (empty license/redistribution).
    Inadmissible {
        /// Which pack.
        pack_id: String,
        /// Why.
        what: &'static str,
    },
    /// The delegated fs-matdb evaluation refused (extrapolation,
    /// unknown property, ambiguity...) — passed through UNCHANGED.
    MatDb(MatDbError),
    /// No claim in the whole corpus carries this property name — a
    /// typo is not an empty result set.
    UnknownProperty {
        /// Requested property.
        property: String,
    },
    /// A discovery value range is reversed or has a nonfinite endpoint.
    InvalidValueRange {
        /// Requested inclusive lower value in SI units.
        lo: f64,
        /// Requested inclusive upper value in SI units.
        hi: f64,
    },
    /// A stored value could not be decoded as the expected SQL type.
    Malformed {
        /// Where.
        context: &'static str,
    },
}

impl core::fmt::Display for StoreError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            StoreError::InvalidDiscoveryRequest { reason } => {
                write!(f, "FS-MATDB-STORE-DISCOVERY-REQUEST: {reason}")
            }
            StoreError::Rollback { operation, error } => write!(
                f,
                "FS-MATDB-STORE-ROLLBACK: {operation}; rollback failed: {error:?}"
            ),
            StoreError::UnsupportedSchema { version } => {
                write!(f, "FS-MATDB-STORE-SCHEMA: unsupported version {version}")
            }
            StoreError::UnknownContent { content_hash } => {
                write!(f, "FS-MATDB-STORE-UNKNOWN-CONTENT: {content_hash}")
            }
            StoreError::WrongPackKind {
                pack_id,
                expected,
                actual,
            } => write!(
                f,
                "FS-MATDB-STORE-PACK-KIND: {pack_id}: expected {} but found {}",
                expected.as_str(),
                actual.as_str()
            ),
            StoreError::NoPropertyClaims { pack_id, kind } => write!(
                f,
                "FS-MATDB-STORE-NO-PROPERTY-CLAIMS: {pack_id} ({})",
                kind.as_str()
            ),
            StoreError::Sql { context, error } => {
                write!(f, "FS-MATDB-STORE-SQL: {context}: {error:?}")
            }
            StoreError::CorpusChanged { sealed, live } => write!(
                f,
                "FS-MATDB-STORE-CORPUS-CHANGED: sealed {sealed} but stored packs hash to {live}; \
                 re-seal deliberately or restore the corpus"
            ),
            StoreError::NotSealed => write!(
                f,
                "FS-MATDB-STORE-NOT-SEALED: seal_corpus must run before queries"
            ),
            StoreError::PackCorrupt { pack_id } => {
                write!(f, "FS-MATDB-STORE-PACK-CORRUPT: {pack_id}")
            }
            StoreError::UnknownPack { pack_id } => {
                write!(f, "FS-MATDB-STORE-UNKNOWN-PACK: {pack_id}")
            }
            StoreError::DuplicatePack { pack_id } => {
                write!(f, "FS-MATDB-STORE-DUPLICATE-PACK: {pack_id}")
            }
            StoreError::IndexMismatch { pack_id, what } => {
                write!(f, "FS-MATDB-STORE-INDEX-MISMATCH: {pack_id}: {what}")
            }
            StoreError::Inadmissible { pack_id, what } => {
                write!(f, "FS-MATDB-STORE-INADMISSIBLE: {pack_id}: {what}")
            }
            StoreError::MatDb(error) => write!(f, "{error}"),
            StoreError::UnknownProperty { property } => {
                write!(f, "FS-MATDB-STORE-UNKNOWN-PROPERTY: {property}")
            }
            StoreError::InvalidValueRange { lo, hi } => write!(
                f,
                "FS-MATDB-STORE-VALUE-RANGE: expected finite lo <= hi, got [{lo}, {hi}]"
            ),
            StoreError::Malformed { context } => {
                write!(f, "FS-MATDB-STORE-MALFORMED: {context}")
            }
        }
    }
}

impl std::error::Error for StoreError {}

impl From<MatDbError> for StoreError {
    fn from(error: MatDbError) -> Self {
        StoreError::MatDb(error)
    }
}

fn sql_err(context: &'static str) -> impl FnOnce(FrankenError) -> StoreError {
    move |error| StoreError::Sql { context, error }
}

/// One discovery row: a property carried by a material pack.
#[derive(Debug, Clone, PartialEq)]
pub struct PropertyRow {
    /// Owning pack id.
    pub pack_id: String,
    /// Distinguishes bulk/named-material claims from ordered-interface claims.
    pub pack_kind: PackKind,
    /// Property name.
    pub property: String,
    /// Scalar value (SI) for scalar claims; `None` for curves and surfaces.
    pub scalar_value: Option<f64>,
    /// `"scalar"`, `"curve"`, or `"surface2d"`.
    pub kind: String,
    /// Whether the claim carries at least one observation.
    pub observation_backed: bool,
}

/// One validity axis of a claim.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidityRow {
    /// Axis name (SI post-normalization).
    pub axis: String,
    /// Lower bound.
    pub lo: f64,
    /// Upper bound.
    pub hi: f64,
}

/// Search the admitted scalar/curve/surface model, using the authoritative
/// pinned evaluator for values and typed support checks. A curve segment is
/// continuous only when its source explicitly admits linear interpolation.
fn claim_attains_range(
    claims: &ClaimSet,
    id: ClaimId,
    claim: &PropertyClaim,
    lo: f64,
    hi: f64,
) -> bool {
    if claim.validity.is_empty() {
        return false;
    }
    let mut point = QueryPoint::new();
    for (axis, &(lower, upper)) in claim.validity.bounds() {
        let value = 0.0_f64.max(lower).min(upper);
        let next = if let Some(quantity) = claim.validity.axis_quantities().get(axis) {
            point.with_quantity(axis, *quantity, value)
        } else {
            point.with(axis, value)
        };
        let Ok(next) = next else {
            return false;
        };
        point = next;
    }
    let evaluate = |point: &QueryPoint| {
        claims
            .query_pinned_typed(&claim.key, point, id)
            .ok()
            .map(|answer| answer.evidence.value.value)
            .filter(|value| value.is_finite())
    };
    match &claim.value {
        PropertyValue::Scalar { .. } => {
            evaluate(&point).is_some_and(|value| lo <= value && value <= hi)
        }
        PropertyValue::Curve {
            abscissa, knots, ..
        } => {
            let at = |x| {
                point
                    .clone()
                    .with(abscissa, x)
                    .ok()
                    .and_then(|p| evaluate(&p))
            };
            let (lower, upper) = claim
                .validity
                .bounds()
                .get(abscissa)
                .copied()
                .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
            match claim.interpolation {
                InterpolationPolicy::TabulatedOnly => knots
                    .iter()
                    .find(|&&(x, y)| lower <= x && x <= upper && lo <= y && y <= hi)
                    .is_some_and(|&(x, _)| at(x).is_some_and(|y| lo <= y && y <= hi)),
                InterpolationPolicy::LinearInside => {
                    let x0 = knots[0].0.max(lower);
                    let x1 = knots[knots.len() - 1].0.min(upper);
                    if x0 > x1 {
                        return false;
                    }
                    let (Some(y0), Some(y1)) = (at(x0), at(x1)) else {
                        return false;
                    };
                    // A continuous piecewise-linear curve attains every value
                    // between its extrema. Evaluate only the two clipped ends;
                    // interior extrema are admitted knots, keeping the scan O(n).
                    let (minimum, maximum) = knots
                        .iter()
                        .filter(|&&(x, _)| x0 <= x && x <= x1)
                        .fold((y0.min(y1), y0.max(y1)), |(min, max), &(_, y)| {
                            (min.min(y), max.max(y))
                        });
                    minimum <= hi && lo <= maximum
                }
                InterpolationPolicy::ConstantWithinValidity => false,
            }
        }
        PropertyValue::Surface2D {
            axes,
            samples,
            triangles,
            ..
        } => {
            // Admission puts every sample inside both source validity bounds.
            // Each declared triangle attains the interval between its vertex
            // extrema. Separate patches do not fill gaps in attained values.
            let values: Vec<_> = samples
                .iter()
                .map(|(coordinates, _)| {
                    point
                        .clone()
                        .with(&axes[0], coordinates[0])
                        .and_then(|p| p.with(&axes[1], coordinates[1]))
                        .ok()
                        .and_then(|p| evaluate(&p))
                })
                .collect();
            if values
                .iter()
                .flatten()
                .any(|&value| lo <= value && value <= hi)
            {
                return true;
            }
            if claim.interpolation != InterpolationPolicy::LinearInside {
                return false;
            }
            triangles.iter().any(|triangle| {
                let [Some(a), Some(b), Some(c)] = triangle.map(|index| values[index as usize])
                else {
                    return false;
                };
                a.min(b).min(c) <= hi && lo <= a.max(b).max(c)
            })
        }
    }
}

/// Whether a longer published name contains each word of the requested one.
fn says_every_word(published: &str, requested: &str) -> bool {
    let words = |name| str::split(name, ['-', '_']);
    words(requested).all(|word| words(published).any(|said| said == word))
}

fn discover_property(
    claims: &ClaimSet,
    key: &PropertyKey,
    domain: &DiscoveryDomain,
    policy: SelectionPolicy,
) -> Result<DiscoverySupport, DiscoveryGap> {
    let (lower, upper) = match domain {
        DiscoveryDomain::LocalState(point) => claims
            .query_typed(key, point, policy)
            .and_then(|answer| {
                claims.verify_receipt(&answer.receipt)?;
                Ok((answer, None))
            })
            .map_err(|error| DiscoveryGap::Evaluation {
                point: point.clone(),
                error: Box::new(error),
            }),
        DiscoveryDomain::Envelope { lower, upper } => claims
            .query_envelope_typed(key, lower, upper, ClaimSelection::Policy(policy))
            .map(|answer| (answer.lower, Some(answer.upper))),
    }?;
    // Selection refused every point outside a declared range, so the axes the
    // claim never mentions are all it leaves open. One claim covers the whole
    // envelope: the lower corner's receipt names it.
    let selected = claims.claim(lower.receipt.selected);
    let undeclared_axes =
        domain.axes_outside(|axis| selected.is_some_and(|claim| claim.declares_axis(axis)));
    Ok(DiscoverySupport {
        lower,
        upper,
        undeclared_axes,
    })
}

fn discover_model(
    members: &[ConstitutiveModelCard],
    requirement: &ModelRequirement,
    domain: &DiscoveryDomain,
    registry: &LawRegistry,
    pack_id: &str,
) -> Result<ConstitutiveModelCard, ModelDiscoveryGap> {
    let matches_identity = |card: &&ConstitutiveModelCard| {
        card.law == requirement.law && card.law_version == requirement.law_version
    };
    let matching: Vec<_> = if let Some(pin) = requirement.pin {
        let card = members
            .iter()
            .find(|card| card.content_hash() == pin)
            .ok_or(ModelDiscoveryGap::PinnedModelAbsent { pin })?;
        if !matches_identity(&card) {
            return Err(ModelDiscoveryGap::PinnedModelMismatch {
                law: card.law.clone(),
                law_version: card.law_version,
            });
        }
        vec![card]
    } else {
        members.iter().filter(matches_identity).collect()
    };
    if matching.is_empty() {
        let mut available_versions: Vec<_> = members
            .iter()
            .filter(|card| card.law == requirement.law)
            .map(|card| card.law_version)
            .collect();
        available_versions.sort_unstable();
        available_versions.dedup();
        return Err(ModelDiscoveryGap::Missing { available_versions });
    }
    let mut supported = Vec::new();
    let mut unsupported = Vec::new();
    for card in &matching {
        if let Some(point) = domain.points().find(|point| {
            !card
                .validity
                .contains_typed(point.axes(), point.axis_quantities())
        }) {
            unsupported.push((card.content_hash(), point.clone()));
        } else {
            supported.push(*card);
        }
    }
    if supported.is_empty() {
        return Err(ModelDiscoveryGap::UnsupportedDomain {
            models: unsupported,
        });
    }
    // Even an interior-only competing calibration needs explicit source
    // selection. A single full-range card must not silently win over it.
    if requirement.pin.is_none() {
        let competing: Vec<_> = matching
            .iter()
            .filter(|card| match domain {
                DiscoveryDomain::LocalState(point) => card
                    .validity
                    .contains_typed(point.axes(), point.axis_quantities()),
                DiscoveryDomain::Envelope { lower, upper } => {
                    card.validity
                        .axis_quantity_mismatch(lower.axis_quantities())
                        .is_none()
                        && card.validity.bounds().iter().all(|(axis, &(lo, hi))| {
                            lower.axes().get(axis).is_some_and(|lower| {
                                lo <= hi && lo <= upper.axes()[axis] && hi >= *lower
                            })
                        })
                }
            })
            .map(|card| card.content_hash())
            .collect();
        if competing.len() > 1 {
            return Err(ModelDiscoveryGap::Ambiguous { models: competing });
        }
    }
    let card = supported[0];
    let model = card.content_hash();
    let node = registry
        .instantiate(&format!("{pack_id}/{model}"), card)
        .map_err(|error| ModelDiscoveryGap::Implementation { model, error })?;
    if let Some(point) = domain.points().find(|point| {
        !node
            .declaration()
            .calibration
            .contains_typed(point.axes(), point.axis_quantities())
    }) {
        return Err(ModelDiscoveryGap::ImplementationDomain {
            model,
            point: point.clone(),
        });
    }
    Ok(card.clone())
}

/// The queryable store.
pub struct MaterialStore {
    conn: AsyncConnection,
}

const DDL: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS packs(
        pack_id TEXT PRIMARY KEY,
        kind TEXT NOT NULL DEFAULT 'properties',
        content_hash BLOB NOT NULL,
        bytes BLOB NOT NULL,
        compiler TEXT NOT NULL,
        redistribution TEXT NOT NULL
    )",
    "CREATE TABLE IF NOT EXISTS claims(
        pack_id TEXT NOT NULL,
        claim_hash BLOB NOT NULL,
        property TEXT NOT NULL,
        kind TEXT NOT NULL,
        scalar_value REAL,
        observation_backed INTEGER NOT NULL,
        license TEXT NOT NULL,
        source TEXT NOT NULL
    )",
    "CREATE TABLE IF NOT EXISTS validity(
        pack_id TEXT NOT NULL,
        claim_hash BLOB NOT NULL,
        axis TEXT NOT NULL,
        lo REAL NOT NULL,
        hi REAL NOT NULL
    )",
    "CREATE TABLE IF NOT EXISTS corpus_seal(
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        digest BLOB NOT NULL,
        pack_count INTEGER NOT NULL
    )",
    "CREATE INDEX IF NOT EXISTS idx_claims_property ON claims(property)",
    "CREATE INDEX IF NOT EXISTS idx_claims_pack ON claims(pack_id)",
    "CREATE INDEX IF NOT EXISTS idx_validity_claim ON validity(pack_id, claim_hash)",
];

impl MaterialStore {
    /// Open (or create) a store at `path` (`":memory:"` supported) and
    /// apply the schema.
    ///
    /// # Errors
    /// Unsupported schema versions, malformed headers, or transactional SQL
    /// failures during creation/migration.
    pub fn open(path: &str) -> Result<Self, StoreError> {
        let conn = AsyncConnection::open_sync(path).map_err(sql_err("open"))?;
        let rows = conn
            .query_sync("PRAGMA user_version")
            .map_err(sql_err("read schema version"))?;
        let version = match rows.first().and_then(|row| row.get(0)) {
            Some(SqliteValue::Integer(version)) => *version,
            _ => {
                return Err(StoreError::Malformed {
                    context: "schema version",
                });
            }
        };
        if !(0..=STORE_SCHEMA_VERSION).contains(&version) {
            return Err(StoreError::UnsupportedSchema { version });
        }
        let store = MaterialStore { conn };
        store.transaction(|| {
            for ddl in DDL {
                store
                    .conn
                    .execute_sync(ddl)
                    .map_err(sql_err("schema ddl"))?;
            }
            if version == 1 {
                store
                    .conn
                    .execute_sync(
                        "ALTER TABLE packs ADD COLUMN kind TEXT NOT NULL DEFAULT 'properties'",
                    )
                    .map_err(sql_err("migrate pack families"))?;
            }
            store
                .conn
                .execute_sync(&format!("PRAGMA user_version = {STORE_SCHEMA_VERSION}"))
                .map_err(sql_err("schema version"))?;
            Ok(())
        })?;
        Ok(store)
    }

    /// Ingest one verified pack: canonical bytes plus derived index
    /// rows. Refuses duplicates and packs with empty license or
    /// redistribution terms (the license gate survives the store).
    ///
    /// # Errors
    /// [`StoreError`] on duplicates, inadmissible metadata, or driver
    /// failures.
    pub fn ingest_pack(&self, pack: &NormalizedPack) -> Result<(), StoreError> {
        self.ingest_prepared(&[PreparedPack {
            pack_id: pack.pack_id(),
            kind: PackKind::Properties,
            hash: pack.content_hash(),
            bytes: pack.to_bytes(),
            compiler: pack.compiler(),
            redistribution: pack.redistribution_terms(),
            claims: Some(pack.claims()),
        }])
    }

    /// Ingest related artifacts atomically, preserving exact canonical bytes.
    /// An empty bundle is a no-op. Pack names remain globally unique; relations
    /// are the caller's exact content pins and the identities inside each pack,
    /// never guessed from similar names. Sealing remains an explicit later step.
    ///
    /// # Errors
    /// Duplicate ids, admission errors, or SQL errors leave the entire bundle
    /// uncommitted, including packs inserted before the failing member.
    pub fn ingest_bundle(&self, packs: &[CatalogPack]) -> Result<(), StoreError> {
        let prepared: Vec<_> = packs.iter().map(CatalogPack::prepare).collect();
        self.ingest_prepared(&prepared)
    }

    fn ingest_prepared(&self, packs: &[PreparedPack<'_>]) -> Result<(), StoreError> {
        if packs.is_empty() {
            return Ok(());
        }
        let mut ids = std::collections::BTreeSet::new();
        for pack in packs {
            if !ids.insert(pack.pack_id) {
                return Err(StoreError::DuplicatePack {
                    pack_id: pack.pack_id.to_owned(),
                });
            }
            if pack.redistribution.trim().is_empty() {
                return Err(StoreError::Inadmissible {
                    pack_id: pack.pack_id.to_owned(),
                    what: "empty redistribution terms",
                });
            }
            if let Some(claims) = pack.claims {
                for (_, claim) in claims.claims_ordered() {
                    if claim.provenance.license.trim().is_empty() {
                        return Err(StoreError::Inadmissible {
                            pack_id: pack.pack_id.to_owned(),
                            what: "claim with empty license",
                        });
                    }
                }
            }
        }
        self.transaction(|| {
            for pack in packs {
                let existing = self
                    .conn
                    .query_with_params_sync(
                        "SELECT 1 FROM packs WHERE pack_id = ?1",
                        &[text_param(pack.pack_id)],
                    )
                    .map_err(sql_err("duplicate probe"))?;
                if !existing.is_empty() {
                    return Err(StoreError::DuplicatePack {
                        pack_id: pack.pack_id.to_owned(),
                    });
                }
                self.ingest_rows(pack)?;
            }
            Ok(())
        })
    }

    fn transaction<T>(
        &self,
        work: impl FnOnce() -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        self.conn
            .execute_sync("BEGIN IMMEDIATE")
            .map_err(sql_err("begin transaction"))?;
        let result = work().and_then(|value| {
            self.conn
                .execute_sync("COMMIT")
                .map_err(sql_err("commit transaction"))?;
            Ok(value)
        });
        match result {
            Ok(value) => Ok(value),
            Err(operation) => match self.conn.execute_sync("ROLLBACK") {
                Ok(_) => Err(operation),
                Err(error) => Err(StoreError::Rollback {
                    operation: Box::new(operation),
                    error,
                }),
            },
        }
    }

    fn ingest_rows(&self, pack: &PreparedPack<'_>) -> Result<(), StoreError> {
        let pack_id = pack.pack_id;
        self.conn
            .execute_with_params_sync(
                "INSERT INTO packs(pack_id, content_hash, bytes, compiler, redistribution, kind) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                &[
                    text_param(pack_id),
                    blob_param(pack.hash.as_bytes()),
                    blob_param(&pack.bytes),
                    text_param(pack.compiler),
                    text_param(pack.redistribution),
                    text_param(pack.kind.as_str()),
                ],
            )
            .map_err(sql_err("insert pack"))?;
        // Derived index rows, in the ClaimSet's canonical order.
        for (claim_id, claim) in pack.claims.into_iter().flat_map(ClaimSet::claims_ordered) {
            let (kind, scalar_value) = match &claim.value {
                fs_matdb::PropertyValue::Scalar { value, .. } => ("scalar", Some(*value)),
                fs_matdb::PropertyValue::Curve { .. } => ("curve", None),
                fs_matdb::PropertyValue::Surface2D { .. } => ("surface2d", None),
            };
            self.conn
                .execute_with_params_sync(
                    "INSERT INTO claims(pack_id, claim_hash, property, kind, scalar_value, \
                     observation_backed, license, source) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    &[
                        text_param(pack_id),
                        blob_param(claim_id.0.as_bytes()),
                        text_param(claim.key.name()),
                        text_param(kind),
                        scalar_value.map_or(SqliteValue::Null, SqliteValue::Float),
                        SqliteValue::Integer(i64::from(!claim.observations.is_empty())),
                        text_param(&claim.provenance.license),
                        text_param(&claim.provenance.source),
                    ],
                )
                .map_err(sql_err("insert claim"))?;
            for (axis, (lo, hi)) in claim.validity.bounds() {
                self.conn
                    .execute_with_params_sync(
                        "INSERT INTO validity(pack_id, claim_hash, axis, lo, hi) \
                         VALUES (?1, ?2, ?3, ?4, ?5)",
                        &[
                            text_param(pack_id),
                            blob_param(claim_id.0.as_bytes()),
                            text_param(axis),
                            SqliteValue::Float(*lo),
                            SqliteValue::Float(*hi),
                        ],
                    )
                    .map_err(sql_err("insert validity"))?;
            }
        }
        Ok(())
    }

    fn live_digest(&self) -> Result<(ContentHash, i64), StoreError> {
        let rows = self
            .conn
            .query_sync("SELECT pack_id, content_hash, kind FROM packs ORDER BY pack_id")
            .map_err(sql_err("digest scan"))?;
        let mut hasher = DomainHasher::new(CORPUS_DIGEST_DOMAIN);
        for row in &rows {
            let id = row_text(row, 0, "packs.pack_id")?;
            let hash = row_blob(row, 1, "packs.content_hash")?;
            hasher.update(&(id.len() as u64).to_le_bytes());
            hasher.update(id.as_bytes());
            hasher.update(&(hash.len() as u64).to_le_bytes());
            hasher.update(&hash);
            let kind = row_text(row, 2, "packs.kind")?;
            PackKind::parse(&kind)?;
            hasher.update(&(kind.len() as u64).to_le_bytes());
            hasher.update(kind.as_bytes());
        }
        Ok((
            hasher.finalize(),
            i64::try_from(rows.len()).expect("pack count fits"),
        ))
    }

    /// Record the corpus digest. Queries refuse until this runs, and
    /// refuse again if the stored packs later drift from the seal.
    ///
    /// # Errors
    /// [`StoreError::Sql`] on driver failures.
    pub fn seal_corpus(&self) -> Result<ContentHash, StoreError> {
        let (digest, count) = self.live_digest()?;
        self.conn
            .execute_with_params_sync(
                "INSERT INTO corpus_seal(singleton, digest, pack_count) VALUES (1, ?1, ?2) \
                 ON CONFLICT(singleton) DO UPDATE SET digest = ?1, pack_count = ?2",
                &[blob_param(digest.as_bytes()), SqliteValue::Integer(count)],
            )
            .map_err(sql_err("seal"))?;
        Ok(digest)
    }

    /// The staleness gate every entry point calls: recompute the live
    /// digest and compare with the seal.
    ///
    /// # Errors
    /// [`StoreError::NotSealed`] / [`StoreError::CorpusChanged`].
    pub fn require_sealed(&self) -> Result<(), StoreError> {
        let rows = self
            .conn
            .query_sync("SELECT digest FROM corpus_seal WHERE singleton = 1")
            .map_err(sql_err("read seal"))?;
        let Some(row) = rows.first() else {
            return Err(StoreError::NotSealed);
        };
        let sealed = row_blob(row, 0, "corpus_seal.digest")?;
        let (live, _) = self.live_digest()?;
        if sealed != live.as_bytes() {
            return Err(StoreError::CorpusChanged {
                sealed: hex(&sealed),
                live: live.to_hex(),
            });
        }
        Ok(())
    }

    /// Discovery: every property row of one material pack.
    ///
    /// # Errors
    /// Staleness refusals plus driver failures.
    pub fn properties_of(&self, pack_id: &str) -> Result<Vec<PropertyRow>, StoreError> {
        self.require_sealed()?;
        let rows = self
            .conn
            .query_with_params_sync(
                "SELECT c.pack_id, c.property, c.scalar_value, c.kind, c.observation_backed, p.kind \
                 FROM claims c JOIN packs p ON p.pack_id = c.pack_id \
                 WHERE c.pack_id = ?1 ORDER BY c.property, c.claim_hash",
                &[text_param(pack_id)],
            )
            .map_err(sql_err("properties_of"))?;
        if rows.is_empty() {
            let known = self
                .conn
                .query_with_params_sync(
                    "SELECT 1 FROM packs WHERE pack_id = ?1",
                    &[text_param(pack_id)],
                )
                .map_err(sql_err("pack probe"))?;
            if known.is_empty() {
                return Err(StoreError::UnknownPack {
                    pack_id: pack_id.to_string(),
                });
            }
        }
        rows.iter().map(property_row).collect()
    }

    /// Discovery: every material carrying `property`, optionally filtered to
    /// claims attaining a value in the inclusive SI range `[lo, hi]` somewhere
    /// in their admitted support. Curves retain their interpolation policy:
    /// exact-only samples do not fill the gaps between their values.
    ///
    /// This is an existential candidate search, not admission over a requested
    /// state envelope. The caller must still select and evaluate exact claims.
    ///
    /// # Errors
    /// Staleness refusals plus driver failures.
    pub fn materials_with(
        &self,
        property: &str,
        value_range: Option<(f64, f64)>,
    ) -> Result<Vec<PropertyRow>, StoreError> {
        self.require_sealed()?;
        if let Some((lo, hi)) = value_range {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(StoreError::InvalidValueRange { lo, hi });
            }
            self.require_known_property(property)?;
            let rows = self
                .conn
                .query_with_params_sync(
                    "SELECT DISTINCT pack_id FROM claims WHERE property = ?1 ORDER BY pack_id",
                    &[text_param(property)],
                )
                .map_err(sql_err("materials_with range candidates"))?;
            let mut matches = Vec::new();
            for row in &rows {
                let pack_id = row_text(row, 0, "claims.pack_id")?;
                let pack = self.load_catalog_pack_unchecked(&pack_id)?;
                let Some(claims_pack) = pack.claims_pack() else {
                    continue;
                };
                let claims = claims_pack.claims();
                for (id, claim) in claims
                    .claims_ordered()
                    .filter(|(_, claim)| claim.key.name() == property)
                {
                    if claim_attains_range(claims, id, claim, lo, hi) {
                        let (scalar_value, kind) = match &claim.value {
                            PropertyValue::Scalar { value, .. } => (Some(*value), "scalar"),
                            PropertyValue::Curve { .. } => (None, "curve"),
                            PropertyValue::Surface2D { .. } => (None, "surface2d"),
                        };
                        matches.push(PropertyRow {
                            pack_id: pack_id.clone(),
                            pack_kind: pack.kind(),
                            property: property.to_owned(),
                            scalar_value,
                            kind: kind.to_owned(),
                            observation_backed: !claim.observations.is_empty(),
                        });
                    }
                }
            }
            return Ok(matches);
        }
        let rows = self
                .conn
                .query_with_params_sync(
                    "SELECT c.pack_id, c.property, c.scalar_value, c.kind, c.observation_backed, p.kind \
                     FROM claims c JOIN packs p ON p.pack_id = c.pack_id \
                     WHERE c.property = ?1 ORDER BY c.pack_id, c.claim_hash",
                    &[text_param(property)],
                )
                .map_err(sql_err("materials_with"))?;
        if rows.is_empty() {
            self.require_known_property(property)?;
        }
        rows.iter().map(property_row).collect()
    }

    fn require_known_property(&self, property: &str) -> Result<(), StoreError> {
        let any = self
            .conn
            .query_with_params_sync(
                "SELECT 1 FROM claims WHERE property = ?1 LIMIT 1",
                &[text_param(property)],
            )
            .map_err(sql_err("property probe"))?;
        if any.is_empty() {
            return Err(StoreError::UnknownProperty {
                property: property.to_string(),
            });
        }
        Ok(())
    }

    /// Discovery: materials whose `property` claim is VALID at the
    /// given axis point (axis present with `lo <= value <= hi`, or no
    /// bound on that axis at all — matching `ValidityDomain`
    /// semantics where a missing axis is unconstrained).
    ///
    /// # Errors
    /// Staleness refusals plus driver failures.
    pub fn valid_at(
        &self,
        property: &str,
        axis: &str,
        value: f64,
    ) -> Result<Vec<PropertyRow>, StoreError> {
        self.require_sealed()?;
        let rows = self
            .conn
            .query_with_params_sync(
                "SELECT c.pack_id, c.property, c.scalar_value, c.kind, c.observation_backed, p.kind \
                 FROM claims c JOIN packs p ON p.pack_id = c.pack_id \
                 WHERE c.property = ?1 AND NOT EXISTS (\
                    SELECT 1 FROM validity v WHERE v.pack_id = c.pack_id \
                    AND v.claim_hash = c.claim_hash AND v.axis = ?2 \
                    AND (v.lo > ?3 OR v.hi < ?3)\
                 ) ORDER BY c.pack_id, c.claim_hash",
                &[
                    text_param(property),
                    text_param(axis),
                    SqliteValue::Float(value),
                ],
            )
            .map_err(sql_err("valid_at"))?;
        if rows.is_empty() {
            self.require_known_property(property)?;
        }
        rows.iter().map(property_row).collect()
    }

    /// Load a pack's canonical bytes and decode them HASH-VERIFIED,
    /// behind the staleness gate like every other surface.
    ///
    /// # Errors
    /// Staleness refusals plus [`StoreError::UnknownPack`] /
    /// [`StoreError::PackCorrupt`].
    pub fn load_pack(&self, pack_id: &str) -> Result<NormalizedPack, StoreError> {
        self.require_sealed()?;
        let pack = self.load_catalog_pack_unchecked(pack_id)?;
        match pack {
            CatalogPack::Properties(pack) => Ok(pack),
            other => Err(StoreError::WrongPackKind {
                pack_id: pack_id.to_owned(),
                expected: PackKind::Properties,
                actual: other.kind(),
            }),
        }
    }

    /// Discover artifact families and whole-pack identities in stable name order.
    /// Model/species packs are included without converting their data to claims.
    ///
    /// # Errors
    /// Staleness, malformed metadata, or SQL failures.
    pub fn packs(&self, kind: Option<PackKind>) -> Result<Vec<PackRow>, StoreError> {
        self.require_sealed()?;
        let rows = if let Some(kind) = kind {
            self.conn.query_with_params_sync(
                "SELECT pack_id, kind, content_hash FROM packs WHERE kind = ?1 ORDER BY pack_id",
                &[text_param(kind.as_str())],
            )
        } else {
            self.conn
                .query_sync("SELECT pack_id, kind, content_hash FROM packs ORDER BY pack_id")
        }
        .map_err(sql_err("discover packs"))?;
        rows.iter()
            .map(|row| {
                Ok(PackRow {
                    pack_id: row_text(row, 0, "packs.pack_id")?,
                    kind: PackKind::parse(&row_text(row, 1, "packs.kind")?)?,
                    content_hash: ContentHash::from_slice(&row_blob(row, 2, "packs.content_hash")?)
                        .ok_or(StoreError::Malformed {
                            context: "packs.content_hash length",
                        })?,
                })
            })
            .collect()
    }

    /// Load an artifact through its existing family-specific canonical decoder.
    ///
    /// # Errors
    /// Staleness, unknown id, or canonical decode refusal.
    pub fn load_catalog_pack(&self, pack_id: &str) -> Result<CatalogPack, StoreError> {
        self.require_sealed()?;
        self.load_catalog_pack_unchecked(pack_id)
    }

    /// Resolve an exact whole-artifact dependency. A scenario pins the family
    /// and content hash, so a similarly named pack cannot satisfy the binding.
    ///
    /// # Errors
    /// Staleness, absent content, wrong family, or canonical decode refusal.
    pub fn load_by_hash(
        &self,
        kind: PackKind,
        content_hash: ContentHash,
    ) -> Result<CatalogPack, StoreError> {
        self.require_sealed()?;
        let rows = self
            .conn
            .query_with_params_sync(
                "SELECT pack_id FROM packs WHERE content_hash = ?1 ORDER BY pack_id",
                &[blob_param(content_hash.as_bytes())],
            )
            .map_err(sql_err("resolve content pin"))?;
        let Some(row) = rows.first() else {
            return Err(StoreError::UnknownContent { content_hash });
        };
        let pack_id = row_text(row, 0, "packs.pack_id")?;
        let pack = self.load_catalog_pack_unchecked(&pack_id)?;
        if pack.kind() != kind {
            return Err(StoreError::WrongPackKind {
                pack_id,
                expected: kind,
                actual: pack.kind(),
            });
        }
        if pack.content_hash() != content_hash {
            return Err(StoreError::PackCorrupt { pack_id });
        }
        Ok(pack)
    }

    /// The gate-free decode used internally after a caller has already
    /// paid `require_sealed` (and by `verify_index`, which must work on
    /// a DRIFTED store precisely because its job is investigating one).
    fn load_catalog_pack_unchecked(&self, pack_id: &str) -> Result<CatalogPack, StoreError> {
        let rows = self
            .conn
            .query_with_params_sync(
                "SELECT content_hash, bytes, kind FROM packs WHERE pack_id = ?1",
                &[text_param(pack_id)],
            )
            .map_err(sql_err("load pack"))?;
        let Some(row) = rows.first() else {
            return Err(StoreError::UnknownPack {
                pack_id: pack_id.to_string(),
            });
        };
        let hash_bytes = row_blob(row, 0, "packs.content_hash")?;
        let bytes = row_blob(row, 1, "packs.bytes")?;
        let expected = ContentHash::from_slice(&hash_bytes).ok_or(StoreError::Malformed {
            context: "packs.content_hash length",
        })?;
        let kind = PackKind::parse(&row_text(row, 2, "packs.kind")?)?;
        let pack = CatalogPack::from_bytes_verified(kind, expected, &bytes).map_err(|_| {
            StoreError::PackCorrupt {
                pack_id: pack_id.to_string(),
            }
        })?;
        if pack.pack_id() != pack_id {
            return Err(StoreError::PackCorrupt {
                pack_id: pack_id.to_owned(),
            });
        }
        Ok(pack)
    }

    /// AUTHORITATIVE evaluation: decode the hash-verified pack and
    /// delegate to the in-memory receipted query — the same evaluator,
    /// receipt, and refusal semantics as direct pack use. Index
    /// tampering cannot reach this path.
    ///
    /// # Errors
    /// Staleness refusals; [`StoreError::MatDb`] passing through every
    /// fs-matdb refusal (extrapolation, unknown property, ambiguity)
    /// unchanged.
    pub fn evaluate(
        &self,
        pack_id: &str,
        property: &str,
        point: &QueryPoint,
        policy: SelectionPolicy,
    ) -> Result<MaterialAnswer, StoreError> {
        self.require_sealed()?;
        let pack = self.load_catalog_pack_unchecked(pack_id)?;
        let claims = pack
            .claims_pack()
            .ok_or_else(|| StoreError::NoPropertyClaims {
                pack_id: pack_id.to_owned(),
                kind: pack.kind(),
            })?
            .claims();
        let answer = claims.query(property, point, policy)?;
        claims.verify_receipt(&answer.receipt)?;
        Ok(answer)
    }

    /// Evaluate an explicit quantity and complete property context through the
    /// canonical pack. This retains typed axes, hardness protocols and tensor
    /// conventions; a dimensionally equal but semantically different key refuses.
    ///
    /// # Errors
    /// The same store integrity refusals as [`Self::evaluate`], followed by the
    /// unchanged [`ClaimSet::query_typed`] and receipt-verification refusals.
    pub fn evaluate_typed(
        &self,
        pack_id: &str,
        property: &PropertyKey,
        point: &QueryPoint,
        policy: SelectionPolicy,
    ) -> Result<MaterialAnswer, StoreError> {
        self.require_sealed()?;
        let pack = self.load_catalog_pack_unchecked(pack_id)?;
        let claims = pack
            .claims_pack()
            .ok_or_else(|| StoreError::NoPropertyClaims {
                pack_id: pack_id.to_owned(),
                kind: pack.kind(),
            })?
            .claims();
        let answer = claims.query_typed(property, point, policy)?;
        claims.verify_receipt(&answer.receipt)?;
        Ok(answer)
    }

    /// Find packs that supply a complete typed property/model bundle at the same
    /// state or throughout a caller-declared conservative envelope. Each pack
    /// is decoded once; no requirements are fused across material conditions.
    ///
    /// All requested gaps are returned, including globally unknown names. The
    /// existing single-property discovery methods retain their unknown-name
    /// error. Evidence weakness in an unrelated property cannot demote a bundle.
    ///
    /// The supplied registry admits each selected model using its real factory.
    /// Declared card and node domains must both cover the request. Initial state,
    /// graph connections and numerical/physical qualification remain binding-time
    /// obligations; returned cards retain their explicit state requirements.
    ///
    /// # Errors
    /// Store integrity/SQL refusals, or [`StoreError::InvalidDiscoveryRequest`].
    /// Per-candidate evaluation refusals are retained in the report instead.
    pub fn discover(
        &self,
        request: &DiscoveryRequest,
        registry: &LawRegistry,
    ) -> Result<DiscoveryReport, StoreError> {
        if request.properties.is_empty() && request.models.is_empty() {
            return Err(StoreError::InvalidDiscoveryRequest {
                reason: "at least one property or model is required",
            });
        }
        for (i, model) in request.models.iter().enumerate() {
            if model.law.0.trim().is_empty() || model.law_version == 0 {
                return Err(StoreError::InvalidDiscoveryRequest {
                    reason: "model requirements need a named law and positive version",
                });
            }
            if request.models[..i].contains(model) {
                return Err(StoreError::InvalidDiscoveryRequest {
                    reason: "duplicate model requirement",
                });
            }
        }
        for (i, property) in request.properties.iter().enumerate() {
            if request.properties[..i].contains(property) {
                return Err(StoreError::InvalidDiscoveryRequest {
                    reason: "duplicate property requirement",
                });
            }
        }
        if let DiscoveryDomain::Envelope { lower, upper } = &request.domain
            && (!lower.axes().keys().eq(upper.axes().keys())
                || lower.axis_quantities() != upper.axis_quantities()
                || lower
                    .axes()
                    .iter()
                    .any(|(axis, lo)| lo > &upper.axes()[axis]))
        {
            return Err(StoreError::InvalidDiscoveryRequest {
                reason: "envelope corners must have identical axes and quantities with lower <= upper",
            });
        }
        let mut known = vec![false; request.properties.len()];
        let mut possible_names = vec![BTreeSet::new(); request.properties.len()];
        let mut known_models = vec![false; request.models.len()];
        let mut candidates = Vec::new();
        // packs() enforces the seal before any canonical bytes are evaluated.
        for row in self.packs(None)? {
            let pack = self.load_catalog_pack_unchecked(&row.pack_id)?;
            for (i, requirement) in request.models.iter().enumerate() {
                known_models[i] |= pack.models().iter().any(|card| {
                    card.law == requirement.law && card.law_version == requirement.law_version
                });
            }
            let Some(claims) = pack.claims_pack().map(NormalizedPack::claims) else {
                continue;
            };
            for (i, key) in request.properties.iter().enumerate() {
                known[i] |= !claims.claims_for(key.name()).is_empty();
                if !known[i] {
                    possible_names[i].extend(
                        claims
                            .claims_ordered()
                            .map(|(_, claim)| &claim.key)
                            .filter(|published| {
                                published.dims() == key.dims()
                                    && says_every_word(published.name(), key.name())
                            })
                            .map(|published| published.name().to_owned()),
                    );
                }
            }
            let matches_target = match (&request.target, &pack) {
                (DiscoveryTarget::Materials, CatalogPack::MaterialCard(_))
                | (DiscoveryTarget::Properties, CatalogPack::Properties(_)) => true,
                (
                    DiscoveryTarget::Interfaces {
                        surface_a,
                        surface_b,
                    },
                    CatalogPack::Interface(p),
                ) => {
                    &p.card().surface_a().material == surface_a
                        && &p.card().surface_b().material == surface_b
                }
                _ => false,
            };
            if !matches_target {
                continue;
            }
            let properties: Vec<_> = request
                .properties
                .iter()
                .map(|key| DiscoveredProperty {
                    property: key.clone(),
                    support: discover_property(claims, key, &request.domain, request.selection),
                })
                .collect();
            let models: Vec<_> = request
                .models
                .iter()
                .map(|requirement| {
                    let support = discover_model(
                        pack.models(),
                        requirement,
                        &request.domain,
                        registry,
                        &row.pack_id,
                    );
                    let undeclared_axes = support.as_ref().map_or_else(
                        |_| Vec::new(),
                        |card| {
                            let bounds = card.validity.bounds();
                            request
                                .domain
                                .axes_outside(|axis| bounds.contains_key(axis))
                        },
                    );
                    DiscoveredModel {
                        requirement: requirement.clone(),
                        support,
                        undeclared_axes,
                    }
                })
                .collect();
            let supported = properties.iter().filter(|p| p.support.is_ok()).count()
                + models.iter().filter(|m| m.support.is_ok()).count();
            let undeclared = properties
                .iter()
                .filter_map(|p| p.support.as_ref().ok())
                .map(|support| support.undeclared_axes.len())
                .chain(models.iter().map(|m| m.undeclared_axes.len()))
                .sum::<usize>();
            let status = if supported == properties.len() + models.len() {
                if undeclared == 0 {
                    DiscoveryStatus::Complete
                } else {
                    DiscoveryStatus::UnprovenConditions
                }
            } else if supported == 0 {
                DiscoveryStatus::Unavailable
            } else {
                DiscoveryStatus::Partial
            };
            candidates.push((
                undeclared,
                DiscoveryCandidate {
                    pack: row,
                    status,
                    properties,
                    models,
                },
            ));
        }
        // Stable, so equals keep the canonical pack-id order of packs().
        candidates.sort_by_key(|(undeclared, candidate)| (candidate.status, *undeclared));
        Ok(DiscoveryReport {
            request: request.clone(),
            possible_names: possible_names
                .into_iter()
                .zip(&known)
                .filter(|(_, found)| !**found)
                .map(|(names, _)| names)
                .collect(),
            unknown_properties: request
                .properties
                .iter()
                .zip(known)
                .filter(|(_, found)| !found)
                .map(|(key, _)| key.clone())
                .collect(),
            unknown_models: request
                .models
                .iter()
                .zip(known_models)
                .filter(|(_, found)| !found)
                .map(|(model, _)| model.clone())
                .collect(),
            candidates: candidates.into_iter().map(|(_, c)| c).collect(),
        })
    }

    /// Cross-check every index row of a pack against its decoded
    /// canonical bytes — the tamper/bug detector for the derived
    /// tables.
    ///
    /// # Errors
    /// [`StoreError::IndexMismatch`] naming the first disagreement.
    pub fn verify_index(&self, pack_id: &str) -> Result<(), StoreError> {
        let pack = self.load_catalog_pack_unchecked(pack_id)?;
        let claims = pack.claims_pack().map(NormalizedPack::claims);
        let index_rows = self
            .conn
            .query_with_params_sync(
                "SELECT property, kind, scalar_value, claim_hash FROM claims \
                 WHERE pack_id = ?1 ORDER BY claim_hash",
                &[text_param(pack_id)],
            )
            .map_err(sql_err("verify_index scan"))?;
        let mut derived: Vec<(String, String, Option<f64>, Vec<u8>)> = claims
            .into_iter()
            .flat_map(ClaimSet::claims_ordered)
            .map(|(claim_id, claim)| {
                let (kind, value) = match &claim.value {
                    fs_matdb::PropertyValue::Scalar { value, .. } => {
                        ("scalar".to_string(), Some(*value))
                    }
                    fs_matdb::PropertyValue::Curve { .. } => ("curve".to_string(), None),
                    fs_matdb::PropertyValue::Surface2D { .. } => ("surface2d".to_string(), None),
                };
                (
                    claim.key.name().to_string(),
                    kind,
                    value,
                    claim_id.0.as_bytes().to_vec(),
                )
            })
            .collect();
        derived.sort_by(|a, b| a.3.cmp(&b.3));
        if index_rows.len() != derived.len() {
            return Err(StoreError::IndexMismatch {
                pack_id: pack_id.to_string(),
                what: "claim count",
            });
        }
        for (row, expect) in index_rows.iter().zip(derived.iter()) {
            if row_text(row, 0, "claims.property")? != expect.0 {
                return Err(StoreError::IndexMismatch {
                    pack_id: pack_id.to_string(),
                    what: "property name",
                });
            }
            if row_text(row, 1, "claims.kind")? != expect.1 {
                return Err(StoreError::IndexMismatch {
                    pack_id: pack_id.to_string(),
                    what: "claim kind",
                });
            }
            let stored_value = match row.get(2) {
                Some(SqliteValue::Float(v)) => Some(*v),
                Some(SqliteValue::Null) | None => None,
                _ => {
                    return Err(StoreError::Malformed {
                        context: "claims.scalar_value type",
                    });
                }
            };
            let matches = match (stored_value, expect.2) {
                (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
                (None, None) => true,
                _ => false,
            };
            if !matches {
                return Err(StoreError::IndexMismatch {
                    pack_id: pack_id.to_string(),
                    what: "scalar value",
                });
            }
            if row_blob(row, 3, "claims.claim_hash")? != expect.3 {
                return Err(StoreError::IndexMismatch {
                    pack_id: pack_id.to_string(),
                    what: "claim hash",
                });
            }
        }
        self.verify_validity_rows(pack_id, claims)
    }

    /// Validity-table arm of [`Self::verify_index`] (review finding:
    /// `valid_at` is DRIVEN by this table, so the tamper detector must
    /// cover it too).
    fn verify_validity_rows(
        &self,
        pack_id: &str,
        claims: Option<&ClaimSet>,
    ) -> Result<(), StoreError> {
        let stored_validity = self
            .conn
            .query_with_params_sync(
                "SELECT lower(hex(claim_hash)), axis, lo, hi FROM validity                  WHERE pack_id = ?1 ORDER BY claim_hash, axis",
                &[text_param(pack_id)],
            )
            .map_err(sql_err("verify_index validity scan"))?;
        let mut derived_validity: Vec<(String, String, f64, f64)> = Vec::new();
        for (claim_id, claim) in claims.into_iter().flat_map(ClaimSet::claims_ordered) {
            for (axis, (lo, hi)) in claim.validity.bounds() {
                derived_validity.push((hex(claim_id.0.as_bytes()), axis.clone(), *lo, *hi));
            }
        }
        derived_validity.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        if stored_validity.len() != derived_validity.len() {
            return Err(StoreError::IndexMismatch {
                pack_id: pack_id.to_string(),
                what: "validity row count",
            });
        }
        for (row, expect) in stored_validity.iter().zip(derived_validity.iter()) {
            let hash_hex = row_text(row, 0, "validity.claim_hash")?;
            let axis = row_text(row, 1, "validity.axis")?;
            let lo = match row.get(2) {
                Some(SqliteValue::Float(v)) => *v,
                _ => {
                    return Err(StoreError::Malformed {
                        context: "validity.lo",
                    });
                }
            };
            let hi = match row.get(3) {
                Some(SqliteValue::Float(v)) => *v,
                _ => {
                    return Err(StoreError::Malformed {
                        context: "validity.hi",
                    });
                }
            };
            if hash_hex != expect.0
                || axis != expect.1
                || lo.to_bits() != expect.2.to_bits()
                || hi.to_bits() != expect.3.to_bits()
            {
                return Err(StoreError::IndexMismatch {
                    pack_id: pack_id.to_string(),
                    what: "validity bounds",
                });
            }
        }
        Ok(())
    }

    /// Canonical dump of the derived tables (for the bitwise-rebuild
    /// determinism proof): every pack, claim, and validity row rendered in a
    /// fixed order and format.
    ///
    /// # Errors
    /// Driver failures.
    pub fn canonical_dump(&self) -> Result<String, StoreError> {
        let mut out = String::new();
        let rows = self.conn.query_sync(
            "SELECT pack_id, kind, lower(hex(content_hash)), compiler, redistribution FROM packs ORDER BY pack_id"
        ).map_err(sql_err("dump packs"))?;
        for row in &rows {
            for i in 0..5 {
                push_field(&mut out, &render_value(row.get(i)));
            }
            out.push('\n');
        }
        let rows = self
            .conn
            .query_sync(
                "SELECT pack_id, property, kind, ifnull(scalar_value, 'NULL'), \
                 observation_backed, lower(hex(claim_hash)) FROM claims \
                 ORDER BY pack_id, claim_hash",
            )
            .map_err(sql_err("dump claims"))?;
        for row in &rows {
            for i in 0..6 {
                push_field(&mut out, &render_value(row.get(i)));
            }
            out.push('\n');
        }
        let rows = self
            .conn
            .query_sync(
                "SELECT pack_id, lower(hex(claim_hash)), axis, lo, hi FROM validity \
                 ORDER BY pack_id, claim_hash, axis",
            )
            .map_err(sql_err("dump validity"))?;
        for row in &rows {
            for i in 0..5 {
                push_field(&mut out, &render_value(row.get(i)));
            }
            out.push('\n');
        }
        Ok(out)
    }
}

/// Length-prefixed field framing so no field content can shift a
/// boundary (review finding: bare separators collide on ids containing
/// the separator).
fn push_field(out: &mut String, field: &str) {
    use core::fmt::Write as _;
    write!(out, "{}:{field}|", field.len()).expect("writing to String cannot fail");
}

fn render_value(value: Option<&SqliteValue>) -> String {
    match value {
        Some(SqliteValue::Text(s)) => s.to_string(),
        Some(SqliteValue::Integer(v)) => v.to_string(),
        Some(SqliteValue::Float(v)) => format!("{:016x}", v.to_bits()),
        Some(SqliteValue::Blob(b)) => hex(b),
        Some(SqliteValue::Null) | None => "NULL".to_string(),
    }
}

fn text_param(s: &str) -> SqliteValue {
    SqliteValue::Text(s.into())
}

fn blob_param(b: &[u8]) -> SqliteValue {
    SqliteValue::Blob(b.to_vec().into())
}

fn hex(bytes: &[u8]) -> String {
    use core::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(out, "{b:02x}").expect("writing to String cannot fail");
    }
    out
}

fn row_text(row: &Row, idx: usize, context: &'static str) -> Result<String, StoreError> {
    match row.get(idx) {
        Some(SqliteValue::Text(s)) => Ok(s.to_string()),
        _ => Err(StoreError::Malformed { context }),
    }
}

fn row_blob(row: &Row, idx: usize, context: &'static str) -> Result<Vec<u8>, StoreError> {
    match row.get(idx) {
        Some(SqliteValue::Blob(b)) => Ok(b.to_vec()),
        _ => Err(StoreError::Malformed { context }),
    }
}

fn property_row(row: &Row) -> Result<PropertyRow, StoreError> {
    let scalar_value = match row.get(2) {
        Some(SqliteValue::Float(v)) => Some(*v),
        Some(SqliteValue::Null) | None => None,
        _ => {
            return Err(StoreError::Malformed {
                context: "claims.scalar_value",
            });
        }
    };
    let observation_backed = match row.get(4) {
        Some(SqliteValue::Integer(v)) => *v != 0,
        _ => {
            return Err(StoreError::Malformed {
                context: "claims.observation_backed",
            });
        }
    };
    Ok(PropertyRow {
        pack_id: row_text(row, 0, "claims.pack_id")?,
        pack_kind: PackKind::parse(&row_text(row, 5, "packs.kind")?)?,
        property: row_text(row, 1, "claims.property")?,
        scalar_value,
        kind: row_text(row, 3, "claims.kind")?,
        observation_backed,
    })
}
