//! Material and constitutive-model cards (bead 5hmy, PR-2 of 5).
//!
//! A [`MaterialCard`] is the immutable, content-addressed identity of a
//! NAMED MATERIAL STATE — chemistry + phase + temper/process + revision
//! — carrying its property claims, its constitutive model cards, and
//! explicit supersedes lineage. Revision is never an edit: a successor
//! card links its predecessor's content hash, and both remain
//! retrievable forever.
//!
//! A [`ConstitutiveModelCard`] names a LAW (id + version), its
//! canonical parameter block, the state schema its internal variables
//! follow, how initial state is obtained, and where its parameters are
//! valid. The card stores DATA about the law — the executable law-node
//! protocol lives in L3 fs-material (bead kagp), never here.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::OnceLock;

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ValidityDomain;
use fs_qty::Dims;

use crate::{
    ClaimId, ClaimSet, InterpolationPolicy, MatDbError, PropertyClaim, PropertyKey, PropertyValue,
    Provenance, UncertaintyModel,
};

/// Hash domain for constitutive-model-card canonical identity.
const MODEL_HASH_DOMAIN: &str = "org.frankensim.fs-matdb.constitutive-model-card.v1";
/// Semantic version of the canonical constitutive parameter-block identity.
pub const CANONICAL_PARAMETER_BLOCK_IDENTITY_VERSION: u32 = 1;
/// BLAKE3 domain for the canonical constitutive parameter-block identity.
pub const CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN: &str =
    "org.frankensim.fs-matdb.canonical-parameter-block.v1";
/// Hash domain for material-card canonical identity.
const MATERIAL_HASH_DOMAIN: &str = "org.frankensim.fs-matdb.material-card.v1";

/// The fs-matdb card schema version (bumped only with a migration note
/// in CONTRACT.md).
pub const MATDB_SCHEMA_VERSION: u32 = 1;

/// A constitutive law's stable identity (e.g. `"j2-plasticity"`,
/// `"neo-hookean"`, `"norton-bailey-creep"`). Free-form name; the
/// (id, version) pair is what parameter blocks bind to.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LawId(pub String);

/// How a law's internal state vector starts. Data only — the L3
/// executable protocol interprets it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitialStatePolicy {
    /// All internal variables start at zero (virgin material).
    ZeroInternalState,
    /// The consumer MUST supply an explicit initial state; the card
    /// refuses to imply one.
    RequiresDeclaredState,
}

/// One named, dimensioned law parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct LawParameter {
    /// SI base-unit value (finite).
    pub value: f64,
    /// The parameter's dimensions.
    pub dims: Dims,
}

/// A constitutive model card: law identity, canonical parameter block,
/// state schema, initial-state policy, validity, and source hashes.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstitutiveModelCard {
    /// The law this parameter block instantiates.
    pub law: LawId,
    /// The law's semantic version (parameter meaning may change across
    /// versions; the pair is the binding identity).
    pub law_version: u32,
    /// Canonical parameter block, keyed by parameter name (BTreeMap =
    /// one canonical order for hashing).
    pub parameters: BTreeMap<String, LawParameter>,
    /// The internal-state schema version the law's variables follow.
    pub state_schema_version: u32,
    /// How initial state is obtained.
    pub initial_state: InitialStatePolicy,
    /// Where the parameter block is valid (THE shared validity type).
    pub validity: ValidityDomain,
    /// Content hashes of the calibration/source artifacts.
    pub sources: Vec<ContentHash>,
    /// Where the card came from and under what license.
    pub provenance: Provenance,
}

/// Exhaustive owner-type classifier for the canonical parameter-block
/// identity. Adding a model-card field must make identity governance fail
/// until that field is classified deliberately.
#[allow(dead_code)]
fn classify_canonical_parameter_block_identity_fields(source: &ConstitutiveModelCard) {
    let ConstitutiveModelCard {
        law,
        law_version,
        parameters,
        state_schema_version,
        initial_state,
        validity,
        sources,
        provenance,
    } = source;
    let _ = (
        law,
        law_version,
        parameters,
        state_schema_version,
        initial_state,
        validity,
        sources,
        provenance,
    );
}

/// Owner-local canonical parameter-block declaration consumed by
/// `xtask check-identities`.
#[allow(dead_code)]
pub const CANONICAL_PARAMETER_BLOCK_IDENTITY_SCHEMA_DECLARATION: &[&str] = &[
    "frankensim-identity-schema-v1",
    "id=fs-matdb:canonical-parameter-block",
    "version_const=CANONICAL_PARAMETER_BLOCK_IDENTITY_VERSION",
    "version=1",
    "domain=org.frankensim.fs-matdb.canonical-parameter-block.v1",
    "domain_const=CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN",
    "encoder=ConstitutiveModelCard::canonical_parameters_hash",
    "encoder_helpers=ConstitutiveModelCard::canonical_parameters_hash_with_schema",
    "schema_constants=CANONICAL_PARAMETER_BLOCK_IDENTITY_VERSION,CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN,crates/fs-qty/src/lib.rs#DIMENSION_COUNT",
    "schema_functions=ConstitutiveModelCard::validate,crates/fs-matdb/src/lib.rs#dims_bytes,crates/fs-matdb/src/lib.rs#Provenance::validate,crates/fs-evidence/src/lib.rs#ValidityDomain::bounds,crates/fs-blake3/src/lib.rs#hash_domain",
    "schema_types=crates/fs-blake3/src/lib.rs#ContentHash,crates/fs-matdb/src/lib.rs#ClaimSet,crates/fs-matdb/src/lib.rs#MatDbError,crates/fs-matdb/src/lib.rs#PropertyClaim",
    "schema_dependencies=none",
    "digest=blake3-256-domain-separated",
    "encoding=typed-binary",
    "sources=ConstitutiveModelCard",
    "source_fields=ConstitutiveModelCard.law:nonsemantic:bound-separately-by-checkpoint,ConstitutiveModelCard.law_version:nonsemantic:bound-separately-by-checkpoint,ConstitutiveModelCard.parameters:semantic,ConstitutiveModelCard.state_schema_version:nonsemantic:bound-separately-by-checkpoint,ConstitutiveModelCard.initial_state:nonsemantic:initialization-policy-not-parameter-bytes,ConstitutiveModelCard.validity:nonsemantic:admission-envelope-not-parameter-identity,ConstitutiveModelCard.sources:nonsemantic:calibration-provenance-not-parameter-identity,ConstitutiveModelCard.provenance:nonsemantic:provenance-envelope-not-parameter-identity",
    "source_bindings=ConstitutiveModelCard.parameters>parameter-count+parameter-order+parameter-name-byte-count+parameter-name-utf8+parameter-value-byte-count+parameter-value-f64-exact-bits-le+parameter-dimensions-byte-count+parameter-dimensions-six-i8-twos-complement",
    "external_semantic_fields=identity-domain,identity-version,canonical-field-order,part-length-u64-le",
    "semantic_fields=identity-domain,identity-version,canonical-field-order,part-length-u64-le,parameter-count,parameter-order,parameter-name-byte-count,parameter-name-utf8,parameter-value-byte-count,parameter-value-f64-exact-bits-le,parameter-dimensions-byte-count,parameter-dimensions-six-i8-twos-complement",
    "excluded_fields=none",
    "consumers=ConstitutiveModelCard::canonical_parameters_hash,crates/fs-ledger/src/state_checkpoint.rs#KnownStateSemantics",
    "mutations=identity-domain:crates/fs-matdb/src/cards.rs#canonical_parameter_identity_schema_moves_version_and_domain,identity-version:crates/fs-matdb/src/cards.rs#canonical_parameter_identity_schema_moves_version_and_domain,canonical-field-order:crates/fs-matdb/src/cards.rs#canonical_parameter_identity_schema_moves_version_and_domain,part-length-u64-le:crates/fs-matdb/src/cards.rs#canonical_parameter_identity_schema_moves_version_and_domain,parameter-count:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,parameter-order:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,parameter-name-byte-count:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,parameter-name-utf8:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,parameter-value-byte-count:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,parameter-value-f64-exact-bits-le:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,parameter-dimensions-byte-count:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,parameter-dimensions-six-i8-twos-complement:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped",
    "nonsemantic_mutations=ConstitutiveModelCard.law:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,ConstitutiveModelCard.law_version:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,ConstitutiveModelCard.state_schema_version:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,ConstitutiveModelCard.initial_state:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,ConstitutiveModelCard.validity:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,ConstitutiveModelCard.sources:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped,ConstitutiveModelCard.provenance:crates/fs-matdb/tests/cards.rs#canonical_parameter_block_hash_is_ordered_and_narrowly_scoped",
    "field_guard=classify_canonical_parameter_block_identity_fields",
    "transport_guard=ConstitutiveModelCard::canonical_parameters_hash",
    "version_guard=crates/fs-matdb/src/cards.rs#canonical_parameter_identity_schema_moves_version_and_domain",
    "coupling_surface=fs-matdb:canonical-parameter-block",
];

impl ConstitutiveModelCard {
    /// Validate the card's structural gates (finite parameters, usable
    /// validity, load-bearing provenance, nonempty parameter block).
    ///
    /// # Errors
    /// Typed [`MatDbError`] refusals; nothing partial.
    pub fn validate(&self) -> Result<(), MatDbError> {
        self.provenance.validate()?;
        if self.parameters.is_empty() {
            return Err(MatDbError::EmptyParameterBlock {
                law: self.law.clone(),
            });
        }
        for (name, parameter) in &self.parameters {
            if !parameter.value.is_finite() {
                return Err(MatDbError::NonFiniteParameter {
                    law: self.law.clone(),
                    parameter: name.clone(),
                    bits: parameter.value.to_bits(),
                });
            }
        }
        for (axis, &(lo, hi)) in self.validity.bounds() {
            if lo.is_nan() || hi.is_nan() {
                return Err(MatDbError::UnusableValidity { axis: axis.clone() });
            }
        }
        Ok(())
    }

    /// Canonical identity of only the ordered, dimensioned parameter block.
    ///
    /// The law id, law version, state schema, validity, sources, and
    /// provenance deliberately do not enter this digest. Consumers must bind
    /// this hash alongside those separate semantic fields rather than treating
    /// a parameter block as a complete model identity.
    ///
    /// # Errors
    /// Refuses to mint authority for a structurally invalid model card.
    pub fn canonical_parameters_hash(&self) -> Result<ContentHash, MatDbError> {
        self.validate()?;
        Ok(self.canonical_parameters_hash_with_schema(
            CANONICAL_PARAMETER_BLOCK_IDENTITY_VERSION,
            CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN,
        ))
    }

    fn canonical_parameters_hash_with_schema(&self, version: u32, domain: &str) -> ContentHash {
        let mut payload = Vec::new();
        payload.extend_from_slice(&version.to_le_bytes());
        payload.extend_from_slice(
            &u64::try_from(self.parameters.len())
                .unwrap_or(u64::MAX)
                .to_le_bytes(),
        );
        let mut push = |part: &[u8]| {
            payload.extend_from_slice(&u64::try_from(part.len()).unwrap_or(u64::MAX).to_le_bytes());
            payload.extend_from_slice(part);
        };
        for (name, parameter) in &self.parameters {
            push(name.as_bytes());
            push(&parameter.value.to_bits().to_le_bytes());
            push(&crate::dims_bytes(parameter.dims));
        }
        hash_domain(domain, &payload)
    }

    /// Canonical content identity over every semantic field.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        let mut payload = Vec::new();
        let mut push = |part: &[u8]| {
            payload.extend_from_slice(&u64::try_from(part.len()).unwrap_or(u64::MAX).to_le_bytes());
            payload.extend_from_slice(part);
        };
        push(self.law.0.as_bytes());
        push(&self.law_version.to_le_bytes());
        for (name, parameter) in &self.parameters {
            push(name.as_bytes());
            push(&parameter.value.to_bits().to_le_bytes());
            push(&crate::dims_bytes(parameter.dims));
        }
        push(&self.state_schema_version.to_le_bytes());
        push(match self.initial_state {
            InitialStatePolicy::ZeroInternalState => b"zero-internal-state".as_slice(),
            InitialStatePolicy::RequiresDeclaredState => b"requires-declared-state",
        });
        for (axis, &(lo, hi)) in self.validity.bounds() {
            push(axis.as_bytes());
            push(&lo.to_bits().to_le_bytes());
            push(&hi.to_bits().to_le_bytes());
        }
        for source in &self.sources {
            push(&source.0);
        }
        push(self.provenance.source.as_bytes());
        push(self.provenance.license.as_bytes());
        if let Some(artifact) = &self.provenance.artifact {
            push(&artifact.0);
        }
        if self.validity.has_typed_axes() {
            push(&(self.validity.axis_quantities().len() as u64).to_le_bytes());
            for (axis, quantity) in self.validity.axis_quantities() {
                push(axis.as_bytes());
                push(&quantity.canonical_bytes());
            }
            hash_domain("org.frankensim.fs-matdb.constitutive-model.v2", &payload)
        } else {
            hash_domain(MODEL_HASH_DOMAIN, &payload)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use fs_evidence::ValidityDomain;

    use super::*;
    use crate::Provenance;

    fn model() -> ConstitutiveModelCard {
        let mut parameters = BTreeMap::new();
        parameters.insert(
            "p".to_string(),
            LawParameter {
                value: 1.0,
                dims: Dims([0; 6]),
            },
        );
        parameters.insert(
            "q".to_string(),
            LawParameter {
                value: 2.0,
                dims: Dims([1, 0, 0, 0, 0, 0]),
            },
        );
        ConstitutiveModelCard {
            law: LawId("identity-test".to_string()),
            law_version: 1,
            parameters,
            state_schema_version: 0,
            initial_state: InitialStatePolicy::ZeroInternalState,
            validity: ValidityDomain::unconstrained(),
            sources: Vec::new(),
            provenance: Provenance {
                source: "identity unit test".to_string(),
                license: "test-only".to_string(),
                artifact: None,
            },
        }
    }

    fn parameter_preimage(
        parameters: &[(&str, &LawParameter)],
        encoded_count: u64,
        length_override: Option<(usize, u64)>,
    ) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&CANONICAL_PARAMETER_BLOCK_IDENTITY_VERSION.to_le_bytes());
        payload.extend_from_slice(&encoded_count.to_le_bytes());
        let mut part_index = 0usize;
        let mut push = |part: &[u8]| {
            let encoded_len = length_override
                .filter(|(index, _)| *index == part_index)
                .map_or_else(|| u64::try_from(part.len()).unwrap(), |(_, len)| len);
            payload.extend_from_slice(&encoded_len.to_le_bytes());
            payload.extend_from_slice(part);
            part_index += 1;
        };
        for (name, parameter) in parameters {
            push(name.as_bytes());
            push(&parameter.value.to_bits().to_le_bytes());
            push(&crate::dims_bytes(parameter.dims));
        }
        payload
    }

    #[test]
    fn canonical_parameter_identity_schema_moves_version_and_domain() {
        let model = model();
        let canonical = model
            .canonical_parameters_hash()
            .expect("valid model mints parameter identity");
        let ordered = model
            .parameters
            .iter()
            .map(|(name, parameter)| (name.as_str(), parameter))
            .collect::<Vec<_>>();
        let encoded_count = u64::try_from(ordered.len()).expect("bounded fixture parameter count");
        assert_eq!(
            canonical,
            hash_domain(
                CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN,
                &parameter_preimage(&ordered, encoded_count, None),
            )
        );
        assert_ne!(
            canonical,
            model.canonical_parameters_hash_with_schema(
                CANONICAL_PARAMETER_BLOCK_IDENTITY_VERSION + 1,
                CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN,
            )
        );
        assert_ne!(
            canonical,
            model.canonical_parameters_hash_with_schema(
                CANONICAL_PARAMETER_BLOCK_IDENTITY_VERSION,
                "org.frankensim.fs-matdb.canonical-parameter-block.foreign",
            )
        );

        let reversed = ordered.iter().rev().copied().collect::<Vec<_>>();
        assert_ne!(
            canonical,
            hash_domain(
                CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN,
                &parameter_preimage(&reversed, encoded_count, None),
            ),
            "canonical parameter order is part of the identity schema"
        );
        assert_ne!(
            canonical,
            hash_domain(
                CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN,
                &parameter_preimage(&ordered, encoded_count + 1, None),
            ),
            "parameter count is part of the identity schema"
        );
        for (part_index, label) in [
            (0, "parameter-name-byte-count"),
            (1, "parameter-value-byte-count"),
            (2, "parameter-dimensions-byte-count"),
        ] {
            assert_ne!(
                canonical,
                hash_domain(
                    CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN,
                    &parameter_preimage(&ordered, encoded_count, Some((part_index, 99))),
                ),
                "{label} is part of the identity schema"
            );
        }

        let mut reordered = Vec::new();
        reordered.extend_from_slice(&CANONICAL_PARAMETER_BLOCK_IDENTITY_VERSION.to_le_bytes());
        reordered.extend_from_slice(
            &u64::try_from(model.parameters.len())
                .expect("bounded fixture parameter count")
                .to_le_bytes(),
        );
        let mut push = |part: &[u8]| {
            reordered.extend_from_slice(
                &u64::try_from(part.len())
                    .expect("bounded fixture field")
                    .to_le_bytes(),
            );
            reordered.extend_from_slice(part);
        };
        for (name, parameter) in &model.parameters {
            push(&parameter.value.to_bits().to_le_bytes());
            push(name.as_bytes());
            push(&crate::dims_bytes(parameter.dims));
        }
        assert_ne!(
            canonical,
            hash_domain(CANONICAL_PARAMETER_BLOCK_IDENTITY_DOMAIN, &reordered),
            "canonical field order is part of the parameter identity schema"
        );
    }
}

/// The identity of a NAMED MATERIAL STATE. "AA6061" is not a material
/// state; "AA6061, wrought FCC matrix, T6, revision 3" is.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct MaterialStateId {
    /// Chemistry / grade designation (e.g. "AA6061", "PA12+CF15").
    pub chemistry: String,
    /// Phase / microstructural family (e.g. "wrought", "as-printed").
    pub phase: String,
    /// Temper / process state (e.g. "T6", "annealed-2h-350C").
    pub process: String,
    /// Revision of THIS named state's data card. Advances only through
    /// [`MaterialCard::supersede`].
    pub revision: u32,
}

impl fmt::Display for MaterialStateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{}/{} rev {}",
            self.chemistry, self.phase, self.process, self.revision
        )
    }
}

/// The immutable card for one material state: claims, models, lineage.
/// Constructed ONLY by [`MaterialCard::assemble`] (revision 0) or
/// [`MaterialCard::supersede`] (revision n+1 linking the predecessor's
/// content hash) — both validate everything; there is no mutable
/// access afterward.
pub struct MaterialCard {
    id: MaterialStateId,
    schema_version: u32,
    supersedes: Option<ContentHash>,
    claims: ClaimSet,
    models: Vec<ConstitutiveModelCard>,
    /// Lazy memo of [`Self::content_hash`]. Safe because every semantic field
    /// is private and immutable after construction.
    cached_hash: OnceLock<ContentHash>,
}

impl fmt::Debug for MaterialCard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaterialCard")
            .field("id", &self.id)
            .field("schema_version", &self.schema_version)
            .field("supersedes", &self.supersedes)
            .field("claims", &self.claims)
            .field("models", &self.models)
            .finish()
    }
}

impl Clone for MaterialCard {
    fn clone(&self) -> Self {
        let cached_hash = OnceLock::new();
        if let Some(&hash) = self.cached_hash.get() {
            let _ = cached_hash.set(hash);
        }
        Self {
            id: self.id.clone(),
            schema_version: self.schema_version,
            supersedes: self.supersedes,
            claims: self.claims.clone(),
            models: self.models.clone(),
            cached_hash,
        }
    }
}

impl PartialEq for MaterialCard {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.schema_version == other.schema_version
            && self.supersedes == other.supersedes
            && self.claims == other.claims
            && self.models == other.models
    }
}

impl MaterialCard {
    /// Estimated full retained card payload, including unselected claims,
    /// observations and models. Uses string/vector capacities and map entry
    /// payloads; excludes allocator-specific overhead and tree-node slack.
    /// Sharing owners may conservatively charge this entire payload per binding.
    /// This is not a resident-memory or exact allocation bound.
    #[must_use]
    pub fn estimated_retained_payload_bytes(&self) -> usize {
        let mut bytes = core::mem::size_of::<Self>()
            + self.id.chemistry.capacity()
            + self.id.phase.capacity()
            + self.id.process.capacity()
            + self.claims.estimated_retained_payload_bytes()
            - core::mem::size_of::<ClaimSet>()
            + self.models.capacity() * core::mem::size_of::<ConstitutiveModelCard>();
        for model in &self.models {
            bytes += model.law.0.capacity()
                + model.sources.capacity() * core::mem::size_of::<ContentHash>()
                + crate::validity_payload_bytes(&model.validity)
                + crate::provenance_payload_bytes(&model.provenance);
            for (key, value) in &model.parameters {
                bytes +=
                    core::mem::size_of_val(key) + core::mem::size_of_val(value) + key.capacity();
            }
        }
        bytes
    }

    /// Derive a research card with explicitly authored, constant SI scalars.
    ///
    /// Each complete context-free key must already exist. All competing claims
    /// for an overridden key are replaced in the NEW card; the predecessor is
    /// untouched. The caller supplies the replacement validity domain and its
    /// own provenance. Replacements carry unstated uncertainty and no observation
    /// links, so existing query policy cannot promote them to measured evidence.
    /// Unchanged claims retain their exact content and linked observations.
    ///
    /// No calibrated model cards are copied: their parameters have not been
    /// revalidated against the authored material. The ordinary successor hash
    /// binds the predecessor, authored values, validity and provenance. This is
    /// not a source-backed correction, new measured material, or evolving state.
    ///
    /// # Errors
    /// Requires 1..=256 distinct context-free keys with their registered quantity
    /// schemas. Hardness and tensor-coordinate overrides require a separate
    /// physical-context treatment. Existing scalar/provenance/validity admission
    /// and revision-overflow refusals propagate before publishing any card.
    pub fn with_authored_scalar_overrides(
        &self,
        overrides: &[(PropertyKey, f64)],
        validity: ValidityDomain,
        mut provenance: Provenance,
    ) -> Result<Self, MatDbError> {
        if overrides.is_empty() || overrides.len() > 256 {
            return Err(MatDbError::InvalidAuthoredOverride {
                reason: "supply between one and 256 scalar replacements",
            });
        }
        if validity.is_empty() {
            return Err(MatDbError::InvalidAuthoredOverride {
                reason: "authored validity must contain usable physical states",
            });
        }
        provenance.validate()?;
        provenance.source = format!("authored scalar override: {}", provenance.source);
        let mut replacements = BTreeMap::new();
        for (key, value) in overrides {
            if key.hardness_test().is_some()
                || key.elastic_component().is_some()
                || key.strain_component().is_some()
                || key.stress_component().is_some()
            {
                return Err(MatDbError::InvalidAuthoredOverride {
                    reason: "hardness and tensor contexts cannot inherit authored scalar values",
                });
            }
            if replacements.insert(key.name(), (key, *value)).is_some() {
                return Err(MatDbError::InvalidAuthoredOverride {
                    reason: "each overridden property must be specified exactly once",
                });
            }
            if !self
                .claims_for(key.name())
                .iter()
                .any(|(_, claim)| claim.key == *key)
            {
                return Err(MatDbError::InvalidAuthoredOverride {
                    reason: "each replacement must match an existing complete property key",
                });
            }
        }
        let mut claims = ClaimSet::new();
        let replacement_claim = |key: &PropertyKey, value, validity| PropertyClaim {
            key: key.clone(),
            value: PropertyValue::Scalar {
                value,
                dims: key.dims(),
            },
            validity,
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: provenance.clone(),
        };
        let mut replacement_values = replacements.values();
        let last_replacement = replacement_values.next_back();
        for (key, value) in replacement_values {
            claims.insert_claim(replacement_claim(key, *value, validity.clone()))?;
        }
        if let Some((key, value)) = last_replacement {
            claims.insert_claim(replacement_claim(key, *value, validity))?;
        }
        for (id, claim) in self.claims.claims_ordered() {
            if replacements
                .get(claim.key.name())
                .is_some_and(|(key, _)| **key == claim.key)
            {
                continue;
            }
            for observation in &claim.observations {
                let dataset = self.claims.observation(*observation).ok_or(
                    MatDbError::UnknownObservation {
                        observation: *observation,
                    },
                )?;
                claims.register_observation(dataset.clone())?;
            }
            claims.insert_product_claim(claim.clone(), self.claims.product_variation(id))?;
        }
        Self::supersede(self, claims, Vec::new())
    }

    /// Assemble a REVISION-0 card from a claim set and model cards.
    ///
    /// # Errors
    /// [`MatDbError::RevisionNotZero`] when the id claims a nonzero
    /// revision (lineage must start at 0 and only `supersede` advances
    /// it), plus every model-card validation refusal.
    pub fn assemble(
        id: MaterialStateId,
        claims: ClaimSet,
        models: Vec<ConstitutiveModelCard>,
    ) -> Result<MaterialCard, MatDbError> {
        if id.revision != 0 {
            return Err(MatDbError::RevisionNotZero {
                offered: id.revision,
            });
        }
        for model in &models {
            model.validate()?;
        }
        Ok(MaterialCard {
            id,
            schema_version: MATDB_SCHEMA_VERSION,
            supersedes: None,
            claims,
            models,
            cached_hash: OnceLock::new(),
        })
    }

    /// Build the successor card: same chemistry/phase/process, revision
    /// exactly one higher, supersedes link bound to the predecessor's
    /// content hash. The predecessor is untouched and stays valid.
    ///
    /// # Errors
    /// [`MatDbError::SupersedesMismatch`] when the named state differs;
    /// model validation refusals as in [`MaterialCard::assemble`].
    pub fn supersede(
        predecessor: &MaterialCard,
        claims: ClaimSet,
        models: Vec<ConstitutiveModelCard>,
    ) -> Result<MaterialCard, MatDbError> {
        for model in &models {
            model.validate()?;
        }
        let id = MaterialStateId {
            revision: predecessor.id.revision.checked_add(1).ok_or(
                MatDbError::SupersedesMismatch {
                    reason: "revision counter exhausted",
                },
            )?,
            ..predecessor.id.clone()
        };
        Ok(MaterialCard {
            id,
            schema_version: MATDB_SCHEMA_VERSION,
            supersedes: Some(predecessor.content_hash()),
            claims,
            models,
            cached_hash: OnceLock::new(),
        })
    }

    /// The named material state this card describes.
    #[must_use]
    pub fn id(&self) -> &MaterialStateId {
        &self.id
    }

    /// The card schema version.
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// The predecessor card's content hash, when this is a successor.
    #[must_use]
    pub fn supersedes(&self) -> Option<ContentHash> {
        self.supersedes
    }

    /// The card's claims (read-only; the by-key index lives on
    /// [`ClaimSet::claims_for`]).
    #[must_use]
    pub fn claims(&self) -> &ClaimSet {
        &self.claims
    }

    /// EVERY claim for a property name, in insertion order (the by-key
    /// index the bead requires, delegated to the claim set).
    #[must_use]
    pub fn claims_for(&self, name: &str) -> Vec<(ClaimId, &PropertyClaim)> {
        self.claims.claims_for(name)
    }

    /// The constitutive model cards.
    #[must_use]
    pub fn models(&self) -> &[ConstitutiveModelCard] {
        &self.models
    }

    /// Model cards instantiating one law id, in card order.
    #[must_use]
    pub fn models_for(&self, law: &LawId) -> Vec<&ConstitutiveModelCard> {
        self.models.iter().filter(|m| &m.law == law).collect()
    }

    /// Canonical content identity: id, schema version, supersedes link,
    /// every claim id (content-ordered), every observation id, every
    /// model-card hash. Claim/observation CONTENT is already
    /// content-addressed, so hashing the id sets binds the full
    /// transitive content.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        *self.cached_hash.get_or_init(|| self.compute_content_hash())
    }

    fn compute_content_hash(&self) -> ContentHash {
        let mut payload = Vec::new();
        let mut push = |part: &[u8]| {
            payload.extend_from_slice(&u64::try_from(part.len()).unwrap_or(u64::MAX).to_le_bytes());
            payload.extend_from_slice(part);
        };
        push(self.id.chemistry.as_bytes());
        push(self.id.phase.as_bytes());
        push(self.id.process.as_bytes());
        push(&self.id.revision.to_le_bytes());
        push(&self.schema_version.to_le_bytes());
        match &self.supersedes {
            Some(hash) => push(&hash.0),
            None => push(b"genesis"),
        }
        for (claim_id, _) in self.claims.claims_ordered() {
            push(&claim_id.0.0);
        }
        for observation_id in self.claims.observation_ids() {
            push(&observation_id.0.0);
        }
        for model in &self.models {
            push(&model.content_hash().0);
        }
        hash_domain(MATERIAL_HASH_DOMAIN, &payload)
    }
}
