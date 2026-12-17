//! Phase 0B-C descriptive support/threat graph and allocation planning.
//!
//! This module consumes the exact candidate identities defined by
//! [`crate::evidence_contract`] and the validated lane charters defined by
//! [`crate::lanes`]. It does not authenticate evidence, execute an e-process,
//! reserve resources in [`crate::lanes::PortfolioLedger`], persist a graph, or
//! mint runtime authority. Every public result here is immutable planning data
//! that a later authenticated checker/ledger adapter must verify again.

#![allow(missing_docs)]

use crate::{
    evidence_contract::{
        AUTHORITY_ALGEBRA_VERSION, AssumptionSetId, AttackEdge, AuthorityState, AuthorityStateId,
        ClaimInstance, ClaimInstanceId, CounterexampleCandidate, CounterexampleId, EvidenceId,
        EvidenceKind, EvidenceRef, SupportEdge,
    },
    lanes::{LaneCharter, ProofLaneId},
};
use fs_blake3::ContentHash;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const EVIDENCE_GRAPH_VERSION: u32 = 3;
/// Version of the exact branch-and-bound / heuristic allocation solver contract.
pub const ALLOCATION_SOLVER_VERSION: u32 = 1;
/// Canonical field tag binding graph nodes and snapshots to the authority
/// algebra they interpret. This tag is part of the v3 identity schema.
pub const EVIDENCE_GRAPH_AUTHORITY_ALGEBRA_TAG: u8 = 250;
pub const FIXED_RATE_SCALE: u32 = 1_000_000;
pub const MAX_GRAPH_NODES: usize = 1_024;
pub const MAX_GRAPH_EDGES: usize = 4_096;
pub const MAX_ALLOCATION_CANDIDATES: usize = 1_024;
pub const MAX_ALLOCATION_SELECTIONS: usize = 256;
pub const MAX_FEASIBILITY_SEARCH_STATES: usize = 100_000;
pub const MAX_GRAPH_TEXT_BYTES: usize = 4_096;

pub const GRAPH_NODE_IDENTITY_DOMAIN: &str = "frankensim.fs-govern.evidence-graph-node.v3";
pub const CONSTRAINT_EDGE_IDENTITY_DOMAIN: &str =
    "frankensim.fs-govern.evidence-constraint-edge.v3";
pub const GRAPH_SNAPSHOT_IDENTITY_DOMAIN: &str = "frankensim.fs-govern.evidence-graph-snapshot.v3";
pub const DEPENDENCE_THEOREM_IDENTITY_DOMAIN: &str =
    "frankensim.fs-govern.doubt-dependence-theorem.v3";
pub const ALLOCATION_WORK_SCOPE_IDENTITY_DOMAIN: &str =
    "frankensim.fs-govern.allocation-work-scope.v3";
pub const ANYTIME_ACCOUNTING_IDENTITY_DOMAIN: &str =
    "frankensim.fs-govern.anytime-accounting-candidate.v3";
pub const ALLOCATION_CANDIDATE_IDENTITY_DOMAIN: &str =
    "frankensim.fs-govern.evidence-allocation-candidate.v3";
pub const ALLOCATION_POLICY_IDENTITY_DOMAIN: &str =
    "frankensim.fs-govern.evidence-allocation-policy.v3";
pub const ALLOCATION_DECISION_IDENTITY_DOMAIN: &str =
    "frankensim.fs-govern.evidence-allocation-decision.v3";

fn push_field(out: &mut Vec<u8>, tag: u8, bytes: &[u8]) {
    out.push(tag);
    out.extend_from_slice(
        &u64::try_from(bytes.len())
            .expect("bounded evidence-graph field length fits u64")
            .to_le_bytes(),
    );
    out.extend_from_slice(bytes);
}

fn push_hash(out: &mut Vec<u8>, tag: u8, hash: &ContentHash) {
    push_field(out, tag, hash.as_bytes());
}

fn require_hash(what: &'static str, hash: ContentHash) -> Result<ContentHash, GraphError> {
    if hash.as_bytes().iter().all(|byte| *byte == 0) {
        Err(GraphError::MissingIdentity { what })
    } else {
        Ok(hash)
    }
}

fn canonical_text(what: &'static str, raw: &str) -> Result<String, GraphError> {
    if raw.len() > MAX_GRAPH_TEXT_BYTES {
        return Err(GraphError::TooLarge {
            what,
            observed: raw.len(),
            cap: MAX_GRAPH_TEXT_BYTES,
        });
    }
    if raw.split_whitespace().next().is_none() {
        return Err(GraphError::EmptyField { what });
    }
    Ok(raw.split_whitespace().collect::<Vec<_>>().join(" "))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    EmptyField {
        what: &'static str,
    },
    TooLarge {
        what: &'static str,
        observed: usize,
        cap: usize,
    },
    MissingIdentity {
        what: &'static str,
    },
    InvalidRate {
        observed: u32,
    },
    InvalidValue {
        what: &'static str,
    },
    DuplicateNode {
        node: GraphNodeId,
    },
    DuplicateSemanticIdentity {
        kind: &'static str,
        identity: ContentHash,
    },
    DuplicateEdge {
        kind: &'static str,
        identity: ContentHash,
    },
    UnknownEndpoint {
        kind: &'static str,
        identity: ContentHash,
    },
    EndpointMismatch {
        what: &'static str,
    },
    SelfSupport {
        claim: ClaimInstanceId,
    },
    SelfConstraint {
        claim: ClaimInstanceId,
    },
    SupportCycle,
    ConflictingConsumerConsequence {
        consumer: ContentHash,
        first: u64,
        second: u64,
    },
    InvalidDependenceTheorem {
        what: &'static str,
    },
    DependenceTheoremProfileMismatch,
    ArithmeticOverflow {
        what: &'static str,
    },
    SnapshotMismatch,
    ClaimLaneMismatch,
    DuplicateCandidate {
        identity: AllocationCandidateId,
    },
    AnytimeAccountingRequired {
        candidate: AllocationCandidateId,
    },
    AnytimeScopeMismatch {
        expected: AllocationWorkScopeId,
    },
    DuplicateScopeInJointLedger {
        scope: AllocationWorkScopeId,
    },
    AnytimeStateReplay {
        state_root: ContentHash,
    },
    FloorUnsatisfied {
        kind: WorkKind,
        required: u64,
        selected: u64,
    },
    DiversityFloorUnsatisfied {
        required: u32,
        selected: u32,
    },
    FeasibilitySearchLimit {
        explored: usize,
        cap: usize,
    },
    OptimalityGapExceeded {
        explored: usize,
        cap: usize,
        primal_value: u128,
        dual_upper_bound: u128,
        gap_ppm: u32,
        max_gap_ppm: u32,
    },
    Cancelled {
        pass: PlanningPass,
    },
}

impl core::fmt::Display for GraphError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyField { what } => write!(f, "evidence-graph field `{what}` is empty"),
            Self::TooLarge {
                what,
                observed,
                cap,
            } => write!(f, "evidence-graph {what} has size {observed}, cap {cap}"),
            Self::MissingIdentity { what } => write!(f, "missing identity for {what}"),
            Self::InvalidRate { observed } => {
                write!(f, "fixed rate {observed} exceeds scale {FIXED_RATE_SCALE}")
            }
            Self::InvalidValue { what } => write!(f, "invalid evidence-graph value: {what}"),
            Self::DuplicateNode { node } => write!(f, "duplicate graph node {node}"),
            Self::DuplicateSemanticIdentity { kind, identity } => {
                write!(f, "duplicate {kind} semantic identity {identity}")
            }
            Self::DuplicateEdge { kind, identity } => {
                write!(f, "duplicate {kind} edge {identity}")
            }
            Self::UnknownEndpoint { kind, identity } => {
                write!(f, "unknown {kind} endpoint {identity}")
            }
            Self::EndpointMismatch { what } => write!(f, "graph endpoint mismatch: {what}"),
            Self::SelfSupport { claim } => write!(f, "claim {claim} cannot support itself"),
            Self::SelfConstraint { claim } => write!(f, "claim {claim} cannot constrain itself"),
            Self::SupportCycle => f.write_str("support graph contains a circular support path"),
            Self::ConflictingConsumerConsequence {
                consumer,
                first,
                second,
            } => write!(
                f,
                "shared consumer {consumer} binds conflicting consequences {first} and {second}"
            ),
            Self::InvalidDependenceTheorem { what } => {
                write!(f, "invalid doubt dependence theorem: {what}")
            }
            Self::DependenceTheoremProfileMismatch => {
                f.write_str("dependence theorem receipt does not match the exact doubt profile")
            }
            Self::ArithmeticOverflow { what } => {
                write!(f, "checked evidence-graph arithmetic overflow in {what}")
            }
            Self::SnapshotMismatch => {
                f.write_str("allocation candidate binds another graph snapshot")
            }
            Self::ClaimLaneMismatch => {
                f.write_str("allocation charter does not mint the claim's exact proof lane")
            }
            Self::DuplicateCandidate { identity } => {
                write!(f, "duplicate allocation candidate {identity}")
            }
            Self::AnytimeAccountingRequired { candidate } => write!(
                f,
                "allocation candidate {candidate} lacks required anytime accounting"
            ),
            Self::AnytimeScopeMismatch { expected } => write!(
                f,
                "anytime accounting does not attest exact work scope {expected}"
            ),
            Self::DuplicateScopeInJointLedger { scope } => write!(
                f,
                "joint anytime spending ledger lists duplicate work scope {scope}"
            ),
            Self::AnytimeStateReplay { state_root } => write!(
                f,
                "anytime optional-stopping state {state_root} replayed across incompatible scopes"
            ),
            Self::FloorUnsatisfied {
                kind,
                required,
                selected,
            } => write!(
                f,
                "{} floor {required} cannot be met; selected {selected}",
                kind.code()
            ),
            Self::DiversityFloorUnsatisfied { required, selected } => write!(
                f,
                "correlation-diversity floor {required} cannot be met; selected {selected}"
            ),
            Self::FeasibilitySearchLimit { explored, cap } => write!(
                f,
                "allocation feasibility search explored {explored} states, cap {cap}"
            ),
            Self::OptimalityGapExceeded {
                explored,
                cap,
                primal_value,
                dual_upper_bound,
                gap_ppm,
                max_gap_ppm,
            } => write!(
                f,
                "allocation branch-and-bound hit cap {cap} (explored {explored}) with primal {primal_value}, dual upper bound {dual_upper_bound}, gap {gap_ppm}ppm > allowed {max_gap_ppm}ppm"
            ),
            Self::Cancelled { pass } => {
                write!(f, "evidence planning cancelled during {}", pass.code())
            }
        }
    }
}

impl std::error::Error for GraphError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphNodeId(ContentHash);

impl GraphNodeId {
    #[must_use]
    pub fn as_hash(&self) -> &ContentHash {
        &self.0
    }
}

impl core::fmt::Display for GraphNodeId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphNodeKind {
    Claim {
        claim: ClaimInstanceId,
        lane: ProofLaneId,
    },
    AuthorityState {
        state: AuthorityStateId,
        claim: ClaimInstanceId,
        consequence: u64,
    },
    AssumptionSet {
        assumptions: AssumptionSetId,
        claim: ClaimInstanceId,
    },
    Evidence {
        evidence: EvidenceId,
        kind: EvidenceKind,
        claim: ClaimInstanceId,
        artifact: ContentHash,
        checker: ContentHash,
        schema_version: u32,
    },
    Checker {
        checker: ContentHash,
        claim: ClaimInstanceId,
    },
    Falsifier {
        falsifier: ContentHash,
        claim: ClaimInstanceId,
    },
    Consumer {
        consumer: ContentHash,
        claim: ClaimInstanceId,
        consequence: u64,
    },
    Counterexample {
        candidate: CounterexampleId,
        claim: ClaimInstanceId,
        evidence: EvidenceId,
    },
}

impl GraphNodeKind {
    fn tag(self) -> u8 {
        match self {
            Self::Claim { .. } => 1,
            Self::AuthorityState { .. } => 2,
            Self::AssumptionSet { .. } => 3,
            Self::Evidence { .. } => 4,
            Self::Checker { .. } => 5,
            Self::Falsifier { .. } => 6,
            Self::Consumer { .. } => 7,
            Self::Counterexample { .. } => 8,
        }
    }

    #[must_use]
    pub fn claim(self) -> ClaimInstanceId {
        match self {
            Self::Claim { claim, .. }
            | Self::AuthorityState { claim, .. }
            | Self::AssumptionSet { claim, .. }
            | Self::Evidence { claim, .. }
            | Self::Checker { claim, .. }
            | Self::Falsifier { claim, .. }
            | Self::Consumer { claim, .. }
            | Self::Counterexample { claim, .. } => claim,
        }
    }

    fn encode(self, out: &mut Vec<u8>) {
        push_field(out, 1, &[self.tag()]);
        push_hash(out, 2, self.claim().as_hash());
        match self {
            Self::Claim { lane, .. } => push_hash(out, 3, lane.as_hash()),
            Self::AuthorityState {
                state, consequence, ..
            } => {
                push_hash(out, 3, state.as_hash());
                push_field(out, 4, &consequence.to_le_bytes());
            }
            Self::AssumptionSet { assumptions, .. } => {
                push_hash(out, 3, assumptions.as_hash());
            }
            Self::Evidence {
                evidence,
                kind,
                artifact,
                checker,
                schema_version,
                ..
            } => {
                push_hash(out, 3, evidence.as_hash());
                push_field(out, 4, kind.code().as_bytes());
                push_hash(out, 5, &artifact);
                push_hash(out, 6, &checker);
                push_field(out, 7, &schema_version.to_le_bytes());
            }
            Self::Checker { checker, .. } => push_hash(out, 3, &checker),
            Self::Falsifier { falsifier, .. } => push_hash(out, 3, &falsifier),
            Self::Consumer {
                consumer,
                consequence,
                ..
            } => {
                push_hash(out, 3, &consumer);
                push_field(out, 4, &consequence.to_le_bytes());
            }
            Self::Counterexample {
                candidate,
                evidence,
                ..
            } => {
                push_hash(out, 3, candidate.as_hash());
                push_hash(out, 4, evidence.as_hash());
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphNode {
    kind: GraphNodeKind,
    identity: GraphNodeId,
}

impl GraphNode {
    fn from_kind(kind: GraphNodeKind) -> Self {
        let mut canonical = Vec::new();
        push_field(&mut canonical, 0, &EVIDENCE_GRAPH_VERSION.to_le_bytes());
        push_field(
            &mut canonical,
            EVIDENCE_GRAPH_AUTHORITY_ALGEBRA_TAG,
            &AUTHORITY_ALGEBRA_VERSION.to_le_bytes(),
        );
        kind.encode(&mut canonical);
        Self {
            kind,
            identity: GraphNodeId(fs_blake3::hash_domain(
                GRAPH_NODE_IDENTITY_DOMAIN,
                &canonical,
            )),
        }
    }

    #[must_use]
    pub fn claim(claim: &ClaimInstance) -> Self {
        Self::from_kind(GraphNodeKind::Claim {
            claim: claim.identity(),
            lane: claim.proof_lane(),
        })
    }

    #[must_use]
    pub fn authority(state: &AuthorityState) -> Self {
        Self::authority_with_consequence(state, 1)
            .expect("the default authority consequence is nonzero")
    }

    /// Add an authority-state node with an explicit downstream consequence.
    /// The weight is descriptive planning input, not authenticated authority.
    pub fn authority_with_consequence(
        state: &AuthorityState,
        consequence: u64,
    ) -> Result<Self, GraphError> {
        if consequence == 0 {
            return Err(GraphError::InvalidValue {
                what: "authority-state consequence must be nonzero",
            });
        }
        Ok(Self::from_kind(GraphNodeKind::AuthorityState {
            state: state.identity(),
            claim: state.claim().identity(),
            consequence,
        }))
    }

    #[must_use]
    pub fn assumptions(claim: &ClaimInstance) -> Self {
        Self::from_kind(GraphNodeKind::AssumptionSet {
            assumptions: claim.assumptions().identity(),
            claim: claim.identity(),
        })
    }

    #[must_use]
    pub fn evidence(evidence: EvidenceRef) -> Self {
        Self::from_kind(GraphNodeKind::Evidence {
            evidence: evidence.identity(),
            kind: evidence.kind(),
            claim: evidence.claim(),
            artifact: evidence.artifact(),
            checker: evidence.checker(),
            schema_version: evidence.schema_version(),
        })
    }

    pub fn checker(claim: &ClaimInstance, checker: ContentHash) -> Result<Self, GraphError> {
        Ok(Self::from_kind(GraphNodeKind::Checker {
            checker: require_hash("checker", checker)?,
            claim: claim.identity(),
        }))
    }

    pub fn falsifier(claim: &ClaimInstance, falsifier: ContentHash) -> Result<Self, GraphError> {
        Ok(Self::from_kind(GraphNodeKind::Falsifier {
            falsifier: require_hash("falsifier", falsifier)?,
            claim: claim.identity(),
        }))
    }

    pub fn consumer(
        claim: &ClaimInstance,
        consumer: ContentHash,
        consequence: u64,
    ) -> Result<Self, GraphError> {
        if consequence == 0 {
            return Err(GraphError::InvalidValue {
                what: "consumer consequence must be nonzero",
            });
        }
        Ok(Self::from_kind(GraphNodeKind::Consumer {
            consumer: require_hash("consumer", consumer)?,
            claim: claim.identity(),
            consequence,
        }))
    }

    #[must_use]
    pub fn counterexample(candidate: &CounterexampleCandidate) -> Self {
        Self::from_kind(GraphNodeKind::Counterexample {
            candidate: candidate.identity(),
            claim: candidate.target(),
            evidence: candidate.evidence(),
        })
    }

    #[must_use]
    pub fn kind(&self) -> GraphNodeKind {
        self.kind
    }

    #[must_use]
    pub fn identity(&self) -> GraphNodeId {
        self.identity
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConstraintEdgeId(ContentHash);

impl ConstraintEdgeId {
    #[must_use]
    pub fn as_hash(&self) -> &ContentHash {
        &self.0
    }
}

impl core::fmt::Display for ConstraintEdgeId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Typed non-support constraint or obstruction relation between two claims.
///
/// Unlike [`SupportEdge`], constraint edges may form cycles (such as mutual
/// compatibility or conservation coupling between two claims) and never enter
/// support reachability or inflate consequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConstraintKind {
    MutualCompatibility,
    ConservationCoupling,
    Obstruction,
}

impl ConstraintKind {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::MutualCompatibility => "mutual-compatibility",
            Self::ConservationCoupling => "conservation-coupling",
            Self::Obstruction => "obstruction",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::MutualCompatibility => 1,
            Self::ConservationCoupling => 2,
            Self::Obstruction => 3,
        }
    }

    #[must_use]
    pub const fn accepts_evidence_kind(self, evidence_kind: EvidenceKind) -> bool {
        match self {
            Self::MutualCompatibility | Self::ConservationCoupling => matches!(
                evidence_kind,
                EvidenceKind::Satisfiable
                    | EvidenceKind::Nonvacuous
                    | EvidenceKind::KernelProof
                    | EvidenceKind::ScaleQualification
                    | EvidenceKind::Adjudication
            ),
            Self::Obstruction => matches!(
                evidence_kind,
                EvidenceKind::Attack | EvidenceKind::Counterexample | EvidenceKind::Unsatisfiable
            ),
        }
    }
}

/// Content-addressed non-support constraint/obstruction edge between distinct claims.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstraintEdge {
    source: ClaimInstanceId,
    target: ClaimInstanceId,
    kind: ConstraintKind,
    evidence: EvidenceId,
    evidence_kind: EvidenceKind,
    constraint_artifact: ContentHash,
    identity: ConstraintEdgeId,
}

impl ConstraintEdge {
    pub fn new(
        source: &ClaimInstance,
        target: &ClaimInstance,
        kind: ConstraintKind,
        evidence: EvidenceRef,
        constraint_artifact: ContentHash,
    ) -> Result<Self, GraphError> {
        if source.identity() == target.identity() {
            return Err(GraphError::SelfConstraint {
                claim: source.identity(),
            });
        }
        if evidence.claim() != target.identity() {
            return Err(GraphError::EndpointMismatch {
                what: "constraint evidence is not bound to the target claim",
            });
        }
        if !kind.accepts_evidence_kind(evidence.kind()) {
            return Err(GraphError::EndpointMismatch {
                what: "constraint edge evidence kind is incompatible with constraint kind",
            });
        }
        let constraint_artifact = require_hash("constraint edge artifact", constraint_artifact)?;
        let mut canonical = Vec::new();
        push_field(&mut canonical, 0, &EVIDENCE_GRAPH_VERSION.to_le_bytes());
        push_field(
            &mut canonical,
            EVIDENCE_GRAPH_AUTHORITY_ALGEBRA_TAG,
            &AUTHORITY_ALGEBRA_VERSION.to_le_bytes(),
        );
        push_hash(&mut canonical, 1, source.identity().as_hash());
        push_hash(&mut canonical, 2, target.identity().as_hash());
        push_field(&mut canonical, 3, &[kind.tag()]);
        push_hash(&mut canonical, 4, evidence.identity().as_hash());
        push_field(&mut canonical, 5, evidence.kind().code().as_bytes());
        push_hash(&mut canonical, 6, &constraint_artifact);
        let identity = ConstraintEdgeId(fs_blake3::hash_domain(
            CONSTRAINT_EDGE_IDENTITY_DOMAIN,
            &canonical,
        ));
        Ok(Self {
            source: source.identity(),
            target: target.identity(),
            kind,
            evidence: evidence.identity(),
            evidence_kind: evidence.kind(),
            constraint_artifact,
            identity,
        })
    }

    #[must_use]
    pub fn source(&self) -> ClaimInstanceId {
        self.source
    }

    #[must_use]
    pub fn target(&self) -> ClaimInstanceId {
        self.target
    }

    #[must_use]
    pub fn kind(&self) -> ConstraintKind {
        self.kind
    }

    #[must_use]
    pub fn evidence(&self) -> EvidenceId {
        self.evidence
    }

    #[must_use]
    pub fn evidence_kind(&self) -> EvidenceKind {
        self.evidence_kind
    }

    #[must_use]
    pub fn constraint_artifact(&self) -> ContentHash {
        self.constraint_artifact
    }

    #[must_use]
    pub fn identity(&self) -> ConstraintEdgeId {
        self.identity
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphSnapshot {
    nodes: Vec<GraphNode>,
    support: Vec<SupportEdge>,
    attacks: Vec<AttackEdge>,
    constraints: Vec<ConstraintEdge>,
    claims: BTreeMap<ClaimInstanceId, ProofLaneId>,
    support_adjacency: BTreeMap<ClaimInstanceId, BTreeSet<ClaimInstanceId>>,
    authority_consequences: BTreeMap<ClaimInstanceId, u64>,
    consumers: BTreeMap<ClaimInstanceId, Vec<(ContentHash, u64)>>,
    direct_attack_counts: BTreeMap<ClaimInstanceId, u64>,
    attack_counts: BTreeMap<ClaimInstanceId, u64>,
    direct_constraint_counts: BTreeMap<ClaimInstanceId, u64>,
    direct_obstruction_counts: BTreeMap<ClaimInstanceId, u64>,
    obstruction_counts: BTreeMap<ClaimInstanceId, u64>,
    identity: ContentHash,
}

impl GraphSnapshot {
    pub fn new(
        nodes: Vec<GraphNode>,
        support: Vec<SupportEdge>,
        attacks: Vec<AttackEdge>,
    ) -> Result<Self, GraphError> {
        Self::new_with_constraints(nodes, support, attacks, Vec::new())
    }

    #[allow(clippy::too_many_lines)]
    pub fn new_with_constraints(
        mut nodes: Vec<GraphNode>,
        mut support: Vec<SupportEdge>,
        mut attacks: Vec<AttackEdge>,
        mut constraints: Vec<ConstraintEdge>,
    ) -> Result<Self, GraphError> {
        if nodes.is_empty() {
            return Err(GraphError::InvalidValue {
                what: "graph snapshot must contain at least one node",
            });
        }
        if nodes.len() > MAX_GRAPH_NODES {
            return Err(GraphError::TooLarge {
                what: "nodes",
                observed: nodes.len(),
                cap: MAX_GRAPH_NODES,
            });
        }
        let edge_count = support
            .len()
            .checked_add(attacks.len())
            .and_then(|count| count.checked_add(constraints.len()))
            .ok_or(GraphError::ArithmeticOverflow { what: "edge count" })?;
        if edge_count > MAX_GRAPH_EDGES {
            return Err(GraphError::TooLarge {
                what: "edges",
                observed: edge_count,
                cap: MAX_GRAPH_EDGES,
            });
        }

        nodes.sort_by_key(GraphNode::identity);
        for pair in nodes.windows(2) {
            if pair[0].identity == pair[1].identity {
                return Err(GraphError::DuplicateNode {
                    node: pair[0].identity,
                });
            }
        }

        let mut claims = BTreeMap::new();
        let mut authorities = BTreeMap::new();
        let mut authority_consequences = BTreeMap::<ClaimInstanceId, u64>::new();
        let mut evidence_nodes = BTreeMap::<EvidenceId, (ClaimInstanceId, EvidenceKind)>::new();
        let mut counterexamples = BTreeMap::new();
        let mut consumers = BTreeMap::<ClaimInstanceId, Vec<(ContentHash, u64)>>::new();
        let mut consumer_weights = BTreeMap::<ContentHash, u64>::new();
        let mut claim_consumers = BTreeSet::<(ClaimInstanceId, ContentHash)>::new();
        for node in &nodes {
            match node.kind {
                GraphNodeKind::Claim { claim, lane } => {
                    if claims.insert(claim, lane).is_some() {
                        return Err(GraphError::DuplicateSemanticIdentity {
                            kind: "claim",
                            identity: *claim.as_hash(),
                        });
                    }
                }
                GraphNodeKind::AuthorityState {
                    state,
                    claim,
                    consequence,
                } => {
                    if authorities.insert(state, claim).is_some() {
                        return Err(GraphError::DuplicateSemanticIdentity {
                            kind: "authority state",
                            identity: *state.as_hash(),
                        });
                    }
                    authority_consequences
                        .entry(claim)
                        .and_modify(|current| *current = (*current).max(consequence))
                        .or_insert(consequence);
                }
                GraphNodeKind::Evidence {
                    evidence,
                    kind,
                    claim,
                    ..
                } => {
                    if evidence_nodes.insert(evidence, (claim, kind)).is_some() {
                        return Err(GraphError::DuplicateSemanticIdentity {
                            kind: "evidence",
                            identity: *evidence.as_hash(),
                        });
                    }
                }
                GraphNodeKind::Counterexample {
                    candidate,
                    claim,
                    evidence,
                } => {
                    if counterexamples
                        .insert(candidate, (claim, evidence))
                        .is_some()
                    {
                        return Err(GraphError::DuplicateSemanticIdentity {
                            kind: "counterexample",
                            identity: *candidate.as_hash(),
                        });
                    }
                }
                GraphNodeKind::Consumer {
                    consumer,
                    claim,
                    consequence,
                } => {
                    if !claim_consumers.insert((claim, consumer)) {
                        return Err(GraphError::DuplicateSemanticIdentity {
                            kind: "consumer",
                            identity: consumer,
                        });
                    }
                    if let Some(&existing) = consumer_weights.get(&consumer) {
                        if existing != consequence {
                            return Err(GraphError::ConflictingConsumerConsequence {
                                consumer,
                                first: existing,
                                second: consequence,
                            });
                        }
                    } else {
                        consumer_weights.insert(consumer, consequence);
                    }
                    consumers
                        .entry(claim)
                        .or_default()
                        .push((consumer, consequence));
                }
                GraphNodeKind::AssumptionSet { .. }
                | GraphNodeKind::Checker { .. }
                | GraphNodeKind::Falsifier { .. } => {}
            }
        }

        for node in &nodes {
            if !matches!(node.kind, GraphNodeKind::Claim { .. })
                && !claims.contains_key(&node.kind.claim())
            {
                return Err(GraphError::UnknownEndpoint {
                    kind: "claim",
                    identity: *node.kind.claim().as_hash(),
                });
            }
        }
        for (claim, evidence) in counterexamples.values() {
            match evidence_nodes.get(evidence).copied() {
                None => {
                    return Err(GraphError::UnknownEndpoint {
                        kind: "counterexample evidence",
                        identity: *evidence.as_hash(),
                    });
                }
                Some((evidence_claim, _)) if evidence_claim != *claim => {
                    return Err(GraphError::EndpointMismatch {
                        what: "counterexample evidence is not bound to the target claim",
                    });
                }
                Some(_) => {}
            }
        }

        support.sort_by_key(SupportEdge::identity);
        for pair in support.windows(2) {
            if pair[0].identity() == pair[1].identity() {
                return Err(GraphError::DuplicateEdge {
                    kind: "support",
                    identity: *pair[0].identity().as_hash(),
                });
            }
        }
        let mut support_adjacency = claims
            .keys()
            .copied()
            .map(|claim| (claim, BTreeSet::new()))
            .collect::<BTreeMap<_, _>>();
        for edge in &support {
            let Some(source_claim) = authorities.get(&edge.source()).copied() else {
                return Err(GraphError::UnknownEndpoint {
                    kind: "support source authority",
                    identity: *edge.source().as_hash(),
                });
            };
            if !claims.contains_key(&edge.target()) {
                return Err(GraphError::UnknownEndpoint {
                    kind: "support target claim",
                    identity: *edge.target().as_hash(),
                });
            }
            if claims.get(&edge.target()).copied() != Some(edge.proof_lane()) {
                return Err(GraphError::EndpointMismatch {
                    what: "support edge proof lane does not match target claim",
                });
            }
            match evidence_nodes.get(&edge.evidence()).copied() {
                None => {
                    return Err(GraphError::UnknownEndpoint {
                        kind: "support evidence",
                        identity: *edge.evidence().as_hash(),
                    });
                }
                Some((evidence_claim, _)) if evidence_claim != edge.target() => {
                    return Err(GraphError::EndpointMismatch {
                        what: "support evidence is not bound to the target claim",
                    });
                }
                Some(_) => {}
            }
            if source_claim == edge.target() {
                return Err(GraphError::SelfSupport {
                    claim: source_claim,
                });
            }
            support_adjacency
                .entry(source_claim)
                .or_default()
                .insert(edge.target());
        }
        validate_support_dag(&support_adjacency)?;

        attacks.sort_by_key(AttackEdge::identity);
        for pair in attacks.windows(2) {
            if pair[0].identity() == pair[1].identity() {
                return Err(GraphError::DuplicateEdge {
                    kind: "attack",
                    identity: *pair[0].identity().as_hash(),
                });
            }
        }
        let mut direct_attack_counts = BTreeMap::new();
        let mut attack_counts = BTreeMap::new();
        for edge in &attacks {
            let Some((candidate_target, _)) = counterexamples.get(&edge.candidate()).copied()
            else {
                return Err(GraphError::UnknownEndpoint {
                    kind: "attack counterexample",
                    identity: *edge.candidate().as_hash(),
                });
            };
            if candidate_target != edge.target() {
                return Err(GraphError::EndpointMismatch {
                    what: "attack candidate target differs from attack edge target",
                });
            }
            if claims.get(&edge.target()).copied() != Some(edge.proof_lane()) {
                return Err(GraphError::EndpointMismatch {
                    what: "attack edge proof lane does not match target claim",
                });
            }
            match evidence_nodes.get(&edge.evidence()).copied() {
                None => {
                    return Err(GraphError::UnknownEndpoint {
                        kind: "attack evidence",
                        identity: *edge.evidence().as_hash(),
                    });
                }
                Some((evidence_claim, _)) if evidence_claim != edge.target() => {
                    return Err(GraphError::EndpointMismatch {
                        what: "attack evidence is not bound to the target claim",
                    });
                }
                Some(_) => {}
            }
            let direct = direct_attack_counts.entry(edge.target()).or_insert(0u64);
            *direct = direct
                .checked_add(1)
                .ok_or(GraphError::ArithmeticOverflow {
                    what: "direct attack count",
                })?;
            for affected in reachable_claims(&support_adjacency, edge.target()) {
                let propagated = attack_counts.entry(affected).or_insert(0u64);
                *propagated = propagated
                    .checked_add(1)
                    .ok_or(GraphError::ArithmeticOverflow {
                        what: "propagated attack count",
                    })?;
            }
        }

        constraints.sort_by_key(ConstraintEdge::identity);
        for pair in constraints.windows(2) {
            if pair[0].identity() == pair[1].identity() {
                return Err(GraphError::DuplicateEdge {
                    kind: "constraint",
                    identity: *pair[0].identity().as_hash(),
                });
            }
        }
        let mut direct_constraint_counts = BTreeMap::new();
        let mut direct_obstruction_counts = BTreeMap::new();
        let mut obstruction_counts = BTreeMap::new();
        for edge in &constraints {
            if !claims.contains_key(&edge.source()) {
                return Err(GraphError::UnknownEndpoint {
                    kind: "constraint source claim",
                    identity: *edge.source().as_hash(),
                });
            }
            if !claims.contains_key(&edge.target()) {
                return Err(GraphError::UnknownEndpoint {
                    kind: "constraint target claim",
                    identity: *edge.target().as_hash(),
                });
            }
            match evidence_nodes.get(&edge.evidence()).copied() {
                None => {
                    return Err(GraphError::UnknownEndpoint {
                        kind: "constraint evidence",
                        identity: *edge.evidence().as_hash(),
                    });
                }
                Some((evidence_claim, _)) if evidence_claim != edge.target() => {
                    return Err(GraphError::EndpointMismatch {
                        what: "constraint evidence is not bound to the target claim",
                    });
                }
                Some((_, evidence_kind))
                    if evidence_kind != edge.evidence_kind()
                        || !edge.kind().accepts_evidence_kind(evidence_kind) =>
                {
                    return Err(GraphError::EndpointMismatch {
                        what: "constraint edge evidence kind is incompatible with constraint kind",
                    });
                }
                Some(_) => {}
            }
            for endpoint in [edge.source(), edge.target()] {
                let direct = direct_constraint_counts.entry(endpoint).or_insert(0u64);
                *direct = direct
                    .checked_add(1)
                    .ok_or(GraphError::ArithmeticOverflow {
                        what: "direct constraint count",
                    })?;
            }
            if edge.kind() == ConstraintKind::Obstruction {
                for endpoint in [edge.source(), edge.target()] {
                    let direct = direct_obstruction_counts.entry(endpoint).or_insert(0u64);
                    *direct = direct
                        .checked_add(1)
                        .ok_or(GraphError::ArithmeticOverflow {
                            what: "direct obstruction count",
                        })?;
                }
                let mut affected = reachable_claims(&support_adjacency, edge.source());
                affected.extend(reachable_claims(&support_adjacency, edge.target()));
                for claim in affected {
                    let propagated = obstruction_counts.entry(claim).or_insert(0u64);
                    *propagated =
                        propagated
                            .checked_add(1)
                            .ok_or(GraphError::ArithmeticOverflow {
                                what: "propagated obstruction count",
                            })?;
                }
            }
        }

        for values in consumers.values_mut() {
            values.sort_by_key(|(consumer_hash, _)| *consumer_hash);
        }
        let mut canonical = Vec::new();
        push_field(&mut canonical, 0, &EVIDENCE_GRAPH_VERSION.to_le_bytes());
        push_field(
            &mut canonical,
            EVIDENCE_GRAPH_AUTHORITY_ALGEBRA_TAG,
            &AUTHORITY_ALGEBRA_VERSION.to_le_bytes(),
        );
        for node in &nodes {
            push_hash(&mut canonical, 1, node.identity.as_hash());
        }
        for edge in &support {
            push_hash(&mut canonical, 2, edge.identity().as_hash());
        }
        for edge in &attacks {
            push_hash(&mut canonical, 3, edge.identity().as_hash());
        }
        for edge in &constraints {
            push_hash(&mut canonical, 4, edge.identity().as_hash());
        }
        let identity = fs_blake3::hash_domain(GRAPH_SNAPSHOT_IDENTITY_DOMAIN, &canonical);
        Ok(Self {
            nodes,
            support,
            attacks,
            constraints,
            claims,
            support_adjacency,
            authority_consequences,
            consumers,
            direct_attack_counts,
            attack_counts,
            direct_constraint_counts,
            direct_obstruction_counts,
            obstruction_counts,
            identity,
        })
    }

    #[must_use]
    pub fn identity(&self) -> ContentHash {
        self.identity
    }

    #[must_use]
    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    #[must_use]
    pub fn support_edges(&self) -> &[SupportEdge] {
        &self.support
    }

    #[must_use]
    pub fn attack_edges(&self) -> &[AttackEdge] {
        &self.attacks
    }

    #[must_use]
    pub fn constraint_edges(&self) -> &[ConstraintEdge] {
        &self.constraints
    }

    #[must_use]
    pub fn contains_claim(&self, claim: ClaimInstanceId) -> bool {
        self.claims.contains_key(&claim)
    }

    #[must_use]
    pub fn attack_count(&self, claim: ClaimInstanceId) -> u64 {
        self.attack_counts.get(&claim).copied().unwrap_or(0)
    }

    /// Count attacks whose target is exactly `claim`, before downstream
    /// propagation through support edges.
    #[must_use]
    pub fn direct_attack_count(&self, claim: ClaimInstanceId) -> u64 {
        self.direct_attack_counts.get(&claim).copied().unwrap_or(0)
    }

    /// Count non-support constraint edges directly incident to `claim`.
    #[must_use]
    pub fn direct_constraint_count(&self, claim: ClaimInstanceId) -> u64 {
        self.direct_constraint_counts
            .get(&claim)
            .copied()
            .unwrap_or(0)
    }

    /// Count obstruction edges directly incident to `claim`.
    #[must_use]
    pub fn direct_obstruction_count(&self, claim: ClaimInstanceId) -> u64 {
        self.direct_obstruction_counts
            .get(&claim)
            .copied()
            .unwrap_or(0)
    }

    /// Count obstruction edges affecting `claim` directly or via support reachability.
    #[must_use]
    pub fn obstruction_count(&self, claim: ClaimInstanceId) -> u64 {
        self.obstruction_counts.get(&claim).copied().unwrap_or(0)
    }

    /// Support-reachable claims starting from `claim` (never traverses constraint edges).
    pub fn support_reachable(
        &self,
        claim: ClaimInstanceId,
    ) -> Result<BTreeSet<ClaimInstanceId>, GraphError> {
        if !self.claims.contains_key(&claim) {
            return Err(GraphError::UnknownEndpoint {
                kind: "support reachability claim",
                identity: *claim.as_hash(),
            });
        }
        Ok(reachable_claims(&self.support_adjacency, claim))
    }

    pub fn consequence(&self, claim: ClaimInstanceId) -> Result<u64, GraphError> {
        if !self.claims.contains_key(&claim) {
            return Err(GraphError::UnknownEndpoint {
                kind: "consequence claim",
                identity: *claim.as_hash(),
            });
        }
        let reachable = reachable_claims(&self.support_adjacency, claim);
        let mut seen_consumers = BTreeSet::new();
        let mut consequence = 0u64;
        for reachable_claim in reachable {
            if let Some(weight) = self.authority_consequences.get(&reachable_claim) {
                consequence =
                    consequence
                        .checked_add(*weight)
                        .ok_or(GraphError::ArithmeticOverflow {
                            what: "reachable consequence",
                        })?;
            }
            for (consumer, weight) in self
                .consumers
                .get(&reachable_claim)
                .map_or(&[][..], Vec::as_slice)
            {
                if seen_consumers.insert(*consumer) {
                    consequence =
                        consequence
                            .checked_add(*weight)
                            .ok_or(GraphError::ArithmeticOverflow {
                                what: "reachable consequence",
                            })?;
                }
            }
        }
        Ok(consequence)
    }
}

fn reachable_claims(
    adjacency: &BTreeMap<ClaimInstanceId, BTreeSet<ClaimInstanceId>>,
    root: ClaimInstanceId,
) -> BTreeSet<ClaimInstanceId> {
    let mut reachable = BTreeSet::from([root]);
    let mut queue = VecDeque::from([root]);
    while let Some(current) = queue.pop_front() {
        if let Some(targets) = adjacency.get(&current) {
            for target in targets {
                if reachable.insert(*target) {
                    queue.push_back(*target);
                }
            }
        }
    }
    reachable
}

fn validate_support_dag(
    adjacency: &BTreeMap<ClaimInstanceId, BTreeSet<ClaimInstanceId>>,
) -> Result<(), GraphError> {
    let mut indegree = adjacency
        .keys()
        .copied()
        .map(|claim| (claim, 0usize))
        .collect::<BTreeMap<_, _>>();
    for targets in adjacency.values() {
        for target in targets {
            let degree = indegree
                .get_mut(target)
                .ok_or(GraphError::UnknownEndpoint {
                    kind: "support DAG claim",
                    identity: *target.as_hash(),
                })?;
            *degree = degree
                .checked_add(1)
                .ok_or(GraphError::ArithmeticOverflow {
                    what: "support indegree",
                })?;
        }
    }
    let mut ready = indegree
        .iter()
        .filter_map(|(claim, degree)| (*degree == 0).then_some(*claim))
        .collect::<BTreeSet<_>>();
    let mut visited = 0usize;
    while let Some(claim) = ready.pop_first() {
        visited = visited
            .checked_add(1)
            .ok_or(GraphError::ArithmeticOverflow {
                what: "support traversal",
            })?;
        if let Some(targets) = adjacency.get(&claim) {
            for target in targets {
                let degree = indegree
                    .get_mut(target)
                    .ok_or(GraphError::UnknownEndpoint {
                        kind: "support DAG claim",
                        identity: *target.as_hash(),
                    })?;
                *degree -= 1;
                if *degree == 0 {
                    ready.insert(*target);
                }
            }
        }
    }
    if visited == adjacency.len() {
        Ok(())
    } else {
        Err(GraphError::SupportCycle)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct FixedRate(u32);

impl FixedRate {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(FIXED_RATE_SCALE);

    pub const fn new(parts_per_million: u32) -> Result<Self, GraphError> {
        if parts_per_million <= FIXED_RATE_SCALE {
            Ok(Self(parts_per_million))
        } else {
            Err(GraphError::InvalidRate {
                observed: parts_per_million,
            })
        }
    }

    #[must_use]
    pub const fn parts_per_million(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn complement(self) -> Self {
        Self(FIXED_RATE_SCALE - self.0)
    }
}

/// Dependence regime governing how marginal doubt components combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoubtDependenceRegime {
    /// Universal dependence-free Fréchet-Boole envelope `[max(r_i), min(1, sum r_i)]`.
    DependenceFreeFrechetBoole,
    /// Tightened under a versioned mutual-independence theorem receipt.
    MutuallyIndependentTheorem,
    /// Tightened under a versioned comonotone/nested-events theorem receipt.
    ComonotoneNestedTheorem,
    /// Tightened under a versioned certified copula envelope receipt.
    CertifiedCopulaTheorem,
}

impl DoubtDependenceRegime {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::DependenceFreeFrechetBoole => "dependence-free-frechet-boole",
            Self::MutuallyIndependentTheorem => "mutually-independent-theorem",
            Self::ComonotoneNestedTheorem => "comonotone-nested-theorem",
            Self::CertifiedCopulaTheorem => "certified-copula-theorem",
        }
    }
}

/// Explicit outward fixed-point envelope `[lower, upper]` for combined doubt.
///
/// Safety ranking always uses [`DoubtEnvelope::upper`], never an unproven
/// independent-events product or the lower bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoubtEnvelope {
    lower: FixedRate,
    upper: FixedRate,
    regime: DoubtDependenceRegime,
}

impl DoubtEnvelope {
    #[must_use]
    pub const fn lower(self) -> FixedRate {
        self.lower
    }

    #[must_use]
    pub const fn upper(self) -> FixedRate {
        self.upper
    }

    #[must_use]
    pub const fn regime(self) -> DoubtDependenceRegime {
        self.regime
    }
}

/// Dependence theorem admitted to tighten a [`DoubtProfile`] inside its
/// universal Fréchet-Boole bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DependenceTheoremKind {
    MutuallyIndependent,
    ComonotoneNested,
    CertifiedCopulaEnvelope { lower: FixedRate, upper: FixedRate },
}

impl DependenceTheoremKind {
    const fn tag(self) -> u8 {
        match self {
            Self::MutuallyIndependent => 1,
            Self::ComonotoneNested => 2,
            Self::CertifiedCopulaEnvelope { .. } => 3,
        }
    }
}

/// Versioned theorem receipt required before tightening combined doubt below
/// the dependence-free Boole upper bound.
///
/// The receipt is bound to one exact [`DoubtProfile`] so it cannot be replayed
/// across different risk components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DependenceTheoremReceipt {
    schema_version: u32,
    kind: DependenceTheoremKind,
    bound_profile: DoubtProfile,
    theorem_artifact: ContentHash,
    checker: ContentHash,
    identity: ContentHash,
}

impl DependenceTheoremReceipt {
    pub fn new(
        schema_version: u32,
        kind: DependenceTheoremKind,
        bound_profile: DoubtProfile,
        theorem_artifact: ContentHash,
        checker: ContentHash,
    ) -> Result<Self, GraphError> {
        if schema_version == 0 {
            return Err(GraphError::InvalidDependenceTheorem {
                what: "dependence theorem schema version must be nonzero",
            });
        }
        let theorem_artifact = require_hash("dependence theorem artifact", theorem_artifact)?;
        let checker = require_hash("dependence theorem checker", checker)?;
        let frechet = bound_profile.envelope();
        if let DependenceTheoremKind::CertifiedCopulaEnvelope { lower, upper } = kind {
            if lower > upper {
                return Err(GraphError::InvalidDependenceTheorem {
                    what: "certified copula lower bound exceeds upper bound",
                });
            }
            if lower < frechet.lower || upper > frechet.upper {
                return Err(GraphError::InvalidDependenceTheorem {
                    what: "certified copula envelope falls outside universal Frechet-Boole bounds",
                });
            }
        }
        let mut canonical = Vec::new();
        push_field(&mut canonical, 0, &EVIDENCE_GRAPH_VERSION.to_le_bytes());
        push_field(&mut canonical, 1, &schema_version.to_le_bytes());
        push_field(&mut canonical, 2, &[kind.tag()]);
        if let DependenceTheoremKind::CertifiedCopulaEnvelope { lower, upper } = kind {
            push_field(&mut canonical, 3, &lower.0.to_le_bytes());
            push_field(&mut canonical, 4, &upper.0.to_le_bytes());
        }
        bound_profile.encode(&mut canonical, 5);
        push_hash(&mut canonical, 6, &theorem_artifact);
        push_hash(&mut canonical, 7, &checker);
        let identity = fs_blake3::hash_domain(DEPENDENCE_THEOREM_IDENTITY_DOMAIN, &canonical);
        Ok(Self {
            schema_version,
            kind,
            bound_profile,
            theorem_artifact,
            checker,
            identity,
        })
    }

    #[must_use]
    pub const fn schema_version(self) -> u32 {
        self.schema_version
    }

    #[must_use]
    pub const fn kind(self) -> DependenceTheoremKind {
        self.kind
    }

    #[must_use]
    pub const fn bound_profile(self) -> DoubtProfile {
        self.bound_profile
    }

    #[must_use]
    pub const fn theorem_artifact(self) -> ContentHash {
        self.theorem_artifact
    }

    #[must_use]
    pub const fn checker(self) -> ContentHash {
        self.checker
    }

    #[must_use]
    pub const fn identity(self) -> ContentHash {
        self.identity
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoubtProfile {
    calibrated_uncertainty: FixedRate,
    attack_coverage: FixedRate,
    independent_support: FixedRate,
    assumption_resolution: FixedRate,
}

impl DoubtProfile {
    #[must_use]
    pub const fn new(
        calibrated_uncertainty: FixedRate,
        attack_coverage: FixedRate,
        independent_support: FixedRate,
        assumption_resolution: FixedRate,
    ) -> Self {
        Self {
            calibrated_uncertainty,
            attack_coverage,
            independent_support,
            assumption_resolution,
        }
    }

    #[must_use]
    pub const fn calibrated_uncertainty(self) -> FixedRate {
        self.calibrated_uncertainty
    }

    #[must_use]
    pub const fn attack_coverage(self) -> FixedRate {
        self.attack_coverage
    }

    #[must_use]
    pub const fn independent_support(self) -> FixedRate {
        self.independent_support
    }

    #[must_use]
    pub const fn assumption_resolution(self) -> FixedRate {
        self.assumption_resolution
    }

    /// The four marginal risk components `[u, 1-c_atk, 1-s_ind, 1-a_res]`.
    #[must_use]
    pub const fn risk_components(self) -> [FixedRate; 4] {
        [
            self.calibrated_uncertainty,
            self.attack_coverage.complement(),
            self.independent_support.complement(),
            self.assumption_resolution.complement(),
        ]
    }

    /// Universal dependence-robust Fréchet-Boole envelope:
    /// `lower = max(r_i)` (comonotone/nested events) and
    /// `upper = min(1, sum r_i)` (disjoint/adversarial-dependence union).
    #[must_use]
    pub fn envelope(self) -> DoubtEnvelope {
        let risks = self.risk_components();
        let mut lower_ppm = 0u32;
        let mut sum_ppm = 0u64;
        for risk in risks {
            lower_ppm = lower_ppm.max(risk.0);
            sum_ppm += u64::from(risk.0);
        }
        let upper_ppm = u32::try_from(sum_ppm.min(u64::from(FIXED_RATE_SCALE)))
            .expect("clamped fixed-rate sum fits u32");
        DoubtEnvelope {
            lower: FixedRate(lower_ppm),
            upper: FixedRate(upper_ppm),
            regime: DoubtDependenceRegime::DependenceFreeFrechetBoole,
        }
    }

    /// Tighten the doubt envelope under an explicit, versioned dependence
    /// theorem receipt bound to this exact [`DoubtProfile`].
    ///
    /// For [`DependenceTheoremKind::MutuallyIndependent`], exact `u128`
    /// fixed-point arithmetic encloses `1 - prod(1 - r_i)` outwardly:
    /// `lower` rounds down and `upper` rounds up so the true independent union
    /// is guaranteed to lie in `[lower, upper]`.
    pub fn envelope_with_theorem(
        self,
        receipt: &DependenceTheoremReceipt,
    ) -> Result<DoubtEnvelope, GraphError> {
        if receipt.bound_profile != self {
            return Err(GraphError::DependenceTheoremProfileMismatch);
        }
        let frechet = self.envelope();
        match receipt.kind {
            DependenceTheoremKind::MutuallyIndependent => {
                let scale = u128::from(FIXED_RATE_SCALE);
                let mut numerator = 1u128;
                for risk in self.risk_components() {
                    numerator *= scale - u128::from(risk.0);
                }
                let denom = scale * scale * scale;
                let rem_floor = numerator / denom;
                let rem_ceil = if numerator == 0 {
                    0
                } else {
                    (numerator - 1) / denom + 1
                };
                let upper = u32::try_from(scale - rem_floor)
                    .expect("independent doubt upper fits FixedRate");
                let lower = u32::try_from(scale - rem_ceil)
                    .expect("independent doubt lower fits FixedRate");
                Ok(DoubtEnvelope {
                    lower: FixedRate(lower.max(frechet.lower.0)),
                    upper: FixedRate(upper.min(frechet.upper.0)),
                    regime: DoubtDependenceRegime::MutuallyIndependentTheorem,
                })
            }
            DependenceTheoremKind::ComonotoneNested => Ok(DoubtEnvelope {
                lower: frechet.lower,
                upper: frechet.lower,
                regime: DoubtDependenceRegime::ComonotoneNestedTheorem,
            }),
            DependenceTheoremKind::CertifiedCopulaEnvelope { lower, upper } => Ok(DoubtEnvelope {
                lower,
                upper,
                regime: DoubtDependenceRegime::CertifiedCopulaTheorem,
            }),
        }
    }

    /// Safety-ranking combined doubt under no unproven dependence assumption:
    /// equals the universal Boole upper bound `min(1, sum r_i)`.
    #[must_use]
    pub fn combined(self) -> FixedRate {
        self.envelope().upper()
    }

    /// Combine doubt envelope (dependence-free by default, or tightened by a
    /// verified profile-matched theorem receipt) with graph-visible
    /// unadjudicated threats (attacks or obstructions). Any unadjudicated
    /// threat raises the safety-ranking upper bound to `1`.
    pub fn envelope_with_unadjudicated_threats(
        self,
        threat_count: u64,
        theorem: Option<&DependenceTheoremReceipt>,
    ) -> Result<DoubtEnvelope, GraphError> {
        let base = match theorem {
            Some(receipt) => self.envelope_with_theorem(receipt)?,
            None => self.envelope(),
        };
        if threat_count == 0 {
            Ok(base)
        } else {
            Ok(DoubtEnvelope {
                lower: base.lower,
                upper: FixedRate::ONE,
                regime: base.regime,
            })
        }
    }

    /// Combine caller-supplied doubt with graph-visible, unadjudicated attack
    /// candidates. Without an authenticated dependence theorem, the baseline
    /// is the dependence-free Boole upper bound, and any reachable attack
    /// raises the safety-ranking doubt to one.
    #[must_use]
    pub fn combined_with_unadjudicated_attacks(self, attack_count: u64) -> FixedRate {
        if attack_count == 0 {
            self.combined()
        } else {
            FixedRate::ONE
        }
    }

    fn encode(self, out: &mut Vec<u8>, tag: u8) {
        let mut value = Vec::new();
        for rate in [
            self.calibrated_uncertainty,
            self.attack_coverage,
            self.independent_support,
            self.assumption_resolution,
        ] {
            value.extend_from_slice(&rate.0.to_le_bytes());
        }
        push_field(out, tag, &value);
    }
}

/// Content-addressed identity of one exact allocation work scope:
/// `(graph, claim, lane, independence_class, work_kind, work_artifact)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AllocationWorkScopeId(ContentHash);

impl AllocationWorkScopeId {
    #[must_use]
    pub fn as_hash(&self) -> &ContentHash {
        &self.0
    }
}

impl core::fmt::Display for AllocationWorkScopeId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Exact work scope bound by an allocation candidate and attested by its
/// anytime optional-stopping accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocationWorkScope {
    graph: ContentHash,
    claim: ClaimInstanceId,
    lane: ProofLaneId,
    independence_class: ContentHash,
    kind: WorkKind,
    work_artifact: ContentHash,
    identity: AllocationWorkScopeId,
}

impl AllocationWorkScope {
    pub fn new(
        graph: &GraphSnapshot,
        claim: &ClaimInstance,
        charter: &LaneCharter,
        kind: WorkKind,
        work_artifact: ContentHash,
    ) -> Result<Self, GraphError> {
        if !graph.contains_claim(claim.identity()) {
            return Err(GraphError::UnknownEndpoint {
                kind: "allocation claim",
                identity: *claim.identity().as_hash(),
            });
        }
        let lane = charter.lane_id();
        if lane != claim.proof_lane() {
            return Err(GraphError::ClaimLaneMismatch);
        }
        let work_artifact = require_hash("allocation work artifact", work_artifact)?;
        let independence_class = charter.independence_class_id();
        let mut canonical = Vec::new();
        push_field(&mut canonical, 0, &EVIDENCE_GRAPH_VERSION.to_le_bytes());
        push_hash(&mut canonical, 1, &graph.identity);
        push_hash(&mut canonical, 2, claim.identity().as_hash());
        push_hash(&mut canonical, 3, lane.as_hash());
        push_hash(&mut canonical, 4, &independence_class);
        push_field(&mut canonical, 5, &[kind.tag()]);
        push_hash(&mut canonical, 6, &work_artifact);
        let identity = AllocationWorkScopeId(fs_blake3::hash_domain(
            ALLOCATION_WORK_SCOPE_IDENTITY_DOMAIN,
            &canonical,
        ));
        Ok(Self {
            graph: graph.identity,
            claim: claim.identity(),
            lane,
            independence_class,
            kind,
            work_artifact,
            identity,
        })
    }

    #[must_use]
    pub fn graph(self) -> ContentHash {
        self.graph
    }

    #[must_use]
    pub fn claim(self) -> ClaimInstanceId {
        self.claim
    }

    #[must_use]
    pub fn lane(self) -> ProofLaneId {
        self.lane
    }

    #[must_use]
    pub fn independence_class(self) -> ContentHash {
        self.independence_class
    }

    #[must_use]
    pub fn kind(self) -> WorkKind {
        self.kind
    }

    #[must_use]
    pub fn work_artifact(self) -> ContentHash {
        self.work_artifact
    }

    #[must_use]
    pub fn identity(self) -> AllocationWorkScopeId {
        self.identity
    }
}

/// Scope authorization attested by an [`AnytimeAccountingCandidate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnytimeScopeBinding {
    /// Dedicated optional-stopping state valid only for one exact work scope.
    ExactScope(AllocationWorkScopeId),
    /// Explicit joint spending ledger (e.g. e-BH / weighted alpha-spending)
    /// authorizing a finite, deduplicated set of at least two exact scopes.
    JointSpendingLedger {
        ledger_id: ContentHash,
        authorized_scopes: Vec<AllocationWorkScopeId>,
    },
}

impl AnytimeScopeBinding {
    #[must_use]
    pub const fn exact(scope: AllocationWorkScopeId) -> Self {
        Self::ExactScope(scope)
    }

    pub fn joint_ledger(
        ledger_id: ContentHash,
        mut scopes: Vec<AllocationWorkScopeId>,
    ) -> Result<Self, GraphError> {
        let ledger_id = require_hash("anytime joint spending ledger", ledger_id)?;
        if scopes.len() < 2 {
            return Err(GraphError::InvalidValue {
                what: "joint spending ledger must authorize at least two distinct work scopes",
            });
        }
        if scopes.len() > MAX_ALLOCATION_SELECTIONS {
            return Err(GraphError::TooLarge {
                what: "joint spending ledger scopes",
                observed: scopes.len(),
                cap: MAX_ALLOCATION_SELECTIONS,
            });
        }
        scopes.sort_unstable();
        for pair in scopes.windows(2) {
            if pair[0] == pair[1] {
                return Err(GraphError::DuplicateScopeInJointLedger { scope: pair[0] });
            }
        }
        Ok(Self::JointSpendingLedger {
            ledger_id,
            authorized_scopes: scopes,
        })
    }

    #[must_use]
    pub fn covers_scope(&self, scope: AllocationWorkScopeId) -> bool {
        match self {
            Self::ExactScope(expected) => *expected == scope,
            Self::JointSpendingLedger {
                authorized_scopes, ..
            } => authorized_scopes.binary_search(&scope).is_ok(),
        }
    }

    #[must_use]
    pub fn joint_ledger_id(&self) -> Option<ContentHash> {
        match self {
            Self::ExactScope(_) => None,
            Self::JointSpendingLedger { ledger_id, .. } => Some(*ledger_id),
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::ExactScope(scope) => {
                push_field(out, 6, &[1]);
                push_hash(out, 7, scope.as_hash());
            }
            Self::JointSpendingLedger {
                ledger_id,
                authorized_scopes,
            } => {
                push_field(out, 6, &[2]);
                push_hash(out, 7, ledger_id);
                for scope in authorized_scopes {
                    push_hash(out, 8, scope.as_hash());
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnytimeAccountingCandidate {
    scope_binding: AnytimeScopeBinding,
    method: String,
    schema_version: u32,
    observations: u64,
    state_root: ContentHash,
    evidence_artifact: ContentHash,
    identity: ContentHash,
}

impl AnytimeAccountingCandidate {
    pub fn new(
        scope_binding: AnytimeScopeBinding,
        method: &str,
        schema_version: u32,
        observations: u64,
        state_root: ContentHash,
        evidence_artifact: ContentHash,
    ) -> Result<Self, GraphError> {
        if schema_version == 0 {
            return Err(GraphError::InvalidValue {
                what: "anytime-accounting schema version must be nonzero",
            });
        }
        if observations == 0 {
            return Err(GraphError::InvalidValue {
                what: "anytime-accounting observation count must be nonzero",
            });
        }
        let scope_binding = match scope_binding {
            AnytimeScopeBinding::ExactScope(scope) => {
                let _ = require_hash("anytime-accounting work scope", *scope.as_hash())?;
                AnytimeScopeBinding::ExactScope(scope)
            }
            AnytimeScopeBinding::JointSpendingLedger {
                ledger_id,
                authorized_scopes,
            } => AnytimeScopeBinding::joint_ledger(ledger_id, authorized_scopes)?,
        };
        let method = canonical_text("anytime-accounting method", method)?;
        let state_root = require_hash("anytime-accounting state", state_root)?;
        let evidence_artifact = require_hash("anytime-accounting evidence", evidence_artifact)?;
        let mut canonical = Vec::new();
        push_field(&mut canonical, 0, &EVIDENCE_GRAPH_VERSION.to_le_bytes());
        push_field(&mut canonical, 1, method.as_bytes());
        push_field(&mut canonical, 2, &schema_version.to_le_bytes());
        push_field(&mut canonical, 3, &observations.to_le_bytes());
        push_hash(&mut canonical, 4, &state_root);
        push_hash(&mut canonical, 5, &evidence_artifact);
        scope_binding.encode(&mut canonical);
        let identity = fs_blake3::hash_domain(ANYTIME_ACCOUNTING_IDENTITY_DOMAIN, &canonical);
        Ok(Self {
            scope_binding,
            method,
            schema_version,
            observations,
            state_root,
            evidence_artifact,
            identity,
        })
    }

    pub fn new_for_scope(
        scope: AllocationWorkScopeId,
        method: &str,
        schema_version: u32,
        observations: u64,
        state_root: ContentHash,
        evidence_artifact: ContentHash,
    ) -> Result<Self, GraphError> {
        Self::new(
            AnytimeScopeBinding::ExactScope(scope),
            method,
            schema_version,
            observations,
            state_root,
            evidence_artifact,
        )
    }

    pub fn new_joint_ledger(
        ledger_id: ContentHash,
        authorized_scopes: Vec<AllocationWorkScopeId>,
        method: &str,
        schema_version: u32,
        observations: u64,
        state_root: ContentHash,
        evidence_artifact: ContentHash,
    ) -> Result<Self, GraphError> {
        Self::new(
            AnytimeScopeBinding::joint_ledger(ledger_id, authorized_scopes)?,
            method,
            schema_version,
            observations,
            state_root,
            evidence_artifact,
        )
    }

    #[must_use]
    pub fn scope_binding(&self) -> &AnytimeScopeBinding {
        &self.scope_binding
    }

    #[must_use]
    pub fn covers_scope(&self, scope: AllocationWorkScopeId) -> bool {
        self.scope_binding.covers_scope(scope)
    }

    #[must_use]
    pub fn joint_ledger_id(&self) -> Option<ContentHash> {
        self.scope_binding.joint_ledger_id()
    }

    #[must_use]
    pub fn method(&self) -> &str {
        &self.method
    }

    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[must_use]
    pub fn observations(&self) -> u64 {
        self.observations
    }

    #[must_use]
    pub fn state_root(&self) -> ContentHash {
        self.state_root
    }

    #[must_use]
    pub fn evidence_artifact(&self) -> ContentHash {
        self.evidence_artifact
    }

    #[must_use]
    pub fn identity(&self) -> ContentHash {
        self.identity
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WorkKind {
    Falsification,
    IndependentCheck,
    Holdout,
    Exploration,
    Reproduction,
}

impl WorkKind {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Falsification => "falsification",
            Self::IndependentCheck => "independent-check",
            Self::Holdout => "holdout",
            Self::Exploration => "exploration",
            Self::Reproduction => "reproduction",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Falsification => 1,
            Self::IndependentCheck => 2,
            Self::Holdout => 3,
            Self::Exploration => 4,
            Self::Reproduction => 5,
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Falsification => 0,
            Self::IndependentCheck => 1,
            Self::Holdout => 2,
            Self::Exploration => 3,
            Self::Reproduction => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AllocationCandidateId(ContentHash);

impl AllocationCandidateId {
    #[must_use]
    pub fn as_hash(&self) -> &ContentHash {
        &self.0
    }
}

impl core::fmt::Display for AllocationCandidateId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationCandidate {
    graph: ContentHash,
    claim: ClaimInstanceId,
    lane: ProofLaneId,
    independence_class: ContentHash,
    kind: WorkKind,
    work_artifact: ContentHash,
    scope: AllocationWorkScopeId,
    cost: u64,
    utility_weight: u32,
    doubt: DoubtProfile,
    dependence_theorem: Option<DependenceTheoremReceipt>,
    prior: ContentHash,
    correlation_class: ContentHash,
    anytime: Option<AnytimeAccountingCandidate>,
    identity: AllocationCandidateId,
}

impl AllocationCandidate {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        graph: &GraphSnapshot,
        claim: &ClaimInstance,
        charter: &LaneCharter,
        kind: WorkKind,
        work_artifact: ContentHash,
        cost: u64,
        utility_weight: u32,
        doubt: DoubtProfile,
        prior: ContentHash,
        correlation_class: ContentHash,
        anytime: Option<AnytimeAccountingCandidate>,
    ) -> Result<Self, GraphError> {
        Self::new_with_dependence_theorem(
            graph,
            claim,
            charter,
            kind,
            work_artifact,
            cost,
            utility_weight,
            doubt,
            None,
            prior,
            correlation_class,
            anytime,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_dependence_theorem(
        graph: &GraphSnapshot,
        claim: &ClaimInstance,
        charter: &LaneCharter,
        kind: WorkKind,
        work_artifact: ContentHash,
        cost: u64,
        utility_weight: u32,
        doubt: DoubtProfile,
        dependence_theorem: Option<DependenceTheoremReceipt>,
        prior: ContentHash,
        correlation_class: ContentHash,
        anytime: Option<AnytimeAccountingCandidate>,
    ) -> Result<Self, GraphError> {
        let scope = AllocationWorkScope::new(graph, claim, charter, kind, work_artifact)?;
        if cost == 0 {
            return Err(GraphError::InvalidValue {
                what: "allocation candidate cost must be nonzero",
            });
        }
        if utility_weight == 0 {
            return Err(GraphError::InvalidValue {
                what: "allocation utility weight must be nonzero",
            });
        }
        if let Some(theorem) = &dependence_theorem
            && theorem.bound_profile() != doubt
        {
            return Err(GraphError::DependenceTheoremProfileMismatch);
        }
        if let Some(accounting) = &anytime
            && !accounting.covers_scope(scope.identity())
        {
            return Err(GraphError::AnytimeScopeMismatch {
                expected: scope.identity(),
            });
        }
        let prior = require_hash("allocation prior", prior)?;
        let correlation_class = require_hash("allocation correlation class", correlation_class)?;
        let lane = scope.lane();
        let independence_class = scope.independence_class();
        let work_artifact = scope.work_artifact();
        let scope_id = scope.identity();
        let mut canonical = Vec::new();
        push_field(&mut canonical, 0, &EVIDENCE_GRAPH_VERSION.to_le_bytes());
        push_hash(&mut canonical, 1, &graph.identity);
        push_hash(&mut canonical, 2, claim.identity().as_hash());
        push_hash(&mut canonical, 3, lane.as_hash());
        push_hash(&mut canonical, 4, &independence_class);
        push_field(&mut canonical, 5, &[kind.tag()]);
        push_hash(&mut canonical, 6, &work_artifact);
        push_field(&mut canonical, 7, &cost.to_le_bytes());
        push_field(&mut canonical, 8, &utility_weight.to_le_bytes());
        doubt.encode(&mut canonical, 9);
        push_hash(&mut canonical, 10, &prior);
        push_hash(&mut canonical, 11, &correlation_class);
        match &anytime {
            None => push_field(&mut canonical, 12, &[0]),
            Some(accounting) => {
                push_field(&mut canonical, 12, &[1]);
                push_hash(&mut canonical, 13, &accounting.identity);
            }
        }
        push_hash(&mut canonical, 14, scope_id.as_hash());
        match &dependence_theorem {
            None => push_field(&mut canonical, 15, &[0]),
            Some(theorem) => {
                push_field(&mut canonical, 15, &[1]);
                push_hash(&mut canonical, 16, &theorem.identity);
            }
        }
        let identity = AllocationCandidateId(fs_blake3::hash_domain(
            ALLOCATION_CANDIDATE_IDENTITY_DOMAIN,
            &canonical,
        ));
        Ok(Self {
            graph: graph.identity,
            claim: claim.identity(),
            lane,
            independence_class,
            kind,
            work_artifact,
            scope: scope_id,
            cost,
            utility_weight,
            doubt,
            dependence_theorem,
            prior,
            correlation_class,
            anytime,
            identity,
        })
    }

    #[must_use]
    pub fn graph(&self) -> ContentHash {
        self.graph
    }

    #[must_use]
    pub fn claim(&self) -> ClaimInstanceId {
        self.claim
    }

    #[must_use]
    pub fn lane(&self) -> ProofLaneId {
        self.lane
    }

    #[must_use]
    pub fn independence_class(&self) -> ContentHash {
        self.independence_class
    }

    #[must_use]
    pub fn kind(&self) -> WorkKind {
        self.kind
    }

    #[must_use]
    pub fn work_artifact(&self) -> ContentHash {
        self.work_artifact
    }

    #[must_use]
    pub fn scope(&self) -> AllocationWorkScopeId {
        self.scope
    }

    #[must_use]
    pub fn cost(&self) -> u64 {
        self.cost
    }

    #[must_use]
    pub fn utility_weight(&self) -> u32 {
        self.utility_weight
    }

    #[must_use]
    pub fn doubt(&self) -> DoubtProfile {
        self.doubt
    }

    #[must_use]
    pub fn dependence_theorem(&self) -> Option<DependenceTheoremReceipt> {
        self.dependence_theorem
    }

    #[must_use]
    pub fn prior(&self) -> ContentHash {
        self.prior
    }

    #[must_use]
    pub fn correlation_class(&self) -> ContentHash {
        self.correlation_class
    }

    #[must_use]
    pub fn anytime(&self) -> Option<&AnytimeAccountingCandidate> {
        self.anytime.as_ref()
    }

    #[must_use]
    pub fn identity(&self) -> AllocationCandidateId {
        self.identity
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocationFloors {
    pub falsification: u64,
    pub independent_check: u64,
    pub holdout: u64,
    pub exploration: u64,
}

impl AllocationFloors {
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            falsification: 0,
            independent_check: 0,
            holdout: 0,
            exploration: 0,
        }
    }

    fn get(self, kind: WorkKind) -> u64 {
        match kind {
            WorkKind::Falsification => self.falsification,
            WorkKind::IndependentCheck => self.independent_check,
            WorkKind::Holdout => self.holdout,
            WorkKind::Exploration => self.exploration,
            WorkKind::Reproduction => 0,
        }
    }

    fn checked_sum(self) -> Option<u64> {
        self.falsification
            .checked_add(self.independent_check)?
            .checked_add(self.holdout)?
            .checked_add(self.exploration)
    }
}

/// Solver policy controlling whether allocation produces an exact optimality
/// certificate or runs in explicit heuristic no-optimality mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationSolverMode {
    /// Versioned exact branch-and-bound over the bounded candidate set.
    /// Fails closed if `max_nodes` is hit unless a feasible incumbent satisfies
    /// the certified relative optimality gap `<= max_optimality_gap_ppm`.
    ExactBranchAndBound {
        max_nodes: usize,
        max_optimality_gap_ppm: u32,
    },
    /// Explicit no-optimality heuristic mode (feasibility DFS + raw-value greedy
    /// fill). Retains a distinct policy identity and emits no optimality bound.
    HeuristicNoOptimalityClaim { max_feasibility_nodes: usize },
}

impl Default for AllocationSolverMode {
    fn default() -> Self {
        Self::ExactBranchAndBound {
            max_nodes: MAX_FEASIBILITY_SEARCH_STATES,
            max_optimality_gap_ppm: 0,
        }
    }
}

impl AllocationSolverMode {
    const fn tag(self) -> u8 {
        match self {
            Self::ExactBranchAndBound { .. } => 1,
            Self::HeuristicNoOptimalityClaim { .. } => 2,
        }
    }

    fn validate(self) -> Result<(), GraphError> {
        match self {
            Self::ExactBranchAndBound {
                max_nodes,
                max_optimality_gap_ppm,
            } => {
                if max_nodes == 0 || max_nodes > MAX_FEASIBILITY_SEARCH_STATES {
                    return Err(GraphError::InvalidValue {
                        what: "branch-and-bound node cap is outside the supported range",
                    });
                }
                if max_optimality_gap_ppm > FIXED_RATE_SCALE {
                    return Err(GraphError::InvalidRate {
                        observed: max_optimality_gap_ppm,
                    });
                }
                Ok(())
            }
            Self::HeuristicNoOptimalityClaim {
                max_feasibility_nodes,
            } => {
                if max_feasibility_nodes == 0
                    || max_feasibility_nodes > MAX_FEASIBILITY_SEARCH_STATES
                {
                    return Err(GraphError::InvalidValue {
                        what: "heuristic feasibility node cap is outside the supported range",
                    });
                }
                Ok(())
            }
        }
    }

    fn encode(self, out: &mut Vec<u8>) {
        push_field(out, 12, &[self.tag()]);
        match self {
            Self::ExactBranchAndBound {
                max_nodes,
                max_optimality_gap_ppm,
            } => {
                push_field(
                    out,
                    13,
                    &u64::try_from(max_nodes)
                        .expect("bounded node cap fits u64")
                        .to_le_bytes(),
                );
                push_field(out, 14, &max_optimality_gap_ppm.to_le_bytes());
            }
            Self::HeuristicNoOptimalityClaim {
                max_feasibility_nodes,
            } => {
                push_field(
                    out,
                    13,
                    &u64::try_from(max_feasibility_nodes)
                        .expect("bounded node cap fits u64")
                        .to_le_bytes(),
                );
            }
        }
    }
}

/// Certification status of an allocation decision's objective value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimalityStatus {
    /// Branch-and-bound exhausted or proved zero gap (`primal == dual_upper_bound`)
    /// under the declared lexicographic objective.
    ExactCertifiedOptimal,
    /// Search cap reached with a feasible incumbent whose certified outward-rounded
    /// relative optimality gap is within the policy's explicit tolerance.
    BoundedGapCertified,
    /// Explicit heuristic mode; no global optimality claim is asserted.
    HeuristicNoOptimalityClaim,
}

impl OptimalityStatus {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::ExactCertifiedOptimal => "exact-certified-optimal",
            Self::BoundedGapCertified => "bounded-gap-certified",
            Self::HeuristicNoOptimalityClaim => "heuristic-no-optimality-claim",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::ExactCertifiedOptimal => 1,
            Self::BoundedGapCertified => 2,
            Self::HeuristicNoOptimalityClaim => 3,
        }
    }
}

/// Primal/dual certificate attached to every [`AllocationDecisionCandidate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimalityCertificate {
    solver_version: u32,
    status: OptimalityStatus,
    primal_value: u128,
    dual_upper_bound: Option<u128>,
    optimality_gap_abs: Option<u128>,
    optimality_gap_ppm: Option<u32>,
    nodes_explored: usize,
    nodes_pruned: usize,
}

impl OptimalityCertificate {
    #[must_use]
    pub const fn solver_version(self) -> u32 {
        self.solver_version
    }

    #[must_use]
    pub const fn status(self) -> OptimalityStatus {
        self.status
    }

    #[must_use]
    pub const fn primal_value(self) -> u128 {
        self.primal_value
    }

    #[must_use]
    pub const fn dual_upper_bound(self) -> Option<u128> {
        self.dual_upper_bound
    }

    #[must_use]
    pub const fn optimality_gap_abs(self) -> Option<u128> {
        self.optimality_gap_abs
    }

    #[must_use]
    pub const fn optimality_gap_ppm(self) -> Option<u32> {
        self.optimality_gap_ppm
    }

    #[must_use]
    pub const fn nodes_explored(self) -> usize {
        self.nodes_explored
    }

    #[must_use]
    pub const fn nodes_pruned(self) -> usize {
        self.nodes_pruned
    }

    fn encode(self, out: &mut Vec<u8>) {
        push_field(out, 16, &self.solver_version.to_le_bytes());
        push_field(out, 17, &[self.status.tag()]);
        push_field(out, 18, &self.primal_value.to_le_bytes());
        match self.dual_upper_bound {
            None => push_field(out, 19, &[0]),
            Some(bound) => {
                push_field(out, 19, &[1]);
                push_field(out, 20, &bound.to_le_bytes());
            }
        }
        match self.optimality_gap_abs {
            None => push_field(out, 21, &[0]),
            Some(gap) => {
                push_field(out, 21, &[1]);
                push_field(out, 22, &gap.to_le_bytes());
            }
        }
        match self.optimality_gap_ppm {
            None => push_field(out, 23, &[0]),
            Some(ppm) => {
                push_field(out, 23, &[1]);
                push_field(out, 24, &ppm.to_le_bytes());
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationPolicy {
    total_budget: u64,
    no_action_reserve: u64,
    max_selections: u32,
    min_correlation_classes: u32,
    require_anytime_accounting: bool,
    floors: AllocationFloors,
    utility_model: ContentHash,
    sensitivity_artifact: ContentHash,
    solver_mode: AllocationSolverMode,
    identity: ContentHash,
}

impl AllocationPolicy {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        total_budget: u64,
        no_action_reserve: u64,
        max_selections: u32,
        min_correlation_classes: u32,
        require_anytime_accounting: bool,
        floors: AllocationFloors,
        utility_model: ContentHash,
        sensitivity_artifact: ContentHash,
    ) -> Result<Self, GraphError> {
        Self::new_with_solver_mode(
            total_budget,
            no_action_reserve,
            max_selections,
            min_correlation_classes,
            require_anytime_accounting,
            floors,
            utility_model,
            sensitivity_artifact,
            AllocationSolverMode::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_solver_mode(
        total_budget: u64,
        no_action_reserve: u64,
        max_selections: u32,
        min_correlation_classes: u32,
        require_anytime_accounting: bool,
        floors: AllocationFloors,
        utility_model: ContentHash,
        sensitivity_artifact: ContentHash,
        solver_mode: AllocationSolverMode,
    ) -> Result<Self, GraphError> {
        solver_mode.validate()?;
        if total_budget == 0 {
            return Err(GraphError::InvalidValue {
                what: "allocation budget must be nonzero",
            });
        }
        if no_action_reserve > total_budget {
            return Err(GraphError::InvalidValue {
                what: "no-action reserve exceeds total budget",
            });
        }
        if max_selections == 0
            || usize::try_from(max_selections).unwrap_or(usize::MAX) > MAX_ALLOCATION_SELECTIONS
        {
            return Err(GraphError::InvalidValue {
                what: "allocation selection cap is outside the supported range",
            });
        }
        if min_correlation_classes > max_selections {
            return Err(GraphError::InvalidValue {
                what: "correlation diversity floor exceeds selection cap",
            });
        }
        let allocatable = total_budget - no_action_reserve;
        let floor_sum = floors.checked_sum().ok_or(GraphError::ArithmeticOverflow {
            what: "floor budget",
        })?;
        if floor_sum > allocatable {
            return Err(GraphError::InvalidValue {
                what: "allocation floors exceed budget after no-action reserve",
            });
        }
        let utility_model = require_hash("allocation utility model", utility_model)?;
        let sensitivity_artifact =
            require_hash("allocation sensitivity artifact", sensitivity_artifact)?;
        let mut canonical = Vec::new();
        push_field(&mut canonical, 0, &EVIDENCE_GRAPH_VERSION.to_le_bytes());
        push_field(&mut canonical, 1, &total_budget.to_le_bytes());
        push_field(&mut canonical, 2, &no_action_reserve.to_le_bytes());
        push_field(&mut canonical, 3, &max_selections.to_le_bytes());
        push_field(&mut canonical, 4, &min_correlation_classes.to_le_bytes());
        push_field(&mut canonical, 5, &[u8::from(require_anytime_accounting)]);
        for (tag, value) in [
            (6, floors.falsification),
            (7, floors.independent_check),
            (8, floors.holdout),
            (9, floors.exploration),
        ] {
            push_field(&mut canonical, tag, &value.to_le_bytes());
        }
        push_hash(&mut canonical, 10, &utility_model);
        push_hash(&mut canonical, 11, &sensitivity_artifact);
        solver_mode.encode(&mut canonical);
        let identity = fs_blake3::hash_domain(ALLOCATION_POLICY_IDENTITY_DOMAIN, &canonical);
        Ok(Self {
            total_budget,
            no_action_reserve,
            max_selections,
            min_correlation_classes,
            require_anytime_accounting,
            floors,
            utility_model,
            sensitivity_artifact,
            solver_mode,
            identity,
        })
    }

    #[must_use]
    pub fn total_budget(&self) -> u64 {
        self.total_budget
    }

    #[must_use]
    pub fn no_action_reserve(&self) -> u64 {
        self.no_action_reserve
    }

    #[must_use]
    pub fn max_selections(&self) -> u32 {
        self.max_selections
    }

    #[must_use]
    pub fn min_correlation_classes(&self) -> u32 {
        self.min_correlation_classes
    }

    #[must_use]
    pub fn require_anytime_accounting(&self) -> bool {
        self.require_anytime_accounting
    }

    #[must_use]
    pub fn floors(&self) -> AllocationFloors {
        self.floors
    }

    #[must_use]
    pub fn utility_model(&self) -> ContentHash {
        self.utility_model
    }

    #[must_use]
    pub fn sensitivity_artifact(&self) -> ContentHash {
        self.sensitivity_artifact
    }

    #[must_use]
    pub fn solver_mode(&self) -> AllocationSolverMode {
        self.solver_mode
    }

    #[must_use]
    pub fn identity(&self) -> ContentHash {
        self.identity
    }

    fn allocatable(&self) -> u64 {
        self.total_budget - self.no_action_reserve
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocationScore {
    consequence: u64,
    doubt_envelope: DoubtEnvelope,
    attack_count: u64,
    obstruction_count: u64,
    constraint_count: u64,
    utility_weight: u32,
    weighted_value: u128,
}

impl AllocationScore {
    fn for_candidate(
        graph: &GraphSnapshot,
        candidate: &AllocationCandidate,
    ) -> Result<Self, GraphError> {
        let consequence = graph.consequence(candidate.claim)?;
        let attack_count = graph.attack_count(candidate.claim);
        let obstruction_count = graph.obstruction_count(candidate.claim);
        let constraint_count = graph.direct_constraint_count(candidate.claim);
        let unadjudicated_threats =
            attack_count
                .checked_add(obstruction_count)
                .ok_or(GraphError::ArithmeticOverflow {
                    what: "unadjudicated threat count",
                })?;
        let doubt_envelope = candidate.doubt.envelope_with_unadjudicated_threats(
            unadjudicated_threats,
            candidate.dependence_theorem.as_ref(),
        )?;
        let doubt = doubt_envelope.upper();
        let weighted_value = u128::from(consequence)
            .checked_mul(u128::from(doubt.0))
            .and_then(|value| value.checked_mul(u128::from(candidate.utility_weight)))
            .ok_or(GraphError::ArithmeticOverflow {
                what: "consequence-times-doubt score",
            })?
            / u128::from(FIXED_RATE_SCALE);
        Ok(Self {
            consequence,
            doubt_envelope,
            attack_count,
            obstruction_count,
            constraint_count,
            utility_weight: candidate.utility_weight,
            weighted_value,
        })
    }

    #[must_use]
    pub fn consequence(self) -> u64 {
        self.consequence
    }

    /// Safety-ranking upper bound of the candidate's [`DoubtEnvelope`].
    #[must_use]
    pub fn doubt(self) -> FixedRate {
        self.doubt_envelope.upper()
    }

    #[must_use]
    pub fn doubt_envelope(self) -> DoubtEnvelope {
        self.doubt_envelope
    }

    #[must_use]
    pub fn doubt_lower(self) -> FixedRate {
        self.doubt_envelope.lower()
    }

    #[must_use]
    pub fn doubt_upper(self) -> FixedRate {
        self.doubt_envelope.upper()
    }

    #[must_use]
    pub fn attack_count(self) -> u64 {
        self.attack_count
    }

    #[must_use]
    pub fn obstruction_count(self) -> u64 {
        self.obstruction_count
    }

    #[must_use]
    pub fn constraint_count(self) -> u64 {
        self.constraint_count
    }

    #[must_use]
    pub fn utility_weight(self) -> u32 {
        self.utility_weight
    }

    #[must_use]
    pub fn weighted_value(self) -> u128 {
        self.weighted_value
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanningPass {
    InputValidation,
    Feasibility,
    Floor(WorkKind),
    Ranking,
    Finalization,
}

impl PlanningPass {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::InputValidation => "input-validation",
            Self::Feasibility => "feasibility",
            Self::Floor(WorkKind::Falsification) => "falsification-floor",
            Self::Floor(WorkKind::IndependentCheck) => "independent-check-floor",
            Self::Floor(WorkKind::Holdout) => "holdout-floor",
            Self::Floor(WorkKind::Exploration) => "exploration-floor",
            Self::Floor(WorkKind::Reproduction) => "reproduction-floor",
            Self::Ranking => "ranking",
            Self::Finalization => "finalization",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankedAllocationCandidate {
    candidate: AllocationCandidateId,
    scope: AllocationWorkScopeId,
    claim: ClaimInstanceId,
    kind: WorkKind,
    lane: ProofLaneId,
    independence_class: ContentHash,
    correlation_class: ContentHash,
    work_artifact: ContentHash,
    cost: u64,
    doubt_profile: DoubtProfile,
    dependence_theorem: Option<DependenceTheoremReceipt>,
    prior: ContentHash,
    anytime_state: Option<AnytimeAccountingCandidate>,
    score: AllocationScore,
    selected: bool,
}

impl RankedAllocationCandidate {
    #[must_use]
    pub fn candidate(&self) -> AllocationCandidateId {
        self.candidate
    }

    #[must_use]
    pub fn scope(&self) -> AllocationWorkScopeId {
        self.scope
    }

    #[must_use]
    pub fn claim(&self) -> ClaimInstanceId {
        self.claim
    }

    #[must_use]
    pub fn kind(&self) -> WorkKind {
        self.kind
    }

    #[must_use]
    pub fn lane(&self) -> ProofLaneId {
        self.lane
    }

    #[must_use]
    pub fn independence_class(&self) -> ContentHash {
        self.independence_class
    }

    #[must_use]
    pub fn correlation_class(&self) -> ContentHash {
        self.correlation_class
    }

    #[must_use]
    pub fn work_artifact(&self) -> ContentHash {
        self.work_artifact
    }

    #[must_use]
    pub fn cost(&self) -> u64 {
        self.cost
    }

    #[must_use]
    pub fn doubt_profile(&self) -> DoubtProfile {
        self.doubt_profile
    }

    #[must_use]
    pub fn dependence_theorem(&self) -> Option<DependenceTheoremReceipt> {
        self.dependence_theorem
    }

    #[must_use]
    pub fn prior(&self) -> ContentHash {
        self.prior
    }

    #[must_use]
    pub fn anytime_accounting(&self) -> Option<ContentHash> {
        self.anytime_state
            .as_ref()
            .map(AnytimeAccountingCandidate::identity)
    }

    #[must_use]
    pub fn anytime_state(&self) -> Option<&AnytimeAccountingCandidate> {
        self.anytime_state.as_ref()
    }

    #[must_use]
    pub fn score(&self) -> AllocationScore {
        self.score
    }

    #[must_use]
    pub fn selected(&self) -> bool {
        self.selected
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationReservationCandidate {
    candidate: AllocationCandidateId,
    scope: AllocationWorkScopeId,
    claim: ClaimInstanceId,
    lane: ProofLaneId,
    independence_class: ContentHash,
    correlation_class: ContentHash,
    kind: WorkKind,
    work_artifact: ContentHash,
    cost: u64,
    doubt_profile: DoubtProfile,
    dependence_theorem: Option<DependenceTheoremReceipt>,
    prior: ContentHash,
    anytime_state: Option<AnytimeAccountingCandidate>,
    score: AllocationScore,
}

impl AllocationReservationCandidate {
    #[must_use]
    pub fn candidate(&self) -> AllocationCandidateId {
        self.candidate
    }

    #[must_use]
    pub fn scope(&self) -> AllocationWorkScopeId {
        self.scope
    }

    #[must_use]
    pub fn claim(&self) -> ClaimInstanceId {
        self.claim
    }

    #[must_use]
    pub fn lane(&self) -> ProofLaneId {
        self.lane
    }

    #[must_use]
    pub fn independence_class(&self) -> ContentHash {
        self.independence_class
    }

    #[must_use]
    pub fn correlation_class(&self) -> ContentHash {
        self.correlation_class
    }

    #[must_use]
    pub fn kind(&self) -> WorkKind {
        self.kind
    }

    #[must_use]
    pub fn work_artifact(&self) -> ContentHash {
        self.work_artifact
    }

    #[must_use]
    pub fn cost(&self) -> u64 {
        self.cost
    }

    #[must_use]
    pub fn doubt_profile(&self) -> DoubtProfile {
        self.doubt_profile
    }

    #[must_use]
    pub fn dependence_theorem(&self) -> Option<DependenceTheoremReceipt> {
        self.dependence_theorem
    }

    #[must_use]
    pub fn prior(&self) -> ContentHash {
        self.prior
    }

    #[must_use]
    pub fn anytime_accounting(&self) -> Option<ContentHash> {
        self.anytime_state
            .as_ref()
            .map(AnytimeAccountingCandidate::identity)
    }

    #[must_use]
    pub fn anytime_state(&self) -> Option<&AnytimeAccountingCandidate> {
        self.anytime_state.as_ref()
    }

    #[must_use]
    pub fn score(&self) -> AllocationScore {
        self.score
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationDecisionCandidate {
    graph: ContentHash,
    policy: ContentHash,
    utility_model: ContentHash,
    sensitivity_artifact: ContentHash,
    ranked: Vec<RankedAllocationCandidate>,
    selected: Vec<AllocationReservationCandidate>,
    used_budget: u64,
    no_action_reserve: u64,
    unused_allocatable_budget: u64,
    unallocated_budget: u64,
    no_action_selected: bool,
    optimality_certificate: OptimalityCertificate,
    identity: ContentHash,
}

impl AllocationDecisionCandidate {
    #[must_use]
    pub fn graph(&self) -> ContentHash {
        self.graph
    }

    #[must_use]
    pub fn policy(&self) -> ContentHash {
        self.policy
    }

    #[must_use]
    pub fn utility_model(&self) -> ContentHash {
        self.utility_model
    }

    #[must_use]
    pub fn sensitivity_artifact(&self) -> ContentHash {
        self.sensitivity_artifact
    }

    #[must_use]
    pub fn ranked(&self) -> &[RankedAllocationCandidate] {
        &self.ranked
    }

    #[must_use]
    pub fn selected(&self) -> &[AllocationReservationCandidate] {
        &self.selected
    }

    #[must_use]
    pub fn used_budget(&self) -> u64 {
        self.used_budget
    }

    #[must_use]
    pub fn no_action_reserve(&self) -> u64 {
        self.no_action_reserve
    }

    #[must_use]
    pub fn unused_allocatable_budget(&self) -> u64 {
        self.unused_allocatable_budget
    }

    #[must_use]
    pub fn unallocated_budget(&self) -> u64 {
        self.unallocated_budget
    }

    #[must_use]
    pub fn no_action_selected(&self) -> bool {
        self.no_action_selected
    }

    #[must_use]
    pub fn optimality_certificate(&self) -> OptimalityCertificate {
        self.optimality_certificate
    }

    #[must_use]
    pub fn identity(&self) -> ContentHash {
        self.identity
    }
}

#[derive(Clone, Default)]
struct SelectionState {
    selected: BTreeSet<usize>,
    scopes: BTreeSet<AllocationWorkScopeId>,
    lanes: BTreeSet<ProofLaneId>,
    independence_classes: BTreeSet<ContentHash>,
    correlation_classes: BTreeSet<ContentHash>,
    exact_anytime_state_roots: BTreeSet<ContentHash>,
    exact_anytime_identities: BTreeSet<ContentHash>,
    joint_anytime_state_roots: BTreeMap<ContentHash, ContentHash>,
    kind_spend: [u64; 5],
    used: u64,
    total_value: u128,
}

impl SelectionState {
    fn can_select(&self, candidate: &AllocationCandidate, policy: &AllocationPolicy) -> bool {
        if self.selected.len()
            >= usize::try_from(policy.max_selections).unwrap_or(MAX_ALLOCATION_SELECTIONS)
        {
            return false;
        }
        if self.scopes.contains(&candidate.scope)
            || self.lanes.contains(&candidate.lane)
            || self
                .independence_classes
                .contains(&candidate.independence_class)
            || self
                .correlation_classes
                .contains(&candidate.correlation_class)
        {
            return false;
        }
        if let Some(accounting) = &candidate.anytime {
            let state_root = accounting.state_root();
            match accounting.scope_binding() {
                AnytimeScopeBinding::ExactScope(_) => {
                    if self.exact_anytime_state_roots.contains(&state_root)
                        || self.joint_anytime_state_roots.contains_key(&state_root)
                        || self
                            .exact_anytime_identities
                            .contains(&accounting.identity())
                    {
                        return false;
                    }
                }
                AnytimeScopeBinding::JointSpendingLedger { .. } => {
                    if self.exact_anytime_state_roots.contains(&state_root) {
                        return false;
                    }
                    if let Some(existing_id) = self.joint_anytime_state_roots.get(&state_root)
                        && *existing_id != accounting.identity()
                    {
                        return false;
                    }
                }
            }
        }
        self.used
            .checked_add(candidate.cost)
            .is_some_and(|needed| needed <= policy.allocatable())
    }

    fn select(
        &mut self,
        index: usize,
        candidate: &AllocationCandidate,
        value: u128,
    ) -> Result<(), GraphError> {
        self.used =
            self.used
                .checked_add(candidate.cost)
                .ok_or(GraphError::ArithmeticOverflow {
                    what: "selected allocation budget",
                })?;
        self.total_value =
            self.total_value
                .checked_add(value)
                .ok_or(GraphError::ArithmeticOverflow {
                    what: "selected allocation value",
                })?;
        let spend = &mut self.kind_spend[candidate.kind.index()];
        *spend = spend
            .checked_add(candidate.cost)
            .ok_or(GraphError::ArithmeticOverflow {
                what: "allocation floor spend",
            })?;
        self.selected.insert(index);
        self.scopes.insert(candidate.scope);
        self.lanes.insert(candidate.lane);
        self.independence_classes
            .insert(candidate.independence_class);
        self.correlation_classes.insert(candidate.correlation_class);
        if let Some(accounting) = &candidate.anytime {
            let state_root = accounting.state_root();
            match accounting.scope_binding() {
                AnytimeScopeBinding::ExactScope(_) => {
                    self.exact_anytime_state_roots.insert(state_root);
                    self.exact_anytime_identities.insert(accounting.identity());
                }
                AnytimeScopeBinding::JointSpendingLedger { .. } => {
                    self.joint_anytime_state_roots
                        .insert(state_root, accounting.identity());
                }
            }
        }
        Ok(())
    }

    fn selected_for_kind(&self, kind: WorkKind) -> u64 {
        self.kind_spend[kind.index()]
    }

    fn meets_requirements(&self, policy: &AllocationPolicy) -> bool {
        [
            WorkKind::Falsification,
            WorkKind::IndependentCheck,
            WorkKind::Holdout,
            WorkKind::Exploration,
        ]
        .into_iter()
        .all(|kind| self.selected_for_kind(kind) >= policy.floors.get(kind))
            && u32::try_from(self.correlation_classes.len()).unwrap_or(u32::MAX)
                >= policy.min_correlation_classes
    }

    fn progress_key(&self, policy: &AllocationPolicy) -> (u64, u32, usize) {
        let floor_progress = [
            WorkKind::Falsification,
            WorkKind::IndependentCheck,
            WorkKind::Holdout,
            WorkKind::Exploration,
        ]
        .into_iter()
        .map(|kind| self.selected_for_kind(kind).min(policy.floors.get(kind)))
        .fold(0u64, u64::saturating_add);
        let diversity = u32::try_from(self.correlation_classes.len())
            .unwrap_or(u32::MAX)
            .min(policy.min_correlation_classes);
        (floor_progress, diversity, self.selected.len())
    }

    fn sorted_candidate_ids(
        &self,
        candidates: &[AllocationCandidate],
    ) -> Vec<AllocationCandidateId> {
        let mut ids = self
            .selected
            .iter()
            .map(|&idx| candidates[idx].identity)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        ids
    }

    fn is_strictly_better_than(&self, other: &Self, candidates: &[AllocationCandidate]) -> bool {
        if self.total_value != other.total_value {
            return self.total_value > other.total_value;
        }
        if self.used != other.used {
            return self.used < other.used;
        }
        if self.selected.len() != other.selected.len() {
            return self.selected.len() < other.selected.len();
        }
        self.sorted_candidate_ids(candidates) < other.sorted_candidate_ids(candidates)
    }
}

/// Exact overflow-free 128x64 -> 192-bit unsigned multiplication `(hi, lo)`.
const fn mul_u128_u64(a: u128, b: u64) -> (u64, u128) {
    let a_lo = (a as u64) as u128;
    let a_hi = a >> 64;
    let b128 = b as u128;
    let p0 = a_lo * b128;
    let p1 = a_hi * b128;
    let mid = (p0 >> 64) + (p1 & 0xffff_ffff_ffff_ffff);
    let lo = (p0 & 0xffff_ffff_ffff_ffff) | ((mid & 0xffff_ffff_ffff_ffff) << 64);
    let hi = ((p1 >> 64) + (mid >> 64)) as u64;
    (hi, lo)
}

/// Exact overflow-free comparison of rational efficiency ratios `v1 / c1` vs `v2 / c2`.
fn cmp_value_per_cost(v1: u128, c1: u64, v2: u128, c2: u64) -> core::cmp::Ordering {
    mul_u128_u64(v1, c2).cmp(&mul_u128_u64(v2, c1))
}

/// Exact overflow-free `ceil(v * num / den)` for `0 <= num < den` (`den > 0`).
const fn ceil_mul_div_u128(v: u128, num: u64, den: u64) -> u128 {
    let d = den as u128;
    let n = num as u128;
    let q = v / d;
    let r = v % d;
    let frac = (r * n).div_ceil(d);
    q * n + frac
}

/// Exact overflow-free outward-rounded relative optimality gap in parts-per-million:
/// `ceil(gap_abs * FIXED_RATE_SCALE / dual_ub)` clamped to `[0, FIXED_RATE_SCALE]`.
fn outward_gap_ppm(gap_abs: u128, dual_ub: u128) -> u32 {
    if gap_abs == 0 || dual_ub == 0 {
        return 0;
    }
    if gap_abs >= dual_ub {
        return FIXED_RATE_SCALE;
    }
    let target = mul_u128_u64(gap_abs, u64::from(FIXED_RATE_SCALE));
    let mut lo = 0u32;
    let mut hi = FIXED_RATE_SCALE;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if mul_u128_u64(dual_ub, u64::from(mid)) >= target {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

fn validate_anytime_non_replay(candidates: &[AllocationCandidate]) -> Result<(), GraphError> {
    enum SeenState {
        Exact {
            scope: AllocationWorkScopeId,
            identity: ContentHash,
        },
        Joint {
            identity: ContentHash,
            ledger_id: ContentHash,
        },
    }
    let mut seen_state_roots = BTreeMap::<ContentHash, SeenState>::new();
    let mut seen_ledgers = BTreeMap::<ContentHash, ContentHash>::new();

    for candidate in candidates {
        let Some(accounting) = &candidate.anytime else {
            continue;
        };
        if !accounting.covers_scope(candidate.scope) {
            return Err(GraphError::AnytimeScopeMismatch {
                expected: candidate.scope,
            });
        }
        let state_root = accounting.state_root();
        match accounting.scope_binding() {
            AnytimeScopeBinding::ExactScope(_) => {
                if let Some(prev) = seen_state_roots.get(&state_root) {
                    match prev {
                        SeenState::Exact { scope, identity }
                            if *scope == candidate.scope && *identity == accounting.identity() => {}
                        _ => {
                            return Err(GraphError::AnytimeStateReplay { state_root });
                        }
                    }
                } else {
                    seen_state_roots.insert(
                        state_root,
                        SeenState::Exact {
                            scope: candidate.scope,
                            identity: accounting.identity(),
                        },
                    );
                }
            }
            AnytimeScopeBinding::JointSpendingLedger { ledger_id, .. } => {
                if let Some(prev_id) = seen_ledgers.get(ledger_id) {
                    if *prev_id != accounting.identity() {
                        return Err(GraphError::AnytimeStateReplay { state_root });
                    }
                } else {
                    seen_ledgers.insert(*ledger_id, accounting.identity());
                }
                if let Some(prev) = seen_state_roots.get(&state_root) {
                    match prev {
                        SeenState::Joint {
                            identity,
                            ledger_id: prev_ledger,
                        } if *identity == accounting.identity() && *prev_ledger == *ledger_id => {}
                        _ => {
                            return Err(GraphError::AnytimeStateReplay { state_root });
                        }
                    }
                } else {
                    seen_state_roots.insert(
                        state_root,
                        SeenState::Joint {
                            identity: accounting.identity(),
                            ledger_id: *ledger_id,
                        },
                    );
                }
            }
        }
    }
    Ok(())
}

fn precheck_raw_feasibility(
    policy: &AllocationPolicy,
    candidates: &[AllocationCandidate],
) -> Result<(), GraphError> {
    for kind in [
        WorkKind::Falsification,
        WorkKind::IndependentCheck,
        WorkKind::Holdout,
        WorkKind::Exploration,
    ] {
        let required = policy.floors.get(kind);
        if required == 0 {
            continue;
        }
        let available = candidates
            .iter()
            .filter(|candidate| candidate.kind == kind)
            .fold(0u64, |sum, candidate| {
                sum.saturating_add(candidate.cost).min(required)
            });
        if available < required {
            return Err(GraphError::FloorUnsatisfied {
                kind,
                required,
                selected: available,
            });
        }
    }
    let available_classes = candidates
        .iter()
        .map(|candidate| candidate.correlation_class)
        .collect::<BTreeSet<_>>()
        .len();
    let available_classes = u32::try_from(available_classes).unwrap_or(u32::MAX);
    if available_classes < policy.min_correlation_classes {
        return Err(GraphError::DiversityFloorUnsatisfied {
            required: policy.min_correlation_classes,
            selected: available_classes,
        });
    }
    Ok(())
}

/// Compute a provably admissible upper bound for any feasible completion of
/// `state` using candidates from `order[position..]`. Returns `None` if a sound
/// necessary feasibility condition already fails (so the subtree is infeasible).
fn admissible_completion_upper_bound(
    state: &SelectionState,
    position: usize,
    order: &[usize],
    candidates: &[AllocationCandidate],
    scores_by_index: &[AllocationScore],
    policy: &AllocationPolicy,
) -> Option<u128> {
    let allocatable = policy.allocatable();
    let rem_budget = allocatable.saturating_sub(state.used);
    let max_sel = usize::try_from(policy.max_selections).unwrap_or(MAX_ALLOCATION_SELECTIONS);
    let rem_slots = max_sel.saturating_sub(state.selected.len());

    let mut rem_kind_cost = [0u64; 5];
    let mut rem_corr_classes = BTreeSet::<ContentHash>::new();
    let mut lane_max = BTreeMap::<ProofLaneId, u128>::new();
    let mut indep_max = BTreeMap::<ContentHash, u128>::new();
    let mut corr_max = BTreeMap::<ContentHash, u128>::new();

    // Exact 1-constraint fractional knapsack LP over individually-compatible
    // positive-value items (order is already sorted by value/cost descending).
    let mut frac_budget_left = rem_budget;
    let mut ub_budget = 0u128;

    for &idx in &order[position..] {
        let candidate = &candidates[idx];
        if !state.can_select(candidate, policy) {
            continue;
        }
        rem_kind_cost[candidate.kind.index()] =
            rem_kind_cost[candidate.kind.index()].saturating_add(candidate.cost);
        rem_corr_classes.insert(candidate.correlation_class);

        let val = scores_by_index[idx].weighted_value;
        if val > 0 {
            lane_max
                .entry(candidate.lane)
                .and_modify(|cur| *cur = (*cur).max(val))
                .or_insert(val);
            indep_max
                .entry(candidate.independence_class)
                .and_modify(|cur| *cur = (*cur).max(val))
                .or_insert(val);
            corr_max
                .entry(candidate.correlation_class)
                .and_modify(|cur| *cur = (*cur).max(val))
                .or_insert(val);

            if frac_budget_left > 0 {
                if candidate.cost <= frac_budget_left {
                    ub_budget = ub_budget.saturating_add(val);
                    frac_budget_left -= candidate.cost;
                } else {
                    let frac_val = ceil_mul_div_u128(val, frac_budget_left, candidate.cost);
                    ub_budget = ub_budget.saturating_add(frac_val);
                    frac_budget_left = 0;
                }
            }
        }
    }

    let mut total_floor_deficit = 0u64;
    for kind in [
        WorkKind::Falsification,
        WorkKind::IndependentCheck,
        WorkKind::Holdout,
        WorkKind::Exploration,
    ] {
        let required = policy.floors.get(kind);
        let selected = state.selected_for_kind(kind);
        if selected < required {
            let deficit = required - selected;
            if rem_kind_cost[kind.index()] < deficit {
                return None;
            }
            total_floor_deficit = total_floor_deficit.saturating_add(deficit);
        }
    }
    if total_floor_deficit > rem_budget {
        return None;
    }

    let current_corr = u32::try_from(state.correlation_classes.len()).unwrap_or(u32::MAX);
    let missing_corr = policy.min_correlation_classes.saturating_sub(current_corr);
    if missing_corr > 0 {
        let avail_corr = u32::try_from(rem_corr_classes.len()).unwrap_or(u32::MAX);
        if avail_corr < missing_corr || u32::try_from(rem_slots).unwrap_or(u32::MAX) < missing_corr
        {
            return None;
        }
    }

    if rem_slots == 0 || rem_budget == 0 {
        return Some(state.total_value);
    }

    let mut lane_vals = lane_max.into_values().collect::<Vec<_>>();
    lane_vals.sort_unstable_by(|a, b| b.cmp(a));
    let ub_card = lane_vals
        .iter()
        .take(rem_slots)
        .copied()
        .fold(0u128, u128::saturating_add);
    let ub_lane = lane_vals.into_iter().fold(0u128, u128::saturating_add);
    let ub_indep = indep_max.into_values().fold(0u128, u128::saturating_add);
    let ub_corr = corr_max.into_values().fold(0u128, u128::saturating_add);

    let extra_ub = ub_budget
        .min(ub_card)
        .min(ub_lane)
        .min(ub_indep)
        .min(ub_corr);
    Some(state.total_value.saturating_add(extra_ub))
}

fn can_prune_by_incumbent(state: &SelectionState, ub: u128, incumbent: &SelectionState) -> bool {
    if ub < incumbent.total_value {
        return true;
    }
    if ub == incumbent.total_value {
        if state.used > incumbent.used {
            return true;
        }
        if state.used == incumbent.used && state.selected.len() > incumbent.selected.len() {
            return true;
        }
    }
    false
}

fn infeasible_error_from_progress(
    policy: &AllocationPolicy,
    best_progress: &SelectionState,
) -> GraphError {
    for kind in [
        WorkKind::Falsification,
        WorkKind::IndependentCheck,
        WorkKind::Holdout,
        WorkKind::Exploration,
    ] {
        let required = policy.floors.get(kind);
        let selected = best_progress.selected_for_kind(kind);
        if selected < required {
            return GraphError::FloorUnsatisfied {
                kind,
                required,
                selected,
            };
        }
    }
    GraphError::DiversityFloorUnsatisfied {
        required: policy.min_correlation_classes,
        selected: u32::try_from(best_progress.correlation_classes.len()).unwrap_or(u32::MAX),
    }
}

#[allow(clippy::too_many_lines)]
fn solve_exact_branch_and_bound<F>(
    policy: &AllocationPolicy,
    candidates: &[AllocationCandidate],
    scores_by_index: &[AllocationScore],
    max_nodes: usize,
    max_optimality_gap_ppm: u32,
    cancelled: &mut F,
) -> Result<(SelectionState, OptimalityCertificate), GraphError>
where
    F: FnMut(PlanningPass) -> bool,
{
    if cancelled(PlanningPass::Feasibility) {
        return Err(GraphError::Cancelled {
            pass: PlanningPass::Feasibility,
        });
    }
    precheck_raw_feasibility(policy, candidates)?;

    let mut order = (0..candidates.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| {
        let va = scores_by_index[a].weighted_value;
        let vb = scores_by_index[b].weighted_value;
        (vb > 0)
            .cmp(&(va > 0))
            .then_with(|| cmp_value_per_cost(vb, candidates[b].cost, va, candidates[a].cost))
            .then_with(|| vb.cmp(&va))
            .then_with(|| candidates[a].cost.cmp(&candidates[b].cost))
            .then_with(|| candidates[a].identity.cmp(&candidates[b].identity))
    });

    if cancelled(PlanningPass::Ranking) {
        return Err(GraphError::Cancelled {
            pass: PlanningPass::Ranking,
        });
    }

    let root = SelectionState::default();
    let Some(root_ub) =
        admissible_completion_upper_bound(&root, 0, &order, candidates, scores_by_index, policy)
    else {
        return Err(infeasible_error_from_progress(policy, &root));
    };

    let mut stack = vec![(0usize, root, root_ub)];
    let mut best_feasible: Option<SelectionState> = None;
    let mut best_progress = SelectionState::default();
    let mut explored = 0usize;
    let mut pruned = 0usize;
    let mut cap_hit = false;

    while let Some((position, state, node_ub)) = stack.pop() {
        if let Some(incumbent) = &best_feasible
            && can_prune_by_incumbent(&state, node_ub, incumbent)
        {
            pruned += 1;
            continue;
        }
        if explored == max_nodes {
            stack.push((position, state, node_ub));
            cap_hit = true;
            break;
        }
        explored += 1;
        let active_pass = if best_feasible.is_none() {
            PlanningPass::Feasibility
        } else {
            PlanningPass::Ranking
        };
        if cancelled(active_pass) {
            return Err(GraphError::Cancelled { pass: active_pass });
        }

        if state.progress_key(policy) > best_progress.progress_key(policy) {
            best_progress.clone_from(&state);
        }
        let meets_now = state.meets_requirements(policy);
        if meets_now {
            let improved = match &best_feasible {
                None => true,
                Some(incumbent) => state.is_strictly_better_than(incumbent, candidates),
            };
            if improved {
                best_feasible = Some(state.clone());
            }
            if let Some(incumbent) = &best_feasible
                && (node_ub < incumbent.total_value
                    || (node_ub == incumbent.total_value && state.used >= incumbent.used))
            {
                // `state` itself was just evaluated above, and every strict extension
                // adds at least one positive-cost item (strictly higher `used`) with
                // value <= `node_ub <= incumbent.total_value`, so no extension can win.
                pruned += 1;
                continue;
            }
        }

        let Some(&cand_idx) = order.get(position) else {
            continue;
        };
        let candidate = &candidates[cand_idx];
        let val = scores_by_index[cand_idx].weighted_value;

        // Exclude branch pushed first (explored after include branch under LIFO).
        if let Some(excl_ub) = admissible_completion_upper_bound(
            &state,
            position + 1,
            &order,
            candidates,
            scores_by_index,
            policy,
        ) {
            if best_feasible
                .as_ref()
                .is_some_and(|inc| can_prune_by_incumbent(&state, excl_ub, inc))
            {
                pruned += 1;
            } else {
                stack.push((position + 1, state.clone(), excl_ub));
            }
        } else {
            pruned += 1;
        }

        // Include branch: skip zero-value candidate once floors & diversity are already met
        // (positive cost strictly worsens the lexicographic objective).
        let should_try_include = (val > 0 || !meets_now) && state.can_select(candidate, policy);
        if should_try_include {
            let mut included = state;
            included.select(cand_idx, candidate, val)?;
            if included.progress_key(policy) > best_progress.progress_key(policy) {
                best_progress.clone_from(&included);
            }
            if let Some(incl_ub) = admissible_completion_upper_bound(
                &included,
                position + 1,
                &order,
                candidates,
                scores_by_index,
                policy,
            ) {
                if best_feasible
                    .as_ref()
                    .is_some_and(|inc| can_prune_by_incumbent(&included, incl_ub, inc))
                {
                    pruned += 1;
                } else {
                    stack.push((position + 1, included, incl_ub));
                }
            } else {
                pruned += 1;
            }
        }
    }

    if cap_hit {
        let Some(incumbent) = best_feasible else {
            return Err(GraphError::FeasibilitySearchLimit {
                explored,
                cap: max_nodes,
            });
        };
        let mut global_dual_ub = incumbent.total_value;
        let mut has_unpruned_tie = false;
        for (_, st, ub) in &stack {
            global_dual_ub = global_dual_ub.max(*ub);
            if *ub == incumbent.total_value && !can_prune_by_incumbent(st, *ub, &incumbent) {
                has_unpruned_tie = true;
            }
        }
        let gap_abs = global_dual_ub.saturating_sub(incumbent.total_value);
        let gap_ppm = outward_gap_ppm(gap_abs, global_dual_ub);
        if gap_ppm > max_optimality_gap_ppm
            || (gap_abs == 0 && has_unpruned_tie && max_optimality_gap_ppm == 0)
        {
            return Err(GraphError::OptimalityGapExceeded {
                explored,
                cap: max_nodes,
                primal_value: incumbent.total_value,
                dual_upper_bound: global_dual_ub,
                gap_ppm,
                max_gap_ppm: max_optimality_gap_ppm,
            });
        }
        let status = if gap_abs == 0 && !has_unpruned_tie {
            OptimalityStatus::ExactCertifiedOptimal
        } else {
            OptimalityStatus::BoundedGapCertified
        };
        let cert = OptimalityCertificate {
            solver_version: ALLOCATION_SOLVER_VERSION,
            status,
            primal_value: incumbent.total_value,
            dual_upper_bound: Some(global_dual_ub),
            optimality_gap_abs: Some(gap_abs),
            optimality_gap_ppm: Some(gap_ppm),
            nodes_explored: explored,
            nodes_pruned: pruned,
        };
        return Ok((incumbent, cert));
    }

    let Some(incumbent) = best_feasible else {
        return Err(infeasible_error_from_progress(policy, &best_progress));
    };
    let cert = OptimalityCertificate {
        solver_version: ALLOCATION_SOLVER_VERSION,
        status: OptimalityStatus::ExactCertifiedOptimal,
        primal_value: incumbent.total_value,
        dual_upper_bound: Some(incumbent.total_value),
        optimality_gap_abs: Some(0),
        optimality_gap_ppm: Some(0),
        nodes_explored: explored,
        nodes_pruned: pruned,
    };
    Ok((incumbent, cert))
}

fn solve_heuristic_no_optimality<F>(
    policy: &AllocationPolicy,
    candidates: &[AllocationCandidate],
    scored: &[(usize, AllocationScore)],
    max_feasibility_nodes: usize,
    cancelled: &mut F,
) -> Result<(SelectionState, OptimalityCertificate), GraphError>
where
    F: FnMut(PlanningPass) -> bool,
{
    precheck_raw_feasibility(policy, candidates)?;
    let mut stack = vec![(0usize, SelectionState::default())];
    let mut best_progress = SelectionState::default();
    let mut explored = 0usize;
    let mut feasible: Option<SelectionState> = None;
    while let Some((position, state)) = stack.pop() {
        if explored == max_feasibility_nodes {
            return Err(GraphError::FeasibilitySearchLimit {
                explored,
                cap: max_feasibility_nodes,
            });
        }
        explored += 1;
        if cancelled(PlanningPass::Feasibility) {
            return Err(GraphError::Cancelled {
                pass: PlanningPass::Feasibility,
            });
        }
        if state.progress_key(policy) > best_progress.progress_key(policy) {
            best_progress.clone_from(&state);
        }
        if state.meets_requirements(policy) {
            feasible = Some(state);
            break;
        }
        let Some((index, score)) = scored.get(position) else {
            continue;
        };
        let candidate = &candidates[*index];
        let included = if state.can_select(candidate, policy) {
            let mut included = state.clone();
            included.select(*index, candidate, score.weighted_value)?;
            Some(included)
        } else {
            None
        };
        stack.push((position + 1, state));
        if let Some(included) = included {
            stack.push((position + 1, included));
        }
    }

    let Some(mut state) = feasible else {
        return Err(infeasible_error_from_progress(policy, &best_progress));
    };

    for (index, score) in scored {
        if score.weighted_value == 0 {
            continue;
        }
        let candidate = &candidates[*index];
        if state.can_select(candidate, policy) {
            state.select(*index, candidate, score.weighted_value)?;
        }
        if cancelled(PlanningPass::Ranking) {
            return Err(GraphError::Cancelled {
                pass: PlanningPass::Ranking,
            });
        }
    }

    let cert = OptimalityCertificate {
        solver_version: ALLOCATION_SOLVER_VERSION,
        status: OptimalityStatus::HeuristicNoOptimalityClaim,
        primal_value: state.total_value,
        dual_upper_bound: None,
        optimality_gap_abs: None,
        optimality_gap_ppm: None,
        nodes_explored: explored,
        nodes_pruned: 0,
    };
    Ok((state, cert))
}

pub fn plan_allocations(
    graph: &GraphSnapshot,
    policy: &AllocationPolicy,
    candidates: &[AllocationCandidate],
) -> Result<AllocationDecisionCandidate, GraphError> {
    plan_allocations_with_cancel(graph, policy, candidates, |_| false)
}

#[allow(clippy::too_many_lines)]
pub fn plan_allocations_with_cancel<F>(
    graph: &GraphSnapshot,
    policy: &AllocationPolicy,
    candidates: &[AllocationCandidate],
    mut cancelled: F,
) -> Result<AllocationDecisionCandidate, GraphError>
where
    F: FnMut(PlanningPass) -> bool,
{
    if cancelled(PlanningPass::InputValidation) {
        return Err(GraphError::Cancelled {
            pass: PlanningPass::InputValidation,
        });
    }
    if candidates.len() > MAX_ALLOCATION_CANDIDATES {
        return Err(GraphError::TooLarge {
            what: "allocation candidates",
            observed: candidates.len(),
            cap: MAX_ALLOCATION_CANDIDATES,
        });
    }
    let mut seen = BTreeSet::new();
    let mut scores_by_index = Vec::with_capacity(candidates.len());
    let mut scored = Vec::with_capacity(candidates.len());
    for (index, candidate) in candidates.iter().enumerate() {
        if candidate.graph != graph.identity {
            return Err(GraphError::SnapshotMismatch);
        }
        if !seen.insert(candidate.identity) {
            return Err(GraphError::DuplicateCandidate {
                identity: candidate.identity,
            });
        }
        if policy.require_anytime_accounting && candidate.anytime.is_none() {
            return Err(GraphError::AnytimeAccountingRequired {
                candidate: candidate.identity,
            });
        }
        let score = AllocationScore::for_candidate(graph, candidate)?;
        scores_by_index.push(score);
        scored.push((index, score));
        if cancelled(PlanningPass::InputValidation) {
            return Err(GraphError::Cancelled {
                pass: PlanningPass::InputValidation,
            });
        }
    }
    validate_anytime_non_replay(candidates)?;

    scored.sort_by(|(left_index, left_score), (right_index, right_score)| {
        right_score
            .weighted_value
            .cmp(&left_score.weighted_value)
            .then_with(|| {
                candidates[*left_index]
                    .identity
                    .cmp(&candidates[*right_index].identity)
            })
    });

    for kind in [
        WorkKind::Falsification,
        WorkKind::IndependentCheck,
        WorkKind::Holdout,
        WorkKind::Exploration,
    ] {
        if policy.floors.get(kind) > 0 && cancelled(PlanningPass::Floor(kind)) {
            return Err(GraphError::Cancelled {
                pass: PlanningPass::Floor(kind),
            });
        }
    }

    let (state, optimality_certificate) = match policy.solver_mode {
        AllocationSolverMode::ExactBranchAndBound {
            max_nodes,
            max_optimality_gap_ppm,
        } => solve_exact_branch_and_bound(
            policy,
            candidates,
            &scores_by_index,
            max_nodes,
            max_optimality_gap_ppm,
            &mut cancelled,
        )?,
        AllocationSolverMode::HeuristicNoOptimalityClaim {
            max_feasibility_nodes,
        } => solve_heuristic_no_optimality(
            policy,
            candidates,
            &scored,
            max_feasibility_nodes,
            &mut cancelled,
        )?,
    };

    if cancelled(PlanningPass::Finalization) {
        return Err(GraphError::Cancelled {
            pass: PlanningPass::Finalization,
        });
    }

    let mut ranked = Vec::with_capacity(scored.len());
    let mut selected = Vec::with_capacity(state.selected.len());
    for (index, score) in scored {
        let candidate = &candidates[index];
        let is_selected = state.selected.contains(&index);
        let anytime_state = candidate.anytime.clone();
        ranked.push(RankedAllocationCandidate {
            candidate: candidate.identity,
            scope: candidate.scope,
            claim: candidate.claim,
            kind: candidate.kind,
            lane: candidate.lane,
            independence_class: candidate.independence_class,
            correlation_class: candidate.correlation_class,
            work_artifact: candidate.work_artifact,
            cost: candidate.cost,
            doubt_profile: candidate.doubt,
            dependence_theorem: candidate.dependence_theorem,
            prior: candidate.prior,
            anytime_state: anytime_state.clone(),
            score,
            selected: is_selected,
        });
        if is_selected {
            selected.push(AllocationReservationCandidate {
                candidate: candidate.identity,
                scope: candidate.scope,
                claim: candidate.claim,
                lane: candidate.lane,
                independence_class: candidate.independence_class,
                correlation_class: candidate.correlation_class,
                kind: candidate.kind,
                work_artifact: candidate.work_artifact,
                cost: candidate.cost,
                doubt_profile: candidate.doubt,
                dependence_theorem: candidate.dependence_theorem,
                prior: candidate.prior,
                anytime_state,
                score,
            });
        }
    }
    let unused_allocatable_budget =
        policy
            .allocatable()
            .checked_sub(state.used)
            .ok_or(GraphError::ArithmeticOverflow {
                what: "unused allocatable budget",
            })?;
    let unallocated_budget = policy
        .no_action_reserve
        .checked_add(unused_allocatable_budget)
        .ok_or(GraphError::ArithmeticOverflow {
            what: "unallocated budget",
        })?;
    let no_action_selected = selected.is_empty();
    let mut canonical = Vec::new();
    push_field(&mut canonical, 0, &EVIDENCE_GRAPH_VERSION.to_le_bytes());
    push_hash(&mut canonical, 1, &graph.identity);
    push_hash(&mut canonical, 2, &policy.identity);
    for row in &ranked {
        push_hash(&mut canonical, 3, row.candidate.as_hash());
        push_field(&mut canonical, 4, &row.score.weighted_value.to_le_bytes());
        push_field(&mut canonical, 5, &[u8::from(row.selected)]);
        push_hash(&mut canonical, 6, &row.prior);
        match row.anytime_accounting() {
            None => push_field(&mut canonical, 7, &[0]),
            Some(accounting) => {
                push_field(&mut canonical, 7, &[1]);
                push_hash(&mut canonical, 8, &accounting);
            }
        }
    }
    push_field(&mut canonical, 9, &state.used.to_le_bytes());
    push_field(&mut canonical, 10, &policy.no_action_reserve.to_le_bytes());
    push_field(&mut canonical, 11, &unused_allocatable_budget.to_le_bytes());
    push_field(&mut canonical, 12, &unallocated_budget.to_le_bytes());
    push_field(&mut canonical, 13, &[u8::from(no_action_selected)]);
    push_hash(&mut canonical, 14, &policy.utility_model);
    push_hash(&mut canonical, 15, &policy.sensitivity_artifact);
    optimality_certificate.encode(&mut canonical);
    let identity = fs_blake3::hash_domain(ALLOCATION_DECISION_IDENTITY_DOMAIN, &canonical);
    if cancelled(PlanningPass::Finalization) {
        return Err(GraphError::Cancelled {
            pass: PlanningPass::Finalization,
        });
    }
    Ok(AllocationDecisionCandidate {
        graph: graph.identity,
        policy: policy.identity,
        utility_model: policy.utility_model,
        sensitivity_artifact: policy.sensitivity_artifact,
        ranked,
        selected,
        used_budget: state.used,
        no_action_reserve: policy.no_action_reserve,
        unused_allocatable_budget,
        unallocated_budget,
        no_action_selected,
        optimality_certificate,
        identity,
    })
}
