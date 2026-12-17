//! G0/G2/G3 conformance for the Phase 0B-C content-addressed evidence graph and
//! anytime consequence-times-doubt allocator.
//!
//! These tests intentionally exercise only descriptive graph snapshots and
//! allocation receipts. They do not treat a graph edge, score, or allocation
//! decision as authenticated evidence or statement truth.

use fs_blake3::ContentHash;
use fs_govern::{
    LaneCharter,
    evidence_contract::{
        AUTHORITY_ALGEBRA_VERSION, AssumptionSet, AttackEdge, AuthorityBudget, AuthorityState,
        CapabilityBinding, ClaimInstance, ClaimLaneBinding, ClaimStatement,
        CounterexampleCandidate, DomainVariable, EvidenceKind, EvidenceRef, ExactInstanceAdmission,
        FiveExplicits, InferenceRule, InvalidationState, KernelState, NoClaimBoundary,
        NonvacuityState, QuantifiedDomain, Quantifier, QuantifierBlock, ReproductionState,
        SatisfiabilityState, ScaleState, SupportEdge, TruthState, UnitSystem, VersionBinding,
    },
    evidence_graph::{
        ALLOCATION_CANDIDATE_IDENTITY_DOMAIN, ALLOCATION_DECISION_IDENTITY_DOMAIN,
        ALLOCATION_POLICY_IDENTITY_DOMAIN, ALLOCATION_SOLVER_VERSION,
        ALLOCATION_WORK_SCOPE_IDENTITY_DOMAIN, ANYTIME_ACCOUNTING_IDENTITY_DOMAIN,
        AllocationCandidate, AllocationFloors, AllocationPolicy, AllocationSolverMode,
        AllocationWorkScope, AllocationWorkScopeId, AnytimeAccountingCandidate,
        AnytimeScopeBinding, CONSTRAINT_EDGE_IDENTITY_DOMAIN, ConstraintEdge, ConstraintKind,
        DEPENDENCE_THEOREM_IDENTITY_DOMAIN, DependenceTheoremKind, DependenceTheoremReceipt,
        DoubtDependenceRegime, DoubtProfile, EVIDENCE_GRAPH_AUTHORITY_ALGEBRA_TAG,
        EVIDENCE_GRAPH_VERSION, FIXED_RATE_SCALE, FixedRate, GRAPH_NODE_IDENTITY_DOMAIN,
        GRAPH_SNAPSHOT_IDENTITY_DOMAIN, GraphError, GraphNode, GraphNodeKind, GraphSnapshot,
        MAX_ALLOCATION_CANDIDATES, MAX_ALLOCATION_SELECTIONS, MAX_GRAPH_NODES,
        MAX_GRAPH_TEXT_BYTES, OptimalityStatus, PlanningPass, WorkKind, plan_allocations,
        plan_allocations_with_cancel,
    },
};
use std::collections::BTreeSet;

/// Fixture-input namespace only; production graph identities use the public
/// v2 domains asserted independently below.
const TEST_EVIDENCE_GRAPH_FIXTURE_IDENTITY_DOMAIN: &str =
    "frankensim.fs-govern.test-evidence-graph.v2";

fn hash(label: &str) -> ContentHash {
    fs_blake3::hash_domain(
        TEST_EVIDENCE_GRAPH_FIXTURE_IDENTITY_DOMAIN,
        label.as_bytes(),
    )
}

fn push_graph_identity_field(out: &mut Vec<u8>, tag: u8, bytes: &[u8]) {
    out.push(tag);
    out.extend_from_slice(
        &u64::try_from(bytes.len())
            .expect("bounded graph identity fixture fits u64")
            .to_le_bytes(),
    );
    out.extend_from_slice(bytes);
}

fn lane(statement: &str, independence_class: &str) -> LaneCharter {
    LaneCharter::new(
        statement,
        "bounded design envelope",
        &["deterministic seed", "registered falsifier"],
        "candidate decision authority",
        "boring reference mechanism",
        "blind holdout and adversarial counterexample family",
        independence_class,
    )
    .expect("valid proof lane")
}

fn claim(statement_text: &str, independence_class: &str) -> ClaimInstance {
    let statement = ClaimStatement::new(&[statement_text]).expect("claim statement");
    let domain = QuantifiedDomain::new(
        vec![
            QuantifierBlock::commutative(
                Quantifier::ForAll,
                vec![
                    DomainVariable::new("design", "registered envelope").expect("domain variable"),
                ],
            )
            .expect("quantifier block"),
        ],
        &["finite candidate set"],
    )
    .expect("quantified domain");
    let assumptions = AssumptionSet::new(&["deterministic seed"]).expect("assumptions");
    let charter = lane(statement_text, independence_class);
    let statement_key = statement.identity().to_string();
    let binding = ClaimLaneBinding::new(
        &statement,
        &domain,
        &assumptions,
        &charter,
        hash(&format!("{statement_key}/lane-binding-artifact")),
        hash(&format!("{statement_key}/lane-binding-reviewer")),
    )
    .expect("claim/lane binding");
    let explicits = FiveExplicits::new(
        UnitSystem::dimensionless(),
        7,
        AuthorityBudget {
            work_units: 100,
            memory_bytes: 4096,
            wall_time_millis: 1_000,
            reviewer_slots: 1,
        },
        vec![VersionBinding::new("graph-fixture", "2").expect("version")],
        vec![CapabilityBinding::new("descriptive-planning", 1).expect("capability")],
    )
    .expect("Five Explicits");
    ClaimInstance::new(
        statement,
        domain,
        assumptions,
        binding,
        explicits,
        NoClaimBoundary::new(&[
            "not authenticated authority",
            "not calibrated probability",
            "not durable budget reservation",
        ])
        .expect("no-claim boundary"),
    )
    .expect("claim instance")
}

fn unknown_state(claim: &ClaimInstance) -> AuthorityState {
    AuthorityState::unknown(claim.clone()).expect("unknown authority state")
}

fn evidence(claim: &ClaimInstance, kind: EvidenceKind, label: &str) -> EvidenceRef {
    EvidenceRef::new(
        kind,
        claim.identity(),
        hash(&format!("{label}/artifact")),
        hash(&format!("{label}/checker")),
        AUTHORITY_ALGEBRA_VERSION,
    )
    .expect("evidence reference")
}

fn support(source: &AuthorityState, target: &ClaimInstance, label: &str) -> SupportEdge {
    let rule = InferenceRule::new(
        &format!("{label} support rule"),
        1,
        hash(&format!("{label}/rule-definition")),
    )
    .expect("inference rule");
    SupportEdge::new(source, target, &rule, support_evidence(target, label)).expect("support edge")
}

fn support_evidence(target: &ClaimInstance, label: &str) -> EvidenceRef {
    evidence(target, EvidenceKind::Support, label)
}

fn support_evidence_node(target: &ClaimInstance, label: &str) -> GraphNode {
    GraphNode::evidence(support_evidence(target, label))
}

fn attack(target: &ClaimInstance, label: &str) -> (CounterexampleCandidate, AttackEdge) {
    let candidate = CounterexampleCandidate::new(
        target,
        evidence(target, EvidenceKind::Counterexample, label),
    )
    .expect("counterexample candidate");
    let edge = AttackEdge::new(
        &candidate,
        target,
        evidence(target, EvidenceKind::Attack, &format!("{label}/attack")),
    )
    .expect("attack edge");
    (candidate, edge)
}

fn attack_evidence_nodes(target: &ClaimInstance, label: &str) -> [GraphNode; 2] {
    [
        GraphNode::evidence(evidence(target, EvidenceKind::Counterexample, label)),
        GraphNode::evidence(evidence(
            target,
            EvidenceKind::Attack,
            &format!("{label}/attack"),
        )),
    ]
}

fn doubt(
    calibrated_uncertainty: u32,
    attack_coverage: u32,
    independent_support: u32,
    assumption_resolution: u32,
) -> DoubtProfile {
    DoubtProfile::new(
        FixedRate::new(calibrated_uncertainty).expect("calibrated uncertainty"),
        FixedRate::new(attack_coverage).expect("attack coverage"),
        FixedRate::new(independent_support).expect("independent support"),
        FixedRate::new(assumption_resolution).expect("assumption resolution"),
    )
}

fn anytime_for_scope(scope: AllocationWorkScopeId, label: &str) -> AnytimeAccountingCandidate {
    AnytimeAccountingCandidate::new_for_scope(
        scope,
        "descriptive wsr e-process candidate",
        1,
        17,
        hash(&format!("{label}/anytime-state")),
        hash(&format!("{label}/anytime-evidence")),
    )
    .expect("anytime-accounting candidate")
}

#[derive(Clone, Copy)]
struct CandidateSpec<'a> {
    statement: &'a str,
    independence_class: &'a str,
    label: &'a str,
    work_artifact: &'a str,
    kind: WorkKind,
    cost: u64,
    utility_weight: u32,
    doubt: DoubtProfile,
    prior: &'a str,
    correlation_class: &'a str,
    include_anytime: bool,
}

impl<'a> CandidateSpec<'a> {
    fn new(
        statement: &'a str,
        independence_class: &'a str,
        label: &'a str,
        kind: WorkKind,
    ) -> Self {
        Self {
            statement,
            independence_class,
            label,
            work_artifact: label,
            kind,
            cost: 1,
            utility_weight: 1,
            doubt: doubt(
                500_000,
                FIXED_RATE_SCALE,
                FIXED_RATE_SCALE,
                FIXED_RATE_SCALE,
            ),
            prior: label,
            correlation_class: label,
            include_anytime: true,
        }
    }

    fn cost(mut self, cost: u64) -> Self {
        self.cost = cost;
        self
    }

    fn work(mut self, work_artifact: &'a str) -> Self {
        self.work_artifact = work_artifact;
        self
    }

    fn utility(mut self, utility_weight: u32) -> Self {
        self.utility_weight = utility_weight;
        self
    }

    fn doubt(mut self, doubt: DoubtProfile) -> Self {
        self.doubt = doubt;
        self
    }

    fn prior(mut self, prior: &'a str) -> Self {
        self.prior = prior;
        self
    }

    fn correlation(mut self, correlation_class: &'a str) -> Self {
        self.correlation_class = correlation_class;
        self
    }

    fn without_anytime(mut self) -> Self {
        self.include_anytime = false;
        self
    }
}

fn allocation_candidate(
    graph: &GraphSnapshot,
    claim: &ClaimInstance,
    spec: CandidateSpec<'_>,
) -> AllocationCandidate {
    let charter = lane(spec.statement, spec.independence_class);
    let work_artifact = hash(&format!("{}/work", spec.work_artifact));
    let scope = AllocationWorkScope::new(graph, claim, &charter, spec.kind, work_artifact)
        .expect("allocation work scope");
    AllocationCandidate::new(
        graph,
        claim,
        &charter,
        spec.kind,
        work_artifact,
        spec.cost,
        spec.utility_weight,
        spec.doubt,
        hash(&format!("{}/prior", spec.prior)),
        hash(&format!("{}/correlation", spec.correlation_class)),
        spec.include_anytime
            .then(|| anytime_for_scope(scope.identity(), spec.label)),
    )
    .expect("allocation candidate")
}

fn allocation_graph(specs: &[(&ClaimInstance, &str, u64)]) -> GraphSnapshot {
    let mut nodes = Vec::with_capacity(specs.len() * 2);
    for (claim, consumer_label, consequence) in specs {
        nodes.push(GraphNode::claim(claim));
        nodes.push(
            GraphNode::consumer(
                claim,
                hash(&format!("{consumer_label}/consumer")),
                *consequence,
            )
            .expect("allocation consumer"),
        );
    }
    GraphSnapshot::new(nodes, vec![], vec![]).expect("allocation graph")
}

#[allow(clippy::too_many_arguments)] // The policy contract deliberately exposes each guard.
fn allocation_policy(
    total_budget: u64,
    no_action_reserve: u64,
    max_selections: u32,
    min_correlation_classes: u32,
    require_anytime: bool,
    floors: AllocationFloors,
    label: &str,
) -> AllocationPolicy {
    AllocationPolicy::new(
        total_budget,
        no_action_reserve,
        max_selections,
        min_correlation_classes,
        require_anytime,
        floors,
        hash(&format!("{label}/utility-model")),
        hash(&format!("{label}/sensitivity")),
    )
    .expect("allocation policy")
}

fn permutations<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
    fn visit<T: Clone>(prefix: &mut Vec<T>, rest: &mut Vec<T>, out: &mut Vec<Vec<T>>) {
        if rest.is_empty() {
            out.push(prefix.clone());
            return;
        }
        for index in 0..rest.len() {
            let item = rest.remove(index);
            prefix.push(item.clone());
            visit(prefix, rest, out);
            prefix.pop();
            rest.insert(index, item);
        }
    }

    let mut out = Vec::new();
    visit(&mut Vec::new(), &mut items.to_vec(), &mut out);
    out
}

fn representative_orders<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
    let mut orders = vec![items.to_vec()];
    let mut reversed = items.to_vec();
    reversed.reverse();
    orders.push(reversed);
    for offset in 1..items.len() {
        let mut rotated = items.to_vec();
        rotated.rotate_left(offset);
        orders.push(rotated);
    }
    orders
}

#[test]
#[allow(clippy::too_many_lines)] // Independent v3 node and snapshot preimages are intentionally explicit.
fn g0_graph_v3_domains_and_node_snapshot_preimages_are_schema_locked() {
    assert_eq!(EVIDENCE_GRAPH_VERSION, 3);
    assert_eq!(EVIDENCE_GRAPH_AUTHORITY_ALGEBRA_TAG, 250);
    assert_eq!(
        GRAPH_NODE_IDENTITY_DOMAIN,
        "frankensim.fs-govern.evidence-graph-node.v3"
    );
    assert_eq!(
        CONSTRAINT_EDGE_IDENTITY_DOMAIN,
        "frankensim.fs-govern.evidence-constraint-edge.v3"
    );
    assert_eq!(
        GRAPH_SNAPSHOT_IDENTITY_DOMAIN,
        "frankensim.fs-govern.evidence-graph-snapshot.v3"
    );
    assert_eq!(
        DEPENDENCE_THEOREM_IDENTITY_DOMAIN,
        "frankensim.fs-govern.doubt-dependence-theorem.v3"
    );
    assert_eq!(
        ALLOCATION_WORK_SCOPE_IDENTITY_DOMAIN,
        "frankensim.fs-govern.allocation-work-scope.v3"
    );
    assert_eq!(
        ANYTIME_ACCOUNTING_IDENTITY_DOMAIN,
        "frankensim.fs-govern.anytime-accounting-candidate.v3"
    );
    assert_eq!(
        ALLOCATION_CANDIDATE_IDENTITY_DOMAIN,
        "frankensim.fs-govern.evidence-allocation-candidate.v3"
    );
    assert_eq!(
        ALLOCATION_POLICY_IDENTITY_DOMAIN,
        "frankensim.fs-govern.evidence-allocation-policy.v3"
    );
    assert_eq!(
        ALLOCATION_DECISION_IDENTITY_DOMAIN,
        "frankensim.fs-govern.evidence-allocation-decision.v3"
    );
    assert_eq!(
        TEST_EVIDENCE_GRAPH_FIXTURE_IDENTITY_DOMAIN,
        "frankensim.fs-govern.test-evidence-graph.v2"
    );

    let claim = claim("graph v3 preimage lock", "graph-v3-preimage/class");
    let state = unknown_state(&claim);
    let counterexample_evidence = evidence(
        &claim,
        EvidenceKind::Counterexample,
        "graph-v3-preimage/counterexample",
    );
    let counterexample = CounterexampleCandidate::new(&claim, counterexample_evidence)
        .expect("counterexample candidate");
    let checker = hash("graph-v3-preimage/checker");
    let falsifier = hash("graph-v3-preimage/falsifier");
    let consumer = hash("graph-v3-preimage/consumer");
    let nodes = [
        GraphNode::claim(&claim),
        GraphNode::authority_with_consequence(&state, 7).expect("nonzero authority consequence"),
        GraphNode::assumptions(&claim),
        GraphNode::evidence(counterexample_evidence),
        GraphNode::checker(&claim, checker).expect("checker node"),
        GraphNode::falsifier(&claim, falsifier).expect("falsifier node"),
        GraphNode::consumer(&claim, consumer, 11).expect("consumer node"),
        GraphNode::counterexample(&counterexample),
    ];

    // Claim: tag 1, exact claim and lane payload.
    let mut preimage = Vec::new();
    push_graph_identity_field(&mut preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 250, &2_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 1, &[1]);
    push_graph_identity_field(&mut preimage, 2, claim.identity().as_hash().as_bytes());
    push_graph_identity_field(&mut preimage, 3, claim.proof_lane().as_hash().as_bytes());
    assert_eq!(
        nodes[0].identity().as_hash(),
        &fs_blake3::hash_domain("frankensim.fs-govern.evidence-graph-node.v3", &preimage)
    );

    // AuthorityState: tag 2, state and consequence payload (not a duplicate Claim fixture).
    preimage.clear();
    push_graph_identity_field(&mut preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 250, &2_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 1, &[2]);
    push_graph_identity_field(&mut preimage, 2, claim.identity().as_hash().as_bytes());
    push_graph_identity_field(&mut preimage, 3, state.identity().as_hash().as_bytes());
    push_graph_identity_field(&mut preimage, 4, &7_u64.to_le_bytes());
    assert_eq!(
        nodes[1].identity().as_hash(),
        &fs_blake3::hash_domain("frankensim.fs-govern.evidence-graph-node.v3", &preimage)
    );

    // AssumptionSet: tag 3 and exact assumption-set root.
    preimage.clear();
    push_graph_identity_field(&mut preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 250, &2_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 1, &[3]);
    push_graph_identity_field(&mut preimage, 2, claim.identity().as_hash().as_bytes());
    push_graph_identity_field(
        &mut preimage,
        3,
        claim.assumptions().identity().as_hash().as_bytes(),
    );
    assert_eq!(
        nodes[2].identity().as_hash(),
        &fs_blake3::hash_domain("frankensim.fs-govern.evidence-graph-node.v3", &preimage)
    );

    // Evidence: tag 4 and every retained EvidenceRef field.
    preimage.clear();
    push_graph_identity_field(&mut preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 250, &2_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 1, &[4]);
    push_graph_identity_field(&mut preimage, 2, claim.identity().as_hash().as_bytes());
    push_graph_identity_field(
        &mut preimage,
        3,
        counterexample_evidence.identity().as_hash().as_bytes(),
    );
    push_graph_identity_field(&mut preimage, 4, b"counterexample");
    push_graph_identity_field(
        &mut preimage,
        5,
        counterexample_evidence.artifact().as_bytes(),
    );
    push_graph_identity_field(
        &mut preimage,
        6,
        counterexample_evidence.checker().as_bytes(),
    );
    push_graph_identity_field(&mut preimage, 7, &2_u32.to_le_bytes());
    assert_eq!(
        nodes[3].identity().as_hash(),
        &fs_blake3::hash_domain("frankensim.fs-govern.evidence-graph-node.v3", &preimage)
    );

    // Checker: tag 5.
    preimage.clear();
    push_graph_identity_field(&mut preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 250, &2_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 1, &[5]);
    push_graph_identity_field(&mut preimage, 2, claim.identity().as_hash().as_bytes());
    push_graph_identity_field(&mut preimage, 3, checker.as_bytes());
    assert_eq!(
        nodes[4].identity().as_hash(),
        &fs_blake3::hash_domain("frankensim.fs-govern.evidence-graph-node.v3", &preimage)
    );

    // Falsifier: tag 6.
    preimage.clear();
    push_graph_identity_field(&mut preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 250, &2_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 1, &[6]);
    push_graph_identity_field(&mut preimage, 2, claim.identity().as_hash().as_bytes());
    push_graph_identity_field(&mut preimage, 3, falsifier.as_bytes());
    assert_eq!(
        nodes[5].identity().as_hash(),
        &fs_blake3::hash_domain("frankensim.fs-govern.evidence-graph-node.v3", &preimage)
    );

    // Consumer: tag 7, semantic consumer identity and consequence.
    preimage.clear();
    push_graph_identity_field(&mut preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 250, &2_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 1, &[7]);
    push_graph_identity_field(&mut preimage, 2, claim.identity().as_hash().as_bytes());
    push_graph_identity_field(&mut preimage, 3, consumer.as_bytes());
    push_graph_identity_field(&mut preimage, 4, &11_u64.to_le_bytes());
    assert_eq!(
        nodes[6].identity().as_hash(),
        &fs_blake3::hash_domain("frankensim.fs-govern.evidence-graph-node.v3", &preimage)
    );

    // Counterexample: tag 8, candidate and exact counterexample-evidence roots.
    preimage.clear();
    push_graph_identity_field(&mut preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 250, &2_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 1, &[8]);
    push_graph_identity_field(&mut preimage, 2, claim.identity().as_hash().as_bytes());
    push_graph_identity_field(
        &mut preimage,
        3,
        counterexample.identity().as_hash().as_bytes(),
    );
    push_graph_identity_field(
        &mut preimage,
        4,
        counterexample_evidence.identity().as_hash().as_bytes(),
    );
    assert_eq!(
        nodes[7].identity().as_hash(),
        &fs_blake3::hash_domain("frankensim.fs-govern.evidence-graph-node.v3", &preimage)
    );

    let snapshot = GraphSnapshot::new(nodes.into_iter().rev().collect(), vec![], vec![])
        .expect("all-node-kinds schema-lock snapshot");
    let mut canonical_node_identities = nodes.map(|node| node.identity());
    canonical_node_identities.sort_unstable();
    assert_eq!(
        snapshot
            .nodes()
            .iter()
            .map(GraphNode::identity)
            .collect::<Vec<_>>(),
        canonical_node_identities.to_vec()
    );
    let mut snapshot_preimage = Vec::new();
    push_graph_identity_field(&mut snapshot_preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut snapshot_preimage, 250, &2_u32.to_le_bytes());
    for node_identity in canonical_node_identities {
        push_graph_identity_field(
            &mut snapshot_preimage,
            1,
            node_identity.as_hash().as_bytes(),
        );
    }
    assert_eq!(
        snapshot.identity(),
        fs_blake3::hash_domain(
            "frankensim.fs-govern.evidence-graph-snapshot.v3",
            &snapshot_preimage,
        )
    );
}

#[test]
#[allow(clippy::too_many_lines)] // Edge-bearing snapshot preimage pins three sorted collection tags.
fn g0_edge_bearing_snapshot_literal_preimage_pins_node_support_and_attack_order() {
    let upstream_a = claim("snapshot upstream A", "snapshot-edge/a");
    let upstream_b = claim("snapshot upstream B", "snapshot-edge/b");
    let downstream = claim("snapshot downstream", "snapshot-edge/downstream");
    let state_a = unknown_state(&upstream_a);
    let state_b = unknown_state(&upstream_b);
    let support_a = support(&state_a, &downstream, "snapshot-edge/support-a");
    let support_b = support(&state_b, &downstream, "snapshot-edge/support-b");
    let (counterexample_a, attack_a) = attack(&upstream_a, "snapshot-edge/attack-a");
    let (counterexample_b, attack_b) = attack(&upstream_b, "snapshot-edge/attack-b");

    let nodes = vec![
        GraphNode::claim(&upstream_a),
        GraphNode::authority(&state_a),
        GraphNode::claim(&upstream_b),
        GraphNode::authority(&state_b),
        GraphNode::claim(&downstream),
        GraphNode::counterexample(&counterexample_a),
        GraphNode::counterexample(&counterexample_b),
        support_evidence_node(&downstream, "snapshot-edge/support-a"),
        support_evidence_node(&downstream, "snapshot-edge/support-b"),
        attack_evidence_nodes(&upstream_a, "snapshot-edge/attack-a")[0],
        attack_evidence_nodes(&upstream_a, "snapshot-edge/attack-a")[1],
        attack_evidence_nodes(&upstream_b, "snapshot-edge/attack-b")[0],
        attack_evidence_nodes(&upstream_b, "snapshot-edge/attack-b")[1],
    ];
    let snapshot = GraphSnapshot::new(
        nodes.iter().copied().rev().collect(),
        vec![support_b, support_a],
        vec![attack_b, attack_a],
    )
    .expect("edge-bearing schema-lock snapshot");

    let mut expected_nodes = nodes.iter().map(GraphNode::identity).collect::<Vec<_>>();
    expected_nodes.sort_unstable();
    let mut expected_support = [support_a.identity(), support_b.identity()];
    expected_support.sort_unstable();
    let mut expected_attacks = [attack_a.identity(), attack_b.identity()];
    expected_attacks.sort_unstable();
    assert_eq!(
        snapshot
            .nodes()
            .iter()
            .map(GraphNode::identity)
            .collect::<Vec<_>>(),
        expected_nodes
    );
    assert_eq!(
        snapshot
            .support_edges()
            .iter()
            .map(SupportEdge::identity)
            .collect::<Vec<_>>(),
        expected_support.to_vec()
    );
    assert_eq!(
        snapshot
            .attack_edges()
            .iter()
            .map(AttackEdge::identity)
            .collect::<Vec<_>>(),
        expected_attacks.to_vec()
    );

    let mut preimage = Vec::new();
    push_graph_identity_field(&mut preimage, 0, &3_u32.to_le_bytes());
    push_graph_identity_field(&mut preimage, 250, &2_u32.to_le_bytes());
    for node in &expected_nodes {
        push_graph_identity_field(&mut preimage, 1, node.as_hash().as_bytes());
    }
    for edge in expected_support {
        push_graph_identity_field(&mut preimage, 2, edge.as_hash().as_bytes());
    }
    for edge in expected_attacks {
        push_graph_identity_field(&mut preimage, 3, edge.as_hash().as_bytes());
    }
    assert_eq!(
        snapshot.identity(),
        fs_blake3::hash_domain("frankensim.fs-govern.evidence-graph-snapshot.v3", &preimage,)
    );
}

#[test]
#[allow(clippy::too_many_lines)] // Node, support-edge, attack-edge, and payload mutations move one root.
fn g0_graph_identity_is_permutation_invariant_and_semantic_mutations_move_the_root() {
    let upstream = claim("upstream residual is bounded", "identity/upstream");
    let downstream = claim("downstream objective is certified", "identity/downstream");
    let upstream_state = unknown_state(&upstream);
    let support_edge = support(&upstream_state, &downstream, "identity");
    let alternate_support = support(&upstream_state, &downstream, "identity/alternate");
    let (counterexample, attack_edge) = attack(&upstream, "identity");
    let (alternate_counterexample, alternate_attack) = attack(&upstream, "identity/alternate");
    let nodes = vec![
        GraphNode::claim(&upstream),
        GraphNode::authority(&upstream_state),
        GraphNode::claim(&downstream),
        GraphNode::consumer(&downstream, hash("identity/consumer"), 17).expect("consumer"),
        GraphNode::counterexample(&counterexample),
        GraphNode::counterexample(&alternate_counterexample),
        support_evidence_node(&downstream, "identity"),
        support_evidence_node(&downstream, "identity/alternate"),
        attack_evidence_nodes(&upstream, "identity")[0],
        attack_evidence_nodes(&upstream, "identity")[1],
        attack_evidence_nodes(&upstream, "identity/alternate")[0],
        attack_evidence_nodes(&upstream, "identity/alternate")[1],
    ];
    let expected = GraphSnapshot::new(
        nodes.clone(),
        vec![support_edge, alternate_support],
        vec![attack_edge, alternate_attack],
    )
    .expect("reference snapshot");

    for permutation in representative_orders(&nodes) {
        let actual = GraphSnapshot::new(
            permutation,
            vec![alternate_support, support_edge],
            vec![alternate_attack, attack_edge],
        )
        .expect("permuted snapshot");
        assert_eq!(actual.identity(), expected.identity());
        assert_eq!(actual.nodes(), expected.nodes());
    }
    let reversed_edges = GraphSnapshot::new(
        nodes.clone(),
        vec![alternate_support, support_edge],
        vec![alternate_attack, attack_edge],
    )
    .expect("reversed edge sets");
    assert_eq!(reversed_edges.identity(), expected.identity());

    let changed_weight = GraphSnapshot::new(
        vec![
            GraphNode::claim(&upstream),
            GraphNode::authority(&upstream_state),
            GraphNode::claim(&downstream),
            GraphNode::consumer(&downstream, hash("identity/consumer"), 18)
                .expect("changed consumer"),
            GraphNode::counterexample(&counterexample),
            GraphNode::counterexample(&alternate_counterexample),
            support_evidence_node(&downstream, "identity"),
            support_evidence_node(&downstream, "identity/alternate"),
            attack_evidence_nodes(&upstream, "identity")[0],
            attack_evidence_nodes(&upstream, "identity")[1],
            attack_evidence_nodes(&upstream, "identity/alternate")[0],
            attack_evidence_nodes(&upstream, "identity/alternate")[1],
        ],
        vec![support_edge, alternate_support],
        vec![attack_edge, alternate_attack],
    )
    .expect("weight-mutated snapshot");
    assert_ne!(changed_weight.identity(), expected.identity());

    let changed_consumer = GraphSnapshot::new(
        vec![
            GraphNode::claim(&upstream),
            GraphNode::authority(&upstream_state),
            GraphNode::claim(&downstream),
            GraphNode::consumer(&downstream, hash("identity/other-consumer"), 17)
                .expect("changed consumer identity"),
            GraphNode::counterexample(&counterexample),
            GraphNode::counterexample(&alternate_counterexample),
            support_evidence_node(&downstream, "identity"),
            support_evidence_node(&downstream, "identity/alternate"),
            attack_evidence_nodes(&upstream, "identity")[0],
            attack_evidence_nodes(&upstream, "identity")[1],
            attack_evidence_nodes(&upstream, "identity/alternate")[0],
            attack_evidence_nodes(&upstream, "identity/alternate")[1],
        ],
        vec![support_edge, alternate_support],
        vec![attack_edge, alternate_attack],
    )
    .expect("consumer-mutated snapshot");
    assert_ne!(changed_consumer.identity(), expected.identity());

    let removed_support = GraphSnapshot::new(
        nodes.clone(),
        vec![support_edge],
        vec![attack_edge, alternate_attack],
    )
    .expect("support-edge removal");
    assert_ne!(removed_support.identity(), expected.identity());
    let removed_attack = GraphSnapshot::new(
        nodes,
        vec![support_edge, alternate_support],
        vec![attack_edge],
    )
    .expect("attack-edge removal");
    assert_ne!(removed_attack.identity(), expected.identity());
}

#[test]
fn g3_cosmetic_claim_relabeling_preserves_graph_identity() {
    let canonical = claim("cosmetic graph relabel claim", "relabel/class");
    let relabeled = claim("  cosmetic   graph relabel   claim  ", "relabel/class");
    assert_eq!(canonical.identity(), relabeled.identity());
    assert_eq!(GraphNode::claim(&canonical), GraphNode::claim(&relabeled));

    let first = GraphSnapshot::new(
        vec![
            GraphNode::claim(&canonical),
            GraphNode::consumer(&canonical, hash("relabel/consumer"), 7)
                .expect("canonical consumer"),
        ],
        vec![],
        vec![],
    )
    .expect("canonical graph");
    let second = GraphSnapshot::new(
        vec![
            GraphNode::claim(&relabeled),
            GraphNode::consumer(&relabeled, hash("relabel/consumer"), 7)
                .expect("relabeled consumer"),
        ],
        vec![],
        vec![],
    )
    .expect("cosmetically relabeled graph");
    assert_eq!(first, second);
    assert_eq!(first.identity(), second.identity());
}

#[test]
fn g3_each_graph_node_kind_and_authority_weight_moves_snapshot_identity() {
    let claim = claim("graph node identity claim", "node-identity/class");
    let state = unknown_state(&claim);
    let base = GraphNode::claim(&claim);
    let evidence_ref = evidence(&claim, EvidenceKind::KernelProof, "node-identity/evidence");
    let evidence_node = GraphNode::evidence(evidence_ref);
    assert_eq!(
        evidence_node.kind(),
        GraphNodeKind::Evidence {
            evidence: evidence_ref.identity(),
            kind: EvidenceKind::KernelProof,
            claim: claim.identity(),
            artifact: evidence_ref.artifact(),
            checker: evidence_ref.checker(),
            schema_version: AUTHORITY_ALGEBRA_VERSION,
        }
    );
    let node_variants = vec![
        vec![base],
        vec![base, GraphNode::assumptions(&claim)],
        vec![base, evidence_node],
        vec![
            base,
            GraphNode::checker(&claim, hash("node-identity/checker")).expect("checker node"),
        ],
        vec![
            base,
            GraphNode::falsifier(&claim, hash("node-identity/falsifier")).expect("falsifier node"),
        ],
        vec![base, GraphNode::authority(&state)],
        vec![
            base,
            GraphNode::authority_with_consequence(&state, 2).expect("weighted authority node"),
        ],
        vec![
            base,
            GraphNode::consumer(&claim, hash("node-identity/consumer"), 1).expect("consumer node"),
        ],
    ];
    let roots = node_variants
        .into_iter()
        .map(|nodes| {
            GraphSnapshot::new(nodes, vec![], vec![])
                .expect("node-kind snapshot")
                .identity()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(roots.len(), 8);
}

#[test]
fn g0_duplicate_semantics_and_unknown_claim_endpoints_are_refused() {
    let first = claim("first duplicate guard claim", "duplicates/first");
    let second = claim("second duplicate guard claim", "duplicates/second");
    let first_node = GraphNode::claim(&first);
    assert_eq!(
        GraphSnapshot::new(vec![first_node, first_node], vec![], vec![]),
        Err(GraphError::DuplicateNode {
            node: first_node.identity(),
        })
    );

    let shared_consumer = hash("duplicates/shared-consumer");
    let conflicting_consumer = GraphSnapshot::new(
        vec![
            GraphNode::claim(&first),
            GraphNode::claim(&second),
            GraphNode::consumer(&first, shared_consumer, 3).expect("first consumer"),
            GraphNode::consumer(&second, shared_consumer, 5).expect("second consumer"),
        ],
        vec![],
        vec![],
    );
    assert!(matches!(
        conflicting_consumer,
        Err(GraphError::ConflictingConsumerConsequence {
            consumer,
            first: 3,
            second: 5,
        }) | Err(GraphError::ConflictingConsumerConsequence {
            consumer,
            first: 5,
            second: 3,
        }) if consumer == shared_consumer
    ));

    let same_claim_duplicate = GraphSnapshot::new(
        vec![
            GraphNode::claim(&first),
            GraphNode::consumer(&first, shared_consumer, 3).expect("first consumer"),
            GraphNode::consumer(&first, shared_consumer, 5).expect("second consumer on same claim"),
        ],
        vec![],
        vec![],
    );
    assert_eq!(
        same_claim_duplicate,
        Err(GraphError::DuplicateSemanticIdentity {
            kind: "consumer",
            identity: shared_consumer,
        })
    );

    let orphan_consumer =
        GraphNode::consumer(&first, hash("duplicates/orphan"), 1).expect("orphan consumer node");
    assert_eq!(
        GraphSnapshot::new(
            vec![GraphNode::claim(&second), orphan_consumer],
            vec![],
            vec![]
        ),
        Err(GraphError::UnknownEndpoint {
            kind: "claim",
            identity: *first.identity().as_hash(),
        })
    );

    assert!(matches!(
        GraphNode::consumer(&first, hash("duplicates/zero-consequence"), 0),
        Err(GraphError::InvalidValue {
            what: "consumer consequence must be nonzero"
        })
    ));
}

#[test]
#[allow(clippy::too_many_lines)] // One refusal table pins every support-DAG guard.
fn g0_support_refuses_duplicate_unknown_self_and_circular_edges() {
    let first = claim("support source one", "support/first");
    let second = claim("support source two", "support/second");
    let third = claim("support source three", "support/third");
    let first_state = unknown_state(&first);
    let second_state = unknown_state(&second);
    let third_state = unknown_state(&third);
    let first_to_second = support(&first_state, &second, "support/first-second");

    assert_eq!(
        GraphSnapshot::new(
            vec![
                GraphNode::claim(&first),
                GraphNode::authority(&first_state),
                GraphNode::claim(&second),
                support_evidence_node(&second, "support/first-second"),
            ],
            vec![first_to_second, first_to_second],
            vec![],
        ),
        Err(GraphError::DuplicateEdge {
            kind: "support",
            identity: *first_to_second.identity().as_hash(),
        })
    );

    assert_eq!(
        GraphSnapshot::new(
            vec![
                GraphNode::claim(&first),
                GraphNode::claim(&second),
                support_evidence_node(&second, "support/first-second"),
            ],
            vec![first_to_second],
            vec![],
        ),
        Err(GraphError::UnknownEndpoint {
            kind: "support source authority",
            identity: *first_state.identity().as_hash(),
        })
    );

    assert_eq!(
        GraphSnapshot::new(
            vec![GraphNode::claim(&first), GraphNode::authority(&first_state)],
            vec![first_to_second],
            vec![],
        ),
        Err(GraphError::UnknownEndpoint {
            kind: "support target claim",
            identity: *second.identity().as_hash(),
        })
    );

    let self_edge = support(&first_state, &first, "support/self");
    assert_eq!(
        GraphSnapshot::new(
            vec![
                GraphNode::claim(&first),
                GraphNode::authority(&first_state),
                support_evidence_node(&first, "support/self"),
            ],
            vec![self_edge],
            vec![],
        ),
        Err(GraphError::SelfSupport {
            claim: first.identity(),
        })
    );

    let second_to_third = support(&second_state, &third, "support/second-third");
    let third_to_first = support(&third_state, &first, "support/third-first");
    assert_eq!(
        GraphSnapshot::new(
            vec![
                GraphNode::claim(&first),
                GraphNode::authority(&first_state),
                GraphNode::claim(&second),
                GraphNode::authority(&second_state),
                GraphNode::claim(&third),
                GraphNode::authority(&third_state),
                support_evidence_node(&second, "support/first-second"),
                support_evidence_node(&third, "support/second-third"),
                support_evidence_node(&first, "support/third-first"),
            ],
            vec![first_to_second, second_to_third, third_to_first],
            vec![],
        ),
        Err(GraphError::SupportCycle)
    );
}

#[test]
fn g0_support_and_attack_edges_require_exact_evidence_nodes() {
    let source = claim("edge evidence source", "edge-evidence/source");
    let target = claim("edge evidence target", "edge-evidence/target");
    let source_state = unknown_state(&source);
    let support = support(&source_state, &target, "edge-evidence/support");
    assert_eq!(
        GraphSnapshot::new(
            vec![
                GraphNode::claim(&source),
                GraphNode::authority(&source_state),
                GraphNode::claim(&target),
            ],
            vec![support],
            vec![],
        ),
        Err(GraphError::UnknownEndpoint {
            kind: "support evidence",
            identity: *support.evidence().as_hash(),
        })
    );

    let (counterexample, attack) = attack(&target, "edge-evidence/attack");
    assert_eq!(
        GraphSnapshot::new(
            vec![
                GraphNode::claim(&target),
                GraphNode::counterexample(&counterexample),
            ],
            vec![],
            vec![attack],
        ),
        Err(GraphError::UnknownEndpoint {
            kind: "counterexample evidence",
            identity: *counterexample.evidence().as_hash(),
        })
    );
    assert_eq!(
        GraphSnapshot::new(
            vec![
                GraphNode::claim(&target),
                GraphNode::counterexample(&counterexample),
                attack_evidence_nodes(&target, "edge-evidence/attack")[0],
            ],
            vec![],
            vec![attack],
        ),
        Err(GraphError::UnknownEndpoint {
            kind: "attack evidence",
            identity: *attack.evidence().as_hash(),
        })
    );

    let complete = GraphSnapshot::new(
        vec![
            GraphNode::claim(&source),
            GraphNode::authority(&source_state),
            GraphNode::claim(&target),
            support_evidence_node(&target, "edge-evidence/support"),
            GraphNode::counterexample(&counterexample),
            attack_evidence_nodes(&target, "edge-evidence/attack")[0],
            attack_evidence_nodes(&target, "edge-evidence/attack")[1],
        ],
        vec![support],
        vec![attack],
    )
    .expect("both exact edge evidence nodes are present");
    assert_eq!(complete.support_edges(), &[support]);
    assert_eq!(complete.attack_edges(), &[attack]);
}

#[test]
fn g0_support_reachability_is_monotone_and_shared_consumers_are_counted_once() {
    let root = claim("root approximation is adequate", "reach/root");
    let left = claim("left derived bound holds", "reach/left");
    let right = claim("right derived bound holds", "reach/right");
    let leaf = claim("leaf decision is safe", "reach/leaf");
    let root_state = unknown_state(&root);
    let left_state = unknown_state(&left);
    let right_state = unknown_state(&right);
    let leaf_state = unknown_state(&leaf);

    let nodes = vec![
        GraphNode::claim(&root),
        GraphNode::authority(&root_state),
        GraphNode::consumer(&root, hash("reach/root-consumer"), 2).expect("root consumer"),
        GraphNode::claim(&left),
        GraphNode::authority(&left_state),
        GraphNode::consumer(&left, hash("reach/left-consumer"), 3).expect("left consumer"),
        GraphNode::claim(&right),
        GraphNode::authority(&right_state),
        GraphNode::consumer(&right, hash("reach/right-consumer"), 5).expect("right consumer"),
        GraphNode::claim(&leaf),
        GraphNode::authority_with_consequence(&leaf_state, 13).expect("leaf authority consequence"),
        GraphNode::consumer(&leaf, hash("reach/shared-leaf-consumer"), 11).expect("leaf consumer"),
        support_evidence_node(&left, "reach/root-left"),
        support_evidence_node(&right, "reach/root-right"),
        support_evidence_node(&leaf, "reach/left-leaf"),
        support_evidence_node(&leaf, "reach/right-leaf"),
    ];
    let decomposed = GraphSnapshot::new(
        nodes.clone(),
        vec![
            support(&root_state, &left, "reach/root-left"),
            support(&root_state, &right, "reach/root-right"),
            support(&left_state, &leaf, "reach/left-leaf"),
            support(&right_state, &leaf, "reach/right-leaf"),
        ],
        vec![],
    )
    .expect("diamond support graph");
    assert_eq!(decomposed.consequence(root.identity()), Ok(37));
    assert_eq!(decomposed.consequence(left.identity()), Ok(28));
    assert_eq!(decomposed.consequence(right.identity()), Ok(30));
    assert_eq!(decomposed.consequence(leaf.identity()), Ok(24));

    let without_right_branch = GraphSnapshot::new(
        nodes,
        vec![
            support(&root_state, &left, "reach/root-left"),
            support(&left_state, &leaf, "reach/left-leaf"),
        ],
        vec![],
    )
    .expect("strict subgraph");
    assert_eq!(without_right_branch.consequence(root.identity()), Ok(31));
    assert!(
        decomposed
            .consequence(root.identity())
            .expect("consequence")
            >= without_right_branch
                .consequence(root.identity())
                .expect("subgraph consequence")
    );

    let absent = claim("absent consequence query", "reach/absent");
    assert_eq!(
        decomposed.consequence(absent.identity()),
        Err(GraphError::UnknownEndpoint {
            kind: "consequence claim",
            identity: *absent.identity().as_hash(),
        })
    );
}

#[test]
fn g0_reachable_authority_consequence_is_explicit_deduplicated_and_nonzero() {
    let root = claim("authority consequence root", "authority-consequence/root");
    let downstream = claim(
        "authority consequence downstream",
        "authority-consequence/downstream",
    );
    let root_state = unknown_state(&root);
    let downstream_state = unknown_state(&downstream);
    let downstream_refuted = AuthorityState::new(
        downstream.clone(),
        TruthState::Refuted,
        SatisfiabilityState::Unknown,
        NonvacuityState::Unknown,
        ExactInstanceAdmission::NotEvaluated,
        KernelState::NotChecked,
        ScaleState::NotQualified,
        ReproductionState::NotAttempted,
        InvalidationState::Clear,
    )
    .expect("distinct downstream authority state");
    let edge = support(&root_state, &downstream, "authority-consequence/support");
    let snapshot = GraphSnapshot::new(
        vec![
            GraphNode::claim(&root),
            GraphNode::authority(&root_state),
            GraphNode::claim(&downstream),
            GraphNode::authority_with_consequence(&downstream_state, 50)
                .expect("weighted downstream authority"),
            GraphNode::authority_with_consequence(&downstream_refuted, 10)
                .expect("lower historical downstream authority"),
            support_evidence_node(&downstream, "authority-consequence/support"),
        ],
        vec![edge],
        vec![],
    )
    .expect("authority consequence graph");
    assert_eq!(snapshot.consequence(root.identity()), Ok(51));
    assert_eq!(snapshot.consequence(downstream.identity()), Ok(50));
    assert!(matches!(
        GraphNode::authority_with_consequence(&downstream_state, 0),
        Err(GraphError::InvalidValue {
            what: "authority-state consequence must be nonzero"
        })
    ));
}

#[test]
fn g0_attacks_are_exact_counted_and_do_not_create_support_cycles() {
    let first = claim("first mutually constrained claim", "attacks/first");
    let second = claim("second mutually constrained claim", "attacks/second");
    let (first_counterexample, first_attack) = attack(&first, "attacks/first");
    let (second_counterexample, second_attack) = attack(&second, "attacks/second");
    let nodes = vec![
        GraphNode::claim(&first),
        GraphNode::counterexample(&first_counterexample),
        GraphNode::claim(&second),
        GraphNode::counterexample(&second_counterexample),
        attack_evidence_nodes(&first, "attacks/first")[0],
        attack_evidence_nodes(&first, "attacks/first")[1],
        attack_evidence_nodes(&second, "attacks/second")[0],
        attack_evidence_nodes(&second, "attacks/second")[1],
    ];
    let snapshot = GraphSnapshot::new(nodes.clone(), vec![], vec![second_attack, first_attack])
        .expect("mutual threat descriptions are not circular support");
    assert_eq!(snapshot.attack_count(first.identity()), 1);
    assert_eq!(snapshot.attack_count(second.identity()), 1);
    assert_eq!(
        snapshot.attack_count(claim("absent attack", "attacks/absent").identity()),
        0
    );

    assert_eq!(
        GraphSnapshot::new(nodes.clone(), vec![], vec![first_attack, first_attack],),
        Err(GraphError::DuplicateEdge {
            kind: "attack",
            identity: *first_attack.identity().as_hash(),
        })
    );
    assert_eq!(
        GraphSnapshot::new(
            vec![
                GraphNode::claim(&first),
                GraphNode::claim(&second),
                attack_evidence_nodes(&first, "attacks/first")[1],
            ],
            vec![],
            vec![first_attack],
        ),
        Err(GraphError::UnknownEndpoint {
            kind: "attack counterexample",
            identity: *first_counterexample.identity().as_hash(),
        })
    );
}

#[test]
fn g0_checked_consequence_arithmetic_refuses_overflow() {
    let claim = claim("overflow guard claim", "overflow");
    let snapshot = GraphSnapshot::new(
        vec![
            GraphNode::claim(&claim),
            GraphNode::consumer(&claim, hash("overflow/consumer-max"), u64::MAX)
                .expect("maximum consumer"),
            GraphNode::consumer(&claim, hash("overflow/consumer-one"), 1).expect("unit consumer"),
        ],
        vec![],
        vec![],
    )
    .expect("snapshot construction does not pre-sum consequences");
    assert_eq!(
        snapshot.consequence(claim.identity()),
        Err(GraphError::ArithmeticOverflow {
            what: "reachable consequence",
        })
    );
}

#[test]
fn g0_doubt_components_are_named_bounded_and_conservatively_combined() {
    let profile = DoubtProfile::new(
        FixedRate::new(200_000).expect("uncertainty"),
        FixedRate::new(750_000).expect("attack coverage"),
        FixedRate::new(500_000).expect("independent support"),
        FixedRate::new(800_000).expect("assumption resolution"),
    );
    // Risks = [0.20, 0.25, 0.50, 0.20]: dependence-free Frechet-Boole envelope is [0.50, 1.00].
    let env = profile.envelope();
    assert_eq!(env.lower().parts_per_million(), 500_000);
    assert_eq!(env.upper().parts_per_million(), FIXED_RATE_SCALE);
    assert_eq!(
        env.regime(),
        DoubtDependenceRegime::DependenceFreeFrechetBoole
    );
    assert_eq!(profile.combined().parts_per_million(), FIXED_RATE_SCALE);
    assert_eq!(
        profile.calibrated_uncertainty().parts_per_million(),
        200_000
    );
    assert_eq!(profile.attack_coverage().parts_per_million(), 750_000);
    assert_eq!(profile.independent_support().parts_per_million(), 500_000);
    assert_eq!(profile.assumption_resolution().parts_per_million(), 800_000);

    // Mutual-independence tightening requires an explicit profile-bound theorem receipt.
    let indep_receipt = DependenceTheoremReceipt::new(
        1,
        DependenceTheoremKind::MutuallyIndependent,
        profile,
        hash("doubt/indep-theorem"),
        hash("doubt/indep-checker"),
    )
    .expect("mutually independent theorem receipt");
    let indep_env = profile
        .envelope_with_theorem(&indep_receipt)
        .expect("profile-matched theorem tightening");
    assert_eq!(indep_env.lower().parts_per_million(), 760_000);
    assert_eq!(indep_env.upper().parts_per_million(), 760_000);
    assert_eq!(
        indep_env.regime(),
        DoubtDependenceRegime::MutuallyIndependentTheorem
    );

    let moderate = DoubtProfile::new(
        FixedRate::new(100_000).expect("uncertainty"),
        FixedRate::new(800_000).expect("attack coverage"),
        FixedRate::new(900_000).expect("independent support"),
        FixedRate::new(950_000).expect("assumption resolution"),
    );
    // Risks = [0.10, 0.20, 0.10, 0.05] -> Frechet-Boole [0.20, 0.45].
    assert_eq!(moderate.envelope().lower().parts_per_million(), 200_000);
    assert_eq!(moderate.combined().parts_per_million(), 450_000);

    let fully_resolved = DoubtProfile::new(
        FixedRate::ZERO,
        FixedRate::ONE,
        FixedRate::ONE,
        FixedRate::ONE,
    );
    assert_eq!(fully_resolved.combined(), FixedRate::ZERO);

    let uncovered_attacks = DoubtProfile::new(
        FixedRate::ZERO,
        FixedRate::ZERO,
        FixedRate::ONE,
        FixedRate::ONE,
    );
    assert_eq!(uncovered_attacks.combined(), FixedRate::ONE);
    assert!(uncovered_attacks.combined() > moderate.combined());
    assert_eq!(
        FixedRate::new(FIXED_RATE_SCALE + 1),
        Err(GraphError::InvalidRate {
            observed: FIXED_RATE_SCALE + 1,
        })
    );
}

#[test]
#[allow(clippy::too_many_lines)] // One table owns tie order and both budget caps.
fn g0_allocator_conserves_budget_and_breaks_ties_by_canonical_identity() {
    let statements = [
        "tie candidate alpha",
        "tie candidate beta",
        "tie candidate gamma",
    ];
    let classes = ["tie/class-alpha", "tie/class-beta", "tie/class-gamma"];
    let claims = statements
        .iter()
        .zip(classes)
        .map(|(statement, class)| claim(statement, class))
        .collect::<Vec<_>>();
    let graph = allocation_graph(&[
        (&claims[0], "tie/alpha", 100),
        (&claims[1], "tie/beta", 100),
        (&claims[2], "tie/gamma", 100),
    ]);
    let candidates = claims
        .iter()
        .zip(statements)
        .zip(classes)
        .enumerate()
        .map(|(index, ((claim, statement), class))| {
            allocation_candidate(
                &graph,
                claim,
                CandidateSpec::new(
                    statement,
                    class,
                    ["tie/alpha", "tie/beta", "tie/gamma"][index],
                    WorkKind::IndependentCheck,
                )
                .cost(3)
                .correlation(["tie/corr-alpha", "tie/corr-beta", "tie/corr-gamma"][index]),
            )
        })
        .collect::<Vec<_>>();
    let policy = allocation_policy(10, 1, 2, 2, true, AllocationFloors::zero(), "tie");
    let expected = plan_allocations(&graph, &policy, &candidates).expect("tie decision");
    assert_eq!(expected.used_budget(), 6);
    assert_eq!(expected.unallocated_budget(), 4);
    assert_eq!(
        expected.used_budget() + expected.unallocated_budget(),
        policy.total_budget()
    );
    assert!(expected.unallocated_budget() >= policy.no_action_reserve());
    assert_eq!(expected.selected().len(), 2);
    assert!(!expected.no_action_selected());
    assert_eq!(expected.graph(), graph.identity());
    assert_eq!(expected.policy(), policy.identity());
    assert_eq!(expected.utility_model(), policy.utility_model());
    assert_eq!(
        expected.sensitivity_artifact(),
        policy.sensitivity_artifact()
    );
    assert_eq!(expected.no_action_reserve(), 1);
    assert_eq!(expected.unused_allocatable_budget(), 3);
    assert_eq!(
        expected.no_action_reserve() + expected.unused_allocatable_budget(),
        expected.unallocated_budget()
    );
    assert_eq!(
        expected
            .selected()
            .iter()
            .map(|reservation| reservation.cost())
            .sum::<u64>(),
        expected.used_budget()
    );

    let ranked_ids = expected
        .ranked()
        .iter()
        .map(|row| row.candidate())
        .collect::<Vec<_>>();
    let mut sorted_ids = ranked_ids.clone();
    sorted_ids.sort_unstable();
    assert_eq!(ranked_ids, sorted_ids);
    for row in expected.ranked() {
        let candidate = candidates
            .iter()
            .find(|candidate| candidate.identity() == row.candidate())
            .expect("ranked candidate retained in input set");
        assert_eq!(row.claim(), candidate.claim());
        assert_eq!(row.work_artifact(), candidate.work_artifact());
        assert_eq!(row.prior(), candidate.prior());
        assert_eq!(row.doubt_profile(), candidate.doubt());
        assert_eq!(row.anytime_state(), candidate.anytime());
        assert_eq!(
            row.anytime_accounting(),
            candidate
                .anytime()
                .map(AnytimeAccountingCandidate::identity)
        );
    }
    for reservation in expected.selected() {
        let candidate = candidates
            .iter()
            .find(|candidate| candidate.identity() == reservation.candidate())
            .expect("selected candidate retained in input set");
        assert_eq!(
            reservation.correlation_class(),
            candidate.correlation_class()
        );
        assert_eq!(reservation.prior(), candidate.prior());
        assert_eq!(reservation.doubt_profile(), candidate.doubt());
        assert_eq!(reservation.anytime_state(), candidate.anytime());
        assert_eq!(
            reservation.anytime_accounting(),
            candidate
                .anytime()
                .map(AnytimeAccountingCandidate::identity)
        );
    }
    assert!(
        expected
            .ranked()
            .windows(2)
            .all(|pair| pair[0].score().weighted_value() == pair[1].score().weighted_value())
    );
    assert!(expected.ranked()[0].selected());
    assert!(expected.ranked()[1].selected());
    assert!(!expected.ranked()[2].selected());

    for permutation in permutations(&candidates) {
        let replay = plan_allocations(&graph, &policy, &permutation).expect("permuted replay");
        assert_eq!(replay, expected);
        assert_eq!(replay.identity(), expected.identity());
    }

    let budget_bound = allocation_policy(
        8,
        2,
        3,
        0,
        true,
        AllocationFloors::zero(),
        "tie/budget-bound",
    );
    let bounded = plan_allocations(&graph, &budget_bound, &candidates).expect("budget-bound plan");
    assert_eq!(bounded.selected().len(), 2);
    assert_eq!(bounded.used_budget(), 6);
    assert_eq!(bounded.unallocated_budget(), 2);
}

#[test]
#[allow(clippy::too_many_lines)] // Each orthogonal anti-gaming cap needs an isolated witness.
fn g0_lane_independence_correlation_scalar_budget_and_selection_caps_each_bind() {
    let first_statement = "cap guard first claim";
    let second_statement = "cap guard second claim";
    let first = claim(first_statement, "caps/shared-independent-class");
    let second = claim(second_statement, "caps/shared-independent-class");
    let graph = allocation_graph(&[(&first, "caps/first", 100), (&second, "caps/second", 90)]);

    let same_lane = [
        allocation_candidate(
            &graph,
            &first,
            CandidateSpec::new(
                first_statement,
                "caps/shared-independent-class",
                "caps/same-lane-a",
                WorkKind::Falsification,
            )
            .correlation("caps/same-lane-corr-a"),
        ),
        allocation_candidate(
            &graph,
            &first,
            CandidateSpec::new(
                first_statement,
                "caps/shared-independent-class",
                "caps/same-lane-b",
                WorkKind::IndependentCheck,
            )
            .correlation("caps/same-lane-corr-b"),
        ),
    ];
    let open_policy = allocation_policy(10, 0, 10, 0, true, AllocationFloors::zero(), "caps/open");
    assert_eq!(
        plan_allocations(&graph, &open_policy, &same_lane)
            .expect("same-lane plan")
            .selected()
            .len(),
        1
    );

    let split_lane_same_class = [
        allocation_candidate(
            &graph,
            &first,
            CandidateSpec::new(
                first_statement,
                "caps/shared-independent-class",
                "caps/split-a",
                WorkKind::IndependentCheck,
            )
            .correlation("caps/split-corr-a"),
        ),
        allocation_candidate(
            &graph,
            &second,
            CandidateSpec::new(
                second_statement,
                "caps/shared-independent-class",
                "caps/split-b",
                WorkKind::IndependentCheck,
            )
            .correlation("caps/split-corr-b"),
        ),
    ];
    assert_ne!(
        split_lane_same_class[0].lane(),
        split_lane_same_class[1].lane()
    );
    assert_eq!(
        split_lane_same_class[0].independence_class(),
        split_lane_same_class[1].independence_class()
    );
    assert_eq!(
        plan_allocations(&graph, &open_policy, &split_lane_same_class)
            .expect("split-lane same-class plan")
            .selected()
            .len(),
        1
    );

    let second_distinct_statement = "cap guard distinct-class claim";
    let second_distinct = claim(second_distinct_statement, "caps/distinct-independent-class");
    let correlation_graph = allocation_graph(&[
        (&first, "caps/correlation-first", 100),
        (&second_distinct, "caps/correlation-second", 90),
    ]);
    let same_correlation = [
        allocation_candidate(
            &correlation_graph,
            &first,
            CandidateSpec::new(
                first_statement,
                "caps/shared-independent-class",
                "caps/correlation-a",
                WorkKind::IndependentCheck,
            )
            .correlation("caps/shared-correlation"),
        ),
        allocation_candidate(
            &correlation_graph,
            &second_distinct,
            CandidateSpec::new(
                second_distinct_statement,
                "caps/distinct-independent-class",
                "caps/correlation-b",
                WorkKind::IndependentCheck,
            )
            .correlation("caps/shared-correlation"),
        ),
    ];
    assert_eq!(
        plan_allocations(&correlation_graph, &open_policy, &same_correlation)
            .expect("correlated plan")
            .selected()
            .len(),
        1
    );

    let one_selection =
        allocation_policy(10, 0, 1, 0, true, AllocationFloors::zero(), "caps/global");
    let distinct = [
        same_correlation[0].clone(),
        allocation_candidate(
            &correlation_graph,
            &second_distinct,
            CandidateSpec::new(
                second_distinct_statement,
                "caps/distinct-independent-class",
                "caps/global-b",
                WorkKind::IndependentCheck,
            )
            .correlation("caps/global-corr-b"),
        ),
    ];
    assert_eq!(
        plan_allocations(&correlation_graph, &one_selection, &distinct)
            .expect("global selection cap")
            .selected()
            .len(),
        1
    );
}

#[test]
#[allow(clippy::too_many_lines)] // All four floors and no-action are one coupled policy law.
fn g0_floors_empty_selection_and_no_action_reserve_are_explicit_and_budget_bounded() {
    let inputs = [
        (
            "floor falsification claim",
            "floors/falsification-class",
            "floors/falsification",
            WorkKind::Falsification,
        ),
        (
            "floor independent-check claim",
            "floors/independent-class",
            "floors/independent",
            WorkKind::IndependentCheck,
        ),
        (
            "floor holdout claim",
            "floors/holdout-class",
            "floors/holdout",
            WorkKind::Holdout,
        ),
        (
            "floor exploration claim",
            "floors/exploration-class",
            "floors/exploration",
            WorkKind::Exploration,
        ),
    ];
    let claims = inputs
        .iter()
        .map(|(statement, class, _, _)| claim(statement, class))
        .collect::<Vec<_>>();
    let graph = allocation_graph(&[
        (&claims[0], "floors/falsification", 1),
        (&claims[1], "floors/independent", 1),
        (&claims[2], "floors/holdout", 1),
        (&claims[3], "floors/exploration", 1),
    ]);
    let resolved_doubt = doubt(0, FIXED_RATE_SCALE, FIXED_RATE_SCALE, FIXED_RATE_SCALE);
    let candidates = inputs
        .iter()
        .enumerate()
        .map(|(index, (statement, class, label, kind))| {
            allocation_candidate(
                &graph,
                &claims[index],
                CandidateSpec::new(statement, class, label, *kind)
                    .cost(2)
                    .doubt(resolved_doubt)
                    .correlation(label),
            )
        })
        .collect::<Vec<_>>();
    let floors = AllocationFloors {
        falsification: 2,
        independent_check: 2,
        holdout: 2,
        exploration: 2,
    };
    let policy = allocation_policy(10, 2, 4, 4, true, floors, "floors");
    let decision = plan_allocations(&graph, &policy, &candidates).expect("floor plan");
    assert_eq!(decision.used_budget(), 8);
    assert_eq!(decision.unallocated_budget(), 2);
    assert_eq!(decision.selected().len(), 4);
    assert!(!decision.no_action_selected());
    assert!(
        decision
            .selected()
            .iter()
            .all(|reservation| reservation.score().weighted_value() == 0)
    );
    let selected_kinds = decision
        .selected()
        .iter()
        .map(|reservation| reservation.kind())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        selected_kinds,
        BTreeSet::from([
            WorkKind::Falsification,
            WorkKind::IndependentCheck,
            WorkKind::Holdout,
            WorkKind::Exploration,
        ])
    );

    let no_floor = allocation_policy(
        10,
        2,
        4,
        0,
        true,
        AllocationFloors::zero(),
        "floors/no-action",
    );
    let no_action = plan_allocations(&graph, &no_floor, &candidates).expect("no-action plan");
    assert!(no_action.no_action_selected());
    assert!(no_action.selected().is_empty());
    assert_eq!(no_action.used_budget(), 0);
    assert_eq!(no_action.unallocated_budget(), 10);

    assert_eq!(
        plan_allocations(&graph, &policy, &candidates[..3]),
        Err(GraphError::FloorUnsatisfied {
            kind: WorkKind::Exploration,
            required: 2,
            selected: 0,
        })
    );

    let positive_candidates = candidates
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let (statement, class, label, kind) = inputs[index];
            allocation_candidate(
                &graph,
                &claims[index],
                CandidateSpec::new(statement, class, label, kind)
                    .cost(2)
                    .utility(2)
                    .correlation(label),
            )
        })
        .collect::<Vec<_>>();
    let reserve_bound = allocation_policy(
        10,
        4,
        4,
        0,
        true,
        AllocationFloors::zero(),
        "floors/reserve-bound",
    );
    let reserved = plan_allocations(&graph, &reserve_bound, &positive_candidates)
        .expect("no-action reserve bound");
    assert_eq!(reserved.selected().len(), 3);
    assert_eq!(reserved.used_budget(), 6);
    assert_eq!(reserved.unallocated_budget(), 4);
}

#[test]
fn g0_snapshot_duplicates_and_anytime_accounting_are_refused_before_selection() {
    let statement = "input validation candidate claim";
    let class = "input-validation/class";
    let claim = claim(statement, class);
    let first_graph = allocation_graph(&[(&claim, "input-validation/first", 10)]);
    let second_graph = allocation_graph(&[(&claim, "input-validation/second", 11)]);
    let complete = allocation_candidate(
        &first_graph,
        &claim,
        CandidateSpec::new(
            statement,
            class,
            "input-validation/complete",
            WorkKind::IndependentCheck,
        ),
    );
    let missing_anytime = allocation_candidate(
        &first_graph,
        &claim,
        CandidateSpec::new(
            statement,
            class,
            "input-validation/missing-anytime",
            WorkKind::IndependentCheck,
        )
        .without_anytime(),
    );
    let required = allocation_policy(
        10,
        0,
        2,
        0,
        true,
        AllocationFloors::zero(),
        "input-validation/required",
    );

    assert_eq!(
        plan_allocations(&second_graph, &required, &[complete.clone()]),
        Err(GraphError::SnapshotMismatch)
    );
    assert_eq!(
        plan_allocations(
            &first_graph,
            &required,
            &[complete.clone(), complete.clone()]
        ),
        Err(GraphError::DuplicateCandidate {
            identity: complete.identity(),
        })
    );
    assert_eq!(
        plan_allocations(&first_graph, &required, &[missing_anytime.clone()]),
        Err(GraphError::AnytimeAccountingRequired {
            candidate: missing_anytime.identity(),
        })
    );

    let optional = allocation_policy(
        10,
        0,
        2,
        0,
        false,
        AllocationFloors::zero(),
        "input-validation/optional",
    );
    let accepted = plan_allocations(&first_graph, &optional, &[missing_anytime])
        .expect("policy explicitly permits absent descriptive anytime accounting");
    assert_eq!(accepted.selected().len(), 1);

    assert_eq!(
        AnytimeAccountingCandidate::new_for_scope(
            complete.scope(),
            "descriptive wsr e-process candidate",
            1,
            0,
            hash("input-validation/zero-observation-state"),
            hash("input-validation/zero-observation-evidence"),
        ),
        Err(GraphError::InvalidValue {
            what: "anytime-accounting observation count must be nonzero",
        })
    );
}

#[test]
fn g0_allocation_candidates_require_registered_claim_exact_lane_cost_and_utility() {
    let statement = "allocation constructor claim";
    let class = "allocation-constructor/class";
    let registered = claim(statement, class);
    let foreign_statement = "allocation constructor foreign claim";
    let foreign_class = "allocation-constructor/foreign-class";
    let foreign = claim(foreign_statement, foreign_class);
    let graph = allocation_graph(&[(&registered, "allocation-constructor", 10)]);
    let profile = doubt(
        500_000,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
    );
    let registered_scope = AllocationWorkScope::new(
        &graph,
        &registered,
        &lane(statement, class),
        WorkKind::IndependentCheck,
        hash("allocation-constructor/zero-cost-work"),
    )
    .expect("registered scope");
    let accounting = Some(anytime_for_scope(
        registered_scope.identity(),
        "allocation-constructor",
    ));

    assert_eq!(
        AllocationCandidate::new(
            &graph,
            &foreign,
            &lane(foreign_statement, foreign_class),
            WorkKind::IndependentCheck,
            hash("allocation-constructor/foreign-work"),
            1,
            1,
            profile,
            hash("allocation-constructor/foreign-prior"),
            hash("allocation-constructor/foreign-correlation"),
            accounting.clone(),
        ),
        Err(GraphError::UnknownEndpoint {
            kind: "allocation claim",
            identity: *foreign.identity().as_hash(),
        })
    );
    assert_eq!(
        AllocationCandidate::new(
            &graph,
            &registered,
            &lane(foreign_statement, foreign_class),
            WorkKind::IndependentCheck,
            hash("allocation-constructor/wrong-lane-work"),
            1,
            1,
            profile,
            hash("allocation-constructor/wrong-lane-prior"),
            hash("allocation-constructor/wrong-lane-correlation"),
            accounting.clone(),
        ),
        Err(GraphError::ClaimLaneMismatch)
    );
    assert!(matches!(
        AllocationCandidate::new(
            &graph,
            &registered,
            &lane(statement, class),
            WorkKind::IndependentCheck,
            hash("allocation-constructor/zero-cost-work"),
            0,
            1,
            profile,
            hash("allocation-constructor/zero-cost-prior"),
            hash("allocation-constructor/zero-cost-correlation"),
            accounting.clone(),
        ),
        Err(GraphError::InvalidValue {
            what: "allocation candidate cost must be nonzero"
        })
    ));
    assert!(matches!(
        AllocationCandidate::new(
            &graph,
            &registered,
            &lane(statement, class),
            WorkKind::IndependentCheck,
            hash("allocation-constructor/zero-utility-work"),
            1,
            0,
            profile,
            hash("allocation-constructor/zero-utility-prior"),
            hash("allocation-constructor/zero-utility-correlation"),
            accounting,
        ),
        Err(GraphError::InvalidValue {
            what: "allocation utility weight must be nonzero"
        })
    ));
}

#[test]
#[allow(clippy::too_many_lines)] // Exact-limit and plus-one mutations share bounded fixtures.
fn g0_public_limits_and_checked_policy_arithmetic_refuse_before_partial_planning() {
    let statement = "bounded limit claim";
    let class = "limits/class";
    let claim = claim(statement, class);
    let node = GraphNode::claim(&claim);
    assert_eq!(
        GraphSnapshot::new(vec![node; MAX_GRAPH_NODES + 1], vec![], vec![]),
        Err(GraphError::TooLarge {
            what: "nodes",
            observed: MAX_GRAPH_NODES + 1,
            cap: MAX_GRAPH_NODES,
        })
    );

    let limit_graph = allocation_graph(&[(&claim, "limits/consumer", 10)]);
    let limit_scope = AllocationWorkScope::new(
        &limit_graph,
        &claim,
        &lane(statement, class),
        WorkKind::IndependentCheck,
        hash("limits/work"),
    )
    .expect("limit scope");
    let oversized_method = "x".repeat(MAX_GRAPH_TEXT_BYTES + 1);
    assert_eq!(
        AnytimeAccountingCandidate::new_for_scope(
            limit_scope.identity(),
            &oversized_method,
            1,
            1,
            hash("limits/oversized-state"),
            hash("limits/oversized-evidence"),
        ),
        Err(GraphError::TooLarge {
            what: "anytime-accounting method",
            observed: MAX_GRAPH_TEXT_BYTES + 1,
            cap: MAX_GRAPH_TEXT_BYTES,
        })
    );

    assert!(matches!(
        AllocationPolicy::new(
            0,
            0,
            1,
            0,
            false,
            AllocationFloors::zero(),
            hash("limits/zero-budget-model"),
            hash("limits/zero-budget-sensitivity"),
        ),
        Err(GraphError::InvalidValue {
            what: "allocation budget must be nonzero"
        })
    ));
    assert!(matches!(
        AllocationPolicy::new(
            2,
            0,
            1,
            2,
            false,
            AllocationFloors::zero(),
            hash("limits/diversity-model"),
            hash("limits/diversity-sensitivity"),
        ),
        Err(GraphError::InvalidValue {
            what: "correlation diversity floor exceeds selection cap"
        })
    ));
    assert!(matches!(
        AllocationPolicy::new(
            2,
            1,
            2,
            0,
            false,
            AllocationFloors {
                falsification: 2,
                independent_check: 0,
                holdout: 0,
                exploration: 0,
            },
            hash("limits/floor-budget-model"),
            hash("limits/floor-budget-sensitivity"),
        ),
        Err(GraphError::InvalidValue {
            what: "allocation floors exceed budget after no-action reserve"
        })
    ));
    assert!(matches!(
        AllocationPolicy::new(
            1,
            2,
            1,
            0,
            false,
            AllocationFloors::zero(),
            hash("limits/reserve-model"),
            hash("limits/reserve-sensitivity"),
        ),
        Err(GraphError::InvalidValue {
            what: "no-action reserve exceeds total budget"
        })
    ));
    let maximum_selection_cap =
        u32::try_from(MAX_ALLOCATION_SELECTIONS).expect("selection cap fits u32");
    assert!(
        AllocationPolicy::new(
            1,
            0,
            maximum_selection_cap,
            0,
            false,
            AllocationFloors::zero(),
            hash("limits/max-selection-model"),
            hash("limits/max-selection-sensitivity"),
        )
        .is_ok()
    );
    assert!(matches!(
        AllocationPolicy::new(
            1,
            0,
            maximum_selection_cap + 1,
            0,
            false,
            AllocationFloors::zero(),
            hash("limits/over-selection-model"),
            hash("limits/over-selection-sensitivity"),
        ),
        Err(GraphError::InvalidValue {
            what: "allocation selection cap is outside the supported range"
        })
    ));
    assert_eq!(
        AllocationPolicy::new(
            u64::MAX,
            0,
            2,
            0,
            false,
            AllocationFloors {
                falsification: u64::MAX,
                independent_check: 1,
                holdout: 0,
                exploration: 0,
            },
            hash("limits/floor-overflow-model"),
            hash("limits/floor-overflow-sensitivity"),
        ),
        Err(GraphError::ArithmeticOverflow {
            what: "floor budget",
        })
    );

    let graph = allocation_graph(&[(&claim, "limits", 1)]);
    let candidate = allocation_candidate(
        &graph,
        &claim,
        CandidateSpec::new(
            statement,
            class,
            "limits/candidate",
            WorkKind::IndependentCheck,
        ),
    );
    let policy = allocation_policy(
        1,
        0,
        1,
        0,
        true,
        AllocationFloors::zero(),
        "limits/candidate-count",
    );
    assert_eq!(
        plan_allocations(
            &graph,
            &policy,
            &vec![candidate; MAX_ALLOCATION_CANDIDATES + 1],
        ),
        Err(GraphError::TooLarge {
            what: "allocation candidates",
            observed: MAX_ALLOCATION_CANDIDATES + 1,
            cap: MAX_ALLOCATION_CANDIDATES,
        })
    );
}

#[test]
fn g0_zero_floors_do_not_sum_irrelevant_huge_candidate_costs() {
    let first_statement = "huge no-action candidate one";
    let second_statement = "huge no-action candidate two";
    let first = claim(first_statement, "huge-cost/first-class");
    let second = claim(second_statement, "huge-cost/second-class");
    let graph = allocation_graph(&[
        (&first, "huge-cost/first", 1),
        (&second, "huge-cost/second", 1),
    ]);
    let resolved = doubt(0, FIXED_RATE_SCALE, FIXED_RATE_SCALE, FIXED_RATE_SCALE);
    let candidates = [
        allocation_candidate(
            &graph,
            &first,
            CandidateSpec::new(
                first_statement,
                "huge-cost/first-class",
                "huge-cost/first",
                WorkKind::IndependentCheck,
            )
            .cost(u64::MAX)
            .doubt(resolved),
        ),
        allocation_candidate(
            &graph,
            &second,
            CandidateSpec::new(
                second_statement,
                "huge-cost/second-class",
                "huge-cost/second",
                WorkKind::IndependentCheck,
            )
            .cost(u64::MAX)
            .doubt(resolved),
        ),
    ];
    let policy = allocation_policy(1, 0, 2, 0, true, AllocationFloors::zero(), "huge-cost");
    let decision = plan_allocations(&graph, &policy, &candidates)
        .expect("zero floors do not inspect irrelevant aggregate cost");
    assert!(decision.no_action_selected());
    assert_eq!(decision.used_budget(), 0);
    assert_eq!(decision.unallocated_budget(), 1);
}

#[test]
fn g0_cancellation_at_every_pass_returns_no_partial_decision_and_replay_is_stable() {
    let statement = "cancellable falsification claim";
    let class = "cancellation/class";
    let claim = claim(statement, class);
    let graph = allocation_graph(&[(&claim, "cancellation", 100)]);
    let candidate = allocation_candidate(
        &graph,
        &claim,
        CandidateSpec::new(
            statement,
            class,
            "cancellation/candidate",
            WorkKind::Falsification,
        )
        .cost(2),
    );
    let candidates = [candidate];
    let policy = allocation_policy(
        4,
        1,
        1,
        1,
        true,
        AllocationFloors {
            falsification: 2,
            independent_check: 0,
            holdout: 0,
            exploration: 0,
        },
        "cancellation",
    );
    let baseline = plan_allocations(&graph, &policy, &candidates).expect("baseline decision");

    for target in [
        PlanningPass::InputValidation,
        PlanningPass::Feasibility,
        PlanningPass::Floor(WorkKind::Falsification),
        PlanningPass::Ranking,
        PlanningPass::Finalization,
    ] {
        let mut observed_target = false;
        let cancelled = plan_allocations_with_cancel(&graph, &policy, &candidates, |pass| {
            if pass == target {
                observed_target = true;
                true
            } else {
                false
            }
        });
        assert!(observed_target, "planner never polled {target:?}");
        assert_eq!(cancelled, Err(GraphError::Cancelled { pass: target }));
        assert_eq!(
            plan_allocations(&graph, &policy, &candidates),
            Ok(baseline.clone()),
            "a cancelled pass must not mutate a later replay"
        );
    }

    let mut finalization_polls = 0u8;
    let after_identity_assembly =
        plan_allocations_with_cancel(&graph, &policy, &candidates, |pass| {
            if pass == PlanningPass::Finalization {
                finalization_polls += 1;
                finalization_polls == 2
            } else {
                false
            }
        });
    assert_eq!(finalization_polls, 2);
    assert_eq!(
        after_identity_assembly,
        Err(GraphError::Cancelled {
            pass: PlanningPass::Finalization,
        })
    );
    assert_eq!(
        plan_allocations(&graph, &policy, &candidates),
        Ok(baseline),
        "cancellation after receipt assembly must still publish no partial decision"
    );
}

#[test]
fn g2_high_consequence_weak_claim_wins_without_starving_blind_falsification() {
    let high_statement = "high consequence weak structural claim";
    let blind_statement = "blind falsification sentinel";
    let high = claim(high_statement, "priority/high-class");
    let blind = claim(blind_statement, "priority/blind-class");
    let graph = allocation_graph(&[
        (&high, "priority/high", 1_000),
        (&blind, "priority/blind", 1),
    ]);
    let high_candidate = allocation_candidate(
        &graph,
        &high,
        CandidateSpec::new(
            high_statement,
            "priority/high-class",
            "priority/high-candidate",
            WorkKind::IndependentCheck,
        )
        .cost(4)
        .utility(2)
        .doubt(doubt(
            900_000,
            FIXED_RATE_SCALE,
            FIXED_RATE_SCALE,
            FIXED_RATE_SCALE,
        ))
        .correlation("priority/high-correlation"),
    );
    let blind_candidate = allocation_candidate(
        &graph,
        &blind,
        CandidateSpec::new(
            blind_statement,
            "priority/blind-class",
            "priority/blind-candidate",
            WorkKind::Falsification,
        )
        .cost(2)
        .doubt(doubt(
            100_000,
            FIXED_RATE_SCALE,
            FIXED_RATE_SCALE,
            FIXED_RATE_SCALE,
        ))
        .correlation("priority/blind-correlation"),
    );
    let policy = allocation_policy(
        6,
        0,
        2,
        2,
        true,
        AllocationFloors {
            falsification: 2,
            independent_check: 0,
            holdout: 0,
            exploration: 0,
        },
        "priority",
    );
    let decision = plan_allocations(
        &graph,
        &policy,
        &[blind_candidate.clone(), high_candidate.clone()],
    )
    .expect("priority plan");
    assert_eq!(decision.ranked()[0].candidate(), high_candidate.identity());
    assert!(
        decision.ranked()[0].score().weighted_value()
            > decision.ranked()[1].score().weighted_value()
    );
    let selected = decision
        .selected()
        .iter()
        .map(|reservation| reservation.candidate())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        selected,
        BTreeSet::from([high_candidate.identity(), blind_candidate.identity()])
    );
    assert_eq!(decision.used_budget(), 6);
    assert_eq!(decision.unallocated_budget(), 0);
}

#[test]
#[allow(clippy::too_many_lines)] // Duplicate, diversity, and de-correlation mutations are coupled.
fn g3_correlated_duplicates_cannot_multiply_budget_or_fake_diversity() {
    let first_statement = "correlated duplicate first claim";
    let second_statement = "correlated duplicate second claim";
    let sentinel_statement = "independent sentinel claim";
    let first = claim(first_statement, "correlation/first-class");
    let second = claim(second_statement, "correlation/second-class");
    let sentinel = claim(sentinel_statement, "correlation/sentinel-class");
    let graph = allocation_graph(&[
        (&first, "correlation/first", 100),
        (&second, "correlation/second", 100),
        (&sentinel, "correlation/sentinel", 10),
    ]);
    let first_duplicate = allocation_candidate(
        &graph,
        &first,
        CandidateSpec::new(
            first_statement,
            "correlation/first-class",
            "correlation/duplicate-a",
            WorkKind::IndependentCheck,
        )
        .cost(2)
        .correlation("correlation/shared-evidence"),
    );
    let second_duplicate = allocation_candidate(
        &graph,
        &second,
        CandidateSpec::new(
            second_statement,
            "correlation/second-class",
            "correlation/duplicate-b",
            WorkKind::IndependentCheck,
        )
        .cost(2)
        .correlation("correlation/shared-evidence"),
    );
    let sentinel_candidate = allocation_candidate(
        &graph,
        &sentinel,
        CandidateSpec::new(
            sentinel_statement,
            "correlation/sentinel-class",
            "correlation/sentinel-candidate",
            WorkKind::Exploration,
        )
        .cost(2)
        .correlation("correlation/independent-sentinel"),
    );
    let candidates = [
        first_duplicate.clone(),
        second_duplicate.clone(),
        sentinel_candidate.clone(),
    ];
    let policy = allocation_policy(6, 0, 3, 2, true, AllocationFloors::zero(), "correlation");
    let decision = plan_allocations(&graph, &policy, &candidates).expect("correlation plan");
    let selected = decision
        .selected()
        .iter()
        .map(|reservation| reservation.candidate())
        .collect::<BTreeSet<_>>();
    assert_eq!(selected.len(), 2);
    assert!(selected.contains(&sentinel_candidate.identity()));
    assert_ne!(
        selected.contains(&first_duplicate.identity()),
        selected.contains(&second_duplicate.identity()),
        "exactly one representative of a correlation class may consume budget"
    );
    assert_eq!(decision.used_budget(), 4);
    assert_eq!(decision.unallocated_budget(), 2);

    let impossible_diversity = allocation_policy(
        6,
        0,
        3,
        3,
        true,
        AllocationFloors::zero(),
        "correlation/impossible-diversity",
    );
    assert_eq!(
        plan_allocations(&graph, &impossible_diversity, &candidates),
        Err(GraphError::DiversityFloorUnsatisfied {
            required: 3,
            selected: 2,
        })
    );

    let independent_second = allocation_candidate(
        &graph,
        &second,
        CandidateSpec::new(
            second_statement,
            "correlation/second-class",
            "correlation/independent-b",
            WorkKind::IndependentCheck,
        )
        .cost(2)
        .correlation("correlation/truly-independent-b"),
    );
    let independent_candidates = [first_duplicate, independent_second, sentinel_candidate];
    let independent = plan_allocations(&graph, &impossible_diversity, &independent_candidates)
        .expect("three genuinely distinct correlation classes");
    assert_eq!(independent.selected().len(), 3);
    assert_eq!(independent.used_budget(), 6);
}

#[test]
fn g3_support_decomposition_preserves_reachable_consequence_and_score() {
    let root_statement = "decomposition root claim";
    let middle_statement = "decomposition intermediate lemma";
    let leaf_statement = "decomposition consumer claim";
    let root = claim(root_statement, "decomposition/root-class");
    let middle = claim(middle_statement, "decomposition/middle-class");
    let leaf = claim(leaf_statement, "decomposition/leaf-class");
    let root_state = unknown_state(&root);
    let middle_state = unknown_state(&middle);
    let nodes = vec![
        GraphNode::claim(&root),
        GraphNode::authority(&root_state),
        GraphNode::claim(&middle),
        GraphNode::authority(&middle_state),
        GraphNode::claim(&leaf),
        GraphNode::consumer(&leaf, hash("decomposition/leaf-consumer"), 100)
            .expect("leaf consumer"),
        support_evidence_node(&leaf, "decomposition/direct"),
        support_evidence_node(&middle, "decomposition/root-middle"),
        support_evidence_node(&leaf, "decomposition/middle-leaf"),
    ];
    let direct = GraphSnapshot::new(
        nodes.clone(),
        vec![
            support(&root_state, &middle, "decomposition/root-middle"),
            support(&root_state, &leaf, "decomposition/direct"),
        ],
        vec![],
    )
    .expect("direct support graph");
    let decomposed = GraphSnapshot::new(
        nodes,
        vec![
            support(&root_state, &middle, "decomposition/root-middle"),
            support(&middle_state, &leaf, "decomposition/middle-leaf"),
        ],
        vec![],
    )
    .expect("decomposed support graph");
    assert_ne!(direct.identity(), decomposed.identity());
    assert_eq!(direct.consequence(root.identity()), Ok(102));
    assert_eq!(decomposed.consequence(root.identity()), Ok(102));

    let spec = CandidateSpec::new(
        root_statement,
        "decomposition/root-class",
        "decomposition/candidate",
        WorkKind::IndependentCheck,
    );
    let direct_candidate = allocation_candidate(&direct, &root, spec);
    let decomposed_candidate = allocation_candidate(&decomposed, &root, spec);
    assert_ne!(direct_candidate.identity(), decomposed_candidate.identity());
    let policy = allocation_policy(1, 0, 1, 1, true, AllocationFloors::zero(), "decomposition");
    let direct_decision =
        plan_allocations(&direct, &policy, &[direct_candidate]).expect("direct decision");
    let decomposed_decision = plan_allocations(&decomposed, &policy, &[decomposed_candidate])
        .expect("decomposed decision");
    assert_eq!(
        direct_decision.ranked()[0].score().weighted_value(),
        decomposed_decision.ranked()[0].score().weighted_value()
    );
    assert_ne!(direct_decision.identity(), decomposed_decision.identity());
}

#[test]
#[allow(clippy::too_many_lines)] // The diamond, duplicate attacks, and clean control are one law.
fn g3_attack_coverage_and_transitive_attack_count_change_descriptive_score() {
    let root_statement = "attacked upstream claim";
    let left_statement = "left attack propagation lemma";
    let right_statement = "right attack propagation lemma";
    let child_statement = "downstream allocation claim";
    let root = claim(root_statement, "attack-score/root-class");
    let left = claim(left_statement, "attack-score/left-class");
    let right = claim(right_statement, "attack-score/right-class");
    let child = claim(child_statement, "attack-score/child-class");
    let root_state = unknown_state(&root);
    let left_state = unknown_state(&left);
    let right_state = unknown_state(&right);
    let support = [
        support(&root_state, &left, "attack-score/root-left"),
        support(&root_state, &right, "attack-score/root-right"),
        support(&left_state, &child, "attack-score/left-child"),
        support(&right_state, &child, "attack-score/right-child"),
    ];
    let (counterexample_a, attack_a) = attack(&root, "attack-score/a");
    let (counterexample_b, attack_b) = attack(&root, "attack-score/b");
    let attacked_graph = GraphSnapshot::new(
        vec![
            GraphNode::claim(&root),
            GraphNode::authority(&root_state),
            GraphNode::claim(&left),
            GraphNode::authority(&left_state),
            GraphNode::claim(&right),
            GraphNode::authority(&right_state),
            GraphNode::claim(&child),
            GraphNode::consumer(&child, hash("attack-score/consumer"), 100).expect("consumer"),
            support_evidence_node(&left, "attack-score/root-left"),
            support_evidence_node(&right, "attack-score/root-right"),
            support_evidence_node(&child, "attack-score/left-child"),
            support_evidence_node(&child, "attack-score/right-child"),
            GraphNode::counterexample(&counterexample_a),
            GraphNode::counterexample(&counterexample_b),
            attack_evidence_nodes(&root, "attack-score/a")[0],
            attack_evidence_nodes(&root, "attack-score/a")[1],
            attack_evidence_nodes(&root, "attack-score/b")[0],
            attack_evidence_nodes(&root, "attack-score/b")[1],
        ],
        support.to_vec(),
        vec![attack_a, attack_b],
    )
    .expect("attacked graph");
    let clean_graph = GraphSnapshot::new(
        vec![
            GraphNode::claim(&root),
            GraphNode::authority(&root_state),
            GraphNode::claim(&left),
            GraphNode::authority(&left_state),
            GraphNode::claim(&right),
            GraphNode::authority(&right_state),
            GraphNode::claim(&child),
            GraphNode::consumer(&child, hash("attack-score/consumer"), 100).expect("consumer"),
            support_evidence_node(&left, "attack-score/root-left"),
            support_evidence_node(&right, "attack-score/root-right"),
            support_evidence_node(&child, "attack-score/left-child"),
            support_evidence_node(&child, "attack-score/right-child"),
        ],
        support.to_vec(),
        vec![],
    )
    .expect("clean comparison graph");
    let covered_profile = doubt(
        200_000,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
    );
    let attacked = allocation_candidate(
        &attacked_graph,
        &child,
        CandidateSpec::new(
            child_statement,
            "attack-score/child-class",
            "attack-score/attacked",
            WorkKind::Falsification,
        )
        .doubt(covered_profile),
    );
    let clean = allocation_candidate(
        &clean_graph,
        &child,
        CandidateSpec::new(
            child_statement,
            "attack-score/child-class",
            "attack-score/clean",
            WorkKind::Falsification,
        )
        .doubt(covered_profile),
    );
    let policy = allocation_policy(1, 0, 1, 1, true, AllocationFloors::zero(), "attack-score");
    let attacked_decision = plan_allocations(&attacked_graph, &policy, &[attacked])
        .expect("attacked downstream decision");
    let clean_decision =
        plan_allocations(&clean_graph, &policy, &[clean]).expect("clean downstream decision");
    let attacked_score = attacked_decision.ranked()[0].score();
    let clean_score = clean_decision.ranked()[0].score();
    assert_eq!(attacked_graph.attack_count(root.identity()), 2);
    assert_eq!(attacked_graph.attack_count(left.identity()), 2);
    assert_eq!(attacked_graph.attack_count(right.identity()), 2);
    assert_eq!(attacked_graph.attack_count(child.identity()), 2);
    assert_eq!(attacked_graph.direct_attack_count(root.identity()), 2);
    assert_eq!(attacked_graph.direct_attack_count(child.identity()), 0);
    assert_eq!(clean_graph.attack_count(child.identity()), 0);
    assert_eq!(attacked_score.attack_count(), 2);
    assert_eq!(clean_score.attack_count(), 0);
    assert_eq!(attacked_score.consequence(), 100);
    assert_eq!(attacked_score.doubt(), FixedRate::ONE);
    assert_eq!(attacked_score.weighted_value(), 100);
    assert_eq!(clean_score.doubt().parts_per_million(), 200_000);
    assert_eq!(clean_score.weighted_value(), 20);
    assert!(attacked_score.weighted_value() > clean_score.weighted_value());
}

#[test]
fn g3_utility_perturbation_changes_rank_while_prior_perturbation_is_retained() {
    let target_statement = "utility perturbation target";
    let reference_statement = "utility perturbation reference";
    let target = claim(target_statement, "perturbation/target-class");
    let reference = claim(reference_statement, "perturbation/reference-class");
    let graph = allocation_graph(&[
        (&target, "perturbation/target", 100),
        (&reference, "perturbation/reference", 100),
    ]);
    let target_base = allocation_candidate(
        &graph,
        &target,
        CandidateSpec::new(
            target_statement,
            "perturbation/target-class",
            "perturbation/target",
            WorkKind::IndependentCheck,
        )
        .utility(1)
        .correlation("perturbation/target-correlation"),
    );
    let reference_candidate = allocation_candidate(
        &graph,
        &reference,
        CandidateSpec::new(
            reference_statement,
            "perturbation/reference-class",
            "perturbation/reference",
            WorkKind::IndependentCheck,
        )
        .utility(2)
        .correlation("perturbation/reference-correlation"),
    );
    let policy = allocation_policy(1, 0, 1, 1, true, AllocationFloors::zero(), "perturbation");
    let baseline = plan_allocations(
        &graph,
        &policy,
        &[target_base.clone(), reference_candidate.clone()],
    )
    .expect("baseline ranking");
    assert_eq!(
        baseline.ranked()[0].candidate(),
        reference_candidate.identity()
    );

    let target_boosted = allocation_candidate(
        &graph,
        &target,
        CandidateSpec::new(
            target_statement,
            "perturbation/target-class",
            "perturbation/target",
            WorkKind::IndependentCheck,
        )
        .utility(3)
        .correlation("perturbation/target-correlation"),
    );
    let boosted = plan_allocations(
        &graph,
        &policy,
        &[reference_candidate, target_boosted.clone()],
    )
    .expect("boosted ranking");
    assert_eq!(boosted.ranked()[0].candidate(), target_boosted.identity());
    assert!(
        boosted.ranked()[0].score().weighted_value()
            > baseline.ranked()[0].score().weighted_value()
    );

    let prior_mutated = allocation_candidate(
        &graph,
        &target,
        CandidateSpec::new(
            target_statement,
            "perturbation/target-class",
            "perturbation/target",
            WorkKind::IndependentCheck,
        )
        .utility(1)
        .prior("perturbation/alternative-prior")
        .correlation("perturbation/target-correlation"),
    );
    assert_ne!(prior_mutated.identity(), target_base.identity());
    let base_prior_decision =
        plan_allocations(&graph, &policy, &[target_base]).expect("base-prior decision");
    let changed_prior_decision =
        plan_allocations(&graph, &policy, &[prior_mutated]).expect("changed-prior decision");
    assert_eq!(
        base_prior_decision.ranked()[0].score(),
        changed_prior_decision.ranked()[0].score(),
        "the opaque prior artifact is retained but is not invented into a numeric prior"
    );
    assert_ne!(
        base_prior_decision.identity(),
        changed_prior_decision.identity(),
        "a different retained prior must move the decision receipt identity"
    );
}

#[test]
fn g3_candidate_identity_is_sensitive_to_every_planning_input() {
    let statement = "candidate identity mutation claim";
    let class = "candidate-identity/class";
    let claim = claim(statement, class);
    let graph = allocation_graph(&[(&claim, "candidate-identity", 100)]);
    let base = CandidateSpec::new(
        statement,
        class,
        "candidate-identity/base",
        WorkKind::IndependentCheck,
    )
    .work("candidate-identity/work")
    .prior("candidate-identity/prior")
    .correlation("candidate-identity/correlation");
    let variants = [
        base,
        base.cost(2),
        base.utility(2),
        base.doubt(doubt(
            600_000,
            FIXED_RATE_SCALE,
            FIXED_RATE_SCALE,
            FIXED_RATE_SCALE,
        )),
        base.doubt(doubt(500_000, 900_000, FIXED_RATE_SCALE, FIXED_RATE_SCALE)),
        base.doubt(doubt(500_000, FIXED_RATE_SCALE, 900_000, FIXED_RATE_SCALE)),
        base.doubt(doubt(500_000, FIXED_RATE_SCALE, FIXED_RATE_SCALE, 900_000)),
        base.prior("candidate-identity/other-prior"),
        base.correlation("candidate-identity/other-correlation"),
        base.work("candidate-identity/other-work"),
        base.without_anytime(),
        CandidateSpec {
            kind: WorkKind::Falsification,
            ..base
        },
        CandidateSpec {
            label: "candidate-identity/other-anytime",
            ..base
        },
    ];
    let identities = variants
        .into_iter()
        .map(|spec| allocation_candidate(&graph, &claim, spec).identity())
        .collect::<BTreeSet<_>>();
    assert_eq!(identities.len(), variants.len());

    let changed_graph = allocation_graph(&[(&claim, "candidate-identity", 101)]);
    let original = allocation_candidate(&graph, &claim, base);
    let rebound = allocation_candidate(&changed_graph, &claim, base);
    assert_ne!(original.graph(), rebound.graph());
    assert_ne!(original.identity(), rebound.identity());
}

#[test]
#[allow(clippy::too_many_lines)] // Each canonical field has one change-only mutation.
fn g3_anytime_accounting_and_policy_identities_bind_every_declared_field() {
    let scope_claim = claim("anytime scope identity claim", "anytime-identity/class");
    let scope_graph = allocation_graph(&[(&scope_claim, "anytime-identity/consumer", 10)]);
    let scope_a = AllocationWorkScope::new(
        &scope_graph,
        &scope_claim,
        &lane("anytime scope identity claim", "anytime-identity/class"),
        WorkKind::IndependentCheck,
        hash("anytime-identity/work-a"),
    )
    .expect("scope a")
    .identity();
    let scope_b = AllocationWorkScope::new(
        &scope_graph,
        &scope_claim,
        &lane("anytime scope identity claim", "anytime-identity/class"),
        WorkKind::Falsification,
        hash("anytime-identity/work-b"),
    )
    .expect("scope b")
    .identity();
    let make_accounting = |scope, method, schema, observations, state, evidence| {
        AnytimeAccountingCandidate::new_for_scope(
            scope,
            method,
            schema,
            observations,
            hash(state),
            hash(evidence),
        )
        .expect("anytime identity fixture")
    };
    let accounting = [
        make_accounting(
            scope_a,
            "wsr e-process",
            1,
            7,
            "anytime/state",
            "anytime/evidence",
        ),
        make_accounting(
            scope_b,
            "wsr e-process",
            1,
            7,
            "anytime/state",
            "anytime/evidence",
        ),
        make_accounting(
            scope_a,
            "safe wsr e-process",
            1,
            7,
            "anytime/state",
            "anytime/evidence",
        ),
        make_accounting(
            scope_a,
            "wsr e-process",
            2,
            7,
            "anytime/state",
            "anytime/evidence",
        ),
        make_accounting(
            scope_a,
            "wsr e-process",
            1,
            8,
            "anytime/state",
            "anytime/evidence",
        ),
        make_accounting(
            scope_a,
            "wsr e-process",
            1,
            7,
            "anytime/other-state",
            "anytime/evidence",
        ),
        make_accounting(
            scope_a,
            "wsr e-process",
            1,
            7,
            "anytime/state",
            "anytime/other-evidence",
        ),
        AnytimeAccountingCandidate::new_joint_ledger(
            hash("anytime/joint-ledger"),
            vec![scope_a, scope_b],
            "wsr e-process",
            1,
            7,
            hash("anytime/state"),
            hash("anytime/evidence"),
        )
        .expect("joint ledger accounting"),
    ];
    assert_eq!(
        accounting
            .iter()
            .map(AnytimeAccountingCandidate::identity)
            .collect::<BTreeSet<_>>()
            .len(),
        accounting.len()
    );
    assert_eq!(
        accounting[0].identity(),
        make_accounting(
            scope_a,
            "  wsr   e-process ",
            1,
            7,
            "anytime/state",
            "anytime/evidence",
        )
        .identity()
    );

    let base_floors = AllocationFloors {
        falsification: 1,
        independent_check: 0,
        holdout: 0,
        exploration: 0,
    };
    let make_policy = |total,
                       reserve,
                       max_selections,
                       min_classes,
                       require_anytime,
                       floors,
                       utility,
                       sensitivity| {
        AllocationPolicy::new(
            total,
            reserve,
            max_selections,
            min_classes,
            require_anytime,
            floors,
            hash(utility),
            hash(sensitivity),
        )
        .expect("policy identity fixture")
    };
    let policies = [
        make_policy(
            10,
            1,
            4,
            1,
            true,
            base_floors,
            "policy/utility",
            "policy/sensitivity",
        ),
        make_policy(
            11,
            1,
            4,
            1,
            true,
            base_floors,
            "policy/utility",
            "policy/sensitivity",
        ),
        make_policy(
            10,
            2,
            4,
            1,
            true,
            base_floors,
            "policy/utility",
            "policy/sensitivity",
        ),
        make_policy(
            10,
            1,
            5,
            1,
            true,
            base_floors,
            "policy/utility",
            "policy/sensitivity",
        ),
        make_policy(
            10,
            1,
            4,
            2,
            true,
            base_floors,
            "policy/utility",
            "policy/sensitivity",
        ),
        make_policy(
            10,
            1,
            4,
            1,
            false,
            base_floors,
            "policy/utility",
            "policy/sensitivity",
        ),
        make_policy(
            10,
            1,
            4,
            1,
            true,
            AllocationFloors {
                falsification: 0,
                independent_check: 1,
                holdout: 0,
                exploration: 0,
            },
            "policy/utility",
            "policy/sensitivity",
        ),
        make_policy(
            10,
            1,
            4,
            1,
            true,
            base_floors,
            "policy/other-utility",
            "policy/sensitivity",
        ),
        make_policy(
            10,
            1,
            4,
            1,
            true,
            base_floors,
            "policy/utility",
            "policy/other-sensitivity",
        ),
    ];
    assert_eq!(
        policies
            .iter()
            .map(AllocationPolicy::identity)
            .collect::<BTreeSet<_>>()
            .len(),
        policies.len()
    );
}

#[test]
fn g3_crossing_lane_and_correlation_constraints_choose_the_feasible_portfolio() {
    let first_statement = "crossing constraint first claim";
    let second_statement = "crossing constraint second claim";
    let first = claim(first_statement, "crossing/first-class");
    let second = claim(second_statement, "crossing/second-class");
    let graph = allocation_graph(&[
        (&first, "crossing/first", 100),
        (&second, "crossing/second", 100),
    ]);
    let tempting = allocation_candidate(
        &graph,
        &first,
        CandidateSpec::new(
            first_statement,
            "crossing/first-class",
            "crossing/tempting",
            WorkKind::Falsification,
        )
        .utility(3)
        .correlation("crossing/correlation-x"),
    );
    let lane_alternative = allocation_candidate(
        &graph,
        &first,
        CandidateSpec::new(
            first_statement,
            "crossing/first-class",
            "crossing/lane-alternative",
            WorkKind::Falsification,
        )
        .utility(2)
        .correlation("crossing/correlation-y"),
    );
    let correlation_alternative = allocation_candidate(
        &graph,
        &second,
        CandidateSpec::new(
            second_statement,
            "crossing/second-class",
            "crossing/correlation-alternative",
            WorkKind::Holdout,
        )
        .utility(1)
        .correlation("crossing/correlation-x"),
    );
    let policy = allocation_policy(
        2,
        0,
        2,
        2,
        true,
        AllocationFloors {
            falsification: 1,
            independent_check: 0,
            holdout: 1,
            exploration: 0,
        },
        "crossing",
    );
    let candidates = vec![
        tempting.clone(),
        correlation_alternative.clone(),
        lane_alternative.clone(),
    ];
    let decision =
        plan_allocations(&graph, &policy, &candidates).expect("a feasible floor portfolio exists");
    let selected = decision
        .selected()
        .iter()
        .map(|reservation| reservation.candidate())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        selected,
        BTreeSet::from([
            lane_alternative.identity(),
            correlation_alternative.identity(),
        ])
    );
    assert!(!selected.contains(&tempting.identity()));
    assert_eq!(decision.used_budget(), 2);
    for permutation in permutations(&candidates) {
        assert_eq!(
            plan_allocations(&graph, &policy, &permutation),
            Ok(decision.clone())
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)] // Covers Frechet-Boole, theorem tightening, outward rounding, and adversarial mutants.
fn g0_doubt_envelope_is_dependence_robust_and_theorem_tightening_is_bound_and_outward_rounded() {
    // Two disjoint 0.5 risks have true union 1.0; dependence-free default MUST NOT return 0.75.
    let disjoint_pair = doubt(500_000, 500_000, FIXED_RATE_SCALE, FIXED_RATE_SCALE);
    let default_env = disjoint_pair.envelope();
    assert_eq!(default_env.lower().parts_per_million(), 500_000);
    assert_eq!(default_env.upper().parts_per_million(), FIXED_RATE_SCALE);
    assert_eq!(
        default_env.regime(),
        DoubtDependenceRegime::DependenceFreeFrechetBoole
    );
    assert_eq!(
        disjoint_pair.combined().parts_per_million(),
        FIXED_RATE_SCALE
    );

    // MutuallyIndependent theorem receipt tightens [0.5, 1.0] to exact [0.75, 0.75].
    let indep_receipt = DependenceTheoremReceipt::new(
        1,
        DependenceTheoremKind::MutuallyIndependent,
        disjoint_pair,
        hash("dep/indep-artifact"),
        hash("dep/indep-checker"),
    )
    .expect("mutually independent receipt");
    let indep_env = disjoint_pair
        .envelope_with_theorem(&indep_receipt)
        .expect("mutually independent envelope");
    assert_eq!(indep_env.lower().parts_per_million(), 750_000);
    assert_eq!(indep_env.upper().parts_per_million(), 750_000);

    // ComonotoneNested theorem receipt collapses [0.5, 1.0] to [0.5, 0.5].
    let comonotone_receipt = DependenceTheoremReceipt::new(
        1,
        DependenceTheoremKind::ComonotoneNested,
        disjoint_pair,
        hash("dep/comonotone-artifact"),
        hash("dep/comonotone-checker"),
    )
    .expect("comonotone receipt");
    let comonotone_env = disjoint_pair
        .envelope_with_theorem(&comonotone_receipt)
        .expect("comonotone envelope");
    assert_eq!(comonotone_env.lower().parts_per_million(), 500_000);
    assert_eq!(comonotone_env.upper().parts_per_million(), 500_000);
    assert_eq!(
        comonotone_env.regime(),
        DoubtDependenceRegime::ComonotoneNestedTheorem
    );

    // CertifiedCopulaEnvelope admits interior tightening strictly inside Frechet-Boole.
    let copula_receipt = DependenceTheoremReceipt::new(
        1,
        DependenceTheoremKind::CertifiedCopulaEnvelope {
            lower: FixedRate::new(600_000).expect("lower"),
            upper: FixedRate::new(850_000).expect("upper"),
        },
        disjoint_pair,
        hash("dep/copula-artifact"),
        hash("dep/copula-checker"),
    )
    .expect("valid copula receipt");
    let copula_env = disjoint_pair
        .envelope_with_theorem(&copula_receipt)
        .expect("copula envelope");
    assert_eq!(copula_env.lower().parts_per_million(), 600_000);
    assert_eq!(copula_env.upper().parts_per_million(), 850_000);
    assert_eq!(
        copula_env.regime(),
        DoubtDependenceRegime::CertifiedCopulaTheorem
    );

    // Outward fixed-point rounding mutant: r = [1_001, 1_001, 0, 0] ppm has exact
    // independent union 0.002000998999 = 2_000.998999 ppm -> [2_000, 2_001].
    let sub_ppm = doubt(
        1_001,
        FIXED_RATE_SCALE - 1_001,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
    );
    let sub_ppm_receipt = DependenceTheoremReceipt::new(
        1,
        DependenceTheoremKind::MutuallyIndependent,
        sub_ppm,
        hash("dep/rounding-artifact"),
        hash("dep/rounding-checker"),
    )
    .expect("rounding receipt");
    let sub_ppm_env = sub_ppm
        .envelope_with_theorem(&sub_ppm_receipt)
        .expect("rounding envelope");
    assert_eq!(sub_ppm_env.lower().parts_per_million(), 2_000);
    assert_eq!(sub_ppm_env.upper().parts_per_million(), 2_001);
    assert!(sub_ppm_env.lower() < sub_ppm_env.upper());

    // Adversarial copula bounds outside Frechet-Boole or inverted must refuse.
    assert!(matches!(
        DependenceTheoremReceipt::new(
            1,
            DependenceTheoremKind::CertifiedCopulaEnvelope {
                lower: FixedRate::new(499_999).expect("too low"),
                upper: FixedRate::new(800_000).expect("ok"),
            },
            disjoint_pair,
            hash("dep/bad-low"),
            hash("dep/checker"),
        ),
        Err(GraphError::InvalidDependenceTheorem { .. })
    ));
    let small = doubt(100_000, 900_000, FIXED_RATE_SCALE, FIXED_RATE_SCALE);
    assert!(matches!(
        DependenceTheoremReceipt::new(
            1,
            DependenceTheoremKind::CertifiedCopulaEnvelope {
                lower: FixedRate::new(100_000).expect("ok"),
                upper: FixedRate::new(200_001).expect("above Boole sum"),
            },
            small,
            hash("dep/bad-high"),
            hash("dep/checker"),
        ),
        Err(GraphError::InvalidDependenceTheorem { .. })
    ));
    assert!(matches!(
        DependenceTheoremReceipt::new(
            1,
            DependenceTheoremKind::CertifiedCopulaEnvelope {
                lower: FixedRate::new(800_000).expect("inverted lower"),
                upper: FixedRate::new(700_000).expect("inverted upper"),
            },
            disjoint_pair,
            hash("dep/inverted"),
            hash("dep/checker"),
        ),
        Err(GraphError::InvalidDependenceTheorem { .. })
    ));

    // Replaying a theorem receipt onto a different DoubtProfile must refuse.
    assert_eq!(
        small.envelope_with_theorem(&indep_receipt),
        Err(GraphError::DependenceTheoremProfileMismatch)
    );

    // Unadjudicated threat conservatively forces upper = 1 while retaining certified lower.
    let threatened = disjoint_pair
        .envelope_with_unadjudicated_threats(1, Some(&indep_receipt))
        .expect("threatened envelope");
    assert_eq!(threatened.lower().parts_per_million(), 750_000);
    assert_eq!(threatened.upper(), FixedRate::ONE);

    // Safety ranking in plan_allocations uses upper bound (1.0 default vs 0.75 with theorem).
    let stmt = "dependence ranking claim";
    let cls = "dep/rank-class";
    let c = claim(stmt, cls);
    let g = allocation_graph(&[(&c, "dep/consumer", 100)]);
    let charter = lane(stmt, cls);
    let work = hash("dep/work");
    let scope =
        AllocationWorkScope::new(&g, &c, &charter, WorkKind::Falsification, work).expect("scope");
    let acct = anytime_for_scope(scope.identity(), "dep/acct");
    let cand_default = AllocationCandidate::new(
        &g,
        &c,
        &charter,
        WorkKind::Falsification,
        work,
        1,
        1,
        disjoint_pair,
        hash("dep/prior"),
        hash("dep/corr"),
        Some(acct.clone()),
    )
    .expect("default candidate");
    let cand_indep = AllocationCandidate::new_with_dependence_theorem(
        &g,
        &c,
        &charter,
        WorkKind::Falsification,
        work,
        1,
        1,
        disjoint_pair,
        Some(indep_receipt),
        hash("dep/prior"),
        hash("dep/corr"),
        Some(acct.clone()),
    )
    .expect("theorem candidate");
    assert_ne!(cand_default.identity(), cand_indep.identity());
    assert_eq!(
        AllocationCandidate::new_with_dependence_theorem(
            &g,
            &c,
            &charter,
            WorkKind::Falsification,
            work,
            1,
            1,
            small,
            Some(indep_receipt),
            hash("dep/prior"),
            hash("dep/corr"),
            Some(acct),
        ),
        Err(GraphError::DependenceTheoremProfileMismatch)
    );

    let pol = allocation_policy(10, 0, 1, 0, true, AllocationFloors::zero(), "dep/pol");
    let dec_default = plan_allocations(&g, &pol, &[cand_default]).expect("default decision");
    let dec_indep = plan_allocations(&g, &pol, &[cand_indep]).expect("indep decision");
    assert_eq!(dec_default.ranked()[0].score().weighted_value(), 100);
    assert_eq!(
        dec_default.ranked()[0]
            .score()
            .doubt_lower()
            .parts_per_million(),
        500_000
    );
    assert_eq!(
        dec_default.ranked()[0]
            .score()
            .doubt_upper()
            .parts_per_million(),
        FIXED_RATE_SCALE
    );
    assert_eq!(dec_indep.ranked()[0].score().weighted_value(), 75);
    assert_eq!(
        dec_indep.ranked()[0]
            .score()
            .doubt_upper()
            .parts_per_million(),
        750_000
    );
}

#[test]
#[allow(clippy::too_many_lines)] // Exercises all cross-scope replay axes plus legitimate joint spending ledger.
fn g0_anytime_accounting_enforces_exact_work_scope_anti_replay_and_joint_spending_ledger() {
    let stmt_a = "anytime scope claim alpha";
    let stmt_b = "anytime scope claim beta";
    let stmt_c = "anytime scope claim gamma";
    let cls_a = "scope/class-alpha";
    let cls_b = "scope/class-beta";
    let cls_c = "scope/class-gamma";
    let claim_a = claim(stmt_a, cls_a);
    let claim_b = claim(stmt_b, cls_b);
    let claim_c = claim(stmt_c, cls_c);
    let graph1 = allocation_graph(&[
        (&claim_a, "scope/cons-a", 100),
        (&claim_b, "scope/cons-b", 100),
        (&claim_c, "scope/cons-c", 100),
    ]);
    let graph2 = allocation_graph(&[(&claim_a, "scope/cons-a-alt", 101)]);

    let charter_a = lane(stmt_a, cls_a);
    let charter_b = lane(stmt_b, cls_b);
    let charter_c = lane(stmt_c, cls_c);
    let work_a = hash("scope/work-a");
    let work_b = hash("scope/work-b");
    let work_c = hash("scope/work-c");

    let scope_a = AllocationWorkScope::new(
        &graph1,
        &claim_a,
        &charter_a,
        WorkKind::Falsification,
        work_a,
    )
    .expect("scope a")
    .identity();
    let scope_b =
        AllocationWorkScope::new(&graph1, &claim_b, &charter_b, WorkKind::Holdout, work_b)
            .expect("scope b")
            .identity();
    let scope_c =
        AllocationWorkScope::new(&graph1, &claim_c, &charter_c, WorkKind::Exploration, work_c)
            .expect("scope c")
            .identity();
    let scope_a_other_kind = AllocationWorkScope::new(
        &graph1,
        &claim_a,
        &charter_a,
        WorkKind::IndependentCheck,
        work_a,
    )
    .expect("scope a other kind")
    .identity();
    let scope_a_other_work = AllocationWorkScope::new(
        &graph1,
        &claim_a,
        &charter_a,
        WorkKind::Falsification,
        work_b,
    )
    .expect("scope a other work")
    .identity();
    let scope_a_graph2 = AllocationWorkScope::new(
        &graph2,
        &claim_a,
        &charter_a,
        WorkKind::Falsification,
        work_a,
    )
    .expect("scope a graph2")
    .identity();

    let acct_a = anytime_for_scope(scope_a, "scope/a");
    let prof = doubt(
        500_000,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
    );

    // 1. Cross-claim / cross-lane / cross-independence-class replay refuses.
    assert_eq!(
        AllocationCandidate::new(
            &graph1,
            &claim_b,
            &charter_b,
            WorkKind::Holdout,
            work_b,
            1,
            1,
            prof,
            hash("scope/p-b"),
            hash("scope/c-b"),
            Some(acct_a.clone()),
        ),
        Err(GraphError::AnytimeScopeMismatch { expected: scope_b })
    );
    // 2. Cross-work-kind replay refuses.
    assert_eq!(
        AllocationCandidate::new(
            &graph1,
            &claim_a,
            &charter_a,
            WorkKind::IndependentCheck,
            work_a,
            1,
            1,
            prof,
            hash("scope/p-k"),
            hash("scope/c-k"),
            Some(acct_a.clone()),
        ),
        Err(GraphError::AnytimeScopeMismatch {
            expected: scope_a_other_kind,
        })
    );
    // 3. Cross-work-artifact replay refuses.
    assert_eq!(
        AllocationCandidate::new(
            &graph1,
            &claim_a,
            &charter_a,
            WorkKind::Falsification,
            work_b,
            1,
            1,
            prof,
            hash("scope/p-w"),
            hash("scope/c-w"),
            Some(acct_a.clone()),
        ),
        Err(GraphError::AnytimeScopeMismatch {
            expected: scope_a_other_work,
        })
    );
    // 4. Cross-graph replay refuses.
    assert_eq!(
        AllocationCandidate::new(
            &graph2,
            &claim_a,
            &charter_a,
            WorkKind::Falsification,
            work_a,
            1,
            1,
            prof,
            hash("scope/p-g"),
            hash("scope/c-g"),
            Some(acct_a),
        ),
        Err(GraphError::AnytimeScopeMismatch {
            expected: scope_a_graph2,
        })
    );

    // 5. Laundered state_root replay across two distinct ExactScope objects refuses in planner.
    let shared_state = hash("scope/laundered-state");
    let acct_exact_a = AnytimeAccountingCandidate::new_for_scope(
        scope_a,
        "wsr e-process",
        1,
        10,
        shared_state,
        hash("scope/ev-a"),
    )
    .expect("exact a");
    let acct_exact_b = AnytimeAccountingCandidate::new_for_scope(
        scope_b,
        "wsr e-process",
        1,
        10,
        shared_state,
        hash("scope/ev-b"),
    )
    .expect("exact b");
    let cand_a_replay = AllocationCandidate::new(
        &graph1,
        &claim_a,
        &charter_a,
        WorkKind::Falsification,
        work_a,
        1,
        1,
        prof,
        hash("scope/p1"),
        hash("scope/corr1"),
        Some(acct_exact_a),
    )
    .expect("cand a");
    let cand_b_replay = AllocationCandidate::new(
        &graph1,
        &claim_b,
        &charter_b,
        WorkKind::Holdout,
        work_b,
        1,
        1,
        prof,
        hash("scope/p2"),
        hash("scope/corr2"),
        Some(acct_exact_b),
    )
    .expect("cand b");
    let pol = allocation_policy(10, 0, 3, 0, true, AllocationFloors::zero(), "scope/pol");
    assert_eq!(
        plan_allocations(&graph1, &pol, &[cand_a_replay, cand_b_replay]),
        Err(GraphError::AnytimeStateReplay {
            state_root: shared_state,
        })
    );

    // 6. Legitimate JointSpendingLedger composition authorizes both scope_a and scope_b together.
    let ledger_id = hash("scope/joint-ebh-ledger");
    let joint_state = hash("scope/joint-state");
    assert_eq!(
        AnytimeScopeBinding::joint_ledger(ledger_id, vec![scope_a, scope_a]),
        Err(GraphError::DuplicateScopeInJointLedger { scope: scope_a })
    );
    let joint_acct = AnytimeAccountingCandidate::new_joint_ledger(
        ledger_id,
        vec![scope_b, scope_a],
        "e-bh joint alpha spending",
        1,
        24,
        joint_state,
        hash("scope/joint-evidence"),
    )
    .expect("valid joint ledger");
    assert_eq!(joint_acct.joint_ledger_id(), Some(ledger_id));
    assert!(joint_acct.covers_scope(scope_a));
    assert!(joint_acct.covers_scope(scope_b));
    assert!(!joint_acct.covers_scope(scope_c));

    let cand_joint_a = AllocationCandidate::new(
        &graph1,
        &claim_a,
        &charter_a,
        WorkKind::Falsification,
        work_a,
        2,
        1,
        prof,
        hash("scope/jp1"),
        hash("scope/jcorr1"),
        Some(joint_acct.clone()),
    )
    .expect("joint cand a");
    let cand_joint_b = AllocationCandidate::new(
        &graph1,
        &claim_b,
        &charter_b,
        WorkKind::Holdout,
        work_b,
        2,
        1,
        prof,
        hash("scope/jp2"),
        hash("scope/jcorr2"),
        Some(joint_acct.clone()),
    )
    .expect("joint cand b");
    // Unauthorized third scope cannot piggyback on the joint ledger.
    assert_eq!(
        AllocationCandidate::new(
            &graph1,
            &claim_c,
            &charter_c,
            WorkKind::Exploration,
            work_c,
            2,
            1,
            prof,
            hash("scope/jp3"),
            hash("scope/jcorr3"),
            Some(joint_acct),
        ),
        Err(GraphError::AnytimeScopeMismatch { expected: scope_c })
    );
    let joint_decision =
        plan_allocations(&graph1, &pol, &[cand_joint_a.clone(), cand_joint_b.clone()])
            .expect("legitimate joint spending ledger co-selects both authorized scopes");
    assert_eq!(joint_decision.selected().len(), 2);
    assert_eq!(joint_decision.used_budget(), 4);

    // Conflicting joint ledger reusing same ledger_id with different observations refuses.
    let drifted_joint = AnytimeAccountingCandidate::new_joint_ledger(
        ledger_id,
        vec![scope_a, scope_b],
        "e-bh joint alpha spending",
        1,
        25,
        hash("scope/joint-state-drifted"),
        hash("scope/joint-evidence"),
    )
    .expect("drifted joint ledger");
    let cand_drifted_b = AllocationCandidate::new(
        &graph1,
        &claim_b,
        &charter_b,
        WorkKind::Holdout,
        work_b,
        2,
        1,
        prof,
        hash("scope/jp2"),
        hash("scope/jcorr2"),
        Some(drifted_joint),
    )
    .expect("drifted cand b");
    assert!(matches!(
        plan_allocations(&graph1, &pol, &[cand_joint_a, cand_drifted_b]),
        Err(GraphError::AnytimeStateReplay { .. })
    ));
}

#[test]
fn g0_shared_consumer_diamond_deduplicates_by_semantic_hash_and_refuses_weight_conflicts() {
    let root = claim("diamond shared consumer root", "diamond-consumer/root");
    let left = claim("diamond shared consumer left", "diamond-consumer/left");
    let right = claim("diamond shared consumer right", "diamond-consumer/right");
    let root_state = unknown_state(&root);
    let shared_consumer = hash("diamond-consumer/shared-downstream-system");
    let extra_right_consumer = hash("diamond-consumer/right-only");

    let nodes = vec![
        GraphNode::claim(&root),
        GraphNode::authority(&root_state),
        GraphNode::claim(&left),
        GraphNode::claim(&right),
        support_evidence_node(&left, "diamond-consumer/root-left"),
        support_evidence_node(&right, "diamond-consumer/root-right"),
        GraphNode::consumer(&left, shared_consumer, 50).expect("left shared consumer"),
        GraphNode::consumer(&right, shared_consumer, 50).expect("right shared consumer"),
        GraphNode::consumer(&right, extra_right_consumer, 20).expect("right extra consumer"),
    ];
    let support_edges = vec![
        support(&root_state, &left, "diamond-consumer/root-left"),
        support(&root_state, &right, "diamond-consumer/root-right"),
    ];
    let snap = GraphSnapshot::new(nodes.clone(), support_edges.clone(), vec![])
        .expect("shared consumer across sibling claims with identical consequence is admitted");
    let reversed = GraphSnapshot::new(
        nodes.into_iter().rev().collect(),
        support_edges.into_iter().rev().collect(),
        vec![],
    )
    .expect("reversed diamond snapshot");
    assert_eq!(snap.identity(), reversed.identity());

    // Sibling claims each see the shared consumer (50), and root deduplicates it to 50 + 20 + root_auth(1) = 71!
    assert_eq!(snap.consequence(left.identity()), Ok(50));
    assert_eq!(snap.consequence(right.identity()), Ok(70));
    assert_eq!(snap.consequence(root.identity()), Ok(71));

    // Conflicting consequence weight for the same semantic consumer refuses.
    let conflict = GraphSnapshot::new(
        vec![
            GraphNode::claim(&left),
            GraphNode::claim(&right),
            GraphNode::consumer(&left, shared_consumer, 50).expect("left"),
            GraphNode::consumer(&right, shared_consumer, 51).expect("right conflict"),
        ],
        vec![],
        vec![],
    );
    assert!(matches!(
        conflict,
        Err(GraphError::ConflictingConsumerConsequence {
            consumer,
            first: 50,
            second: 51,
        }) | Err(GraphError::ConflictingConsumerConsequence {
            consumer,
            first: 51,
            second: 50,
        }) if consumer == shared_consumer
    ));
}

#[test]
#[allow(clippy::too_many_lines)] // Covers two-way mutual constraints, obstruction propagation, and edge-kind mutants.
fn g0_non_support_constraint_edges_permit_mutual_cycles_without_support_leakage() {
    let stmt_a = "mutual constraint claim alpha";
    let stmt_b = "mutual constraint claim beta";
    let stmt_c = "downstream dependent claim gamma";
    let cls_a = "constraint/class-a";
    let cls_b = "constraint/class-b";
    let cls_c = "constraint/class-c";
    let claim_a = claim(stmt_a, cls_a);
    let claim_b = claim(stmt_b, cls_b);
    let claim_c = claim(stmt_c, cls_c);
    let state_a = unknown_state(&claim_a);
    let state_b = unknown_state(&claim_b);

    let ev_ab = evidence(&claim_b, EvidenceKind::Satisfiable, "constraint/ab");
    let ev_ba = evidence(&claim_a, EvidenceKind::KernelProof, "constraint/ba");
    let c_ab = ConstraintEdge::new(
        &claim_a,
        &claim_b,
        ConstraintKind::MutualCompatibility,
        ev_ab,
        hash("constraint/artifact-ab"),
    )
    .expect("mutual compatibility A->B");
    let c_ba = ConstraintEdge::new(
        &claim_b,
        &claim_a,
        ConstraintKind::ConservationCoupling,
        ev_ba,
        hash("constraint/artifact-ba"),
    )
    .expect("conservation coupling B->A");

    // Self-constraint refuses.
    let ev_aa = evidence(&claim_a, EvidenceKind::Satisfiable, "constraint/aa");
    assert_eq!(
        ConstraintEdge::new(
            &claim_a,
            &claim_a,
            ConstraintKind::MutualCompatibility,
            ev_aa,
            hash("constraint/self"),
        ),
        Err(GraphError::SelfConstraint {
            claim: claim_a.identity(),
        })
    );

    // Edge-kind substitution mutants: Support evidence cannot enter ConstraintEdge,
    // and structural vs Obstruction evidence kinds are strictly disjoint.
    let sup_ev = evidence(
        &claim_b,
        EvidenceKind::Support,
        "constraint/smuggled-support",
    );
    assert!(matches!(
        ConstraintEdge::new(
            &claim_a,
            &claim_b,
            ConstraintKind::MutualCompatibility,
            sup_ev,
            hash("constraint/art"),
        ),
        Err(GraphError::EndpointMismatch { .. })
    ));
    assert!(matches!(
        ConstraintEdge::new(
            &claim_a,
            &claim_b,
            ConstraintKind::Obstruction,
            sup_ev,
            hash("constraint/art"),
        ),
        Err(GraphError::EndpointMismatch { .. })
    ));
    assert!(matches!(
        ConstraintEdge::new(
            &claim_a,
            &claim_b,
            ConstraintKind::Obstruction,
            ev_ab,
            hash("constraint/art"),
        ),
        Err(GraphError::EndpointMismatch { .. })
    ));
    let atk_ev = evidence(&claim_b, EvidenceKind::Attack, "constraint/obstruction-ev");
    assert!(matches!(
        ConstraintEdge::new(
            &claim_a,
            &claim_b,
            ConstraintKind::MutualCompatibility,
            atk_ev,
            hash("constraint/art"),
        ),
        Err(GraphError::EndpointMismatch { .. })
    ));

    // Mutual two-way constraint cycle A <-> B succeeds with zero support leakage!
    let nodes = vec![
        GraphNode::claim(&claim_a),
        GraphNode::claim(&claim_b),
        GraphNode::claim(&claim_c),
        GraphNode::authority(&state_a),
        GraphNode::authority(&state_b),
        GraphNode::consumer(&claim_a, hash("constraint/cons-a"), 10).expect("cons a"),
        GraphNode::consumer(&claim_b, hash("constraint/cons-b"), 40).expect("cons b"),
        GraphNode::consumer(&claim_c, hash("constraint/cons-c"), 100).expect("cons c"),
        GraphNode::evidence(ev_ab),
        GraphNode::evidence(ev_ba),
        support_evidence_node(&claim_c, "constraint/a-c"),
        support_evidence_node(&claim_c, "constraint/b-c"),
    ];
    let sup_edges = vec![
        support(&state_a, &claim_c, "constraint/a-c"),
        support(&state_b, &claim_c, "constraint/b-c"),
    ];
    let snap = GraphSnapshot::new_with_constraints(
        nodes.clone(),
        sup_edges.clone(),
        vec![],
        vec![c_ab, c_ba],
    )
    .expect("two-way mutual constraint cycle is admitted");
    let snap_rev = GraphSnapshot::new_with_constraints(
        nodes.clone(),
        sup_edges.clone(),
        vec![],
        vec![c_ba, c_ab],
    )
    .expect("reversed constraint order");
    assert_eq!(snap.identity(), snap_rev.identity());
    assert_eq!(snap.constraint_edges().len(), 2);
    assert_eq!(snap.direct_constraint_count(claim_a.identity()), 2);
    assert_eq!(snap.direct_constraint_count(claim_b.identity()), 2);
    assert_eq!(snap.obstruction_count(claim_a.identity()), 0);
    // Support reachability from A reaches ONLY {A, C}, NEVER B!
    assert_eq!(
        snap.support_reachable(claim_a.identity()),
        Ok(BTreeSet::from([claim_a.identity(), claim_c.identity()]))
    );
    // Consequence(A) = auth_a(1) + cons_a(10) + cons_c(100) = 111 (does NOT include cons_b=40!).
    assert_eq!(snap.consequence(claim_a.identity()), Ok(111));
    assert_eq!(snap.consequence(claim_b.identity()), Ok(141));

    // Support-cycle refusal still holds if someone tries to replace the mutual constraint with SupportEdges.
    let mut cycle_nodes = vec![
        GraphNode::claim(&claim_a),
        GraphNode::claim(&claim_b),
        GraphNode::authority(&state_a),
        GraphNode::authority(&state_b),
        support_evidence_node(&claim_b, "constraint/sup-ab"),
        support_evidence_node(&claim_a, "constraint/sup-ba"),
    ];
    cycle_nodes.reverse();
    assert_eq!(
        GraphSnapshot::new(
            cycle_nodes,
            vec![
                support(&state_a, &claim_b, "constraint/sup-ab"),
                support(&state_b, &claim_a, "constraint/sup-ba"),
            ],
            vec![],
        ),
        Err(GraphError::SupportCycle)
    );

    // Obstruction edge between A and B propagates to A, B, and common downstream C (counted ONCE on C!),
    // and conservatively raises safety doubt upper bound on C to 1.0.
    let obs_edge = ConstraintEdge::new(
        &claim_a,
        &claim_b,
        ConstraintKind::Obstruction,
        atk_ev,
        hash("constraint/obstruction-artifact"),
    )
    .expect("obstruction edge");
    let mut obs_nodes = nodes;
    obs_nodes.push(GraphNode::evidence(atk_ev));
    let obs_snap =
        GraphSnapshot::new_with_constraints(obs_nodes, sup_edges, vec![], vec![c_ab, obs_edge])
            .expect("obstruction snapshot");
    assert_ne!(obs_snap.identity(), snap.identity());
    assert_eq!(obs_snap.direct_obstruction_count(claim_a.identity()), 1);
    assert_eq!(obs_snap.direct_obstruction_count(claim_b.identity()), 1);
    assert_eq!(obs_snap.direct_obstruction_count(claim_c.identity()), 0);
    assert_eq!(obs_snap.obstruction_count(claim_c.identity()), 1);

    let low_doubt = doubt(
        100_000,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
    );
    let cand_c_clean = allocation_candidate(
        &snap,
        &claim_c,
        CandidateSpec::new(
            stmt_c,
            cls_c,
            "constraint/cand-c",
            WorkKind::IndependentCheck,
        )
        .doubt(low_doubt),
    );
    let cand_c_obs = allocation_candidate(
        &obs_snap,
        &claim_c,
        CandidateSpec::new(
            stmt_c,
            cls_c,
            "constraint/cand-c",
            WorkKind::IndependentCheck,
        )
        .doubt(low_doubt),
    );
    let pol = allocation_policy(
        10,
        0,
        1,
        0,
        true,
        AllocationFloors::zero(),
        "constraint/pol",
    );
    let dec_clean = plan_allocations(&snap, &pol, &[cand_c_clean]).expect("clean decision");
    let dec_obs = plan_allocations(&obs_snap, &pol, &[cand_c_obs]).expect("obstructed decision");
    assert_eq!(
        dec_clean.ranked()[0].score().doubt().parts_per_million(),
        100_000
    );
    assert_eq!(dec_clean.ranked()[0].score().obstruction_count(), 0);
    assert_eq!(dec_obs.ranked()[0].score().doubt(), FixedRate::ONE);
    assert_eq!(dec_obs.ranked()[0].score().obstruction_count(), 1);
}

#[test]
#[allow(clippy::too_many_lines)] // Tests greedy-trap knapsack, cost tie-break, bounded-gap refusal, and 256-subset brute-force oracle.
fn g2_g3_g5_exact_branch_and_bound_beats_greedy_certifies_optimality_and_matches_bruteforce() {
    // 1. Greedy-trap knapsack: A(val=100, cost=10) vs B(val=70, cost=5) + C(val=70, cost=5), budget=10.
    let stmts = ["knap greedy trap A", "knap pair B", "knap pair C"];
    let classes = ["knap/a", "knap/b", "knap/c"];
    let claims = stmts
        .iter()
        .zip(classes)
        .map(|(s, c)| claim(s, c))
        .collect::<Vec<_>>();
    let graph = allocation_graph(&[
        (&claims[0], "knap/cons-a", 200),
        (&claims[1], "knap/cons-b", 140),
        (&claims[2], "knap/cons-c", 140),
    ]);
    // With default doubt=0.5, weighted_values are A=100, B=70, C=70.
    let cand_a = allocation_candidate(
        &graph,
        &claims[0],
        CandidateSpec::new(stmts[0], classes[0], "knap/a", WorkKind::IndependentCheck).cost(10),
    );
    let cand_b = allocation_candidate(
        &graph,
        &claims[1],
        CandidateSpec::new(stmts[1], classes[1], "knap/b", WorkKind::Falsification).cost(5),
    );
    let cand_c = allocation_candidate(
        &graph,
        &claims[2],
        CandidateSpec::new(stmts[2], classes[2], "knap/c", WorkKind::Holdout).cost(5),
    );
    let cands = vec![cand_a.clone(), cand_b.clone(), cand_c.clone()];

    let exact_pol = allocation_policy(10, 0, 2, 0, true, AllocationFloors::zero(), "knap/exact");
    let exact_dec = plan_allocations(&graph, &exact_pol, &cands).expect("exact B&B plan");
    let exact_sel = exact_dec
        .selected()
        .iter()
        .map(|r| r.candidate())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        exact_sel,
        BTreeSet::from([cand_b.identity(), cand_c.identity()])
    );
    let cert = exact_dec.optimality_certificate();
    assert_eq!(cert.solver_version(), ALLOCATION_SOLVER_VERSION);
    assert_eq!(cert.status(), OptimalityStatus::ExactCertifiedOptimal);
    assert_eq!(cert.primal_value(), 140);
    assert_eq!(cert.dual_upper_bound(), Some(140));
    assert_eq!(cert.optimality_gap_abs(), Some(0));
    assert_eq!(cert.optimality_gap_ppm(), Some(0));
    for perm in permutations(&cands) {
        assert_eq!(
            plan_allocations(&graph, &exact_pol, &perm),
            Ok(exact_dec.clone())
        );
    }

    // Explicit HeuristicNoOptimalityClaim mode retains distinct policy identity and chooses greedy A(100).
    let heur_pol = AllocationPolicy::new_with_solver_mode(
        10,
        0,
        2,
        0,
        true,
        AllocationFloors::zero(),
        hash("knap/exact/utility-model"),
        hash("knap/exact/sensitivity"),
        AllocationSolverMode::HeuristicNoOptimalityClaim {
            max_feasibility_nodes: 1_000,
        },
    )
    .expect("heuristic policy");
    assert_ne!(exact_pol.identity(), heur_pol.identity());
    let heur_dec = plan_allocations(&graph, &heur_pol, &cands).expect("heuristic plan");
    assert_eq!(heur_dec.selected().len(), 1);
    assert_eq!(heur_dec.selected()[0].candidate(), cand_a.identity());
    assert_eq!(
        heur_dec.optimality_certificate().status(),
        OptimalityStatus::HeuristicNoOptimalityClaim
    );
    assert_eq!(heur_dec.optimality_certificate().primal_value(), 100);
    assert_eq!(heur_dec.optimality_certificate().dual_upper_bound(), None);

    // 2. Lexicographic lower-cost tie-break: equal total value (100) chooses cost 4 over cost 6.
    let cheap_claims = [
        claim("cost tie cheap", "cost-tie/cheap"),
        claim("cost tie expensive", "cost-tie/expensive"),
    ];
    let cheap_graph = allocation_graph(&[
        (&cheap_claims[0], "cost-tie/c1", 200),
        (&cheap_claims[1], "cost-tie/c2", 200),
    ]);
    let cheap = allocation_candidate(
        &cheap_graph,
        &cheap_claims[0],
        CandidateSpec::new(
            "cost tie cheap",
            "cost-tie/cheap",
            "ct/cheap",
            WorkKind::Falsification,
        )
        .cost(4),
    );
    let expensive = allocation_candidate(
        &cheap_graph,
        &cheap_claims[1],
        CandidateSpec::new(
            "cost tie expensive",
            "cost-tie/expensive",
            "ct/expensive",
            WorkKind::Falsification,
        )
        .cost(6),
    );
    let cost_pol = allocation_policy(10, 0, 1, 0, true, AllocationFloors::zero(), "ct/pol");
    let cost_dec = plan_allocations(&cheap_graph, &cost_pol, &[expensive, cheap.clone()])
        .expect("cost tie decision");
    assert_eq!(cost_dec.selected().len(), 1);
    assert_eq!(cost_dec.selected()[0].candidate(), cheap.identity());
    assert_eq!(cost_dec.used_budget(), 4);
    assert_eq!(cost_dec.unallocated_budget(), 6);

    // 3. Search cap fail-closed at max_optimality_gap_ppm=0 vs explicit BoundedGapCertified.
    let cap_fail_pol = AllocationPolicy::new_with_solver_mode(
        10,
        0,
        2,
        0,
        true,
        AllocationFloors::zero(),
        hash("knap/cap/u"),
        hash("knap/cap/s"),
        AllocationSolverMode::ExactBranchAndBound {
            max_nodes: 1,
            max_optimality_gap_ppm: 0,
        },
    )
    .expect("strict cap policy");
    assert!(matches!(
        plan_allocations(&graph, &cap_fail_pol, &cands),
        Err(GraphError::OptimalityGapExceeded {
            explored: 1,
            cap: 1,
            primal_value: 0,
            dual_upper_bound: 140,
            gap_ppm: FIXED_RATE_SCALE,
            max_gap_ppm: 0,
        })
    ));
    let cap_admit_pol = AllocationPolicy::new_with_solver_mode(
        10,
        0,
        2,
        0,
        true,
        AllocationFloors::zero(),
        hash("knap/cap/u"),
        hash("knap/cap/s"),
        AllocationSolverMode::ExactBranchAndBound {
            max_nodes: 1,
            max_optimality_gap_ppm: FIXED_RATE_SCALE,
        },
    )
    .expect("bounded-gap policy");
    let bounded_dec = plan_allocations(&graph, &cap_admit_pol, &cands)
        .expect("explicit bounded-gap policy admits gap-certified decision");
    let bcert = bounded_dec.optimality_certificate();
    assert_eq!(bcert.status(), OptimalityStatus::BoundedGapCertified);
    assert_eq!(bcert.primal_value(), 0);
    assert_eq!(bcert.dual_upper_bound(), Some(140));
    assert_eq!(bcert.optimality_gap_abs(), Some(140));
    assert_eq!(bcert.optimality_gap_ppm(), Some(FIXED_RATE_SCALE));

    // 4. Exhaustive 2^8 = 256 subset brute-force oracle with mixed floors, lane/corr conflicts, and zero-value item.
    let bf_specs: [(&str, &str, u64, WorkKind, u64, u32, &str); 8] = [
        (
            "bf claim 0",
            "bf/lane-0",
            120,
            WorkKind::Falsification,
            3,
            500_000,
            "bf/corr-a",
        ),
        (
            "bf claim 1",
            "bf/lane-1",
            180,
            WorkKind::IndependentCheck,
            6,
            500_000,
            "bf/corr-b",
        ),
        (
            "bf claim 2",
            "bf/lane-2",
            90,
            WorkKind::Holdout,
            2,
            500_000,
            "bf/corr-c",
        ),
        (
            "bf claim 3",
            "bf/lane-3",
            200,
            WorkKind::Exploration,
            5,
            500_000,
            "bf/corr-d",
        ),
        (
            "bf claim 4",
            "bf/lane-4",
            150,
            WorkKind::Falsification,
            4,
            500_000,
            "bf/corr-b",
        ),
        (
            "bf claim 5",
            "bf/lane-5",
            110,
            WorkKind::Holdout,
            3,
            500_000,
            "bf/corr-e",
        ),
        (
            "bf claim 0",
            "bf/lane-0",
            120,
            WorkKind::Holdout,
            2,
            500_000,
            "bf/corr-f",
        ), // shares lane-0!
        (
            "bf claim 6",
            "bf/lane-6",
            100,
            WorkKind::Exploration,
            2,
            0,
            "bf/corr-g",
        ), // zero doubt -> zero value!
    ];
    let mut unique_claims = Vec::new();
    let mut seen_stmts = BTreeSet::new();
    let mut bf_claims = Vec::new();
    for (i, &(stmt, cls, cons, _, _, _, _)) in bf_specs.iter().enumerate() {
        let c = claim(stmt, cls);
        if seen_stmts.insert(stmt) {
            unique_claims.push((c.clone(), format!("bf/cons-{i}"), cons));
        }
        bf_claims.push(c);
    }
    let graph_specs = unique_claims
        .iter()
        .map(|(c, lbl, w)| (c, lbl.as_str(), *w))
        .collect::<Vec<_>>();
    let bf_graph = allocation_graph(&graph_specs);
    let bf_cands = bf_specs
        .iter()
        .enumerate()
        .map(|(i, &(stmt, cls, _, kind, cost, unc, corr))| {
            let lbl = format!("bf/cand-{i}");
            allocation_candidate(
                &bf_graph,
                &bf_claims[i],
                CandidateSpec::new(stmt, cls, &lbl, kind)
                    .cost(cost)
                    .doubt(doubt(
                        unc,
                        FIXED_RATE_SCALE,
                        FIXED_RATE_SCALE,
                        FIXED_RATE_SCALE,
                    ))
                    .correlation(corr),
            )
        })
        .collect::<Vec<_>>();

    let bf_floors = AllocationFloors {
        falsification: 3,
        independent_check: 0,
        holdout: 2,
        exploration: 2,
    };
    let bf_pol = allocation_policy(12, 1, 4, 3, true, bf_floors, "bf/pol");
    let bf_dec = plan_allocations(&bf_graph, &bf_pol, &bf_cands).expect("B&B exact solution");

    // Independent exhaustive enumeration over all 256 subsets.
    let allocatable = bf_pol.total_budget() - bf_pol.no_action_reserve();
    let mut oracle_best: Option<(u128, u64, usize, Vec<_>)> = None;
    for mask in 0u32..(1u32 << bf_cands.len()) {
        let mut used = 0u64;
        let mut total_val = 0u128;
        let mut lanes = BTreeSet::new();
        let mut indeps = BTreeSet::new();
        let mut corrs = BTreeSet::new();
        let mut kind_spend = [0u64; 5];
        let mut ids = Vec::new();
        let mut valid = true;
        for (i, cand) in bf_cands.iter().enumerate() {
            if (mask & (1u32 << i)) == 0 {
                continue;
            }
            if !lanes.insert(cand.lane())
                || !indeps.insert(cand.independence_class())
                || !corrs.insert(cand.correlation_class())
            {
                valid = false;
                break;
            }
            used += cand.cost();
            let k_idx = match cand.kind() {
                WorkKind::Falsification => 0,
                WorkKind::IndependentCheck => 1,
                WorkKind::Holdout => 2,
                WorkKind::Exploration => 3,
                WorkKind::Reproduction => 4,
            };
            kind_spend[k_idx] += cand.cost();
            let cons = bf_graph.consequence(cand.claim()).expect("cons");
            let v = u128::from(cons)
                * u128::from(cand.doubt().combined().parts_per_million())
                * u128::from(cand.utility_weight())
                / u128::from(FIXED_RATE_SCALE);
            total_val += v;
            ids.push(cand.identity());
        }
        if !valid
            || ids.len() > bf_pol.max_selections() as usize
            || used > allocatable
            || kind_spend[0] < bf_floors.falsification
            || kind_spend[1] < bf_floors.independent_check
            || kind_spend[2] < bf_floors.holdout
            || kind_spend[3] < bf_floors.exploration
            || (corrs.len() as u32) < bf_pol.min_correlation_classes()
        {
            continue;
        }
        ids.sort_unstable();
        let key = (total_val, used, ids.len(), ids);
        let better = match &oracle_best {
            None => true,
            Some(best) => {
                key.0 > best.0
                    || (key.0 == best.0 && key.1 < best.1)
                    || (key.0 == best.0 && key.1 == best.1 && key.2 < best.2)
                    || (key.0 == best.0 && key.1 == best.1 && key.2 == best.2 && key.3 < best.3)
            }
        };
        if better {
            oracle_best = Some(key);
        }
    }
    let (exp_val, exp_used, exp_len, exp_ids) = oracle_best.expect("oracle feasible optimum");
    let mut got_ids = bf_dec
        .selected()
        .iter()
        .map(|r| r.candidate())
        .collect::<Vec<_>>();
    got_ids.sort_unstable();
    assert_eq!(
        bf_dec.optimality_certificate().status(),
        OptimalityStatus::ExactCertifiedOptimal
    );
    assert_eq!(bf_dec.optimality_certificate().primal_value(), exp_val);
    assert_eq!(
        bf_dec.optimality_certificate().dual_upper_bound(),
        Some(exp_val)
    );
    assert_eq!(bf_dec.used_budget(), exp_used);
    assert_eq!(bf_dec.selected().len(), exp_len);
    assert_eq!(got_ids, exp_ids);
}

#[test]
fn g4_g5_eproc_anytime_validity_and_portfolio_ledger_idempotent_admission_replay() {
    use fs_eproc::BettingEProcess;
    use fs_govern::lanes::{
        IdempotencyKey, LaneError, PortfolioLedger, PortfolioPolicy, ResourceEnvelope,
    };

    // 1. Optional-stopping adversary under H0 (mean = 0.5): peeking at EVERY step across 200 streams
    // must keep familywise false-rejection rate <= alpha = 0.05 (Ville's inequality).
    let alpha = 0.05;
    let mut null_rejections = 0usize;
    let total_null_streams = 200usize;
    for stream in 0..total_null_streams {
        let mut proc = BettingEProcess::new(0.5);
        let mut state = (stream as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut rejected = false;
        for _ in 0..60 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let u =
                ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
            let _ = proc.observe(u);
            if proc.rejects_at(alpha) {
                rejected = true;
                break;
            }
        }
        if rejected {
            null_rejections += 1;
        }
    }
    assert!(
        null_rejections <= 10,
        "optional-stopping adversary exceeded Ville bound: {null_rejections}/{total_null_streams}"
    );

    // 2. Real BettingEProcess under H1 (mean = 0.85) mints scope-bound AnytimeAccountingCandidate.
    let mut active_eproc = BettingEProcess::new(0.5);
    for step in 0..24u64 {
        let obs = if step % 5 == 0 { 0.70 } else { 0.90 };
        let _ = active_eproc.observe(obs);
    }
    assert!(active_eproc.rejects_at(alpha));
    let mut eproc_state_bytes = Vec::new();
    eproc_state_bytes.extend_from_slice(&active_eproc.len().to_le_bytes());
    eproc_state_bytes.extend_from_slice(&active_eproc.log_e_value().to_bits().to_le_bytes());
    let eproc_state_root =
        fs_blake3::hash_domain("frankensim.fs-govern.test-eproc.v1", &eproc_state_bytes);

    let stmt_a = "eproc ledger claim alpha";
    let stmt_b = "eproc ledger claim beta";
    let cls_a = "eproc-ledger/alpha";
    let cls_b = "eproc-ledger/beta";
    let claim_a = claim(stmt_a, cls_a);
    let claim_b = claim(stmt_b, cls_b);
    let charter_a = lane(stmt_a, cls_a);
    let charter_b = lane(stmt_b, cls_b);
    let graph = allocation_graph(&[
        (&claim_a, "eproc-ledger/cons-a", 200),
        (&claim_b, "eproc-ledger/cons-b", 120),
    ]);
    let work_a = hash("eproc-ledger/work-a");
    let work_b = hash("eproc-ledger/work-b");
    let scope_a = AllocationWorkScope::new(
        &graph,
        &claim_a,
        &charter_a,
        WorkKind::Falsification,
        work_a,
    )
    .expect("scope a")
    .identity();
    let scope_b = AllocationWorkScope::new(&graph, &claim_b, &charter_b, WorkKind::Holdout, work_b)
        .expect("scope b")
        .identity();

    let acct_a = AnytimeAccountingCandidate::new_for_scope(
        scope_a,
        "fs-eproc BettingEProcess WSR",
        1,
        active_eproc.len(),
        eproc_state_root,
        hash("eproc-ledger/evidence-a"),
    )
    .expect("eproc accounting a");
    let acct_b = anytime_for_scope(scope_b, "eproc-ledger/b");
    let prof = doubt(
        500_000,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
        FIXED_RATE_SCALE,
    );
    let cand_a = AllocationCandidate::new(
        &graph,
        &claim_a,
        &charter_a,
        WorkKind::Falsification,
        work_a,
        5,
        1,
        prof,
        hash("eproc-ledger/prior-a"),
        hash("eproc-ledger/corr-a"),
        Some(acct_a),
    )
    .expect("cand a");
    let cand_b = AllocationCandidate::new(
        &graph,
        &claim_b,
        &charter_b,
        WorkKind::Holdout,
        work_b,
        3,
        1,
        prof,
        hash("eproc-ledger/prior-b"),
        hash("eproc-ledger/corr-b"),
        Some(acct_b),
    )
    .expect("cand b");
    let pol = allocation_policy(
        10,
        2,
        2,
        2,
        true,
        AllocationFloors {
            falsification: 5,
            independent_check: 0,
            holdout: 3,
            exploration: 0,
        },
        "eproc-ledger/pol",
    );
    let decision = plan_allocations(&graph, &pol, &[cand_a.clone(), cand_b.clone()])
        .expect("eproc allocation plan");
    assert_eq!(decision.used_budget(), 8);
    assert_eq!(decision.selected().len(), 2);

    // 3. Admit selected reservations into PortfolioLedger with deterministic idempotency keys
    // and verify allocator-restart replay (zero double-charge) + conflict refusal.
    let mut ledger = PortfolioLedger::new(PortfolioPolicy {
        global: ResourceEnvelope {
            work_units: 8,
            memory_bytes: 8 * 1024 * 1024,
            reviewer_slots: 2,
            falsification_capacity: 2,
        },
        max_active_mechanisms: 2,
    });
    for (idx, res) in decision.selected().iter().enumerate() {
        let charter = if res.claim() == claim_a.identity() {
            &charter_a
        } else {
            &charter_b
        };
        let mech = charter
            .mechanism_id(&format!("alloc-mech-{idx}"), 1)
            .expect("mechanism id");
        let env = ResourceEnvelope {
            work_units: res.cost(),
            memory_bytes: 1024 * 1024,
            reviewer_slots: 1,
            falsification_capacity: 1,
        };
        let key = IdempotencyKey::derive(&format!("{}:{}", decision.identity(), res.candidate()));
        ledger
            .admit(charter, mech, env, key)
            .expect("initial admission");
        // Simulated restart / exact retry must replay without double-charging.
        ledger
            .admit(charter, mech, env, key)
            .expect("idempotent restart replay");
        // Conflicting request under the same idempotency key must refuse cleanly without mutation.
        let mutated_env = ResourceEnvelope {
            work_units: res.cost() + 1,
            ..env
        };
        assert!(matches!(
            ledger.admit(charter, mech, mutated_env, key),
            Err(LaneError::IdempotencyConflict { .. })
        ));
    }
    assert_eq!(ledger.active_count(), 2);
    assert_eq!(ledger.reserved().work_units, decision.used_budget());
}
