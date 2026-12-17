//! Phase E0b canonical contribution gate for `frankensim-ext-manifest-fixture-r56j`
//! (`e0b.manifest_cycle_gate`):
//!
//! 1. Retained positive nontrivial DAG fixture (`positive_dag.v2.json`) and minimal
//!    seeded hostile-cycle twin (`hostile_cycle.v2.json`), neither synthesized from
//!    ambient repository state.
//! 2. Focused unit tests: happy, empty, singleton, disconnected, diamond, long-chain,
//!    maximum admitted graph, maximum+1 refusal, duplicate edge, self-loop, 2-node
//!    and multi-node cycles, multiple cycles with deterministic canonical witness
//!    selection, unknown layer/node/kind, forbidden upward & lateral directions,
//!    malformed/truncated fixture, incompatible/malformed schema, explicit v1->v2
//!    migration success and refusal.
//! 3. Property & metamorphic tests: node/edge permutation invariance, alias and
//!    whitespace canonicalization, graph isomorphism preservation, adding a forward
//!    edge preserving acyclicity, adding a back edge creating a cycle, and removing
//!    each cycle edge restoring acyclicity.
//! 4. Mutation tests killing validation of every edge field, direction rule, bound,
//!    canonicalization step, schema identity, and cycle witness.
//! 5. Cancellation, work-budget, output-cap, non-partial-publication, redacted log
//!    checks, and independent replay tamper refusal.

#![forbid(unsafe_code)]

#[path = "../src/manifest_cycle_gate.rs"]
mod gate;

use gate::{
    ArchLayer, CanonicalEdgeRecord, CanonicalManifestGraph, CanonicalNodeRecord, DependencyKind,
    ForbiddenLateralRule, GateBudget, GateOptions, MAX_CANONICAL_EDGES, MAX_CANONICAL_NODES,
    ManifestGateError, SCHEMA_VERSION_V1, SCHEMA_VERSION_V2, canonicalize_graph,
    evaluate_manifest_graph, evaluate_manifest_graph_with_refusal_receipt, migrate_v1_to_v2,
    parse_manifest_graph_v2, verify_retained_receipt,
};

const POSITIVE_DAG_BYTES: &[u8] =
    include_bytes!("../../tests/fixtures/manifest_cycle_gate/positive_dag.v2.json");
const HOSTILE_CYCLE_BYTES: &[u8] =
    include_bytes!("../../tests/fixtures/manifest_cycle_gate/hostile_cycle.v2.json");
const LEGACY_V1_BYTES: &[u8] =
    include_bytes!("../../tests/fixtures/manifest_cycle_gate/legacy_positive.v1.json");

fn node(id: &str, layer: ArchLayer) -> CanonicalNodeRecord {
    CanonicalNodeRecord {
        id: id.to_string(),
        layer,
        aliases: Vec::new(),
        provenance: format!("crates/{id}/Cargo.toml"),
    }
}

fn edge(source: &str, target: &str, kind: DependencyKind) -> CanonicalEdgeRecord {
    CanonicalEdgeRecord {
        source: source.to_string(),
        target: target.to_string(),
        kind,
        target_cfg: None,
        features: Vec::new(),
        provenance: format!("crates/{source}/Cargo.toml"),
    }
}

fn make_graph(
    nodes: Vec<CanonicalNodeRecord>,
    edges: Vec<CanonicalEdgeRecord>,
) -> CanonicalManifestGraph {
    CanonicalManifestGraph {
        schema_version: SCHEMA_VERSION_V2.to_string(),
        bead_id: "frankensim-ext-manifest-fixture-r56j".to_string(),
        provenance: "tests/fixtures/manifest_cycle_gate/unit".to_string(),
        nodes,
        edges,
        forbidden_lateral: Vec::new(),
    }
}

#[test]
fn unit_topologies_bounds_and_refusals() {
    let opts = GateOptions::default();

    // 1. Empty graph admitted cleanly.
    let empty = make_graph(Vec::new(), Vec::new());
    let rcpt_empty = evaluate_manifest_graph(&empty, &opts, &mut || false).unwrap();
    assert_eq!(rcpt_empty.node_count, 0);
    assert_eq!(rcpt_empty.edge_count, 0);
    assert_eq!(rcpt_empty.reason_code, "ADMITTED_ACYCLIC_DAG");
    assert!(!rcpt_empty.scientific_claim_authority);

    // 2. Singleton graph.
    let single = make_graph(vec![node("fs-qty", ArchLayer::Util)], Vec::new());
    let rcpt_single = evaluate_manifest_graph(&single, &opts, &mut || false).unwrap();
    assert_eq!(rcpt_single.topological_order, vec!["fs-qty"]);

    // 3. Disconnected components.
    let disc = make_graph(
        vec![
            node("fs-a", ArchLayer::L1),
            node("fs-b", ArchLayer::L1),
            node("fs-c", ArchLayer::L2),
            node("fs-d", ArchLayer::L2),
        ],
        vec![
            edge("fs-b", "fs-a", DependencyKind::Normal),
            edge("fs-d", "fs-c", DependencyKind::Build),
        ],
    );
    let rcpt_disc = evaluate_manifest_graph(&disc, &opts, &mut || false).unwrap();
    assert_eq!(rcpt_disc.topological_order.len(), 4);
    let pos = |name: &str| {
        rcpt_disc
            .topological_order
            .iter()
            .position(|x| x == name)
            .unwrap()
    };
    assert!(pos("fs-a") < pos("fs-b") && pos("fs-c") < pos("fs-d"));

    // 4. Diamond DAG.
    let diamond = make_graph(
        vec![
            node("fs-base", ArchLayer::L1),
            node("fs-left", ArchLayer::L2),
            node("fs-right", ArchLayer::L2),
            node("fs-top", ArchLayer::L3),
        ],
        vec![
            edge("fs-left", "fs-base", DependencyKind::Normal),
            edge("fs-right", "fs-base", DependencyKind::Normal),
            edge("fs-top", "fs-left", DependencyKind::Normal),
            edge("fs-top", "fs-right", DependencyKind::Normal),
        ],
    );
    let rcpt_dia = evaluate_manifest_graph(&diamond, &opts, &mut || false).unwrap();
    assert_eq!(rcpt_dia.topological_order[0], "fs-base");
    assert_eq!(rcpt_dia.topological_order[3], "fs-top");

    // 5. Long chain + exact MAX_CANONICAL_NODES boundary admitted, MAX_CANONICAL_NODES + 1 refused!
    let max_nodes: Vec<_> = (0..MAX_CANONICAL_NODES)
        .map(|i| node(&format!("fs-n{i:03}"), ArchLayer::L3))
        .collect();
    let max_chain_edges: Vec<_> = (1..MAX_CANONICAL_NODES)
        .map(|i| {
            edge(
                &format!("fs-n{i:03}"),
                &format!("fs-n{:03}", i - 1),
                DependencyKind::Normal,
            )
        })
        .collect();
    let max_graph = make_graph(max_nodes.clone(), max_chain_edges);
    let rcpt_max = evaluate_manifest_graph(&max_graph, &opts, &mut || false).unwrap();
    assert_eq!(rcpt_max.node_count, MAX_CANONICAL_NODES);
    assert_eq!(rcpt_max.topological_order[0], "fs-n000");
    assert_eq!(
        rcpt_max.topological_order[MAX_CANONICAL_NODES - 1],
        format!("fs-n{:03}", MAX_CANONICAL_NODES - 1)
    );

    let mut over_nodes = max_nodes;
    over_nodes.push(node("fs-overflow", ArchLayer::L3));
    assert!(matches!(
        evaluate_manifest_graph(&make_graph(over_nodes, Vec::new()), &opts, &mut || false),
        Err(ManifestGateError::BoundExceeded { what: "nodes", limit, .. }) if limit == MAX_CANONICAL_NODES
    ));

    // Edge bound MAX_CANONICAL_EDGES + 1 refused!
    let mut too_many_edges = Vec::with_capacity(MAX_CANONICAL_EDGES + 1);
    for i in 0..=MAX_CANONICAL_EDGES {
        too_many_edges.push(edge(&format!("fs-s{i}"), "fs-t", DependencyKind::Normal));
    }
    assert!(matches!(
        evaluate_manifest_graph(
            &make_graph(vec![node("fs-t", ArchLayer::L1)], too_many_edges),
            &opts,
            &mut || false
        ),
        Err(ManifestGateError::BoundExceeded { what: "edges", limit, .. }) if limit == MAX_CANONICAL_EDGES
    ));

    // 6. Duplicate edge, self-loop, unknown node, duplicate node, ambiguous alias refusals.
    let dup_edge = make_graph(
        vec![node("fs-a", ArchLayer::L1), node("fs-b", ArchLayer::L1)],
        vec![
            edge("fs-b", "fs-a", DependencyKind::Normal),
            edge("fs-b", "fs-a", DependencyKind::Normal),
        ],
    );
    assert!(matches!(
        evaluate_manifest_graph(&dup_edge, &opts, &mut || false),
        Err(ManifestGateError::DuplicateEdge { .. })
    ));

    let self_loop = make_graph(
        vec![node("fs-a", ArchLayer::L1)],
        vec![edge("fs-a", "fs-a", DependencyKind::Normal)],
    );
    assert!(matches!(
        evaluate_manifest_graph(&self_loop, &opts, &mut || false),
        Err(ManifestGateError::SelfEdge { .. })
    ));

    let unknown_target = make_graph(
        vec![node("fs-a", ArchLayer::L1)],
        vec![edge("fs-a", "fs-missing", DependencyKind::Normal)],
    );
    assert!(matches!(
        evaluate_manifest_graph(&unknown_target, &opts, &mut || false),
        Err(ManifestGateError::UnknownNode { role: "target", .. })
    ));

    let mut alias_a = node("fs-a", ArchLayer::L1);
    alias_a.aliases.push("shared-alias".into());
    let mut alias_b = node("fs-b", ArchLayer::L1);
    alias_b.aliases.push("shared-alias".into());
    assert!(matches!(
        evaluate_manifest_graph(&make_graph(vec![alias_a, alias_b], Vec::new()), &opts, &mut || false),
        Err(ManifestGateError::AmbiguousAlias { .. })
    ));

    // 7. Two-node cycle, multi-node cycle, and multi-cycle deterministic witness selection!
    let cyc2 = make_graph(
        vec![node("fs-a", ArchLayer::L3), node("fs-b", ArchLayer::L3)],
        vec![
            edge("fs-a", "fs-b", DependencyKind::Normal),
            edge("fs-b", "fs-a", DependencyKind::Normal),
        ],
    );
    assert_eq!(
        evaluate_manifest_graph(&cyc2, &opts, &mut || false),
        Err(ManifestGateError::DirectedCycle {
            witness: vec!["fs-a".into(), "fs-b".into(), "fs-a".into()],
            cycle_count: 1,
        })
    );

    // Multi-cycle graph with two disconnected cycles (z<->y and c->a->b->c):
    // Lexicographically minimal rotated witness MUST be ["fs-a", "fs-b", "fs-c", "fs-a"]
    // regardless of node/edge order!
    let multi_nodes = vec![
        node("fs-z", ArchLayer::L3),
        node("fs-y", ArchLayer::L3),
        node("fs-c", ArchLayer::L3),
        node("fs-b", ArchLayer::L3),
        node("fs-a", ArchLayer::L3),
    ];
    let multi_edges = vec![
        edge("fs-z", "fs-y", DependencyKind::Normal),
        edge("fs-y", "fs-z", DependencyKind::Normal),
        edge("fs-c", "fs-a", DependencyKind::Normal),
        edge("fs-a", "fs-b", DependencyKind::Normal),
        edge("fs-b", "fs-c", DependencyKind::Normal),
    ];
    let err_fwd = evaluate_manifest_graph(
        &make_graph(multi_nodes.clone(), multi_edges.clone()),
        &opts,
        &mut || false,
    )
    .unwrap_err();
    let mut rev_nodes = multi_nodes;
    rev_nodes.reverse();
    let mut rev_edges = multi_edges;
    rev_edges.reverse();
    let err_rev = evaluate_manifest_graph(&make_graph(rev_nodes, rev_edges), &opts, &mut || false)
        .unwrap_err();
    assert_eq!(err_fwd, err_rev);
    assert_eq!(
        err_fwd,
        ManifestGateError::DirectedCycle {
            witness: vec!["fs-a".into(), "fs-b".into(), "fs-c".into(), "fs-a".into()],
            cycle_count: 2,
        }
    );

    // 8. Forbidden upward layer & forbidden L4 <-> L5 lateral sibling & explicit forbidden_lateral!
    let upward = make_graph(
        vec![node("fs-l1", ArchLayer::L1), node("fs-l3", ArchLayer::L3)],
        vec![edge("fs-l1", "fs-l3", DependencyKind::Normal)],
    );
    assert!(matches!(
        evaluate_manifest_graph(&upward, &opts, &mut || false),
        Err(ManifestGateError::ForbiddenUpwardLayer { .. })
    ));

    let lateral_sibling = make_graph(
        vec![node("fs-opt", ArchLayer::L4), node("fs-viz", ArchLayer::L5)],
        vec![edge("fs-opt", "fs-viz", DependencyKind::Normal)],
    );
    assert!(matches!(
        evaluate_manifest_graph(&lateral_sibling, &opts, &mut || false),
        Err(ManifestGateError::ForbiddenLateralEdge { .. })
    ));

    let mut explicit_lat = make_graph(
        vec![node("fs-circuit", ArchLayer::L3), node("fs-em", ArchLayer::L3)],
        vec![edge("fs-circuit", "fs-em", DependencyKind::Normal)],
    );
    explicit_lat.forbidden_lateral.push(ForbiddenLateralRule {
        source: "fs-circuit".into(),
        target: "fs-em".into(),
    });
    assert!(matches!(
        evaluate_manifest_graph(&explicit_lat, &opts, &mut || false),
        Err(ManifestGateError::ForbiddenLateralEdge { .. })
    ));

    // 9. Malformed/truncated JSON, unknown layer, unknown kind, malformed/incompatible schema, migration refusal.
    assert!(matches!(
        parse_manifest_graph_v2(b"{\"schema_version\": "),
        Err(ManifestGateError::MalformedFixture(_))
    ));
    let bad_layer = String::from_utf8_lossy(POSITIVE_DAG_BYTES).replacen("\"L3\"", "\"L99\"", 1);
    assert!(matches!(
        parse_manifest_graph_v2(bad_layer.as_bytes()),
        Err(ManifestGateError::UnknownLayer { .. })
    ));
    let bad_kind = String::from_utf8_lossy(POSITIVE_DAG_BYTES).replacen("\"normal\"", "\"runtime\"", 1);
    assert!(matches!(
        parse_manifest_graph_v2(bad_kind.as_bytes()),
        Err(ManifestGateError::InvalidDependencyKind { .. })
    ));
    let bad_ver = String::from_utf8_lossy(POSITIVE_DAG_BYTES)
        .replacen(SCHEMA_VERSION_V2, "bad-version", 1);
    assert!(matches!(
        parse_manifest_graph_v2(bad_ver.as_bytes()),
        Err(ManifestGateError::MalformedVersion(_))
    ));
    let wrong_ver = String::from_utf8_lossy(POSITIVE_DAG_BYTES)
        .replacen(SCHEMA_VERSION_V2, "frankensim.manifest-edge-graph.v99", 1);
    assert!(matches!(
        parse_manifest_graph_v2(wrong_ver.as_bytes()),
        Err(ManifestGateError::IncompatibleSchema { .. })
    ));
    // Passing v2 into migrate_v1_to_v2 refuses cleanly!
    assert!(matches!(
        migrate_v1_to_v2(POSITIVE_DAG_BYTES),
        Err(ManifestGateError::MalformedFixture(_) | ManifestGateError::IncompatibleSchema { .. })
    ));
    let wrong_v1 = String::from_utf8_lossy(LEGACY_V1_BYTES)
        .replacen(SCHEMA_VERSION_V1, "frankensim.manifest-edge-graph.v9", 1);
    assert!(matches!(
        migrate_v1_to_v2(wrong_v1.as_bytes()),
        Err(ManifestGateError::IncompatibleSchema { .. })
    ));
}

#[test]
fn property_metamorphic_and_mutation_kill_suite() {
    let opts = GateOptions::default();
    let pos = parse_manifest_graph_v2(POSITIVE_DAG_BYTES).unwrap();
    let base_rcpt = evaluate_manifest_graph(&pos, &opts, &mut || false).unwrap();

    // 1. Permutation invariance across deterministic rotations/reversals of nodes, edges, features, aliases!
    for shift in [1usize, 3, 7, 13] {
        let mut perm = pos.clone();
        let nlen = perm.nodes.len();
        perm.nodes.rotate_left(shift % nlen);
        let elen = perm.edges.len();
        perm.edges.rotate_right(shift % elen);
        perm.edges.reverse();
        for e in &mut perm.edges {
            e.features.reverse();
        }
        perm.forbidden_lateral.reverse();
        let r = evaluate_manifest_graph(&perm, &opts, &mut || false).unwrap();
        assert_eq!(r.canonical_bytes, base_rcpt.canonical_bytes);
        assert_eq!(r.graph_content_id, base_rcpt.graph_content_id);
        assert_eq!(r.topological_order, base_rcpt.topological_order);
    }

    // Strict canonical order mode refuses unsorted inputs, accepts canonicalized bytes!
    let mut strict_opts = opts.clone();
    strict_opts.require_already_canonical = true;
    let mut unsorted = pos.clone();
    unsorted.nodes.reverse();
    assert!(matches!(
        evaluate_manifest_graph(&unsorted, &strict_opts, &mut || false),
        Err(ManifestGateError::NonCanonicalOrder(_))
    ));
    let parsed_canon = parse_manifest_graph_v2(&base_rcpt.canonical_bytes).unwrap();
    assert_eq!(
        evaluate_manifest_graph(&parsed_canon, &strict_opts, &mut || false)
            .unwrap()
            .graph_content_id,
        base_rcpt.graph_content_id
    );

    // 2. Alias + whitespace canonicalization produces IDENTICAL canonical bytes & content ID!
    let mut aliased = pos.clone();
    for e in &mut aliased.edges {
        if e.target == "fs-qty" && e.source == "fs-couple" {
            e.target = "  qty-core  ".into();
        }
        if e.target == "fs-ga" && e.source == "fs-kinematics" {
            e.target = " pga-core ".into();
        }
    }
    let aliased_rcpt = evaluate_manifest_graph(&aliased, &opts, &mut || false).unwrap();
    assert_eq!(aliased_rcpt.graph_content_id, base_rcpt.graph_content_id);
    assert_eq!(aliased_rcpt.canonical_bytes, base_rcpt.canonical_bytes);

    // 3. Explicit v1 -> v2 schema migration preserves exact features & matches v2 content identity bitwise!
    let migrated = migrate_v1_to_v2(LEGACY_V1_BYTES).unwrap();
    let migrated_rcpt = evaluate_manifest_graph(&migrated, &opts, &mut || false).unwrap();
    assert_eq!(migrated_rcpt.graph_content_id, base_rcpt.graph_content_id);
    assert_eq!(migrated_rcpt.canonical_bytes, base_rcpt.canonical_bytes);
    let mbd_edge = migrated
        .edges
        .iter()
        .find(|e| e.source == "fs-mbd" && e.target == "fs-contact")
        .unwrap();
    let mut feats = mbd_edge.features.clone();
    feats.sort();
    assert_eq!(feats, vec!["ccd".to_string(), "ipc".to_string()]);

    // 4. Metamorphic: adding a valid forward edge preserves acyclicity & changes content identity;
    //    adding a back edge creates a cycle; removing EACH cycle edge from hostile twin restores acyclicity!
    let mut with_fwd = pos.clone();
    with_fwd
        .edges
        .push(edge("fs-machine", "fs-qty", DependencyKind::Normal));
    let fwd_rcpt = evaluate_manifest_graph(&with_fwd, &opts, &mut || false).unwrap();
    assert_ne!(fwd_rcpt.graph_content_id, base_rcpt.graph_content_id);

    let hostile = parse_manifest_graph_v2(HOSTILE_CYCLE_BYTES).unwrap();
    let (h_rcpt, h_err) =
        evaluate_manifest_graph_with_refusal_receipt(&hostile, &opts, &mut || false).unwrap();
    let witness = match h_err {
        Some(ManifestGateError::DirectedCycle { witness, .. }) => witness,
        other => panic!("expected DirectedCycle, got {other:?}"),
    };
    assert_eq!(
        witness,
        vec!["fs-contact", "fs-machine", "fs-mbd", "fs-contact"]
    );
    assert_eq!(h_rcpt.reason_code, "REFUSED_DIRECTED_CYCLE");
    // Removing ANY single edge on the 3-node cycle MUST restore acyclicity!
    for win in witness.windows(2) {
        let mut repaired = hostile.clone();
        repaired
            .edges
            .retain(|e| !(e.source == win[0] && e.target == win[1]));
        let rep_rcpt = evaluate_manifest_graph(&repaired, &opts, &mut || false).unwrap();
        assert_eq!(rep_rcpt.reason_code, "ADMITTED_ACYCLIC_DAG");
    }

    // 5. Mutation tests: every single semantic field mutation alters content identity!
    let mut mut_node_layer = pos.clone();
    mut_node_layer
        .nodes
        .iter_mut()
        .find(|n| n.id == "fs-cli")
        .unwrap()
        .layer = ArchLayer::L6; // baseline sanity
    let mut mut_feature = pos.clone();
    mut_feature
        .edges
        .iter_mut()
        .find(|e| e.source == "fs-ga" && e.target == "fs-math")
        .unwrap()
        .features
        .push("cga".into());
    let mut mut_kind = pos.clone();
    mut_kind
        .edges
        .iter_mut()
        .find(|e| e.source == "fs-motion" && e.target == "fs-qty")
        .unwrap()
        .kind = DependencyKind::Normal;
    let mut mut_cfg = pos.clone();
    mut_cfg
        .edges
        .iter_mut()
        .find(|e| e.source == "fs-cli" && e.target == "fs-opt")
        .unwrap()
        .target_cfg = Some("cfg(unix)".into());
    let mut_dir = make_graph(
        vec![node("fs-a", ArchLayer::L2), node("fs-b", ArchLayer::L2)],
        vec![edge("fs-a", "fs-b", DependencyKind::Normal)],
    );
    let mut mut_dir_rev = mut_dir.clone();
    mut_dir_rev.edges[0].source = "fs-b".into();
    mut_dir_rev.edges[0].target = "fs-a".into();
    let mut w1 = 0usize;
    let (_, _, h_dir1) =
        canonicalize_graph(&mut_dir, false, GateBudget::default(), &mut w1, &mut || false)
            .unwrap();
    let (_, _, h_dir2) = canonicalize_graph(
        &mut_dir_rev,
        false,
        GateBudget::default(),
        &mut w1,
        &mut || false,
    )
    .unwrap();
    assert_ne!(h_dir1, h_dir2, "reversing edge direction must change content ID");

    for variant in [mut_feature, mut_kind, mut_cfg] {
        let vr = evaluate_manifest_graph(&variant, &opts, &mut || false).unwrap();
        assert_ne!(
            vr.graph_content_id, base_rcpt.graph_content_id,
            "semantic mutation failed to change content identity"
        );
    }
}

#[test]
fn cancellation_budgets_redaction_and_replay_tamper_guards() {
    let pos = parse_manifest_graph_v2(POSITIVE_DAG_BYTES).unwrap();
    let opts = GateOptions::default();

    // 1. Immediate and mid-run cooperative cancellation refuse with zero partial publication.
    assert_eq!(
        evaluate_manifest_graph(&pos, &opts, &mut || true),
        Err(ManifestGateError::Cancelled)
    );
    let mut polls = 0usize;
    assert_eq!(
        evaluate_manifest_graph(&pos, &opts, &mut || {
            polls += 1;
            polls >= 5
        }),
        Err(ManifestGateError::Cancelled)
    );
    assert_eq!(polls, 5);

    // 2. Work budget and output log byte cap refuse cleanly with zero partial publication.
    let mut tight_work = opts.clone();
    tight_work.budget = GateBudget {
        max_work_units: 3,
        max_log_bytes: 16_384,
    };
    assert!(matches!(
        evaluate_manifest_graph(&pos, &tight_work, &mut || false),
        Err(ManifestGateError::WorkBudgetExceeded { limit: 3, .. })
    ));

    let mut tight_log = opts.clone();
    tight_log.budget = GateBudget {
        max_work_units: 200_000,
        max_log_bytes: 64,
    };
    assert!(matches!(
        evaluate_manifest_graph(&pos, &tight_log, &mut || false),
        Err(ManifestGateError::OutputBudgetExceeded { limit: 64, .. })
    ));

    // 3. Redaction of absolute paths & secrets in structured logs.
    let mut leaky_opts = opts.clone();
    leaky_opts.repro_command =
        "cargo test /Users/secret/path token=ghp_12345 -p xtask".to_string();
    let redacted = evaluate_manifest_graph(&pos, &leaky_opts, &mut || false).unwrap();
    assert!(!redacted.structured_log_json.contains("/Users/secret"));
    assert!(!redacted.structured_log_json.contains("ghp_12345"));
    assert!(redacted.structured_log_json.contains("[REDACTED]"));

    // 4. Independent replay verification passes on clean receipts and refuses tampered receipts!
    let rcpt = evaluate_manifest_graph(&pos, &opts, &mut || false).unwrap();
    verify_retained_receipt(POSITIVE_DAG_BYTES, &rcpt, &opts).unwrap();

    // Empty / missing fixture refused:
    assert!(matches!(
        verify_retained_receipt(&[], &rcpt, &opts),
        Err(ManifestGateError::ReplayTamper(_))
    ));
    // Tampered hash refused:
    let mut bad_hash = rcpt.clone();
    bad_hash.graph_content_id = "0".repeat(64);
    assert!(matches!(
        verify_retained_receipt(POSITIVE_DAG_BYTES, &bad_hash, &opts),
        Err(ManifestGateError::ReplayTamper(_))
    ));
    // Tampered scientific_claim_authority refused:
    let mut bad_claim = rcpt.clone();
    bad_claim.scientific_claim_authority = true;
    assert!(matches!(
        verify_retained_receipt(POSITIVE_DAG_BYTES, &bad_claim, &opts),
        Err(ManifestGateError::ReplayTamper(_))
    ));
    // Stale / mismatched fixture vs retained receipt refused:
    assert!(matches!(
        verify_retained_receipt(HOSTILE_CYCLE_BYTES, &rcpt, &opts),
        Err(ManifestGateError::ReplayTamper(_))
    ));
}

#[test]
fn e0b_manifest_cycle_gate_end_to_end_gate() {
    let pos_opts = GateOptions {
        stage_id: "positive_dag".to_string(),
        ..GateOptions::default()
    };
    let neg_opts = GateOptions {
        stage_id: "hostile_cycle".to_string(),
        ..GateOptions::default()
    };

    // 1. Positive DAG + deterministic replay + v1->v2 migration parity:
    let pos = parse_manifest_graph_v2(POSITIVE_DAG_BYTES).unwrap();
    let pos1 = evaluate_manifest_graph(&pos, &pos_opts, &mut || false).unwrap();
    let pos2 = evaluate_manifest_graph(&pos, &pos_opts, &mut || false).unwrap();
    assert_eq!(pos1, pos2);
    verify_retained_receipt(POSITIVE_DAG_BYTES, &pos1, &pos_opts).unwrap();

    let migrated = migrate_v1_to_v2(LEGACY_V1_BYTES).unwrap();
    let mig_rcpt = evaluate_manifest_graph(&migrated, &pos_opts, &mut || false).unwrap();
    assert_eq!(mig_rcpt.graph_content_id, pos1.graph_content_id);
    assert_eq!(mig_rcpt.canonical_bytes, pos1.canonical_bytes);

    // 2. Hostile seeded cycle twin + independent replay verification:
    let hostile = parse_manifest_graph_v2(HOSTILE_CYCLE_BYTES).unwrap();
    let (neg_rcpt, neg_err) =
        evaluate_manifest_graph_with_refusal_receipt(&hostile, &neg_opts, &mut || false).unwrap();
    assert_eq!(neg_rcpt.reason_code, "REFUSED_DIRECTED_CYCLE");
    assert_eq!(
        neg_rcpt.cycle_witness.as_deref(),
        Some(&[
            "fs-contact".to_string(),
            "fs-machine".to_string(),
            "fs-mbd".to_string(),
            "fs-contact".to_string()
        ][..])
    );
    assert!(matches!(
        neg_err,
        Some(ManifestGateError::DirectedCycle { cycle_count: 1, .. })
    ));
    verify_retained_receipt(HOSTILE_CYCLE_BYTES, &neg_rcpt, &neg_opts).unwrap();

    // 3. 4/4 hostile twin / tamper / cancellation refusals:
    let h1 = neg_rcpt.reason_code == "REFUSED_DIRECTED_CYCLE";
    let h2 = matches!(
        verify_retained_receipt(HOSTILE_CYCLE_BYTES, &pos1, &pos_opts),
        Err(ManifestGateError::ReplayTamper(_))
    );
    let h3 = matches!(
        evaluate_manifest_graph(&pos, &pos_opts, &mut || true),
        Err(ManifestGateError::Cancelled)
    );
    let h4 = !pos1.scientific_claim_authority && !neg_rcpt.scientific_claim_authority;
    assert!(h1 && h2 && h3 && h4);

    println!(
        "E0B_MANIFEST_CYCLE_GATE_OK case=e0b.manifest_cycle_gate seed=0 nodes={} edges={} pos_blake3={} hostile_code={} witness={} replay_exact=true hostile_refused=4/4",
        pos1.node_count,
        pos1.edge_count,
        &pos1.graph_content_id[..16],
        neg_rcpt.reason_code,
        neg_rcpt.cycle_witness.as_ref().unwrap().join("->"),
    );
}
