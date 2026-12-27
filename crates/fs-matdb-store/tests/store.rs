//! Conformance battery for the FrankenSQLite material store
//! (bead frankensim-oecdy): discovery correctness, evaluation parity
//! by construction, staleness/tamper fail-closed, and bitwise rebuild.

use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, ConstitutiveModelCard, InitialStatePolicy, InterpolationPolicy, LawId, LawParameter,
    MODEL_PACK_TARGET_BASIS, MatDbError, MaterialStateId, ModelNormalizationReceipt,
    ModelNormalizationTarget, NormalizedInterfacePack, NormalizedMaterialCardPack,
    NormalizedModelPack, NormalizedPack, NormalizedSpeciesPack, ObservationDataset, PropertyClaim,
    PropertyKey, PropertyValue, Provenance, QueryPoint, SPECIES_MOLAR_MASS_DIMS,
    SPECIES_PACK_TARGET_BASIS, SPECIES_REFERENCE_PRESSURE_DIMS, SelectionPolicy,
    SpeciesAssociation, SpeciesNormalizationReceipt, SpeciesNormalizationTarget, SurfaceSpec,
    SystemContext, UncertaintyModel, ValidityBoundSide,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryCandidate, DiscoveryDomain, DiscoveryGap, DiscoveryReport,
    DiscoveryRequest, DiscoveryStatus, DiscoveryTarget, MaterialStore, ModelDiscoveryGap,
    ModelRequirement, PackKind, STORE_SCHEMA_VERSION, StoreError,
};
use fs_material::graph::{
    Differentiability, EnergyBehavior, GraphError, LawNode, LawRegistry, NodeDeclaration,
    NodeOutput, NodeRole, Port, TimeParity,
};
use fs_qty::Dims;
use fsqlite::{AsyncConnection, SqliteValue};

fn dims_none() -> Dims {
    Dims::NONE
}

fn provenance() -> Provenance {
    Provenance {
        source: "Store battery synthetic source".to_string(),
        license: "CC-BY-4.0".to_string(),
        artifact: None,
    }
}

/// A synthetic pack with the given scalar properties, each valid on
/// `temperature` in [200, 400].
fn test_pack(pack_id: &str, properties: &[(&str, f64)]) -> NormalizedPack {
    let mut claims = ClaimSet::new();
    let observation = claims
        .register_observation(ObservationDataset {
            specimen: format!("{pack_id} synthetic specimen"),
            method: "authored".to_string(),
            artifact: fs_blake3_hash(pack_id.as_bytes()),
            caveats: "synthetic battery data".to_string(),
            provenance: provenance(),
        })
        .expect("observation");
    for &(name, value) in properties {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims_none()),
                value: PropertyValue::Scalar {
                    value,
                    dims: dims_none(),
                },
                validity: ValidityDomain::unconstrained().with("temperature", 200.0, 400.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![observation],
                provenance: provenance(),
            })
            .expect("claim");
    }
    NormalizedPack::new(
        pack_id,
        "store-battery-v1",
        fs_blake3_hash(b"synthetic source artifact"),
        "synthetic redistribution permitted for tests",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .expect("pack")
}

fn fs_blake3_hash(bytes: &[u8]) -> fs_blake3::ContentHash {
    fs_blake3::hash_bytes(bytes)
}

fn scratch_path(tag: &str) -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let sequence = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "fs-matdb-store-{tag}-{}-{nonce}-{sequence}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("fresh scratch dir without deleting previous evidence");
    dir.join("store.db").to_string_lossy().into_owned()
}

fn seeded_store(path: &str) -> MaterialStore {
    let store = MaterialStore::open(path).expect("open");
    store
        .ingest_pack(&test_pack(
            "steel-304-synth",
            &[("young_modulus", 193.0e9), ("melting_point", 1673.0)],
        ))
        .expect("ingest steel");
    store
        .ingest_pack(&test_pack(
            "balsa-synth",
            &[("young_modulus", 3.4e9), ("density", 160.0)],
        ))
        .expect("ingest balsa");
    store.seal_corpus().expect("seal");
    store
}

#[test]
fn discovery_surfaces_answer_the_owner_questions() {
    let path = scratch_path("discovery");
    let store = seeded_store(&path);
    // Everything about one material.
    let steel = store.properties_of("steel-304-synth").expect("props");
    assert_eq!(steel.len(), 2);
    assert!(steel.iter().any(|r| r.property == "melting_point"));
    // Every material with a property, range-filtered.
    let stiff = store
        .materials_with("young_modulus", Some((100.0e9, 300.0e9)))
        .expect("range");
    assert_eq!(stiff.len(), 1);
    assert_eq!(stiff[0].pack_id, "steel-304-synth");
    let all = store.materials_with("young_modulus", None).expect("all");
    assert_eq!(all.len(), 2);
    // Validity-window discovery: both packs valid at 300 K, none at
    // 500 K.
    assert_eq!(
        store
            .valid_at("young_modulus", "temperature", 300.0)
            .expect("valid")
            .len(),
        2
    );
    assert_eq!(
        store
            .valid_at("young_modulus", "temperature", 500.0)
            .expect("valid")
            .len(),
        0
    );
    // Unknown pack refuses by name.
    assert!(matches!(
        store.properties_of("unobtainium"),
        Err(StoreError::UnknownPack { .. })
    ));
    println!("{{\"suite\":\"fs-matdb-store\",\"case\":\"discovery\",\"verdict\":\"pass\"}}");
}

fn discovery_request(names: &[&str], lo: f64, hi: f64) -> DiscoveryRequest {
    DiscoveryRequest {
        target: DiscoveryTarget::Materials,
        properties: names
            .iter()
            .map(|name| PropertyKey::new(*name, Dims::NONE))
            .collect(),
        models: Vec::new(),
        domain: DiscoveryDomain::Envelope {
            lower: QueryPoint::new().with("temperature", lo).unwrap(),
            upper: QueryPoint::new().with("temperature", hi).unwrap(),
        },
        selection: SelectionPolicy::SingleClaimOnly,
    }
}

fn discovery_pack(id: &str, claims: ClaimSet) -> NormalizedPack {
    NormalizedPack::new(
        id,
        "store-discovery-synthetic-v1",
        fs_blake3_hash(id.as_bytes()),
        "synthetic redistribution permitted for tests",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .unwrap()
}

fn candidate<'r>(report: &'r DiscoveryReport, pack_id: &str) -> &'r DiscoveryCandidate {
    report
        .candidates
        .iter()
        .find(|candidate| candidate.pack.pack_id == pack_id)
        .unwrap_or_else(|| panic!("{pack_id} is not a candidate"))
}

/// `latent-heat` does not say which change of phase it means. Discovery offers
/// the published names it could stand for and never takes a value from one.
#[test]
fn g0_an_incomplete_property_name_lists_what_it_could_mean() {
    let store = MaterialStore::open(":memory:").unwrap();
    for (id, name) in [
        ("melts", "latent-heat-fusion"),
        ("boils", "latent_heat_of_vaporization"),
        ("warms", "specific-heat-capacity"),
    ] {
        let pack = test_pack(id, &[(name, 1.0)]);
        store
            .ingest_bundle(&[CatalogPack::Properties(pack)])
            .unwrap();
    }
    store.seal_corpus().unwrap();
    let mut request = discovery_request(&["latent-heat", "opacity"], 300.0, 350.0);
    request.target = DiscoveryTarget::Properties;
    let report = store.discover(&request, &LawRegistry::new()).unwrap();
    assert_eq!(report.unknown_properties, request.properties);
    assert_eq!(
        report.possible_names[0].iter().collect::<Vec<_>>(),
        ["latent-heat-fusion", "latent_heat_of_vaporization"]
    );
    assert!(report.possible_names[1].is_empty());
    assert!(
        report
            .candidates
            .iter()
            .all(|c| c.status == DiscoveryStatus::Unavailable)
    );
    // The same words with other units are another quantity.
    request.properties = vec![PropertyKey::new("latent-heat", Dims([2, 0, -2, 0, 0, 0]))];
    let report = store.discover(&request, &LawRegistry::new()).unwrap();
    assert_eq!(report.possible_names.len(), 1);
    assert!(report.possible_names[0].is_empty());
}

#[test]
fn g0_compound_discovery_reports_all_heating_gaps_and_distinguishes_local_support() {
    let store = MaterialStore::open(":memory:").unwrap();
    // Synthetic dimensionless software fixtures: these are not lead datasets.
    for (id, properties) in [
        (
            "lead-room-synth",
            vec![("density", 11.34), ("conductivity", 35.0)],
        ),
        ("lead-incomplete-synth", vec![("density", 11.34)]),
        ("unrelated-synth", vec![("optical-index", 1.5)]),
    ] {
        let pack =
            NormalizedMaterialCardPack::new(named_state(id), test_pack(id, &properties)).unwrap();
        store
            .ingest_bundle(&[CatalogPack::MaterialCard(pack)])
            .unwrap();
    }
    store.seal_corpus().unwrap();
    let mut request = discovery_request(&["density", "conductivity"], 300.0, 350.0);
    let report = store.discover(&request, &LawRegistry::new()).unwrap();
    assert!(report.unknown_properties.is_empty());
    assert_eq!(
        report
            .candidates
            .iter()
            .map(|c| (c.pack.pack_id.as_str(), c.status))
            .collect::<Vec<_>>(),
        vec![
            ("lead-room-synth", DiscoveryStatus::Complete),
            ("lead-incomplete-synth", DiscoveryStatus::Partial),
            ("unrelated-synth", DiscoveryStatus::Unavailable),
        ]
    );
    let complete = &report.candidates[0];
    for result in &complete.properties {
        let support = result.support.as_ref().unwrap();
        let direct = store
            .evaluate_typed(
                &complete.pack.pack_id,
                &result.property,
                &QueryPoint::new().with("temperature", 300.0).unwrap(),
                request.selection,
            )
            .unwrap();
        assert_eq!(support.lower, direct);
        assert!(support.upper.is_some());
    }
    request.properties.extend([
        PropertyKey::new("specific-heat", Dims::NONE),
        PropertyKey::new("latent-heat", Dims::NONE),
    ]);
    request.domain = discovery_request(&["unused"], 300.0, 650.0).domain;
    let heating = store.discover(&request, &LawRegistry::new()).unwrap();
    assert_eq!(
        heating
            .unknown_properties
            .iter()
            .map(PropertyKey::name)
            .collect::<Vec<_>>(),
        vec!["specific-heat", "latent-heat"]
    );
    let lead = candidate(&heating, "lead-room-synth");
    assert_eq!(lead.status, DiscoveryStatus::Unavailable);
    assert_eq!(lead.properties.len(), 4);
    for p in &lead.properties[..2] {
        assert!(matches!(
            &p.support,
            Err(DiscoveryGap::Evaluation { error, .. })
                if matches!(**error, MatDbError::NoClaimInDomain { .. })
        ));
    }
    for p in &lead.properties[2..] {
        assert!(matches!(&p.support, Err(DiscoveryGap::Evaluation { error, .. })
            if matches!(&**error, MatDbError::UnknownProperty { property }
                if property == p.property.name())));
    }
    request.properties.truncate(2);
    request.domain =
        DiscoveryDomain::LocalState(QueryPoint::new().with("temperature", 300.0).unwrap());
    let local = store.discover(&request, &LawRegistry::new()).unwrap();
    let lead = candidate(&local, "lead-room-synth");
    assert_eq!(lead.status, DiscoveryStatus::Complete);
    assert!(
        lead.properties
            .iter()
            .all(|p| p.support.as_ref().unwrap().upper.is_none())
    );
    // A known property with no matching target is distinct from an unknown name.
    request.target = DiscoveryTarget::Interfaces {
        surface_a: named_state("lead"),
        surface_b: named_state("air"),
    };
    let empty = store.discover(&request, &LawRegistry::new()).unwrap();
    assert!(empty.candidates.is_empty());
    assert!(empty.unknown_properties.is_empty());
    store
        .ingest_pack(&test_pack("later", &[("density", 1.0)]))
        .unwrap();
    assert!(matches!(
        store.discover(&request, &LawRegistry::new()),
        Err(StoreError::CorpusChanged { .. })
    ));
}

#[test]
fn g0_envelope_discovery_refuses_sparse_holes_and_interior_selection_changes() {
    let store = MaterialStore::open(":memory:").unwrap();
    let base = test_pack("base", &[("density", 1.0)]);
    for (id, interpolation) in [
        ("linear", InterpolationPolicy::LinearInside),
        ("samples", InterpolationPolicy::TabulatedOnly),
    ] {
        let mut claims = base.claims().clone();
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new("conductivity", Dims::NONE),
                value: PropertyValue::Curve {
                    abscissa: "temperature".into(),
                    abscissa_dims: Dims([0, 0, 0, 1, 0, 0]),
                    knots: vec![(300.0, 1.0), (350.0, 3.0), (400.0, 2.0)],
                    dims: Dims::NONE,
                },
                validity: ValidityDomain::unconstrained().with("temperature", 200.0, 500.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation,
                observations: Vec::new(),
                provenance: provenance(),
            })
            .unwrap();
        store
            .ingest_pack(&discovery_pack(id, claims.clone()))
            .unwrap();
        if id == "linear" {
            let mut weak = base.claims().claims_for("density")[0].1.clone();
            weak.key = PropertyKey::new("unrelated-weak-property", Dims::NONE);
            weak.observations.clear();
            claims.insert_claim(weak).unwrap();
            store
                .ingest_pack(&discovery_pack("z-weak-extra", claims))
                .unwrap();
        }
    }
    let mut conflicts = base.claims().clone();
    let mut competitor = conflicts.claims_for("density")[0].1.clone();
    competitor.value = PropertyValue::Scalar {
        value: 2.0,
        dims: Dims::NONE,
    };
    competitor.validity = ValidityDomain::unconstrained().with("temperature", 325.0, 375.0);
    competitor.observations.clear();
    conflicts.insert_claim(competitor).unwrap();
    store
        .ingest_pack(&discovery_pack("conflict", conflicts))
        .unwrap();
    store.seal_corpus().unwrap();
    let mut request = discovery_request(&["conductivity"], 300.0, 400.0);
    request.target = DiscoveryTarget::Properties;
    let report = store.discover(&request, &LawRegistry::new()).unwrap();
    let linear = candidate(&report, "linear");
    let weak_extra = candidate(&report, "z-weak-extra");
    assert_eq!(linear.status, DiscoveryStatus::Complete);
    // G3: adding unrelated weak evidence changes neither queried receipts nor
    // support. The catalog artifact identity changes, as it must.
    assert_eq!(linear.properties, weak_extra.properties);
    assert_eq!(weak_extra.status, DiscoveryStatus::Complete);
    assert!(matches!(&candidate(&report, "samples").properties[0].support,
        Err(DiscoveryGap::DiscreteSupport { axis, lower: 300.0, upper: 400.0, .. }) if axis == "temperature"));
    // A single supported knot is a degenerate envelope, not a filled gap.
    request.domain = discovery_request(&["unused"], 350.0, 350.0).domain;
    let report = store.discover(&request, &LawRegistry::new()).unwrap();
    assert_eq!(
        candidate(&report, "samples").status,
        DiscoveryStatus::Complete
    );
    request.domain = discovery_request(&["unused"], 250.0, 400.0).domain;
    let report = store.discover(&request, &LawRegistry::new()).unwrap();
    assert!(matches!(
        &candidate(&report, "linear").properties[0].support,
        Err(DiscoveryGap::Evaluation { error, .. })
            if matches!(**error, MatDbError::OutsideKnotSpan { .. })
    ));
    request.properties = vec![PropertyKey::new("density", Dims::NONE)];
    request.domain = discovery_request(&["unused"], 300.0, 400.0).domain;
    let report = store.discover(&request, &LawRegistry::new()).unwrap();
    assert!(matches!(&candidate(&report, "conflict").properties[0].support,
        Err(DiscoveryGap::Evaluation { point, error })
        if matches!(**error, MatDbError::AmbiguousSelection { .. })
            && point.axes()["temperature"] == 325.0));
    // Existing observation precedence still decides; a weaker competing claim
    // does not demote this supported bundle under the declared policy (G3).
    request.selection = SelectionPolicy::PreferObservationBacked;
    let report = store.discover(&request, &LawRegistry::new()).unwrap();
    assert_eq!(
        candidate(&report, "conflict").status,
        DiscoveryStatus::Complete
    );
}

#[test]
fn g0_compound_discovery_preserves_typed_axes_ordered_interfaces_and_request_errors() {
    use fs_qty::{
        QuantitySpec,
        semantic::{QuantityKind, SemanticType, ValueForm},
    };
    let quantity = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
    let temp = quantity(QuantityKind::AbsoluteTemperature);
    let key = PropertyKey::with_quantity("work", quantity(QuantityKind::Energy));
    let mut claims = ClaimSet::new();
    let observation = claims
        .register_observation(ObservationDataset {
            specimen: "compound-interface synthetic specimen".into(),
            method: "authored typed scalar for discovery regression".into(),
            artifact: fs_blake3_hash(b"compound-interface synthetic observation"),
            caveats: "software fixture, not measured interface data".into(),
            provenance: provenance(),
        })
        .unwrap();
    claims
        .insert_claim(PropertyClaim {
            key: key.clone(),
            value: PropertyValue::Scalar {
                value: 12.0,
                dims: key.dims(),
            },
            validity: ValidityDomain::unconstrained().with_quantity(
                "temperature",
                temp,
                300.0,
                400.0,
            ),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![observation],
            provenance: provenance(),
        })
        .unwrap();
    let a = named_state("body");
    let b = named_state("counter");
    let store = MaterialStore::open(":memory:").unwrap();
    for (id, first, second) in [("ab", a.clone(), b.clone()), ("ba", b.clone(), a.clone())] {
        store
            .ingest_bundle(&[CatalogPack::Interface(
                NormalizedInterfacePack::new(
                    SurfaceSpec {
                        material: first,
                        texture_frame: "a/frame".into(),
                    },
                    SurfaceSpec {
                        material: second,
                        texture_frame: "b/frame".into(),
                    },
                    SystemContext {
                        medium: "dry".into(),
                        third_body: None,
                        environment: "air".into(),
                        history: "virgin".into(),
                    },
                    discovery_pack(id, claims.clone()),
                )
                .unwrap(),
            )])
            .unwrap();
    }
    store.seal_corpus().unwrap();
    let mut request = discovery_request(&["unused"], 300.0, 400.0);
    request.properties = vec![key];
    request.target = DiscoveryTarget::Interfaces {
        surface_a: a,
        surface_b: b,
    };
    let wrong_axes = store.discover(&request, &LawRegistry::new()).unwrap();
    assert_eq!(wrong_axes.candidates.len(), 1);
    assert_eq!(wrong_axes.candidates[0].pack.pack_id, "ab");
    assert!(matches!(
        &wrong_axes.candidates[0].properties[0].support,
        Err(DiscoveryGap::Evaluation { error, .. })
            if matches!(**error, MatDbError::AxisQuantityMismatch { .. })
    ));
    request.domain = DiscoveryDomain::Envelope {
        lower: QueryPoint::new()
            .with_quantity("temperature", temp, 300.0)
            .unwrap(),
        upper: QueryPoint::new()
            .with_quantity("temperature", temp, 400.0)
            .unwrap(),
    };
    assert_eq!(
        store
            .discover(&request, &LawRegistry::new())
            .unwrap()
            .candidates[0]
            .status,
        DiscoveryStatus::Complete
    );
    request.properties[0] = PropertyKey::with_quantity("work", quantity(QuantityKind::Torque));
    assert!(matches!(
        &store
            .discover(&request, &LawRegistry::new())
            .unwrap()
            .candidates[0]
            .properties[0]
            .support,
        Err(DiscoveryGap::Evaluation { error, .. })
            if matches!(**error, MatDbError::QuantityMismatch { .. })
    ));
    request.domain = discovery_request(&["unused"], 400.0, 300.0).domain;
    assert!(matches!(
        store.discover(&request, &LawRegistry::new()),
        Err(StoreError::InvalidDiscoveryRequest { .. })
    ));
    request.domain = DiscoveryDomain::Envelope {
        lower: QueryPoint::new()
            .with_quantity("temperature", temp, 300.0)
            .unwrap(),
        upper: QueryPoint::new().with("temperature", 400.0).unwrap(),
    };
    assert!(matches!(
        store.discover(&request, &LawRegistry::new()),
        Err(StoreError::InvalidDiscoveryRequest { .. })
    ));
    request.domain = discovery_request(&["unused"], 300.0, 400.0).domain;
    request.properties.push(request.properties[0].clone());
    assert!(matches!(
        store.discover(&request, &LawRegistry::new()),
        Err(StoreError::InvalidDiscoveryRequest { .. })
    ));
    request.properties.clear();
    assert!(matches!(
        store.discover(&request, &LawRegistry::new()),
        Err(StoreError::InvalidDiscoveryRequest { .. })
    ));
}

/// One density claim whose source states exactly these conditions, each as the
/// closed range given.
fn stated_material(id: &str, conditions: &[(&str, f64, f64)]) -> CatalogPack {
    let mut claims = ClaimSet::new();
    let observation = claims
        .register_observation(ObservationDataset {
            specimen: format!("{id} synthetic specimen"),
            method: "authored".into(),
            artifact: fs_blake3_hash(id.as_bytes()),
            caveats: "software fixture, not a measured material".into(),
            provenance: provenance(),
        })
        .unwrap();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("density", Dims::NONE),
            value: PropertyValue::Scalar {
                value: 1.0,
                dims: Dims::NONE,
            },
            validity: conditions
                .iter()
                .fold(ValidityDomain::unconstrained(), |v, &(axis, lo, hi)| {
                    v.with(axis, lo, hi)
                }),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![observation],
            provenance: provenance(),
        })
        .unwrap();
    CatalogPack::MaterialCard(
        NormalizedMaterialCardPack::new(named_state(id), discovery_pack(id, claims)).unwrap(),
    )
}

/// Adds one more condition, held at `value`, to both corners of a request.
fn also_at(mut request: DiscoveryRequest, axis: &str, value: f64) -> DiscoveryRequest {
    let DiscoveryDomain::Envelope { lower, upper } = request.domain else {
        panic!("envelope request");
    };
    request.domain = DiscoveryDomain::Envelope {
        lower: lower.with(axis, value).unwrap(),
        upper: upper.with(axis, value).unwrap(),
    };
    request
}

/// A request for one grade must not call a source complete that never says what
/// grade it is: on 2026-12-21 a rigid-PVC request returned magnesium that way.
#[test]
fn g0_discovery_never_completes_a_source_silent_about_a_requested_condition() {
    let store = MaterialStore::open(":memory:").unwrap();
    let temperature = ("temperature", 200.0, 400.0);
    store
        .ingest_bundle(&[
            stated_material("a-silent", &[temperature]),
            stated_material("b-other-grade", &[temperature, ("grade-pvc", 0.0, 0.0)]),
            stated_material("c-pvc", &[temperature, ("grade-pvc", 1.0, 1.0)]),
            stated_material(
                "d-pvc-needs-humidity",
                &[temperature, ("grade-pvc", 1.0, 1.0), ("humidity", 0.0, 0.5)],
            ),
        ])
        .unwrap();
    store.seal_corpus().unwrap();
    let request = also_at(
        discovery_request(&["density"], 300.0, 350.0),
        "grade-pvc",
        1.0,
    );
    let summary = |request: &DiscoveryRequest| {
        store
            .discover(request, &LawRegistry::new())
            .unwrap()
            .candidates
            .iter()
            .map(|c| {
                let undeclared = c.properties[0]
                    .support
                    .as_ref()
                    .map_or(Vec::new(), |s| s.undeclared_axes.clone());
                (c.pack.pack_id.clone(), c.status, undeclared.join(","))
            })
            .collect::<Vec<_>>()
    };
    let row = |id: &str, status, undeclared: &str| (id.to_owned(), status, undeclared.to_owned());
    assert_eq!(
        summary(&request),
        vec![
            row("c-pvc", DiscoveryStatus::Complete, ""),
            row("a-silent", DiscoveryStatus::UnprovenConditions, "grade-pvc"),
            row("b-other-grade", DiscoveryStatus::Unavailable, ""),
            row("d-pvc-needs-humidity", DiscoveryStatus::Unavailable, ""),
        ]
    );
    // Two silent conditions rank behind one, whatever the pack is called.
    assert_eq!(
        summary(&also_at(request, "humidity", 0.25)),
        vec![
            row("d-pvc-needs-humidity", DiscoveryStatus::Complete, ""),
            row("c-pvc", DiscoveryStatus::UnprovenConditions, "humidity"),
            row(
                "a-silent",
                DiscoveryStatus::UnprovenConditions,
                "grade-pvc,humidity"
            ),
            row("b-other-grade", DiscoveryStatus::Unavailable, ""),
        ]
    );
}

/// Asking for one more condition can only help a source that states it. Every
/// source over three axes meets every request over them.
#[test]
fn g3_a_condition_a_source_never_states_cannot_raise_its_status() {
    const AXES: [&str; 3] = ["grade", "humidity", "temperature"];
    let subset = |mask: usize| (0..AXES.len()).filter(move |i| mask >> i & 1 == 1);
    let store = MaterialStore::open(":memory:").unwrap();
    let packs: Vec<_> = (1..8)
        .map(|mask| {
            let conditions: Vec<_> = subset(mask).map(|i| (AXES[i], 1.0, 2.0)).collect();
            stated_material(&format!("states-{mask}"), &conditions)
        })
        .collect();
    store.ingest_bundle(&packs).unwrap();
    store.seal_corpus().unwrap();
    let status = |request_mask: usize, pack_mask: usize| {
        let mut request = discovery_request(&["density"], 1.0, 1.0);
        request.domain = DiscoveryDomain::LocalState(
            subset(request_mask).fold(QueryPoint::new(), |p, i| p.with(AXES[i], 1.5).unwrap()),
        );
        store
            .discover(&request, &LawRegistry::new())
            .unwrap()
            .candidates
            .into_iter()
            .find(|c| c.pack.pack_id == format!("states-{pack_mask}"))
            .unwrap()
            .status
    };
    for pack in 1..8 {
        for request in 1..8 {
            let expected = if pack & !request != 0 {
                DiscoveryStatus::Unavailable
            } else if request & !pack != 0 {
                DiscoveryStatus::UnprovenConditions
            } else {
                DiscoveryStatus::Complete
            };
            assert_eq!(status(request, pack), expected, "{request:03b} {pack:03b}");
            for extra in (0..3)
                .map(|i| 1 << i)
                .filter(|bit| (pack | request) & bit == 0)
            {
                // Variants are ordered best first.
                assert!(
                    status(request | extra, pack) >= expected,
                    "axis {extra:03b} raised {request:03b} against {pack:03b}"
                );
            }
        }
    }
}

#[test]
fn g0_value_range_discovery_respects_curve_support_and_interpolation() {
    let temperature = fs_qty::QuantitySpec::semantic(fs_qty::semantic::SemanticType::new(
        fs_qty::semantic::QuantityKind::AbsoluteTemperature,
        fs_qty::semantic::ValueForm::Static,
    ));
    let curve_pack = |name: &str, interpolation, lower, upper| {
        let mut claims = ClaimSet::new();
        let observation = claims
            .register_observation(ObservationDataset {
                specimen: format!("{name} synthetic specimen"),
                method: "authored curve for range discovery".into(),
                artifact: fs_blake3_hash(name.as_bytes()),
                caveats: "synthetic software regression; no measured material claim".into(),
                provenance: provenance(),
            })
            .unwrap();
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new("response", Dims::NONE),
                value: PropertyValue::Curve {
                    abscissa: "T".into(),
                    abscissa_dims: temperature.dims(),
                    knots: vec![(200.0, 10.0), (300.0, 30.0), (400.0, 10.0)],
                    dims: Dims::NONE,
                },
                validity: ValidityDomain::unconstrained().with_quantity(
                    "T",
                    temperature,
                    lower,
                    upper,
                ),
                uncertainty: UncertaintyModel::Unstated,
                interpolation,
                observations: vec![observation],
                provenance: provenance(),
            })
            .unwrap();
        NormalizedPack::new(
            name,
            "store-range-test",
            fs_blake3_hash(name.as_bytes()),
            "synthetic redistribution permitted for tests",
            claims,
            Vec::new(),
            Vec::new(),
        )
        .unwrap()
    };
    let linear = NormalizedMaterialCardPack::new(
        named_state("curve-body"),
        curve_pack("a-linear", InterpolationPolicy::LinearInside, 250.0, 350.0),
    )
    .unwrap();
    let store = MaterialStore::open(&scratch_path("curve-range")).unwrap();
    store
        .ingest_bundle(&[
            CatalogPack::MaterialCard(linear),
            CatalogPack::Properties(curve_pack(
                "b-exact",
                InterpolationPolicy::TabulatedOnly,
                250.0,
                350.0,
            )),
            CatalogPack::Properties(curve_pack(
                "c-no-support",
                InterpolationPolicy::LinearInside,
                500.0,
                600.0,
            )),
            CatalogPack::Properties(curve_pack(
                "d-wrong-policy",
                InterpolationPolicy::ConstantWithinValidity,
                250.0,
                350.0,
            )),
        ])
        .unwrap();
    let seal = store.seal_corpus().unwrap();
    assert_eq!(store.materials_with("response", None).unwrap().len(), 4);

    // Neither the first knot nor any other stored knot has a value in this
    // band. Only the admitted linear model attains it, at T=275 and 325 K.
    let interior = store
        .materials_with("response", Some((24.0, 26.0)))
        .unwrap();
    assert_eq!(interior.len(), 1);
    assert_eq!(interior[0].pack_id, "a-linear");
    assert_eq!(interior[0].pack_kind, PackKind::MaterialCard);
    assert_eq!(interior[0].kind, "curve");
    assert_eq!(interior[0].scalar_value, None);
    assert!(interior[0].observation_backed);
    let answer = store
        .evaluate(
            "a-linear",
            "response",
            &QueryPoint::new()
                .with_quantity("T", temperature, 275.0)
                .unwrap(),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
    assert_eq!(answer.evidence.value.value, 25.0);
    // Inclusive endpoint and exact sample support, without inventing the
    // unsupported low-temperature/high-temperature parts of the curve.
    assert_eq!(
        store
            .materials_with("response", Some((20.0, 20.0)))
            .unwrap()
            .len(),
        1
    );
    let exact = store
        .materials_with("response", Some((30.0, 30.0)))
        .unwrap();
    assert_eq!(
        exact
            .iter()
            .map(|row| row.pack_id.as_str())
            .collect::<Vec<_>>(),
        vec!["a-linear", "b-exact"]
    );
    assert!(
        store
            .materials_with("response", Some((10.0, 19.0)))
            .unwrap()
            .is_empty()
    );
    assert!(
        store
            .materials_with("response", Some((31.0, 100.0)))
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        store.materials_with("missing-response", Some((0.0, 100.0))),
        Err(StoreError::UnknownProperty { .. })
    ));
    for range in [(2.0, 1.0), (f64::NAN, 1.0), (0.0, f64::INFINITY)] {
        assert!(matches!(
            store.materials_with("response", Some(range)),
            Err(StoreError::InvalidValueRange { .. })
        ));
    }
    assert_eq!(store.seal_corpus().unwrap(), seal);
}

#[test]
fn evaluation_is_the_same_answer_as_direct_pack_use() {
    // Parity by construction, ASSERTED: the store's answer must be
    // bitwise the in-memory answer, receipt hash included.
    let path = scratch_path("parity");
    let store = seeded_store(&path);
    let pack = test_pack(
        "steel-304-synth",
        &[("young_modulus", 193.0e9), ("melting_point", 1673.0)],
    );
    let point = QueryPoint::new().with("temperature", 300.0).expect("point");
    let direct = pack
        .claims()
        .query("young_modulus", &point, SelectionPolicy::SingleClaimOnly)
        .expect("direct");
    let stored = store
        .evaluate(
            "steel-304-synth",
            "young_modulus",
            &point,
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("stored");
    assert_eq!(
        stored.evidence.value.value.to_bits(),
        direct.evidence.value.value.to_bits()
    );
    assert_eq!(
        stored.receipt.content_hash().to_hex(),
        direct.receipt.content_hash().to_hex()
    );
    // Extrapolation refusal passes through UNCHANGED.
    let outside = QueryPoint::new().with("temperature", 500.0).expect("point");
    let refusal = store.evaluate(
        "steel-304-synth",
        "young_modulus",
        &outside,
        SelectionPolicy::SingleClaimOnly,
    );
    assert!(matches!(
        refusal,
        Err(StoreError::MatDb(MatDbError::NoClaimInDomain { .. }))
    ));
    // Absent data is a named refusal, never a fabricated row.
    let missing = store.evaluate(
        "balsa-synth",
        "melting_point",
        &point,
        SelectionPolicy::SingleClaimOnly,
    );
    assert!(matches!(
        missing,
        Err(StoreError::MatDb(MatDbError::UnknownProperty { .. }))
    ));
    println!(
        "{{\"suite\":\"fs-matdb-store\",\"case\":\"evaluation-parity\",\"verdict\":\"pass\"}}"
    );
}

#[test]
fn g0_typed_store_evaluation_preserves_quantity_axes_and_receipts() {
    use fs_qty::{
        QuantitySpec,
        semantic::{QuantityKind, SemanticType, ValueForm},
    };
    let quantity = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
    let temperature = quantity(QuantityKind::AbsoluteTemperature);
    let key = PropertyKey::with_quantity("work", quantity(QuantityKind::Energy));
    let mut claims = ClaimSet::new();
    let observation = claims
        .register_observation(ObservationDataset {
            specimen: "typed-work synthetic specimen".into(),
            method: "authored scalar for typed store evaluation".into(),
            artifact: fs_blake3_hash(b"typed-work observation"),
            caveats: "synthetic software regression; no measured material claim".into(),
            provenance: provenance(),
        })
        .unwrap();
    claims
        .insert_claim(PropertyClaim {
            key: key.clone(),
            value: PropertyValue::Scalar {
                value: 12.0,
                dims: key.dims(),
            },
            validity: ValidityDomain::unconstrained().with_quantity("T", temperature, 300.0, 400.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: vec![observation],
            provenance: provenance(),
        })
        .unwrap();
    let pack = NormalizedPack::new(
        "typed-work",
        "store-typed-test",
        fs_blake3_hash(b"typed"),
        "synthetic redistribution permitted for tests",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let families = [
        CatalogPack::Properties(pack.clone()),
        CatalogPack::MaterialCard(
            NormalizedMaterialCardPack::new(named_state("body"), pack.clone()).unwrap(),
        ),
        CatalogPack::Interface(
            NormalizedInterfacePack::new(
                SurfaceSpec {
                    material: named_state("body"),
                    texture_frame: "body/frame".into(),
                },
                SurfaceSpec {
                    material: named_state("base"),
                    texture_frame: "base/frame".into(),
                },
                SystemContext {
                    medium: "dry".into(),
                    third_body: None,
                    environment: "air".into(),
                    history: "virgin".into(),
                },
                pack.clone(),
            )
            .unwrap(),
        ),
    ];
    let point = QueryPoint::new()
        .with_quantity("T", temperature, 350.0)
        .unwrap();
    let wrong_key = PropertyKey::with_quantity("work", quantity(QuantityKind::Torque));
    let wrong_axis = QueryPoint::new()
        .with_quantity("T", quantity(QuantityKind::TemperatureDifference), 350.0)
        .unwrap();
    for family in families {
        let store = MaterialStore::open(":memory:").unwrap();
        store.ingest_bundle(&[family]).unwrap();
        store.seal_corpus().unwrap();
        for policy in [
            SelectionPolicy::SingleClaimOnly,
            SelectionPolicy::PreferObservationBacked,
        ] {
            let direct = pack.claims().query_typed(&key, &point, policy).unwrap();
            let stored = store
                .evaluate_typed("typed-work", &key, &point, policy)
                .unwrap();
            assert_eq!(
                stored.evidence.value.value.to_bits(),
                direct.evidence.value.value.to_bits()
            );
            assert_eq!(stored.receipt, direct.receipt);
            assert!(matches!(
                store.evaluate_typed("typed-work", &wrong_key, &point, policy),
                Err(StoreError::MatDb(MatDbError::QuantityMismatch { .. }))
            ));
            assert!(matches!(
                store.evaluate_typed("typed-work", &key, &wrong_axis, policy),
                Err(StoreError::MatDb(MatDbError::AxisQuantityMismatch { .. }))
            ));
        }
        store
            .ingest_pack(&test_pack("post-seal", &[("density", 1.0)]))
            .unwrap();
        assert!(matches!(
            store.evaluate_typed("typed-work", &key, &point, SelectionPolicy::SingleClaimOnly),
            Err(StoreError::CorpusChanged { .. })
        ));
    }
}

#[test]
fn staleness_fails_closed_and_resealing_is_deliberate() {
    let path = scratch_path("staleness");
    let store = seeded_store(&path);
    assert!(store.require_sealed().is_ok());
    // A pack ingested after sealing makes EVERY surface refuse.
    store
        .ingest_pack(&test_pack("late-arrival", &[("density", 1000.0)]))
        .expect("late ingest");
    assert!(matches!(
        store.require_sealed(),
        Err(StoreError::CorpusChanged { .. })
    ));
    assert!(matches!(
        store.properties_of("steel-304-synth"),
        Err(StoreError::CorpusChanged { .. })
    ));
    assert!(matches!(
        store.evaluate(
            "steel-304-synth",
            "young_modulus",
            &QueryPoint::new().with("temperature", 300.0).expect("point"),
            SelectionPolicy::SingleClaimOnly,
        ),
        Err(StoreError::CorpusChanged { .. })
    ));
    // Re-sealing is an explicit act that restores service.
    store.seal_corpus().expect("re-seal");
    assert!(store.require_sealed().is_ok());
    // A fresh unsealed store refuses by name.
    let empty_path = scratch_path("unsealed");
    let empty = MaterialStore::open(&empty_path).expect("open");
    assert!(matches!(
        empty.materials_with("density", None),
        Err(StoreError::NotSealed)
    ));
    println!("{{\"suite\":\"fs-matdb-store\",\"case\":\"staleness\",\"verdict\":\"pass\"}}");
}

#[test]
fn index_tampering_is_detected_and_cannot_poison_answers() {
    let path = scratch_path("tamper");
    let store = seeded_store(&path);
    assert!(store.verify_index("steel-304-synth").is_ok());
    // Tamper with the DERIVED index through a raw connection.
    let mut raw = AsyncConnection::open_sync(&path).expect("raw");
    raw.execute_with_params_sync(
        "UPDATE claims SET scalar_value = ?1 WHERE property = 'young_modulus' \
         AND pack_id = 'steel-304-synth'",
        &[SqliteValue::Float(999.0)],
    )
    .expect("tamper");
    raw.close_sync().expect("close raw");
    // (a) The cross-check catches it by name.
    assert!(matches!(
        store.verify_index("steel-304-synth"),
        Err(StoreError::IndexMismatch {
            what: "scalar value",
            ..
        })
    ));
    // (b) THE LOAD-BEARING CLAIM: evaluation is untouched, because it
    // never reads the index — the canonical hash-verified bytes are
    // the only evaluation path.
    let answer = store
        .evaluate(
            "steel-304-synth",
            "young_modulus",
            &QueryPoint::new().with("temperature", 300.0).expect("point"),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("evaluate");
    assert_eq!(answer.evidence.value.value.to_bits(), 193.0e9f64.to_bits());
    // (b2) Review finding: valid_at is DRIVEN by the validity table,
    // so verify_index must cover it too.
    let mut raw = AsyncConnection::open_sync(&path).expect("raw");
    raw.execute_sync("UPDATE validity SET lo = 0.0, hi = 1.0e9 WHERE pack_id = 'steel-304-synth'")
        .expect("validity tamper");
    raw.close_sync().expect("close raw");
    assert!(matches!(
        store.verify_index("steel-304-synth"),
        Err(StoreError::IndexMismatch {
            what: "validity bounds" | "scalar value",
            ..
        })
    ));
    // (c) Tampering with the CANONICAL BYTES is caught by the content
    // hash at decode time.
    let mut raw = AsyncConnection::open_sync(&path).expect("raw");
    raw.execute_sync("UPDATE packs SET bytes = x'deadbeef' WHERE pack_id = 'steel-304-synth'")
        .expect("corrupt");
    raw.close_sync().expect("close raw");
    assert!(matches!(
        store.evaluate(
            "steel-304-synth",
            "young_modulus",
            &QueryPoint::new().with("temperature", 300.0).expect("point"),
            SelectionPolicy::SingleClaimOnly,
        ),
        Err(StoreError::PackCorrupt { .. })
    ));
    println!("{{\"suite\":\"fs-matdb-store\",\"case\":\"tamper\",\"verdict\":\"pass\"}}");
}

#[test]
fn rebuild_is_bitwise_identical() {
    let a = seeded_store(&scratch_path("rebuild-a"));
    let b = seeded_store(&scratch_path("rebuild-b"));
    assert_eq!(
        a.seal_corpus().expect("digest a").to_hex(),
        b.seal_corpus().expect("digest b").to_hex()
    );
    assert_eq!(
        a.canonical_dump().expect("dump a"),
        b.canonical_dump().expect("dump b")
    );
    println!("{{\"suite\":\"fs-matdb-store\",\"case\":\"bitwise-rebuild\",\"verdict\":\"pass\"}}");
}

#[test]
fn partial_ingest_rolls_back_atomically() {
    // Review finding follow-through, with an executed twist: an
    // unlicensed claim turned out to be UNREPRESENTABLE — fs-matdb's
    // own ClaimSet::insert_claim refuses it (MissingLicense), so the
    // store's admission pre-pass is defense-in-depth for future pack
    // paths, and this test pins the upstream gate...
    let mut claims = ClaimSet::new();
    let refused = claims.insert_claim(PropertyClaim {
        key: PropertyKey::new("young_modulus", dims_none()),
        value: PropertyValue::Scalar {
            value: 1.0e9,
            dims: dims_none(),
        },
        validity: ValidityDomain::unconstrained(),
        uncertainty: UncertaintyModel::Unstated,
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        observations: vec![],
        provenance: Provenance {
            source: "unlicensed".to_string(),
            license: "  ".to_string(),
            artifact: None,
        },
    });
    assert!(
        refused.is_err(),
        "fs-matdb itself must refuse an unlicensed claim"
    );
    // ...and the TRANSACTIONAL machinery is exercised by an induced
    // mid-ingest SQL failure: with the validity table dropped, the
    // third insert of a fresh pack fails and the whole pack — packs
    // row and claims rows — must roll back, leaving a retry able to
    // succeed once the schema is restored.
    let path = scratch_path("rollback");
    let store = MaterialStore::open(&path).expect("open");
    let mut raw = AsyncConnection::open_sync(&path).expect("raw");
    raw.execute_sync("DROP TABLE validity")
        .expect("drop validity");
    raw.close_sync().expect("close raw");
    assert!(matches!(
        store.ingest_pack(&test_pack("rollback-pack", &[("density", 1000.0)])),
        Err(StoreError::Sql { .. })
    ));
    // Restore the schema; the retry must NOT hit DuplicatePack —
    // nothing of the failed ingest survived.
    let mut raw = AsyncConnection::open_sync(&path).expect("raw");
    raw.execute_sync(
        "CREATE TABLE validity(pack_id TEXT NOT NULL, claim_hash BLOB NOT NULL, \
         axis TEXT NOT NULL, lo REAL NOT NULL, hi REAL NOT NULL)",
    )
    .expect("recreate validity");
    raw.close_sync().expect("close raw");
    store
        .ingest_pack(&test_pack("rollback-pack", &[("density", 1000.0)]))
        .expect("retry succeeds — the failed ingest left no residue");
    store.seal_corpus().expect("seal");
    assert_eq!(
        store.properties_of("rollback-pack").expect("props").len(),
        1
    );
    store
        .verify_index("rollback-pack")
        .expect("index consistent");
    println!("{{\"suite\":\"fs-matdb-store\",\"case\":\"atomic-rollback\",\"verdict\":\"pass\"}}");
}

#[test]
fn unknown_property_refuses_by_name() {
    // Review finding: a typo'd property must be a NAMED refusal, not
    // an empty result set.
    let path = scratch_path("unknown-prop");
    let store = seeded_store(&path);
    assert!(matches!(
        store.materials_with("yuong_modulus", None),
        Err(StoreError::UnknownProperty { .. })
    ));
    assert!(matches!(
        store.valid_at("yuong_modulus", "temperature", 300.0),
        Err(StoreError::UnknownProperty { .. })
    ));
    // An empty RANGE result on a KNOWN property is a legitimate empty
    // set, not a refusal.
    assert!(
        store
            .materials_with("young_modulus", Some((1.0, 2.0)))
            .expect("known property, empty range")
            .is_empty()
    );
}

#[test]
fn duplicates_refuse() {
    let path = scratch_path("dup");
    let store = seeded_store(&path);
    assert!(matches!(
        store.ingest_pack(&test_pack("balsa-synth", &[("density", 160.0)])),
        Err(StoreError::DuplicatePack { .. })
    ));
}

fn named_state(name: &str) -> MaterialStateId {
    MaterialStateId {
        chemistry: name.into(),
        phase: "solid".into(),
        process: "synthetic-test-specimen".into(),
        revision: 0,
    }
}

/// Real canonical codecs and real SQL storage, with explicitly synthetic data.
/// These fixtures verify transport/evaluation, not measured material accuracy.
fn family_bundle() -> Vec<CatalogPack> {
    let property = test_pack("unbound-claims", &[("density", 1000.0)]);
    let material = NormalizedMaterialCardPack::new(
        named_state("body"),
        test_pack("body-card", &[("young_modulus", 2.0e9)]),
    )
    .unwrap();
    let interface = NormalizedInterfacePack::new(
        SurfaceSpec {
            material: named_state("body"),
            texture_frame: "body/grain".into(),
        },
        SurfaceSpec {
            material: named_state("base"),
            texture_frame: "base/polish".into(),
        },
        SystemContext {
            medium: "dry".into(),
            third_body: None,
            environment: "air".into(),
            history: "virgin".into(),
        },
        test_pack("ordered-contact", &[("friction", 0.25)]),
    )
    .unwrap();
    let (models, species) = model_and_species();
    vec![
        CatalogPack::Properties(property),
        CatalogPack::MaterialCard(material),
        CatalogPack::Interface(interface),
        CatalogPack::Model(models),
        CatalogPack::Species(species),
    ]
}

fn model_and_species() -> (NormalizedModelPack, NormalizedSpeciesPack) {
    let source = fs_blake3_hash(b"synthetic-model-and-species-source");
    let provenance = Provenance {
        artifact: Some(source),
        ..provenance()
    };
    let model = ConstitutiveModelCard {
        law: LawId("synthetic-law".into()),
        law_version: 7,
        parameters: std::collections::BTreeMap::from([(
            "stiffness".into(),
            LawParameter {
                value: 3.0,
                dims: Dims([0, 1, -2, 0, 0, 0]),
            },
        )]),
        state_schema_version: 2,
        initial_state: InitialStatePolicy::RequiresDeclaredState,
        validity: ValidityDomain::unconstrained(),
        sources: vec![source],
        provenance: provenance.clone(),
    };
    let receipt = ModelNormalizationReceipt::new(
        ModelNormalizationTarget::Parameter {
            model: model.content_hash(),
            parameter: "stiffness".into(),
        },
        source,
        Dims([0, 1, -2, 0, 0, 0]),
        1.0,
        0.0,
        "N/m",
        MODEL_PACK_TARGET_BASIS,
        None,
        None,
    );
    let models = NormalizedModelPack::new(
        "constitutive-models",
        "test-compiler",
        source,
        "test redistribution",
        vec![model],
        vec![receipt],
    )
    .unwrap();
    let association = SpeciesAssociation::new(
        fs_qty::chemistry::SpeciesId::new("N2").unwrap(),
        0.028_013_4,
        "gas",
        "ideal-gas",
        100_000.0,
        "NASA-TP-2002-211556",
        vec![source],
        provenance,
    )
    .unwrap();
    let normalizations = vec![
        SpeciesNormalizationReceipt::new(
            SpeciesNormalizationTarget::MolarMass,
            source,
            SPECIES_MOLAR_MASS_DIMS,
            1.0,
            0.0,
            "kg/mol",
            SPECIES_PACK_TARGET_BASIS,
        ),
        SpeciesNormalizationReceipt::new(
            SpeciesNormalizationTarget::ReferencePressure,
            source,
            SPECIES_REFERENCE_PRESSURE_DIMS,
            1.0,
            0.0,
            "Pa",
            SPECIES_PACK_TARGET_BASIS,
        ),
    ];
    let species = NormalizedSpeciesPack::new(
        "N2",
        "test-compiler",
        source,
        "test redistribution",
        association,
        normalizations,
    )
    .unwrap();
    (models, species)
}

fn discovery_model(stiffness: f64, lower: f64, upper: f64) -> ConstitutiveModelCard {
    let (pack, _) = model_and_species();
    let mut model = pack.models()[0].clone();
    model.parameters.get_mut("stiffness").unwrap().value = stiffness;
    model.validity = ValidityDomain::unconstrained().with("temperature", lower, upper);
    model
}

fn discovery_model_pack(id: &str, models: Vec<ConstitutiveModelCard>) -> NormalizedModelPack {
    let source = fs_blake3_hash(b"synthetic model discovery normalization");
    let mut receipts = Vec::new();
    for card in &models {
        let model = card.content_hash();
        for (name, parameter) in &card.parameters {
            receipts.push(ModelNormalizationReceipt::new(
                ModelNormalizationTarget::Parameter {
                    model,
                    parameter: name.clone(),
                },
                source,
                parameter.dims,
                1.0,
                0.0,
                "synthetic SI",
                MODEL_PACK_TARGET_BASIS,
                None,
                None,
            ));
        }
        for axis in card.validity.bounds().keys() {
            for side in [ValidityBoundSide::Lower, ValidityBoundSide::Upper] {
                receipts.push(ModelNormalizationReceipt::new(
                    ModelNormalizationTarget::ValidityBound {
                        model,
                        axis: axis.clone(),
                        side,
                    },
                    source,
                    Dims([0, 0, 0, 1, 0, 0]),
                    1.0,
                    0.0,
                    "K",
                    MODEL_PACK_TARGET_BASIS,
                    None,
                    None,
                ));
            }
        }
    }
    NormalizedModelPack::new(
        id,
        "test-compiler",
        source,
        "synthetic test redistribution",
        models,
        receipts,
    )
    .unwrap()
}

fn model_material(id: &str, models: Vec<ConstitutiveModelCard>) -> CatalogPack {
    CatalogPack::MaterialCard(
        NormalizedMaterialCardPack::new_with_models(
            named_state(id),
            test_pack(id, &[("density", 1.0)]),
            discovery_model_pack(&format!("{id}-models"), models),
        )
        .unwrap(),
    )
}

/// Authored law plugged into the real public registry, not a physical dataset.
/// A declared rest displacement is required; discovery does not initialize it.
struct DiscoverySpring {
    declaration: NodeDeclaration,
    stiffness: f64,
}

impl DiscoverySpring {
    fn from_card(card: &ConstitutiveModelCard) -> Result<Self, GraphError> {
        let stiffness = &card.parameters["stiffness"];
        if stiffness.value <= 0.0 || stiffness.dims != Dims([0, 1, -2, 0, 0, 0]) {
            return Err(GraphError::CardMismatch {
                law: card.law.0.clone(),
                obligation: "spring needs positive stiffness in N/m",
            });
        }
        Ok(Self {
            stiffness: stiffness.value,
            declaration: NodeDeclaration {
                law: card.law.clone(),
                law_version: card.law_version,
                role: NodeRole::BulkTransport,
                inputs: vec![Port {
                    name: "displacement".into(),
                    dims: Dims([1, 0, 0, 0, 0, 0]),
                    parity: TimeParity::Even,
                }],
                outputs: vec![Port {
                    name: "force".into(),
                    dims: Dims([1, 1, -2, 0, 0, 0]),
                    parity: TimeParity::Even,
                }],
                state_slots: vec!["rest-displacement".into()],
                state_schema_version: card.state_schema_version,
                calibration: card.validity.clone(),
                differentiability: Differentiability::Smooth,
                energy: EnergyBehavior::Empirical,
                tangent_claimed: true,
            },
        })
    }
}

impl LawNode for DiscoverySpring {
    fn declaration(&self) -> &NodeDeclaration {
        &self.declaration
    }
    fn evaluate(&self, state: &[f64], inputs: &[f64]) -> Result<NodeOutput, GraphError> {
        Ok(NodeOutput {
            outputs: vec![self.stiffness * (inputs[0] - state[0])],
            next_state: state.to_vec(),
            dissipation_rate: None,
        })
    }
    fn tangent(&self, _state: &[f64], _inputs: &[f64]) -> Option<Vec<f64>> {
        Some(vec![self.stiffness])
    }
}

fn discovery_registry() -> LawRegistry {
    let mut registry = LawRegistry::new();
    registry.register(&LawId("synthetic-law".into()), 7, |card| {
        Ok(Box::new(DiscoverySpring::from_card(card)?))
    });
    registry
}

fn required_model(law: &str, law_version: u32) -> ModelRequirement {
    ModelRequirement {
        law: LawId(law.into()),
        law_version,
        pin: None,
    }
}

#[test]
fn g0_model_discovery_reports_membership_versions_and_actual_implementation_gaps() {
    let store = MaterialStore::open(":memory:").unwrap();
    let model = discovery_model(3.0, 250.0, 450.0);
    let mut unassociated = model.clone();
    unassociated.law = LawId("catalog-only".into());
    store
        .ingest_bundle(&[
            model_material("a-bound", vec![model.clone()]),
            CatalogPack::MaterialCard(
                NormalizedMaterialCardPack::new(
                    named_state("a-bound"),
                    test_pack("b-unbound", &[("density", 1.0)]),
                )
                .unwrap(),
            ),
            CatalogPack::Model(discovery_model_pack("standalone", vec![unassociated])),
        ])
        .unwrap();
    store.seal_corpus().unwrap();
    let mut request = discovery_request(&["density", "latent-heat"], 300.0, 350.0);
    request.models = vec![
        required_model("synthetic-law", 7),
        required_model("synthetic-law", 8),
        required_model("catalog-only", 7),
        required_model("absent-law", 1),
    ];
    let report = store.discover(&request, &LawRegistry::new()).unwrap();
    assert_eq!(
        report.unknown_properties,
        vec![PropertyKey::new("latent-heat", Dims::NONE)]
    );
    assert_eq!(
        report.unknown_models,
        vec![request.models[1].clone(), request.models[3].clone()]
    );
    let bound = &report.candidates[0];
    assert_eq!(bound.models.len(), 4);
    assert_eq!(bound.status, DiscoveryStatus::Partial);
    assert!(matches!(
        &bound.models[0].support,
        Err(ModelDiscoveryGap::Implementation {
            error: GraphError::UnknownLaw { version: 7, .. },
            ..
        })
    ));
    assert!(
        matches!(&bound.models[1].support, Err(ModelDiscoveryGap::Missing {
        available_versions }) if available_versions == &[7])
    );
    assert!(
        matches!(&bound.models[2].support, Err(ModelDiscoveryGap::Missing {
        available_versions }) if available_versions.is_empty())
    );
    assert!(
        matches!(&report.candidates[1].models[0].support, Err(ModelDiscoveryGap::Missing {
        available_versions }) if available_versions.is_empty())
    );

    request.properties.truncate(1);
    request.models.truncate(1);
    let registry = discovery_registry();
    let report = store.discover(&request, &registry).unwrap();
    assert_eq!(report.candidates[0].status, DiscoveryStatus::Complete);
    assert_eq!(report.candidates[1].status, DiscoveryStatus::Partial);
    let selected = report.candidates[0].models[0].support.as_ref().unwrap();
    assert_eq!(selected, &model);
    assert_eq!(
        selected.initial_state,
        InitialStatePolicy::RequiresDeclaredState
    );
    let node = registry.instantiate("actual-consumer", selected).unwrap();
    assert_eq!(node.evaluate(&[0.5], &[2.0]).unwrap().outputs, vec![4.5]);
    request.properties.clear();
    let report = store.discover(&request, &registry).unwrap();
    assert_eq!(report.candidates[0].status, DiscoveryStatus::Complete);
    assert_eq!(report.candidates[1].status, DiscoveryStatus::Unavailable);
    // The model card says nothing about the grade either.
    let report = store
        .discover(&also_at(request, "grade", 1.0), &registry)
        .unwrap();
    assert_eq!(
        report.candidates[0].status,
        DiscoveryStatus::UnprovenConditions
    );
    assert_eq!(report.candidates[0].models[0].undeclared_axes, ["grade"]);
}

#[test]
fn g0_model_discovery_enforces_pins_interior_conflicts_and_both_declared_domains() {
    let store = MaterialStore::open(":memory:").unwrap();
    let wide = discovery_model(3.0, 200.0, 500.0);
    let interior = discovery_model(4.0, 325.0, 335.0);
    let disjoint = discovery_model(5.0, 700.0, 800.0);
    store
        .ingest_bundle(&[model_material(
            "body",
            vec![wide.clone(), interior.clone(), disjoint],
        )])
        .unwrap();
    store.seal_corpus().unwrap();
    let mut request = discovery_request(&[], 300.0, 400.0);
    request.models = vec![required_model("synthetic-law", 7)];
    let mut registry = discovery_registry();
    let report = store.discover(&request, &registry).unwrap();
    assert!(
        matches!(&report.candidates[0].models[0].support, Err(ModelDiscoveryGap::Ambiguous { models })
        if models.len() == 2 && models.contains(&wide.content_hash()) && models.contains(&interior.content_hash()))
    );
    request.domain =
        DiscoveryDomain::LocalState(QueryPoint::new().with("temperature", 310.0).unwrap());
    assert_eq!(
        store.discover(&request, &registry).unwrap().candidates[0].status,
        DiscoveryStatus::Complete
    );
    request.domain = discovery_request(&[], 300.0, 400.0).domain;
    request.models[0].pin = Some(wide.content_hash());
    assert_eq!(
        store.discover(&request, &registry).unwrap().candidates[0].status,
        DiscoveryStatus::Complete
    );
    request.models[0].pin = Some(interior.content_hash());
    assert!(
        matches!(&store.discover(&request, &registry).unwrap().candidates[0].models[0].support,
        Err(ModelDiscoveryGap::UnsupportedDomain { models })
        if models.len() == 1 && models[0].0 == interior.content_hash() && models[0].1.axes()["temperature"] == 300.0)
    );
    request.models[0].pin = Some(fs_blake3_hash(b"foreign member"));
    assert!(matches!(
        &store.discover(&request, &registry).unwrap().candidates[0].models[0].support,
        Err(ModelDiscoveryGap::PinnedModelAbsent { .. })
    ));
    request.models[0].pin = Some(wide.content_hash());
    request.models[0].law_version = 8;
    assert!(matches!(
        &store.discover(&request, &registry).unwrap().candidates[0].models[0].support,
        Err(ModelDiscoveryGap::PinnedModelMismatch { law_version: 7, .. })
    ));
    request.models[0].law_version = 7;
    registry.register(&wide.law, 7, |card| {
        let mut node = DiscoverySpring::from_card(card)?;
        node.declaration.calibration =
            ValidityDomain::unconstrained().with("temperature", 250.0, 350.0);
        Ok(Box::new(node))
    });
    assert!(
        matches!(&store.discover(&request, &registry).unwrap().candidates[0].models[0].support,
        Err(ModelDiscoveryGap::ImplementationDomain { point, .. }) if point.axes()["temperature"] == 400.0)
    );
    let registry = discovery_registry();
    request.domain = DiscoveryDomain::LocalState(
        QueryPoint::new()
            .with_quantity(
                "temperature",
                fs_qty::QuantitySpec::semantic(fs_qty::semantic::SemanticType::new(
                    fs_qty::semantic::QuantityKind::AbsoluteTemperature,
                    fs_qty::semantic::ValueForm::Static,
                )),
                310.0,
            )
            .unwrap(),
    );
    assert!(matches!(
        &store.discover(&request, &registry).unwrap().candidates[0].models[0].support,
        Err(ModelDiscoveryGap::UnsupportedDomain { .. })
    ));
}

#[test]
fn g0_model_discovery_keeps_factory_refusals_and_validates_model_only_requests() {
    let store = MaterialStore::open(":memory:").unwrap();
    store
        .ingest_bundle(&[model_material(
            "invalid-spring",
            vec![discovery_model(-3.0, 250.0, 450.0)],
        )])
        .unwrap();
    store.seal_corpus().unwrap();
    let mut request = discovery_request(&[], 300.0, 350.0);
    request.models = vec![required_model("synthetic-law", 7)];
    let registry = discovery_registry();
    let report = store.discover(&request, &registry).unwrap();
    assert_eq!(report.candidates[0].status, DiscoveryStatus::Unavailable);
    assert!(matches!(
        &report.candidates[0].models[0].support,
        Err(ModelDiscoveryGap::Implementation {
            error: GraphError::CardMismatch {
                obligation: "spring needs positive stiffness in N/m",
                ..
            },
            ..
        })
    ));
    request.models.push(request.models[0].clone());
    assert!(matches!(
        store.discover(&request, &registry),
        Err(StoreError::InvalidDiscoveryRequest {
            reason: "duplicate model requirement"
        })
    ));
    request.models.pop();
    request.models[0].law_version = 0;
    assert!(matches!(
        store.discover(&request, &registry),
        Err(StoreError::InvalidDiscoveryRequest { .. })
    ));
    request.models[0] = required_model(" ", 7);
    assert!(matches!(
        store.discover(&request, &registry),
        Err(StoreError::InvalidDiscoveryRequest { .. })
    ));
}

#[test]
fn g0_material_model_membership_survives_storage_without_name_inference() {
    let path = scratch_path("material-model-membership");
    let (models, _) = model_and_species();
    let material = NormalizedMaterialCardPack::new_with_models(
        named_state("body"),
        test_pack("body-with-model", &[("young_modulus", 2.0e9)]),
        models.clone(),
    )
    .unwrap();
    let unbound = NormalizedMaterialCardPack::new(
        named_state("body"),
        test_pack("body-without-model", &[("young_modulus", 2.0e9)]),
    )
    .unwrap();
    {
        let store = MaterialStore::open(&path).unwrap();
        store
            .ingest_bundle(&[
                CatalogPack::MaterialCard(material.clone()),
                CatalogPack::MaterialCard(unbound.clone()),
                CatalogPack::Model(models.clone()),
            ])
            .unwrap();
        store.seal_corpus().unwrap();
    }
    let store = MaterialStore::open(&path).unwrap();
    let CatalogPack::MaterialCard(loaded) = store
        .load_by_hash(PackKind::MaterialCard, material.content_hash())
        .unwrap()
    else {
        panic!("material family")
    };
    assert_eq!(loaded, material);
    assert_eq!(loaded.card().models(), models.models());
    assert_eq!(loaded.model_pack(), Some(&models));
    assert_eq!(
        store
            .load_by_hash(PackKind::Model, models.content_hash())
            .unwrap(),
        CatalogPack::Model(models)
    );
    let CatalogPack::MaterialCard(without_models) =
        store.load_catalog_pack(unbound.pack_id()).unwrap()
    else {
        panic!("material family")
    };
    assert_eq!(without_models.card().id(), loaded.card().id());
    assert!(without_models.card().models().is_empty());
    assert!(without_models.model_pack().is_none());
    assert_ne!(
        without_models.card().content_hash(),
        loaded.card().content_hash()
    );
    store.verify_index(loaded.pack_id()).unwrap();
    let point = QueryPoint::new().with("temperature", 300.0).unwrap();
    let answer = store
        .evaluate(
            loaded.pack_id(),
            "young_modulus",
            &point,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
    loaded
        .card()
        .claims()
        .verify_receipt(&answer.receipt)
        .unwrap();
    assert_eq!(answer.evidence.value.value, 2.0e9);
    // A model parameter is still not a material property claim.
    assert!(matches!(
        store.evaluate(
            loaded.pack_id(),
            "stiffness",
            &point,
            SelectionPolicy::SingleClaimOnly
        ),
        Err(StoreError::MatDb(MatDbError::UnknownProperty { .. }))
    ));
}

fn assert_family_round_trip(store: &MaterialStore, pack: &CatalogPack, point: &QueryPoint) {
    let discovered = store.packs(Some(pack.kind())).unwrap();
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].content_hash, pack.content_hash());
    let loaded = store
        .load_by_hash(pack.kind(), pack.content_hash())
        .unwrap();
    assert_eq!(&loaded, pack);
    assert_eq!(loaded.to_bytes(), pack.to_bytes());
    store.verify_index(pack.pack_id()).unwrap();
    if let Some(claims) = pack.claims_pack() {
        let name = claims
            .claims()
            .claims_ordered()
            .next()
            .unwrap()
            .1
            .key
            .name();
        let direct = claims
            .claims()
            .query(name, point, SelectionPolicy::SingleClaimOnly)
            .unwrap();
        let stored = store
            .evaluate(
                pack.pack_id(),
                name,
                point,
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap();
        assert_eq!(
            stored.evidence.value.value.to_bits(),
            direct.evidence.value.value.to_bits()
        );
        assert_eq!(stored.receipt.content_hash(), direct.receipt.content_hash());
        assert_eq!(
            store.properties_of(pack.pack_id()).unwrap()[0].pack_kind,
            pack.kind()
        );
    } else {
        assert!(store.properties_of(pack.pack_id()).unwrap().is_empty());
        assert!(matches!(
            store.evaluate(
                pack.pack_id(),
                "stiffness",
                point,
                SelectionPolicy::SingleClaimOnly
            ),
            Err(StoreError::NoPropertyClaims { .. })
        ));
    }
}

#[test]
fn g0_all_families_round_trip_and_resolve_body_and_ordered_interface() {
    let path = scratch_path("families");
    let bundle = family_bundle();
    {
        let store = MaterialStore::open(&path).unwrap();
        store.ingest_bundle(&bundle).unwrap();
        store.seal_corpus().unwrap();
    }
    let store = MaterialStore::open(&path).unwrap();
    assert_eq!(store.packs(None).unwrap().len(), 5);
    let point = QueryPoint::new().with("temperature", 300.0).unwrap();
    for pack in &bundle {
        assert_family_round_trip(&store, pack, &point);
    }
    let CatalogPack::MaterialCard(body) = store
        .load_by_hash(PackKind::MaterialCard, bundle[1].content_hash())
        .unwrap()
    else {
        panic!("material family");
    };
    let CatalogPack::Interface(contact) = store
        .load_by_hash(PackKind::Interface, bundle[2].content_hash())
        .unwrap()
    else {
        panic!("interface family");
    };
    assert_eq!(contact.card().surface_a().material, *body.card().id());
    assert_eq!(contact.card().surface_b().material, named_state("base"));
    assert_eq!(contact.card().surface_a().texture_frame, "body/grain");
    assert_eq!(contact.card().history(), "virgin");
    let reversed = NormalizedInterfacePack::new(
        contact.card().surface_b().clone(),
        contact.card().surface_a().clone(),
        contact.card().context().clone(),
        contact.claims_pack().clone(),
    )
    .unwrap();
    assert_ne!(
        reversed.content_hash(),
        contact.content_hash(),
        "surface order remains identity-bearing"
    );
    assert!(matches!(
        store.load_by_hash(PackKind::Interface, reversed.content_hash()),
        Err(StoreError::UnknownContent { .. })
    ));
    assert!(matches!(
        store.load_by_hash(PackKind::Model, bundle[1].content_hash()),
        Err(StoreError::WrongPackKind { .. })
    ));
    assert!(matches!(
        store.load_pack("body-card"),
        Err(StoreError::WrongPackKind { .. })
    ));
}

#[test]
fn g4_bundle_failure_rolls_back_earlier_families_and_preserves_the_seal() {
    let store = MaterialStore::open(":memory:").unwrap();
    let baseline = test_pack("already-present", &[("density", 42.0)]);
    store.ingest_pack(&baseline).unwrap();
    let seal = store.seal_corpus().unwrap();
    let dump = store.canonical_dump().unwrap();
    let mut bundle = family_bundle();
    // The final existing-id conflict occurs after all five distinct families
    // have been written inside the transaction. It must roll all of them back.
    bundle.push(CatalogPack::Properties(baseline));
    assert!(matches!(
        store.ingest_bundle(&bundle),
        Err(StoreError::DuplicatePack { .. })
    ));
    assert_eq!(store.canonical_dump().unwrap(), dump);
    store.require_sealed().unwrap();
    assert_eq!(store.seal_corpus().unwrap(), seal);
    assert_eq!(store.packs(None).unwrap().len(), 1);
    assert!(matches!(
        store.load_catalog_pack("body-card"),
        Err(StoreError::UnknownPack { .. })
    ));
    store.ingest_bundle(&bundle[..5]).unwrap();
    assert!(matches!(
        store.packs(None),
        Err(StoreError::CorpusChanged { .. })
    ));
    store.seal_corpus().unwrap();
    assert_eq!(store.packs(None).unwrap().len(), 6);
}

#[test]
fn g5_family_bundle_rebuild_is_independent_of_ingest_order() {
    let a = MaterialStore::open(":memory:").unwrap();
    let b = MaterialStore::open(":memory:").unwrap();
    let mut bundle = family_bundle();
    a.ingest_bundle(&bundle).unwrap();
    bundle.reverse();
    b.ingest_bundle(&bundle).unwrap();
    assert_eq!(a.seal_corpus().unwrap(), b.seal_corpus().unwrap());
    assert_eq!(a.canonical_dump().unwrap(), b.canonical_dump().unwrap());
    a.ingest_bundle(&[]).unwrap();
    a.require_sealed().unwrap();
}

#[test]
fn g0_family_hash_and_wire_version_refuse_before_ingestion() {
    for pack in family_bundle() {
        assert!(
            CatalogPack::from_bytes_verified(
                pack.kind(),
                fs_blake3_hash(b"wrong hash"),
                &pack.to_bytes()
            )
            .is_err()
        );
        let wrong_kind = if pack.kind() == PackKind::Properties {
            PackKind::Model
        } else {
            PackKind::Properties
        };
        assert!(
            CatalogPack::from_bytes_verified(wrong_kind, pack.content_hash(), &pack.to_bytes())
                .is_err()
        );
        let mut bytes = pack.to_bytes();
        bytes[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        // Recompute the exact family hash so rejection must come from the
        // version-aware decoder, rather than merely a mismatched old digest.
        let domain = match pack.kind() {
            PackKind::Properties => "org.frankensim.fs-matdb.normalized-pack.v1",
            PackKind::MaterialCard => "org.frankensim.fs-matdb.normalized-material-card-pack.v1",
            PackKind::Interface => "org.frankensim.fs-matdb.normalized-interface-pack.v1",
            PackKind::Model => "org.frankensim.fs-matdb.normalized-model-pack.v1",
            PackKind::Species => "org.frankensim.fs-matdb.normalized-species-pack.v1",
        };
        let hash = fs_blake3::hash_domain(domain, &bytes);
        assert!(
            matches!(
                CatalogPack::from_bytes_verified(pack.kind(), hash, &bytes),
                Err(fs_matdb::PackError::Malformed { .. })
            ),
            "{:?}",
            pack.kind()
        );
    }
}

#[test]
fn g0_v1_migration_preserves_canonical_bytes_and_requires_explicit_reseal() {
    let path = scratch_path("migration");
    let pack = test_pack("legacy", &[("density", 1000.0)]);
    let mut raw = AsyncConnection::open_sync(&path).unwrap();
    raw.execute_sync("CREATE TABLE packs(pack_id TEXT PRIMARY KEY, content_hash BLOB NOT NULL, bytes BLOB NOT NULL, compiler TEXT NOT NULL, redistribution TEXT NOT NULL)").unwrap();
    raw.execute_sync("CREATE TABLE claims(pack_id TEXT NOT NULL, claim_hash BLOB NOT NULL, property TEXT NOT NULL, kind TEXT NOT NULL, scalar_value REAL, observation_backed INTEGER NOT NULL, license TEXT NOT NULL, source TEXT NOT NULL)").unwrap();
    raw.execute_sync("CREATE TABLE validity(pack_id TEXT NOT NULL, claim_hash BLOB NOT NULL, axis TEXT NOT NULL, lo REAL NOT NULL, hi REAL NOT NULL)").unwrap();
    raw.execute_sync("CREATE TABLE corpus_seal(singleton INTEGER PRIMARY KEY, digest BLOB NOT NULL, pack_count INTEGER NOT NULL)").unwrap();
    raw.execute_with_params_sync(
        "INSERT INTO packs VALUES (?1, ?2, ?3, ?4, ?5)",
        &[
            SqliteValue::Text(pack.pack_id().into()),
            SqliteValue::Blob(pack.content_hash().as_bytes().to_vec().into()),
            SqliteValue::Blob(pack.to_bytes().into()),
            SqliteValue::Text(pack.compiler().into()),
            SqliteValue::Text(pack.redistribution_terms().into()),
        ],
    )
    .unwrap();
    let (claim_id, claim) = pack.claims().claims_ordered().next().unwrap();
    raw.execute_with_params_sync(
        "INSERT INTO claims VALUES ('legacy', ?1, 'density', 'scalar', 1000.0, 1, ?2, ?3)",
        &[
            SqliteValue::Blob(claim_id.0.as_bytes().to_vec().into()),
            SqliteValue::Text(claim.provenance.license.clone().into()),
            SqliteValue::Text(claim.provenance.source.clone().into()),
        ],
    )
    .unwrap();
    raw.execute_with_params_sync(
        "INSERT INTO validity VALUES ('legacy', ?1, 'temperature', 200.0, 400.0)",
        &[SqliteValue::Blob(claim_id.0.as_bytes().to_vec().into())],
    )
    .unwrap();
    let mut old = fs_blake3::DomainHasher::new("org.frankensim.fs-matdb-store.corpus.v1");
    old.update(&(pack.pack_id().len() as u64).to_le_bytes());
    old.update(pack.pack_id().as_bytes());
    old.update(&32_u64.to_le_bytes());
    old.update(pack.content_hash().as_bytes());
    raw.execute_with_params_sync(
        "INSERT INTO corpus_seal VALUES (1, ?1, 1)",
        &[SqliteValue::Blob(old.finalize().as_bytes().to_vec().into())],
    )
    .unwrap();
    raw.execute_sync("PRAGMA user_version = 1").unwrap();
    raw.close_sync().unwrap();
    let store = MaterialStore::open(&path).unwrap();
    assert!(matches!(
        store.load_pack("legacy"),
        Err(StoreError::CorpusChanged { .. })
    ));
    store.seal_corpus().unwrap();
    assert_eq!(store.load_pack("legacy").unwrap(), pack);
    store.verify_index("legacy").unwrap();
    assert_eq!(store.properties_of("legacy").unwrap().len(), 1);
    assert_eq!(
        store
            .valid_at("density", "temperature", 300.0)
            .unwrap()
            .len(),
        1
    );
    assert!(
        store
            .valid_at("density", "temperature", 500.0)
            .unwrap()
            .is_empty()
    );
    assert_eq!(store.packs(None).unwrap()[0].kind, PackKind::Properties);
    drop(store);
    let mut raw = AsyncConnection::open_sync(&path).unwrap();
    assert!(
        matches!(raw.query_sync("PRAGMA user_version").unwrap()[0].get(0), Some(SqliteValue::Integer(v)) if *v == STORE_SCHEMA_VERSION)
    );
    raw.execute_sync("PRAGMA user_version = 99").unwrap();
    raw.close_sync().unwrap();
    assert!(matches!(
        MaterialStore::open(&path),
        Err(StoreError::UnsupportedSchema { version: 99 })
    ));
}
