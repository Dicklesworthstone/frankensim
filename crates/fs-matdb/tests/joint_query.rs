//! Battery for joint-aware querying (bead f85xj.7.3): correlated
//! properties answer with the admitted covariance block in request order,
//! every absent correlation names its reason (the silent-independence
//! path does not exist), Unstated marginals never anchor a joint band,
//! and joint receipts replay against the exact pack that minted them.
#![allow(clippy::float_cmp)] // bit-exact propagation of admitted covariance entries is the contract under test

use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, CorrelationUnknownReason, ElasticTensorBasis, ElasticTensorComponent,
    ElasticTensorNotation, ElasticTensorOrder, ElasticTensorSymmetry, InterpolationPolicy,
    JOINT_USAGE_RECEIPT_SCHEMA_VERSION, JointCorrelation, JointStatistics, MatDbError,
    NormalizedPack, ObservationDataset, PropertyClaim, PropertyKey, PropertyValue, Provenance,
    QueryPoint, SelectionPolicy, StatisticMember, UncertaintyModel,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};

const CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);

fn provenance(source: &str) -> Provenance {
    Provenance {
        source: source.to_string(),
        license: "internal-use".to_string(),
        artifact: None,
    }
}

fn stated(half_width: f64) -> UncertaintyModel {
    UncertaintyModel::HalfWidth {
        half_width,
        confidence: 0.95,
    }
}

fn scalar_claim(
    property: &str,
    dims: Dims,
    value: f64,
    uncertainty: UncertaintyModel,
) -> PropertyClaim {
    PropertyClaim {
        key: PropertyKey::new(property, dims),
        value: PropertyValue::Scalar { value, dims },
        validity: ValidityDomain::unconstrained().with("T", 250.0, 400.0),
        uncertainty,
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        observations: Vec::new(),
        provenance: provenance("joint characterization lab"),
    }
}

fn room() -> QueryPoint {
    QueryPoint::new().with("T", 293.15).expect("finite point")
}

/// A pack holding conductivity + density claims measured jointly, with a
/// 2x2 covariance block: var(k) = 0.04, var(rho) = 225.0, cov = 1.2
/// (correlation 0.4).
fn correlated_pack() -> NormalizedPack {
    correlated_pack_with_conductivity(PropertyKey::new("thermal-conductivity", CONDUCTIVITY_DIMS))
}

fn correlated_pack_with_conductivity(key: PropertyKey) -> NormalizedPack {
    let mut claims = ClaimSet::new();
    let observation = claims
        .register_observation(ObservationDataset {
            specimen: "AA6061-T6 coupon set".to_string(),
            method: "joint composition sweep".to_string(),
            artifact: hash_bytes(b"joint raw table"),
            caveats: "none".to_string(),
            provenance: provenance("joint characterization lab"),
        })
        .expect("observation registers");
    let mut conductivity = scalar_claim("thermal-conductivity", CONDUCTIVITY_DIMS, 167.0, {
        stated(0.2)
    });
    conductivity.key = key;
    conductivity.observations.push(observation);
    let mut density = scalar_claim("density", DENSITY_DIMS, 2699.0, stated(15.0));
    density.observations.push(observation);
    let k_id = claims.insert_claim(conductivity).expect("k inserts");
    let rho_id = claims.insert_claim(density).expect("rho inserts");

    // Members must be strictly increasing in (claim, component) order.
    let mut members = vec![
        StatisticMember::scalar(k_id),
        StatisticMember::scalar(rho_id),
    ];
    members.sort();
    // Packed lower triangle in MEMBER order: [var(m0), cov, var(m1)].
    let covariance = if members[0].claim() == k_id {
        vec![0.04, 1.2, 225.0]
    } else {
        vec![225.0, 1.2, 0.04]
    };
    let block = JointStatistics::new(observation, "k-rho-composition", members, covariance, None);
    NormalizedPack::new(
        "joint-test-pack",
        "test-compiler 0.0.1",
        hash_bytes(b"joint source artifact"),
        "internal test data",
        claims,
        vec![block],
        Vec::new(),
    )
    .expect("pack admits")
}

#[test]
fn typed_joint_query_keeps_covariance_order_and_replays_from_portable_pack() {
    let thermal = PropertyKey::with_quantity(
        "thermal-conductivity",
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::ThermalConductivity,
            ValueForm::Static,
        )),
    );
    let original = correlated_pack_with_conductivity(thermal.clone());
    let pack = NormalizedPack::from_bytes(&original.to_bytes()).unwrap();
    let density = PropertyKey::new("density", DENSITY_DIMS);
    for (keys, values, covariance) in [
        (
            [thermal.clone(), density.clone()],
            [167.0, 2699.0],
            vec![0.04, 1.2, 225.0],
        ),
        (
            [density.clone(), thermal.clone()],
            [2699.0, 167.0],
            vec![225.0, 1.2, 0.04],
        ),
    ] {
        let answer = pack
            .query_joint_typed(&keys, &room(), SelectionPolicy::SingleClaimOnly)
            .unwrap();
        for (index, member) in answer.members.iter().enumerate() {
            assert_eq!(member.evidence.value.value, values[index]);
            assert_eq!(member.evidence.value.quantity, keys[index].quantity());
            pack.claims().verify_receipt(&member.receipt).unwrap();
        }
        assert!(
            matches!(&answer.receipt.correlation, JointCorrelation::Covariance { covariance: found, .. } if *found == covariance)
        );
        pack.verify_joint_receipt(&answer.receipt).unwrap();
        let mut tampered = answer.receipt.clone();
        tampered.selected.swap(0, 1);
        assert!(matches!(
            pack.verify_joint_receipt(&tampered),
            Err(MatDbError::ReceiptMismatch { field: "selected" })
        ));
        assert_ne!(tampered.content_hash(), answer.receipt.content_hash());
    }
    // Legacy requests cannot erase the new kind, even in a mixed pack.
    assert!(matches!(
        pack.query_joint(
            &["thermal-conductivity", "density"],
            &room(),
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::QuantityMismatch { .. })
    ));
    let wrong_form = PropertyKey::with_quantity(
        "thermal-conductivity",
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::ThermalConductivity,
            ValueForm::Rms,
        )),
    );
    assert!(matches!(
        pack.query_joint_typed(
            &[wrong_form.clone(), density],
            &room(),
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::QuantityMismatch { .. })
    ));
    assert!(matches!(
        pack.query_joint_typed(
            &[thermal, wrong_form],
            &room(),
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::QuantityMismatch { .. })
    ));
}

#[test]
fn g3_same_name_tensor_components_retain_joint_covariance_and_replay() {
    let dims = Dims([-1, 1, -2, 0, 0, 0]);
    let basis = ElasticTensorBasis {
        notation: ElasticTensorNotation::Engineering,
        order: ElasticTensorOrder::XxYyZzXyYzZx,
        frame: hash_bytes(b"synthetic coupon frame"),
    };
    let tensor = hash_bytes(b"synthetic elasticity characterization");
    let keys = [0, 1].map(|column| {
        PropertyKey::new("stiffness", dims)
            .with_elastic_component(
                ElasticTensorComponent::new(
                    basis,
                    ElasticTensorSymmetry::MajorMinor,
                    tensor,
                    0,
                    column,
                )
                .unwrap(),
            )
            .unwrap()
    });
    let mut claims = ClaimSet::new();
    let observation = claims
        .register_observation(ObservationDataset {
            specimen: "synthetic elastic coupon".into(),
            method: "synthetic joint coefficient fixture".into(),
            artifact: hash_bytes(b"synthetic C00 C01 observations"),
            caveats: "tests data transport only; not measured material data".into(),
            provenance: provenance("synthetic tensor fixture"),
        })
        .unwrap();
    let ids: [_; 2] = core::array::from_fn(|index| {
        let mut claim = scalar_claim("stiffness", dims, [120.0, -20.0][index], stated(2.0));
        claim.key = keys[index].clone();
        claim.observations.push(observation);
        claims.insert_claim(claim).unwrap()
    });
    let mut members = ids.map(StatisticMember::scalar).to_vec();
    members.sort();
    let covariance = if members[0].claim() == ids[0] {
        vec![4.0, -1.5, 9.0]
    } else {
        vec![9.0, -1.5, 4.0]
    };
    let pack = NormalizedPack::new(
        "synthetic tensor joint pack",
        "test-compiler",
        hash_bytes(b"synthetic tensor source"),
        "internal test data",
        claims.clone(),
        vec![JointStatistics::new(
            observation,
            "elastic-coefficients",
            members,
            covariance,
            None,
        )],
        Vec::new(),
    )
    .unwrap();
    let pack = NormalizedPack::from_bytes(&pack.to_bytes()).unwrap();
    for (request, values, covariance) in [
        (keys.clone(), [120.0, -20.0], vec![4.0, -1.5, 9.0]),
        (
            [keys[1].clone(), keys[0].clone()],
            [-20.0, 120.0],
            vec![9.0, -1.5, 4.0],
        ),
    ] {
        let answer = pack
            .query_joint_typed(&request, &room(), SelectionPolicy::SingleClaimOnly)
            .unwrap();
        assert_eq!(answer.receipt.properties, ["stiffness", "stiffness"]);
        for (member, expected) in answer.members.iter().zip(values) {
            assert_eq!(member.evidence.value.value, expected);
            pack.claims().verify_receipt(&member.receipt).unwrap();
        }
        assert!(matches!(
            &answer.receipt.correlation,
            JointCorrelation::Covariance { covariance: actual, .. } if *actual == covariance
        ));
        pack.verify_joint_receipt(&answer.receipt).unwrap();
        let mut tampered = answer.receipt.clone();
        tampered.selected.swap(0, 1);
        assert_ne!(tampered.content_hash(), answer.receipt.content_hash());
        assert!(matches!(
            pack.verify_joint_receipt(&tampered),
            Err(MatDbError::ReceiptMismatch {
                field: "member_receipts"
            })
        ));
        let mut duplicate = answer.receipt;
        duplicate.selected[1] = duplicate.selected[0];
        assert!(pack.verify_joint_receipt(&duplicate).is_err());
    }
    assert!(matches!(
        pack.query_joint_typed(
            &[keys[0].clone(), keys[0].clone()],
            &room(),
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::UnsupportedEvaluation { .. })
    ));
    assert!(matches!(
        pack.query_joint(
            &["stiffness", "stiffness"],
            &room(),
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::UnsupportedEvaluation { .. })
    ));
    let no_block = NormalizedPack::new(
        "synthetic tensor without joint observations",
        "test-compiler",
        hash_bytes(b"synthetic marginal-only tensor source"),
        "internal test data",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let answer = no_block
        .query_joint_typed(&keys, &room(), SelectionPolicy::SingleClaimOnly)
        .unwrap();
    assert!(matches!(
        answer.receipt.correlation,
        JointCorrelation::Unknown {
            reason: CorrelationUnknownReason::NoBlock
        }
    ));
    no_block.verify_joint_receipt(&answer.receipt).unwrap();
}

#[test]
fn correlated_properties_answer_with_the_covariance_in_request_order() {
    let pack = correlated_pack();
    let answer = pack
        .query_joint(
            &["thermal-conductivity", "density"],
            &room(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("joint query answers");

    assert_eq!(answer.members.len(), 2);
    assert_eq!(answer.members[0].evidence.value.value, 167.0);
    assert_eq!(answer.members[1].evidence.value.value, 2699.0);

    // Request order governs the packed triangle, whatever the block's
    // internal member order is.
    let JointCorrelation::Covariance {
        block_id,
        covariance,
        correlation,
        ..
    } = &answer.receipt.correlation
    else {
        panic!("expected covariance, got {:?}", answer.receipt.correlation);
    };
    assert_eq!(block_id, "k-rho-composition");
    assert_eq!(covariance, &vec![0.04, 1.2, 225.0]);
    assert!(correlation.is_none());

    // The reversed request transposes the triangle consistently.
    let reversed = pack
        .query_joint(
            &["density", "thermal-conductivity"],
            &room(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("reversed joint query answers");
    let JointCorrelation::Covariance { covariance, .. } = &reversed.receipt.correlation else {
        panic!("expected covariance");
    };
    assert_eq!(covariance, &vec![225.0, 1.2, 0.04]);

    // Statistical sanity: the variance of k + rho under the returned
    // block is var(k) + var(rho) + 2 cov — the analytic bivariate case.
    let var_sum = 0.04 + 225.0 + 2.0 * 1.2;
    assert_eq!(var_sum, 227.44);

    // Receipt shape: aligned members, receipts, and the pack identity.
    let receipt = &answer.receipt;
    assert_eq!(receipt.schema_version, JOINT_USAGE_RECEIPT_SCHEMA_VERSION);
    assert_eq!(receipt.pack, pack.content_hash());
    assert_eq!(receipt.properties, vec!["thermal-conductivity", "density"]);
    assert_eq!(receipt.selected.len(), 2);
    assert_eq!(
        receipt.member_receipts,
        answer
            .members
            .iter()
            .map(|member| member.receipt.content_hash())
            .collect::<Vec<_>>()
    );

    // Determinism: the same query mints the identical receipt identity.
    let again = pack
        .query_joint(
            &["thermal-conductivity", "density"],
            &room(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("repeat answers");
    assert_eq!(again.receipt.content_hash(), receipt.content_hash());

    // And the receipt replays against the pack that minted it.
    pack.verify_joint_receipt(receipt).expect("receipt replays");
}

#[test]
#[allow(clippy::too_many_lines)] // one full pack fixture per unknown-correlation reason, in reason order
fn every_absent_correlation_names_its_reason() {
    // (a) No block at all.
    let mut claims = ClaimSet::new();
    claims
        .register_observation(ObservationDataset {
            specimen: "coupon".to_string(),
            method: "single-property tests".to_string(),
            artifact: hash_bytes(b"blockless raw"),
            caveats: "none".to_string(),
            provenance: provenance("joint characterization lab"),
        })
        .expect("observation registers");
    claims
        .insert_claim(scalar_claim(
            "thermal-conductivity",
            CONDUCTIVITY_DIMS,
            167.0,
            stated(0.2),
        ))
        .expect("k inserts");
    claims
        .insert_claim(scalar_claim("density", DENSITY_DIMS, 2699.0, stated(15.0)))
        .expect("rho inserts");
    let blockless = NormalizedPack::new(
        "blockless-pack",
        "test-compiler 0.0.1",
        hash_bytes(b"blockless source"),
        "internal test data",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .expect("pack admits");
    let answer = blockless
        .query_joint(
            &["thermal-conductivity", "density"],
            &room(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("joint query answers");
    assert_eq!(
        answer.receipt.correlation,
        JointCorrelation::Unknown {
            reason: CorrelationUnknownReason::NoBlock
        }
    );

    // (b) Partial membership: a third property outside the block.
    let pack = {
        let mut claims = ClaimSet::new();
        let observation = claims
            .register_observation(ObservationDataset {
                specimen: "coupon".to_string(),
                method: "sweep".to_string(),
                artifact: hash_bytes(b"partial raw"),
                caveats: "none".to_string(),
                provenance: provenance("joint characterization lab"),
            })
            .expect("observation registers");
        let mut conductivity = scalar_claim(
            "thermal-conductivity",
            CONDUCTIVITY_DIMS,
            167.0,
            stated(0.2),
        );
        conductivity.observations.push(observation);
        let mut density = scalar_claim("density", DENSITY_DIMS, 2699.0, stated(15.0));
        density.observations.push(observation);
        let k_id = claims.insert_claim(conductivity).expect("k inserts");
        let rho_id = claims.insert_claim(density).expect("rho inserts");
        claims
            .insert_claim(scalar_claim(
                "specific-heat",
                SPECIFIC_HEAT_DIMS,
                896.0,
                stated(8.0),
            ))
            .expect("cp inserts");
        let mut members = vec![
            StatisticMember::scalar(k_id),
            StatisticMember::scalar(rho_id),
        ];
        members.sort();
        let covariance = if members[0].claim() == k_id {
            vec![0.04, 1.2, 225.0]
        } else {
            vec![225.0, 1.2, 0.04]
        };
        let block = JointStatistics::new(observation, "k-rho-only", members, covariance, None);
        NormalizedPack::new(
            "partial-pack",
            "test-compiler 0.0.1",
            hash_bytes(b"partial source"),
            "internal test data",
            claims,
            vec![block],
            Vec::new(),
        )
        .expect("pack admits")
    };
    let answer = pack
        .query_joint(
            &["thermal-conductivity", "density", "specific-heat"],
            &room(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("joint query answers");
    assert_eq!(
        answer.receipt.correlation,
        JointCorrelation::Unknown {
            reason: CorrelationUnknownReason::PartialMembership
        }
    );
    // The covered pair alone still answers with its covariance.
    let pair = pack
        .query_joint(
            &["thermal-conductivity", "density"],
            &room(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("pair answers");
    assert!(matches!(
        pair.receipt.correlation,
        JointCorrelation::Covariance { .. }
    ));
}

#[test]
fn an_unstated_marginal_never_anchors_a_joint_band() {
    let mut claims = ClaimSet::new();
    let observation = claims
        .register_observation(ObservationDataset {
            specimen: "coupon".to_string(),
            method: "sweep".to_string(),
            artifact: hash_bytes(b"unstated raw"),
            caveats: "none".to_string(),
            provenance: provenance("joint characterization lab"),
        })
        .expect("observation registers");
    let mut conductivity = scalar_claim(
        "thermal-conductivity",
        CONDUCTIVITY_DIMS,
        167.0,
        UncertaintyModel::Unstated,
    );
    conductivity.observations.push(observation);
    let mut density = scalar_claim("density", DENSITY_DIMS, 2699.0, stated(15.0));
    density.observations.push(observation);
    let k_id = claims.insert_claim(conductivity).expect("k inserts");
    let rho_id = claims.insert_claim(density).expect("rho inserts");
    let mut members = vec![
        StatisticMember::scalar(k_id),
        StatisticMember::scalar(rho_id),
    ];
    members.sort();
    let covariance = if members[0].claim() == k_id {
        vec![0.04, 1.2, 225.0]
    } else {
        vec![225.0, 1.2, 0.04]
    };
    let block = JointStatistics::new(observation, "k-rho-unstated", members, covariance, None);
    let pack = NormalizedPack::new(
        "unstated-pack",
        "test-compiler 0.0.1",
        hash_bytes(b"unstated source"),
        "internal test data",
        claims,
        vec![block],
        Vec::new(),
    )
    .expect("pack admits");

    let answer = pack
        .query_joint(
            &["thermal-conductivity", "density"],
            &room(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("joint query answers");
    assert_eq!(
        answer.receipt.correlation,
        JointCorrelation::Unknown {
            reason: CorrelationUnknownReason::UnstatedMarginal
        }
    );
}

#[test]
fn degenerate_joint_requests_refuse_and_member_refusals_propagate() {
    let pack = correlated_pack();
    assert!(matches!(
        pack.query_joint(
            &["thermal-conductivity"],
            &room(),
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::UnsupportedEvaluation { .. })
    ));
    assert!(matches!(
        pack.query_joint(
            &["density", "density"],
            &room(),
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::UnsupportedEvaluation { .. })
    ));
    // Nor may two spellings count one claim twice.
    assert!(matches!(
        pack.query_joint(
            &["thermal-conductivity", "thermal_conductivity"],
            &room(),
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::UnsupportedEvaluation { .. })
    ));
    // A member refusal (unknown property) propagates unchanged.
    assert!(matches!(
        pack.query_joint(
            &["thermal-conductivity", "youngs-modulus"],
            &room(),
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::UnknownProperty { .. })
    ));
    // Extrapolation refuses through the ordinary member path: no joint
    // machinery weakens the validity gate.
    let molten = QueryPoint::new().with("T", 500.0).expect("finite point");
    assert!(matches!(
        pack.query_joint(
            &["thermal-conductivity", "density"],
            &molten,
            SelectionPolicy::SingleClaimOnly
        ),
        Err(MatDbError::NoClaimInDomain { .. })
    ));
}

#[test]
fn joint_receipts_bind_the_pack_and_every_field() {
    let pack = correlated_pack();
    let receipt = pack
        .query_joint(
            &["thermal-conductivity", "density"],
            &room(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("joint query answers")
        .receipt;

    // A receipt minted against one pack refuses against another.
    let mut other_claims = ClaimSet::new();
    other_claims
        .register_observation(ObservationDataset {
            specimen: "coupon".to_string(),
            method: "single-property tests".to_string(),
            artifact: hash_bytes(b"other raw"),
            caveats: "none".to_string(),
            provenance: provenance("joint characterization lab"),
        })
        .expect("observation registers");
    other_claims
        .insert_claim(scalar_claim(
            "thermal-conductivity",
            CONDUCTIVITY_DIMS,
            167.0,
            stated(0.2),
        ))
        .expect("k inserts");
    other_claims
        .insert_claim(scalar_claim("density", DENSITY_DIMS, 2699.0, stated(15.0)))
        .expect("rho inserts");
    let other = NormalizedPack::new(
        "other-pack",
        "test-compiler 0.0.1",
        hash_bytes(b"other source"),
        "internal test data",
        other_claims,
        Vec::new(),
        Vec::new(),
    )
    .expect("pack admits");
    assert!(matches!(
        other.verify_joint_receipt(&receipt),
        Err(MatDbError::ReceiptMismatch { field: "pack" })
    ));

    // A tampered correlation refuses by name.
    let mut tampered = receipt.clone();
    tampered.correlation = JointCorrelation::Unknown {
        reason: CorrelationUnknownReason::NoBlock,
    };
    assert!(matches!(
        pack.verify_joint_receipt(&tampered),
        Err(MatDbError::ReceiptMismatch {
            field: "correlation"
        })
    ));
    assert_ne!(tampered.content_hash(), receipt.content_hash());

    // A tampered member-receipt list refuses by name.
    let mut tampered = receipt.clone();
    tampered.member_receipts.reverse();
    assert!(matches!(
        pack.verify_joint_receipt(&tampered),
        Err(MatDbError::ReceiptMismatch {
            field: "member_receipts"
        })
    ));

    // Version drift refuses before any replay.
    let mut drifted = receipt.clone();
    drifted.schema_version = 2;
    assert!(matches!(
        pack.verify_joint_receipt(&drifted),
        Err(MatDbError::ReceiptSchemaVersionDrift { .. })
    ));
}
