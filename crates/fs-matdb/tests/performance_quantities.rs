//! Physical equipment maps retain output quantities through evaluation and transport.

use fs_blake3::hash_domain;
use fs_evidence::ValidityDomain;
use fs_matdb::performance::{
    CurveAxis, CurveCard, CurveFlag, CurveForm, CurveNormalization, PERFORMANCE_CURVE_LAW,
};
use fs_matdb::{
    ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, MODEL_PACK_TARGET_BASIS,
    MatDbError, ModelNormalizationReceipt, ModelNormalizationTarget, NormalizedModelPack,
    Provenance, ValidityBoundSide,
};
use fs_qty::Dims;

const K: Dims = Dims([0, 0, 0, 1, 0, 0]);
const W: Dims = Dims([2, 1, -3, 0, 0, 0]);
const KG_PER_S: Dims = Dims([0, 1, -1, 0, 0, 0]);
const M3_PER_S: Dims = Dims([3, 0, -1, 0, 0, 0]);

fn provenance() -> Provenance {
    Provenance {
        source: "Synthetic capacity and flow maps with closed-form physical oracles".into(),
        license: "MIT".into(),
        artifact: Some(hash_domain("quantity-grid-test", b"authored SI samples")),
    }
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * expected.abs().max(1.0),
        "{actual} vs {expected}"
    );
}

// Independent multi-affine capacity in W; temperature is Celsius, flow kg/s.
fn capacity(t: f64, mass_flow: f64, speed: f64) -> f64 {
    1500.0
        + 20.0 * t
        + 3000.0 * mass_flow
        + 400.0 * speed
        + 5.0 * t * mass_flow
        + 70.0 * mass_flow * speed
        + 3.0 * t * mass_flow * speed
}

fn capacity_map(normalization: CurveNormalization) -> CurveCard {
    let nodes = vec![
        vec![0.0, 20.0, 40.0],
        vec![500.0, 1000.0, 2000.0],
        vec![0.5, 1.0],
    ];
    let mut samples = Vec::new();
    // The final declared axis varies fastest; axis names are deliberately unsorted.
    for &t in &nodes[0] {
        for &grams_per_second in &nodes[1] {
            for &speed in &nodes[2] {
                samples.push(capacity(t, grams_per_second * 0.001, speed));
            }
        }
    }
    CurveCard::quantity_grid(
        nodes,
        samples,
        W,
        vec![
            CurveAxis {
                name: "outdoor".into(),
                dims: K,
                origin: 273.15,
                scale: 1.0,
            },
            CurveAxis {
                name: "mass_flow".into(),
                dims: KG_PER_S,
                origin: 0.0,
                scale: 0.001,
            },
            CurveAxis {
                name: "speed".into(),
                dims: Dims::NONE,
                origin: 0.0,
                scale: 1.0,
            },
        ],
        ValidityDomain::unconstrained()
            .with("outdoor", 273.15, 313.15)
            .with("mass_flow", 0.5, 2.0)
            .with("speed", 0.5, 1.0),
        vec![293.15, 1.0, 1.0],
        normalization,
        provenance(),
    )
    .unwrap()
}

#[test]
fn capacity_map_preserves_watts_exact_knots_and_si_gradients() {
    let card = capacity_map(CurveNormalization::AsAuthored);
    assert_eq!(card.output_dims(), W);
    assert_eq!(card.model().law_version, 2);
    for (name, parameter) in &card.model().parameters {
        if name.starts_with("coefficient.") {
            assert_eq!(parameter.dims, W);
        }
    }
    for t in [0.0, 20.0, 40.0] {
        for m in [0.5, 1.0, 2.0] {
            for s in [0.5, 1.0] {
                let actual = card.eval_in_domain(&[273.15 + t, m, s]).unwrap();
                assert_eq!(actual.value.to_bits(), capacity(t, m, s).to_bits());
            }
        }
    }
    for t in [8.0, 27.0, 36.0] {
        for m in [0.8, 1.2, 1.7] {
            let s = 0.75;
            let actual = card.eval_in_domain(&[273.15 + t, m, s]).unwrap();
            near(actual.value, capacity(t, m, s));
            // W/K, W/(kg/s), and W per unit speed fraction, respectively.
            near(actual.gradient[0], 20.0 + 5.0 * m + 3.0 * m * s);
            near(
                actual.gradient[1],
                3000.0 + 5.0 * t + 70.0 * s + 3.0 * t * s,
            );
            near(actual.gradient[2], 400.0 + 70.0 * m + 3.0 * t * m);
            assert_eq!(actual.flag, CurveFlag::InBox);
        }
    }
}

#[test]
fn volume_flow_map_retains_si_outputs_and_refuses_scored_extrapolation() {
    let card = CurveCard::quantity_grid(
        vec![vec![0.0, 50.0, 100.0]],
        vec![0.0, 0.02, 0.04],
        M3_PER_S,
        vec![CurveAxis {
            name: "speed".into(),
            dims: Dims::NONE,
            origin: 0.0,
            scale: 0.01,
        }],
        ValidityDomain::unconstrained().with("speed", 0.0, 1.0),
        vec![1.0],
        CurveNormalization::AsAuthored,
        provenance(),
    )
    .unwrap();
    assert_eq!(card.output_dims(), M3_PER_S);
    let value = card.eval_in_domain(&[0.75]).unwrap();
    near(value.value, 0.03);
    near(value.gradient[0], 0.04);
    let outside = card.eval(&[1.25]).unwrap();
    near(outside.value, 0.05);
    assert_eq!(
        outside.flag,
        CurveFlag::Extrapolated {
            axis: "speed".into(),
            distance: 0.25
        }
    );
    assert!(card.eval_in_domain(&[1.25]).is_err());
}

#[test]
fn rating_normalization_is_dimensionless_without_rewriting_physical_samples() {
    let authored = capacity_map(CurveNormalization::AsAuthored);
    let normalized = capacity_map(CurveNormalization::AtRating);
    assert_eq!(normalized.output_dims(), Dims::NONE);
    assert_eq!(normalized.model().law_version, 2);
    assert_eq!(
        normalized
            .eval_in_domain(normalized.rating_point())
            .unwrap()
            .value,
        1.0
    );
    let rating = capacity(20.0, 1.0, 1.0);
    let point = [281.15, 0.8, 0.75];
    let raw = authored.eval_in_domain(&point).unwrap();
    let ratio = normalized.eval_in_domain(&point).unwrap();
    near(ratio.value, raw.value / rating);
    for (derivative, raw_derivative) in ratio.gradient.iter().zip(&raw.gradient) {
        near(*derivative, *raw_derivative / rating);
    }
    for (name, sample) in &authored.model().parameters {
        if name.starts_with("coefficient.") {
            assert_eq!(&normalized.model().parameters[name], sample);
        }
    }
    assert_eq!(
        CurveCard::from_model(normalized.model()).unwrap(),
        normalized
    );
}

#[test]
fn quantity_map_survives_real_normalized_model_pack_round_trip() {
    for normalization in [CurveNormalization::AsAuthored, CurveNormalization::AtRating] {
        let card = capacity_map(normalization);
        let model = card.model();
        let identity = model.content_hash();
        let source = model.sources[0];
        let mut receipts = Vec::new();
        for (name, parameter) in &model.parameters {
            receipts.push(ModelNormalizationReceipt::new(
                ModelNormalizationTarget::Parameter {
                    model: identity,
                    parameter: name.clone(),
                },
                source,
                parameter.dims,
                1.0,
                0.0,
                "coherent-SI",
                MODEL_PACK_TARGET_BASIS,
                None,
                None,
            ));
        }
        for axis in card.axes() {
            for side in [ValidityBoundSide::Lower, ValidityBoundSide::Upper] {
                receipts.push(ModelNormalizationReceipt::new(
                    ModelNormalizationTarget::ValidityBound {
                        model: identity,
                        axis: axis.name.clone(),
                        side,
                    },
                    source,
                    axis.dims,
                    1.0,
                    0.0,
                    "coherent-SI",
                    MODEL_PACK_TARGET_BASIS,
                    None,
                    None,
                ));
            }
        }
        let pack = NormalizedModelPack::new(
            "capacity-map",
            "analytic-fixture",
            source,
            "MIT",
            vec![model.clone()],
            receipts,
        )
        .unwrap();
        let bytes = pack.to_bytes();
        let decoded =
            NormalizedModelPack::from_bytes_verified(pack.content_hash(), &bytes).unwrap();
        assert_eq!(decoded.to_bytes(), bytes);
        let restored = CurveCard::from_model(&decoded.models()[0]).unwrap();
        assert_eq!(restored, card);
        assert_eq!(restored.model().content_hash(), identity);
        assert_eq!(restored.output_dims(), card.output_dims());
        assert_eq!(
            restored.eval_in_domain(&[301.15, 1.2, 0.8]),
            card.eval_in_domain(&[301.15, 1.2, 0.8])
        );
    }
}

#[test]
fn quantity_grid_admission_rejects_mixed_output_units_and_wrong_law_versions() {
    for normalization in [CurveNormalization::AsAuthored, CurveNormalization::AtRating] {
        let card = capacity_map(normalization);
        for index in [0, 1, 17] {
            let mut model = card.model().clone();
            model
                .parameters
                .get_mut(&format!("coefficient.{index}"))
                .unwrap()
                .dims = M3_PER_S;
            assert!(matches!(
                CurveCard::from_model(&model),
                Err(MatDbError::DimsMismatch { .. })
            ));
        }
        for version in [0, 1, 3, u32::MAX] {
            let mut model = card.model().clone();
            model.law_version = version;
            assert!(CurveCard::from_model(&model).is_err());
        }
        let mut missing = card.model().clone();
        missing.parameters.remove("coefficient.0");
        assert!(CurveCard::from_model(&missing).is_err());
        let mut dimensionless_v2 = card.model().clone();
        for (name, parameter) in &mut dimensionless_v2.parameters {
            if name.starts_with("coefficient.") {
                parameter.dims = Dims::NONE;
            }
        }
        assert!(CurveCard::from_model(&dimensionless_v2).is_err());
    }
    let polynomial = CurveCard::new(
        CurveForm::Quadratic,
        vec![1.0, 0.0, 0.0],
        vec![CurveAxis {
            name: "fraction".into(),
            dims: Dims::NONE,
            origin: 0.0,
            scale: 1.0,
        }],
        ValidityDomain::unconstrained().with("fraction", 0.0, 1.0),
        vec![1.0],
        CurveNormalization::AsAuthored,
        provenance(),
    )
    .unwrap();
    assert_eq!(polynomial.output_dims(), Dims::NONE);
    let mut v2_polynomial = polynomial.model().clone();
    v2_polynomial.law_version = 2;
    for (name, parameter) in &mut v2_polynomial.parameters {
        if name.starts_with("coefficient.") {
            parameter.dims = W;
        }
    }
    assert!(CurveCard::from_model(&v2_polynomial).is_err());
}

#[test]
fn dimensionless_grid_preserves_the_original_v1_model_definition() {
    let axes = vec![CurveAxis {
        name: "fraction".into(),
        dims: Dims::NONE,
        origin: 0.0,
        scale: 1.0,
    }];
    let validity = ValidityDomain::unconstrained().with("fraction", 0.0, 1.0);
    let original = CurveCard::grid(
        vec![vec![0.0, 1.0]],
        vec![0.25, 1.0],
        axes.clone(),
        validity.clone(),
        vec![1.0],
        CurveNormalization::AsAuthored,
        provenance(),
    )
    .unwrap();
    let explicit = CurveCard::quantity_grid(
        vec![vec![0.0, 1.0]],
        vec![0.25, 1.0],
        Dims::NONE,
        axes,
        validity.clone(),
        vec![1.0],
        CurveNormalization::AsAuthored,
        provenance(),
    )
    .unwrap();
    // Explicit legacy transport fixture, independent of both constructors.
    let parameters = [
        ("form", 4.0),
        ("normalize", 0.0),
        ("coefficient.0", 0.25),
        ("coefficient.1", 1.0),
        ("rating.0.fraction", 1.0),
        ("origin.0", 0.0),
        ("scale.0", 1.0),
        ("grid.axes", 1.0),
        ("grid.0.size", 2.0),
        ("grid.0.node.0", 0.0),
        ("grid.0.node.1", 1.0),
    ]
    .into_iter()
    .map(|(name, value)| {
        (
            name.into(),
            LawParameter {
                value,
                dims: Dims::NONE,
            },
        )
    })
    .collect();
    let legacy = ConstitutiveModelCard {
        law: LawId(PERFORMANCE_CURVE_LAW.into()),
        law_version: 1,
        parameters,
        state_schema_version: 0,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity,
        sources: provenance().artifact.into_iter().collect(),
        provenance: provenance(),
    };
    assert_eq!(original.model(), &legacy);
    assert_eq!(explicit.model(), &legacy);
    assert_eq!(explicit.model().content_hash(), legacy.content_hash());
    assert_eq!(original.output_dims(), Dims::NONE);
    let loaded = CurveCard::from_model(&legacy).unwrap();
    assert_eq!(loaded, original);
    assert_eq!(loaded.eval_in_domain(&[0.5]).unwrap().value, 0.625);
}
