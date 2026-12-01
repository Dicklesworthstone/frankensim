//! Polynomial equipment corrections and their existing model-pack transport.

use fs_blake3::hash_domain;
use fs_evidence::ValidityDomain;
use fs_matdb::performance::{CurveAxis, CurveCard, CurveFlag, CurveForm, CurveNormalization};
use fs_matdb::{
    InitialStatePolicy, LawParameter, MODEL_PACK_TARGET_BASIS, MatDbError,
    ModelNormalizationReceipt, ModelNormalizationTarget, NormalizedModelPack, Provenance,
    ValidityBoundSide,
};
use fs_qty::Dims;

const K: Dims = Dims([0, 0, 0, 1, 0, 0]);

fn provenance() -> Provenance {
    Provenance {
        source: "Analytic equipment-curve fixture; synthetic coefficients".into(),
        license: "MIT".into(),
        artifact: Some(hash_domain("performance-test", b"source coefficients")),
    }
}

fn temperature_axis(name: &str) -> CurveAxis {
    CurveAxis {
        name: name.into(),
        dims: K,
        origin: 273.15,
        scale: 1.0,
    }
}

fn biquadratic(normalization: CurveNormalization) -> CurveCard {
    CurveCard::new(
        CurveForm::Biquadratic,
        vec![0.8, 0.018, -0.0002, -0.009, 0.00007, 0.00011],
        vec![temperature_axis("wet-bulb"), temperature_axis("outdoor")],
        ValidityDomain::unconstrained()
            .with("wet-bulb", 278.15, 303.15)
            .with("outdoor", 283.15, 323.15),
        vec![292.59, 308.15],
        normalization,
        provenance(),
    )
    .unwrap()
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11 * expected.abs().max(1.0),
        "{actual} vs {expected}"
    );
}

#[test]
fn biquadratic_uses_source_coordinate_conventions_and_analytic_gradients() {
    let card = biquadratic(CurveNormalization::AsAuthored);
    for i in 0..50 {
        for j in 0..50 {
            let x = 5.0 + f64::from(i) / 2.0;
            let y = 10.0 + f64::from(j) * 0.8;
            let actual = card.eval_in_domain(&[x + 273.15, y + 273.15]).unwrap();
            let expected =
                0.8 + 0.018 * x - 0.0002 * x * x - 0.009 * y + 0.00007 * y * y + 0.00011 * x * y;
            near(actual.value, expected);
            near(actual.gradient[0], 0.018 - 0.0004 * x + 0.00011 * y);
            near(actual.gradient[1], -0.009 + 0.00014 * y + 0.00011 * x);
            assert_eq!(actual.flag, CurveFlag::InBox);
        }
    }
    let normalized = biquadratic(CurveNormalization::AtRating);
    assert_eq!(
        normalized
            .eval_in_domain(normalized.rating_point())
            .unwrap()
            .value,
        1.0
    );
    let rating = card.eval_in_domain(card.rating_point()).unwrap().value;
    let raw = card.eval_in_domain(&[295.0, 311.0]).unwrap();
    let scaled = normalized.eval_in_domain(&[295.0, 311.0]).unwrap();
    near(scaled.value, raw.value / rating);
    near(scaled.gradient[0], raw.gradient[0] / rating);
    near(scaled.gradient[1], raw.gradient[1] / rating);
}

#[test]
fn cubic_quadratic_and_bilinear_reproduce_their_independent_polynomials() {
    for (form, coefficients) in [
        (CurveForm::Quadratic, vec![0.85, 0.1, 0.05]),
        (CurveForm::Cubic, vec![0.1, 0.2, 0.3, 0.4]),
    ] {
        let card = CurveCard::new(
            form,
            coefficients.clone(),
            vec![CurveAxis {
                name: "flow-fraction".into(),
                dims: Dims::NONE,
                origin: 0.0,
                scale: 2.0,
            }],
            ValidityDomain::unconstrained().with("flow-fraction", 0.0, 2.0),
            vec![2.0],
            CurveNormalization::AtRating,
            provenance(),
        )
        .unwrap();
        for i in 0..101 {
            let source_x = f64::from(i) / 100.0;
            let mut power = 1.0;
            let mut expected = 0.0;
            for coefficient in &coefficients {
                expected += coefficient * power;
                power *= source_x;
            }
            let actual = card.eval_in_domain(&[2.0 * source_x]).unwrap();
            near(actual.value, expected);
            let step = 1e-4;
            let up = card.eval(&[2.0 * source_x + step]).unwrap().value;
            let down = card.eval(&[2.0 * source_x - step]).unwrap().value;
            assert!((actual.gradient[0] - (up - down) / (2.0 * step)).abs() < 1e-8);
        }
    }
    let card = CurveCard::new(
        CurveForm::Bilinear,
        vec![1.0, 2.0, -3.0, 4.0],
        vec![temperature_axis("x"), temperature_axis("y")],
        ValidityDomain::unconstrained()
            .with("x", 273.15, 280.15)
            .with("y", 273.15, 290.15),
        vec![274.15, 275.15],
        CurveNormalization::AsAuthored,
        provenance(),
    )
    .unwrap();
    let result = card.eval_in_domain(&[275.15, 276.15]).unwrap();
    near(result.value, 20.0);
    assert_eq!(result.gradient, vec![14.0, 5.0]);
}

#[test]
fn domain_and_schema_refusals_cannot_become_scored_values() {
    let card = biquadratic(CurveNormalization::AtRating);
    assert_eq!(
        card.eval(&[277.15, 310.0]).unwrap().flag,
        CurveFlag::Extrapolated {
            axis: "wet-bulb".into(),
            distance: 1.0
        }
    );
    assert!(card.eval_in_domain(&[277.15, 310.0]).is_err());
    assert!(card.eval(&[290.0]).is_err());
    assert!(matches!(
        card.eval(&[290.0, f64::NAN]),
        Err(MatDbError::NonFiniteQueryPoint { .. })
    ));
    for mutation in 0..7 {
        let mut model = card.model().clone();
        match mutation {
            0 => model.law_version = 2,
            1 => model.initial_state = InitialStatePolicy::RequiresDeclaredState,
            2 => model.parameters.get_mut("scale.1").unwrap().value = 0.0,
            3 => model.parameters.get_mut("scale.1").unwrap().dims = Dims::NONE,
            4 => model.parameters.get_mut("rating.0.wet-bulb").unwrap().value = 1000.0,
            5 => {
                model.parameters.insert(
                    "coefficient.extra".into(),
                    LawParameter {
                        value: 1.0,
                        dims: Dims::NONE,
                    },
                );
            }
            _ => model.parameters.get_mut("normalize").unwrap().value = 0.5,
        }
        assert!(CurveCard::from_model(&model).is_err());
    }
}

#[test]
fn model_pack_round_trip_preserves_axes_normalization_and_source_identity() {
    let card = biquadratic(CurveNormalization::AtRating);
    let model = card.model();
    let hash = model.content_hash();
    let source = model.sources[0];
    let mut receipts = Vec::new();
    for (name, parameter) in &model.parameters {
        receipts.push(ModelNormalizationReceipt::new(
            ModelNormalizationTarget::Parameter {
                model: hash,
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
                    model: hash,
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
        "equipment-example",
        "analytic-fixture",
        source,
        "MIT",
        vec![model.clone()],
        receipts,
    )
    .unwrap();
    let bytes = pack.to_bytes();
    let loaded = NormalizedModelPack::from_bytes(&bytes).unwrap();
    let result = CurveCard::from_model(&loaded.models()[0]).unwrap();
    assert_eq!(card, result);
    assert_eq!(result.model().content_hash(), hash);
    assert_eq!(result.eval(&[289.0, 305.0]), card.eval(&[289.0, 305.0]));
}
