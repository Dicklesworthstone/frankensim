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
    for card in [
        biquadratic(CurveNormalization::AtRating),
        table(CurveNormalization::AtRating),
    ] {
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
        assert_eq!(
            result.eval(card.rating_point()),
            card.eval(card.rating_point())
        );
    }
}

fn multilinear(x: f64, y: f64, z: f64) -> f64 {
    1.0 + 0.2 * x - 0.3 * y + z + 0.5 * x * y - 0.1 * x * z + 0.4 * y * z + 0.2 * x * y * z
}

fn table(normalization: CurveNormalization) -> CurveCard {
    let nodes = vec![vec![0.0, 1.0, 2.0], vec![-1.0, 3.0], vec![10.0, 15.0, 30.0]];
    let mut values = Vec::new();
    for &x in &nodes[0] {
        for &y in &nodes[1] {
            for &z in &nodes[2] {
                values.push(multilinear(x, y, z));
            }
        }
    }
    CurveCard::grid(
        nodes,
        values,
        vec![
            CurveAxis {
                name: "flow".into(),
                dims: Dims::NONE,
                origin: 0.0,
                scale: 2.0,
            },
            temperature_axis("temperature"),
            CurveAxis {
                name: "speed".into(),
                dims: Dims([0, 0, -1, 0, 0, 0]),
                origin: 0.0,
                scale: 0.01,
            },
        ],
        ValidityDomain::unconstrained()
            .with("flow", 0.0, 4.0)
            .with("temperature", 272.15, 276.15)
            .with("speed", 0.1, 0.3),
        vec![2.0, 274.15, 0.15],
        normalization,
        provenance(),
    )
    .unwrap()
}

#[test]
fn rectilinear_map_preserves_every_original_knot_and_source_axis_order() {
    let card = table(CurveNormalization::AsAuthored);
    for x in [0.0, 1.0, 2.0] {
        for y in [-1.0, 3.0] {
            for z in [10.0, 15.0, 30.0] {
                let actual = card
                    .eval_in_domain(&[2.0 * x, 273.15 + y, 0.01 * z])
                    .unwrap();
                assert_eq!(actual.value.to_bits(), multilinear(x, y, z).to_bits());
            }
        }
    }
    let normalized = table(CurveNormalization::AtRating);
    assert_eq!(
        normalized
            .eval_in_domain(normalized.rating_point())
            .unwrap()
            .value,
        1.0
    );
    assert_eq!(CurveCard::from_model(card.model()).unwrap(), card);
}

#[test]
fn multilinear_map_interpolates_inside_and_marks_each_extrapolated_query() {
    let card = table(CurveNormalization::AsAuthored);
    for i in 0..80 {
        let x = 0.01 + 1.98 * f64::from(i) / 79.0;
        let y = -0.99 + 3.98 * f64::from((i * 17) % 80) / 79.0;
        let z = 10.01 + 19.98 * f64::from((i * 31) % 80) / 79.0;
        let actual = card
            .eval_in_domain(&[x * 2.0, 273.15 + y, z * 0.01])
            .unwrap();
        near(actual.value, multilinear(x, y, z));
        near(
            actual.gradient[0],
            (0.2 + 0.5 * y - 0.1 * z + 0.2 * y * z) / 2.0,
        );
        near(actual.gradient[1], -0.3 + 0.5 * x + 0.4 * z + 0.2 * x * z);
        near(
            actual.gradient[2],
            (1.0 - 0.1 * x + 0.4 * y + 0.2 * x * y) / 0.01,
        );
    }
    for (point, axis, distance) in [
        ([-0.2, 274.15, 0.15], "flow", 0.2),
        ([1.0, 278.15, 0.15], "temperature", 2.0),
        ([1.0, 274.15, 0.5], "speed", 0.2),
    ] {
        let result = card.eval(&point).unwrap();
        assert_eq!(
            result.flag,
            CurveFlag::Extrapolated {
                axis: axis.into(),
                distance
            }
        );
        assert!(card.eval_in_domain(&point).is_err());
        near(
            result.value,
            multilinear(point[0] / 2.0, point[1] - 273.15, point[2] / 0.01),
        );
    }
}

#[test]
fn g0_scored_buffer_preserves_si_partials_and_refuses_without_publishing() {
    let curve = biquadratic(CurveNormalization::AtRating);
    let map = table(CurveNormalization::AtRating);
    for (card, x) in [
        (&curve, &[295.0, 311.0][..]),
        (&map, &[1.8, 274.15, 0.18][..]),
    ] {
        let expected = card.eval_in_domain(x).unwrap();
        let mut gradient = vec![f64::NAN; x.len()];
        let value = card.eval_in_domain_into(x, &mut gradient).unwrap();
        assert_eq!(value.to_bits(), expected.value.to_bits());
        assert_eq!(gradient, expected.gradient);
        assert!(card.eval_in_domain_into(x, &mut gradient[1..]).is_err());
        assert!(card.eval_in_domain_into(&x[1..], &mut gradient).is_err());
        for invalid in [f64::NAN, -1.0] {
            let mut outside = x.to_vec();
            outside[0] = invalid;
            assert!(card.eval_in_domain_into(&outside, &mut gradient).is_err());
        }
        assert_eq!(gradient, expected.gradient);
    }
    // In-box value is finite, but the slope at x = 1 overflows.
    let steep = CurveCard::new(
        CurveForm::Quadratic,
        vec![0.0, 0.0, f64::MAX],
        vec![CurveAxis {
            name: "flow".into(),
            dims: Dims::NONE,
            origin: 0.0,
            scale: 1.0,
        }],
        ValidityDomain::unconstrained().with("flow", 0.0, 1.0),
        vec![0.5],
        CurveNormalization::AsAuthored,
        provenance(),
    )
    .unwrap();
    let mut previous = [7.0];
    assert!(steep.eval_in_domain_into(&[1.0], &mut previous).is_err());
    assert_eq!(previous, [7.0]);
}

#[test]
fn singleton_coordinates_and_cell_boundary_slopes_are_explicit() {
    let card = CurveCard::grid(
        vec![vec![1.0], vec![0.0, 1.0, 3.0]],
        vec![-0.0, 1.0, 5.0],
        vec![
            CurveAxis {
                name: "fixed".into(),
                dims: Dims::NONE,
                origin: 0.0,
                scale: 1.0,
            },
            CurveAxis {
                name: "load".into(),
                dims: Dims::NONE,
                origin: 0.0,
                scale: 1.0,
            },
        ],
        ValidityDomain::unconstrained()
            .with("fixed", 1.0, 1.0)
            .with("load", 0.0, 3.0),
        vec![1.0, 1.0],
        CurveNormalization::AsAuthored,
        provenance(),
    )
    .unwrap();
    let first = card.eval_in_domain(&[1.0, 0.0]).unwrap();
    assert_eq!(first.value.to_bits(), (-0.0f64).to_bits());
    assert_eq!(first.gradient, vec![0.0, 1.0]);
    let mut gradient = [f64::NAN; 2];
    let knot = card
        .eval_in_domain_into(&[1.0, 0.0], &mut gradient)
        .unwrap();
    assert_eq!(knot.to_bits(), first.value.to_bits());
    assert_eq!(gradient, [0.0, 1.0]);
    let interior = card.eval_in_domain(&[1.0, 1.0]).unwrap();
    assert_eq!(interior.gradient, vec![0.0, 2.0]);
    assert_eq!(
        card.eval_in_domain(&[1.0, 3.0]).unwrap().gradient,
        vec![0.0, 2.0]
    );
    assert!(card.eval_in_domain(&[1.01, 1.0]).is_err());
}

#[test]
fn malformed_grid_payloads_refuse_before_numeric_lookup() {
    let card = table(CurveNormalization::AsAuthored);
    for mutation in 0..8 {
        let mut model = card.model().clone();
        match mutation {
            0 => model.parameters.get_mut("grid.axes").unwrap().value = 2.5,
            1 => model.parameters.get_mut("grid.0.size").unwrap().value = 0.0,
            2 => model.parameters.get_mut("grid.0.node.1").unwrap().value = 0.0,
            3 => model.parameters.get_mut("grid.0.node.1").unwrap().dims = K,
            4 => {
                model.parameters.remove("coefficient.1");
            }
            5 => model.validity = model.validity.with("flow", -1.0, 4.0),
            6 => model.parameters.get_mut("scale.1").unwrap().value = f64::MIN_POSITIVE,
            _ => model.parameters.get_mut("grid.2.node.1").unwrap().value = f64::NAN,
        }
        assert!(CurveCard::from_model(&model).is_err());
    }
}

#[test]
fn at_rating_overflow_and_nonfinite_extrapolation_distance_refuse() {
    let unit_axis = CurveAxis {
        name: "x".into(),
        dims: Dims::NONE,
        origin: 0.0,
        scale: 1.0,
    };

    // Tiny positive rating value whose normalized derivative (1.0 / 1e-310) overflows
    // must be refused at construction on both polynomial and gridded forms.
    assert!(
        CurveCard::new(
            CurveForm::Quadratic,
            vec![1.0e-310, 1.0, 0.0],
            vec![unit_axis.clone()],
            ValidityDomain::unconstrained().with("x", 0.0, 1.0),
            vec![0.0],
            CurveNormalization::AtRating,
            provenance(),
        )
        .is_err()
    );
    assert!(
        CurveCard::grid(
            vec![vec![0.0, 1.0]],
            vec![1.0e-310, 1.0],
            vec![unit_axis.clone()],
            ValidityDomain::unconstrained().with("x", 0.0, 1.0),
            vec![0.0],
            CurveNormalization::AtRating,
            provenance(),
        )
        .is_err()
    );
    assert!(
        CurveCard::quantity_grid(
            vec![vec![0.0, 1.0]],
            vec![1.0e-310, 1.0],
            Dims([2, 1, -3, 0, 0, 0]),
            vec![unit_axis.clone()],
            ValidityDomain::unconstrained().with("x", 0.0, 1.0),
            vec![0.0],
            CurveNormalization::AtRating,
            provenance(),
        )
        .is_err()
    );
    // Flat constant tiny positive curve stays finite (`0.0 / 1e-310 == 0.0`, `v == 1.0`).
    let flat = CurveCard::new(
        CurveForm::Quadratic,
        vec![1.0e-310, 0.0, 0.0],
        vec![unit_axis.clone()],
        ValidityDomain::unconstrained().with("x", 0.0, 1.0),
        vec![0.0],
        CurveNormalization::AtRating,
        provenance(),
    )
    .unwrap();
    let at_rating = flat.eval_in_domain(&[0.0]).unwrap();
    assert_eq!(at_rating.value, 1.0);
    assert_eq!(at_rating.gradient, vec![0.0]);

    // Extreme opposite-sign query whose distance to the validity box overflows f64
    // must refuse rather than returning `Extrapolated { distance: inf }`.
    let extreme_poly = CurveCard::new(
        CurveForm::Quadratic,
        vec![1.0, 0.0, 0.0],
        vec![unit_axis.clone()],
        ValidityDomain::unconstrained().with("x", -1.0e308, -1.0e308),
        vec![-1.0e308],
        CurveNormalization::AsAuthored,
        provenance(),
    )
    .unwrap();
    let extreme_grid = CurveCard::grid(
        vec![vec![-1.0e308]],
        vec![1.0],
        vec![unit_axis],
        ValidityDomain::unconstrained().with("x", -1.0e308, -1.0e308),
        vec![-1.0e308],
        CurveNormalization::AsAuthored,
        provenance(),
    )
    .unwrap();
    for card in [&extreme_poly, &extreme_grid] {
        assert!(matches!(
            card.eval(&[1.0e308]),
            Err(MatDbError::UnsupportedEvaluation {
                reason: "performance extrapolation distance is not finite"
            })
        ));
        assert!(matches!(
            card.eval_in_domain(&[1.0e308]),
            Err(MatDbError::UnsupportedEvaluation {
                reason: "scored performance evaluation refuses extrapolation"
            })
        ));
    }
}
