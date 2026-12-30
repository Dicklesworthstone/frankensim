//! G0/G3 correlation-card, refusal, typing, and metamorphic coverage.

use fs_convection::{
    CorrelationError, CorrelationId, CorrelationInputs, DiscrepancyBasis, EvaluationSourceRegion,
    HeatTransferCoefficient, HorizontalPlateFacing, NaturalConvectionGeometry, ThermalConductivity,
    ThermalDirection, correlation_catalog, evaluate,
};
use fs_evidence::{CertifyError, NumericalKind};
use fs_math::det;
use fs_qty::Length;
use fs_vvreg::thermal_level_a::{
    ThermalLevelAAcceptance, ThermalLevelACase, ThermalLevelAFamily, ThermalLevelAKind,
    thermal_level_a_cases,
};

const LEVEL_A_CONVECTION_BINDINGS: [(&str, &str); 2] = [
    (
        "thermal-a-duct-nu-cwt",
        "tests/correlations.rs::level_a_fully_developed_limits_and_rectangular_square_values_are_frozen",
    ),
    (
        "thermal-a-duct-nu-chf",
        "tests/correlations.rs::level_a_fully_developed_limits_and_rectangular_square_values_are_frozen",
    ),
];

fn close(observed: f64, expected: f64, relative: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (observed - expected).abs() <= relative * scale,
        "observed={observed:.17e} expected={expected:.17e} tolerance={relative:.3e}"
    );
}

fn duct_inputs() -> CorrelationInputs {
    CorrelationInputs::forced(1_000.0, 0.7).with_length_ratio(100.0)
}

fn rectangular_developing_inputs(graetz: f64) -> CorrelationInputs {
    const REYNOLDS: f64 = 1_000.0;
    const PRANDTL: f64 = 0.72;
    CorrelationInputs::forced(REYNOLDS, PRANDTL)
        .with_length_ratio(REYNOLDS * PRANDTL / graetz)
        .with_aspect_ratio(0.5)
}

fn level_a_convection_case(case_id: &str) -> &'static ThermalLevelACase {
    let case = thermal_level_a_cases()
        .iter()
        .find(|case| case.id == case_id)
        .unwrap_or_else(|| panic!("missing Level-A case {case_id}"));
    assert_eq!(case.family, ThermalLevelAFamily::ConvectionLimit);
    assert_eq!(case.kind, ThermalLevelAKind::AnalyticReference);
    assert_eq!(case.metric, "nusselt-number");
    assert!(
        LEVEL_A_CONVECTION_BINDINGS
            .iter()
            .any(|(id, _)| *id == case_id),
        "{case_id} is not declared as an executing fs-convection binding"
    );
    let reynolds = case
        .context
        .iter()
        .find(|axis| axis.name == "reynolds-number")
        .unwrap_or_else(|| panic!("{case_id} must declare its Reynolds context"));
    assert!(reynolds.lo <= 1_000.0 && 1_000.0 <= reynolds.hi);
    case
}

fn assert_level_a_convection_limit(case_id: &str, observed: f64) {
    let case = level_a_convection_case(case_id);
    let ThermalLevelAAcceptance::Tolerance { atol, rtol } = case.acceptance else {
        panic!("{case_id}: analytic Level-A row must carry a scalar tolerance");
    };
    let absolute_error = (observed - case.reference_value_si).abs();
    let envelope = atol + rtol * case.reference_value_si.abs();
    assert!(
        absolute_error <= envelope,
        "{case_id}: Nu={observed:.17e}, reference={:.17e}, error={absolute_error:.3e}, \
         envelope={envelope:.3e}",
        case.reference_value_si
    );
    assert_eq!(observed.to_bits(), case.reference_value_si.to_bits());
    println!(
        "{{\"suite\":\"fs-convection/level-a\",\"case_id\":\"{case_id}\",\
         \"computed\":{observed:.17e},\"reference\":{:.17e},\
         \"absolute_error\":{absolute_error:.17e},\"envelope\":{envelope:.17e},\
         \"authority\":\"executed-formula-limit-not-registry-receipt\",\
         \"verdict\":\"pass\"}}",
        case.reference_value_si
    );
}

#[test]
fn catalog_has_twenty_seven_sourced_cards_and_no_unlabeled_discrepancy() {
    let catalog = correlation_catalog();
    assert_eq!(catalog.len(), 27);
    assert_eq!(catalog.len(), CorrelationId::ALL.len());

    let mut names = std::collections::BTreeSet::new();
    for card in catalog {
        assert!(
            names.insert(card.id.name()),
            "duplicate card {}",
            card.id.name()
        );
        assert_eq!(card.model.name, card.id.name());
        assert!(!card.model.validity.bounds().is_empty());
        assert!(!card.source.citation.trim().is_empty());
        assert!(!card.source.identifier.trim().is_empty());
        assert!(!card.model.assumptions.is_empty());
        assert!(!card.model.known_failures.is_empty());
        match card.discrepancy_basis {
            DiscrepancyBasis::AnalyticIdealLimit => {
                assert_eq!(card.model.discrepancy_rel.to_bits(), 0);
            }
            DiscrepancyBasis::EngineeringAllowance => {
                assert!(card.model.discrepancy_rel >= 0.10 && card.model.discrepancy_rel <= 0.30);
            }
            DiscrepancyBasis::MeasuredLevelBCrossCode => {
                assert!(card.model.discrepancy_rel > 0.0 && card.model.discrepancy_rel < 0.10);
            }
        }
    }
}

fn combined_entry(reynolds: f64, prandtl: f64, length: f64, aspect: f64) -> f64 {
    evaluate(
        CorrelationId::RectangularDuctLaminarCwtCombinedEntry,
        CorrelationInputs::forced(reynolds, prandtl)
            .with_length_ratio(length)
            .with_aspect_ratio(aspect),
    )
    .unwrap()
    .evidence()
    .value
}

/// A long channel against the exact developed values, a short one against the flat plate, and the
/// range between them against the numerical solution at aspect ratio 0.5: three results that are no
/// part of the relation.
#[test]
fn the_combined_entry_relation_keeps_its_allowance_at_every_known_limit() {
    let card = correlation_catalog()
        .into_iter()
        .find(|card| card.id == CorrelationId::RectangularDuctLaminarCwtCombinedEntry)
        .unwrap();
    let allowance = card.model.discrepancy_rel;
    // Shah and London (1978), Table 42, all four walls at one temperature.
    for (aspect, exact) in [
        (1.0, 2.976),
        (0.5, 3.391),
        (0.25, 4.439),
        (0.125, 5.597),
        (0.05, 6.686),
    ] {
        let off = combined_entry(100.0, 0.71, 1.0e5, aspect) / exact - 1.0;
        assert!(off.abs() < 0.05, "developed, shape {aspect}: {off}");
    }
    // Table 52 of the same book.
    for (graetz, table) in [(10.0, 4.20), (40.0, 5.61), (100.0, 7.42), (220.0, 10.00)] {
        let off = combined_entry(1_000.0, 0.72, 720.0 / graetz, 0.5) / table - 1.0;
        assert!(off.abs() < allowance, "Gz {graetz}: {off}");
    }
    // At the inlet edge every wall is a flat plate: Nu = 0.664 (Re Dh/L)^(1/2) Pr^(1/3).
    for aspect in [0.05, 0.3, 1.0] {
        let plate = 0.664 * (2_000.0_f64 / 0.05).sqrt() * 0.71_f64.cbrt();
        let off = combined_entry(2_000.0, 0.71, 0.05, aspect) / plate - 1.0;
        assert!(off.abs() < 0.05, "inlet edge, shape {aspect}: {off}");
    }
}

/// Pires-Fonseca and co-workers (2024) measured flat aluminium fins 0.86 mm thick, 1.86 mm apart,
/// 11.3 mm high and 90 mm long, tips against the duct: their Eq. (18), 1.9 V^-0.5 K/W, within 1.2
/// percent. The same channels by the relation for a round pipe come out 16 to 24 percent too hot.
#[test]
fn the_combined_entry_relation_meets_a_measured_heatsink_and_the_round_pipe_does_not() {
    const AIR: [f64; 4] = [0.71, 0.025_14, 1.516e-5, 1.204 * 1_007.0];
    let (gap, high, thick, long, wide) = (1.86e-3, 11.3e-3, 0.86e-3, 0.09, 41.5e-3);
    let across = 2.0 * gap * high / (gap + high);
    let warms = |nusselt: f64, speed: f64| {
        let film = nusselt * AIR[1] / across;
        let slope = (2.0 * film / (200.0 * thick)).sqrt() * high;
        let fins = slope.tanh() / slope * 32.0 * high * long;
        let taken = film * (fins + (wide - 16.0 * thick) * long);
        let stream = AIR[3] * speed * 17.0 * gap * high;
        1.0 / (stream * (1.0 - (-taken / stream).exp()))
    };
    for reynolds in [820.0, 1_200.0, 1_600.0, 2_000.0] {
        let speed: f64 = reynolds * AIR[2] / across;
        let measured = 1.9 / speed.sqrt();
        let slot = warms(
            combined_entry(reynolds, AIR[0], long / across, gap / high),
            speed,
        );
        let pipe = evaluate(
            CorrelationId::CircularDuctHausen,
            CorrelationInputs::forced(reynolds, AIR[0]).with_length_ratio(long / across),
        )
        .unwrap();
        let pipe = warms(pipe.evidence().value, speed);
        assert!(
            (slot / measured - 1.0).abs() < 0.08,
            "Re {reynolds}: {slot} against {measured}"
        );
        assert!(
            pipe / measured > 1.15,
            "Re {reynolds}: {pipe} against {measured}"
        );
    }
}

#[test]
fn flat_plate_cards_retain_distinct_formula_authorities() {
    let catalog = correlation_catalog();
    let laminar = catalog
        .iter()
        .find(|card| card.id == CorrelationId::FlatPlateLaminarAverage)
        .expect("laminar flat-plate card");
    let mixed = catalog
        .iter()
        .find(|card| card.id == CorrelationId::FlatPlateTurbulentAverage)
        .expect("mixed flat-plate card");

    assert_ne!(laminar.source, mixed.source);
    assert!(laminar.source.citation.contains("Pohlhausen"));
    assert_eq!(
        mixed.source.identifier,
        "doi:10.1002/9781119686040; ISBN 978-1-119-68597-5"
    );
    assert!(mixed.source.citation.contains("Eq. (1.62)"));
    assert!(
        mixed
            .model
            .assumptions
            .iter()
            .any(|assumption| assumption.contains("laminar leading edge"))
    );
    assert!(
        mixed
            .model
            .known_failures
            .iter()
            .any(|failure| failure.contains("transition Reynolds number"))
    );
}

#[test]
fn horizontal_plate_cards_follow_handbook_powers_and_refuse_extrapolation() {
    // ASHRAE 2025 Fundamentals, Ch. 4 Table 9, T9.7--T9.9.
    // Exact fourth/cube powers make these independent arithmetic checks.
    for (id, ra, expected, range) in [
        (
            CorrelationId::HorizontalPlateUnstableLaminar,
            1_048_576.0,
            17.28,
            [2.2e4, 8e6],
        ),
        (
            CorrelationId::HorizontalPlateStable,
            1_048_576.0,
            8.64,
            [1e5, 1e10],
        ),
        (
            CorrelationId::HorizontalPlateUnstableTurbulent,
            1e9,
            150.0,
            [8e6, 1.5e9],
        ),
    ] {
        let result = evaluate(id, CorrelationInputs::natural(ra, 0.7)).unwrap();
        close(result.evidence().value, expected, 3e-13);
        assert_eq!(
            result.card().model.validity.bounds()["Ra"],
            (range[0], range[1])
        );
        assert!(result.card().source.citation.contains("ASHRAE"));
        assert_eq!(
            result.card().discrepancy_basis,
            DiscrepancyBasis::EngineeringAllowance
        );
        assert!(!result.card().model.validity.bounds().contains_key("Pr"));
        for edge in range {
            assert!(evaluate(id, CorrelationInputs::natural(edge, 0.7)).is_ok());
        }
        for outside in [range[0] * 0.99, range[1] * 1.01, 0.0, f64::NAN] {
            assert!(evaluate(id, CorrelationInputs::natural(outside, 0.7)).is_err());
        }
    }
}

#[test]
fn horizontal_geometry_selects_density_stability_and_exposes_the_source_transition() {
    let up = NaturalConvectionGeometry::HorizontalPlate(HorizontalPlateFacing::Up);
    let down = NaturalConvectionGeometry::HorizontalPlate(HorizontalPlateFacing::Down);
    let hot_up = up.evaluate(1e6, 0.7).unwrap();
    let hot_down = down.evaluate(1e6, 0.7).unwrap();
    close(
        hot_up.evidence().value,
        2.0 * hot_down.evidence().value,
        2e-14,
    );
    assert_eq!(
        hot_up.card().id,
        CorrelationId::HorizontalPlateUnstableLaminar
    );
    assert_eq!(hot_down.card().id, CorrelationId::HorizontalPlateStable);
    // Reversing both orientation and signed density departure preserves h.
    assert_eq!(hot_up, down.evaluate(-1e6, 0.7).unwrap());
    assert_eq!(hot_down, up.evaluate(-1e6, 0.7).unwrap());
    assert_eq!(
        up.evaluate(8e6, 0.7).unwrap().card().id,
        CorrelationId::HorizontalPlateUnstableLaminar
    );
    let next = up.evaluate(8e6_f64.next_up(), 0.7).unwrap();
    assert_eq!(
        next.card().id,
        CorrelationId::HorizontalPlateUnstableTurbulent
    );
    let ratio = next.evidence().value / up.evaluate(8e6, 0.7).unwrap().evidence().value;
    assert!(ratio > 1.04 && ratio < 1.05);
    // Do not silently borrow an unstable or cylinder fit for a low-Ra stable face.
    assert!(down.evaluate(5e4, 0.7).is_err());
    assert!(up.evaluate(0.0, 0.7).is_err());
}

#[test]
fn horizontal_cylinder_uses_diameter_and_matches_handbook_heater_example() {
    // ASHRAE Ch. 4 Example 11: the 10 mm x 400 mm heater is rated 733 W;
    // the handbook accepts the first 64 C surface guess in 20 C water.
    // With its rounded properties the formula gives heat within 3% of that
    // rating. This is a handbook calculation check, not experimental validation.
    let ra = 9.81 * 0.4004e-3 * 44.0 * 0.01_f64.powi(3) / (6.25e-7 * 1.53e-7);
    let geometry = NaturalConvectionGeometry::HorizontalCylinder;
    let result = geometry.evaluate(ra, 4.08).unwrap();
    assert_eq!(
        result.card().id,
        CorrelationId::ChurchillChuHorizontalCylinder
    );
    assert_eq!(
        result.card().source.identifier,
        "doi:10.1016/0017-9310(75)90222-7"
    );
    let h = result
        .heat_transfer_coefficient(ThermalConductivity::new(0.634), Length::new(0.01))
        .unwrap();
    let power = h.value.value() * core::f64::consts::PI * 0.01 * 0.4 * 44.0;
    close(power, 733.0, 0.03);
    assert_eq!(result, geometry.evaluate(-ra, 4.08).unwrap());
    assert!(geometry.evaluate(1e-7, 4.08).is_err());
    assert!(geometry.evaluate(1e14, 4.08).is_err());
}

#[test]
fn new_natural_card_partials_match_independent_input_perturbations() {
    for (id, ra) in [
        (CorrelationId::ChurchillChuHorizontalCylinder, 1e6),
        (CorrelationId::HorizontalPlateUnstableLaminar, 1e6),
        (CorrelationId::HorizontalPlateUnstableTurbulent, 1e8),
        (CorrelationId::HorizontalPlateStable, 1e6),
    ] {
        let pr = 0.7;
        let evaluated = CorrelationInputs::natural(ra, pr)
            .evaluate_with_sensitivities(id)
            .unwrap();
        let step = 1e-5;
        let value = |r, p| {
            evaluate(id, CorrelationInputs::natural(r, p))
                .unwrap()
                .evidence()
                .value
        };
        for (axis, expected, scale) in [
            (
                "Ra",
                (value(ra * (1.0 + step), pr) - value(ra * (1.0 - step), pr)) / (2.0 * step),
                ra,
            ),
            (
                "Pr",
                (value(ra, pr * (1.0 + step)) - value(ra, pr * (1.0 - step))) / (2.0 * step),
                pr,
            ),
        ] {
            close(
                evaluated.evidence().sensitivity.d_qoi[axis] * scale,
                expected,
                2e-8,
            );
        }
        let low = evaluated.card().model.validity.bounds()["Ra"].0;
        let boundary = CorrelationInputs::natural(low, pr)
            .evaluate_with_sensitivities(id)
            .unwrap();
        assert!(!boundary.evidence().sensitivity.d_qoi.contains_key("Ra"));
    }
}

#[test]
fn level_a_fully_developed_limits_and_rectangular_square_values_are_frozen() {
    let cwt = evaluate(CorrelationId::CircularDuctLaminarCwt, duct_inputs()).expect("CWT");
    let chf = evaluate(CorrelationId::CircularDuctLaminarChf, duct_inputs()).expect("CHF");
    assert_level_a_convection_limit("thermal-a-duct-nu-cwt", cwt.evidence().value);
    assert_level_a_convection_limit("thermal-a-duct-nu-chf", chf.evidence().value);

    let square = CorrelationInputs::forced(1_000.0, 0.7)
        .with_length_ratio(100.0)
        .with_aspect_ratio(1.0);
    close(
        evaluate(CorrelationId::RectangularDuctLaminarCwt, square)
            .expect("square CWT")
            .evidence()
            .value,
        2.978_695,
        2.0e-15,
    );
    close(
        evaluate(CorrelationId::RectangularDuctLaminarChf, square)
            .expect("square CHF")
            .evidence()
            .value,
        3.610_224,
        2.0e-15,
    );
}

#[test]
fn level_a_convection_binding_partition_is_complete() {
    let catalog_ids = thermal_level_a_cases()
        .iter()
        .filter(|case| case.family == ThermalLevelAFamily::ConvectionLimit)
        .map(|case| case.id)
        .collect::<std::collections::BTreeSet<_>>();
    let binding_ids = LEVEL_A_CONVECTION_BINDINGS
        .iter()
        .map(|(id, _)| *id)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(binding_ids, catalog_ids);
    assert_eq!(binding_ids.len(), 2);
    for (id, test) in LEVEL_A_CONVECTION_BINDINGS {
        assert!(
            test.starts_with("tests/correlations.rs::"),
            "{id}: executing test path must be stable"
        );
    }
}

#[test]
fn every_nonconstant_formula_has_a_frozen_source_formula_spot_value() {
    let cases = [
        (
            CorrelationId::CircularDuctHausen,
            CorrelationInputs::forced(1_000.0, 7.0).with_length_ratio(20.0),
            11.488_360_610_697_356,
        ),
        (
            CorrelationId::RectangularDuctLaminarCwt,
            CorrelationInputs::forced(1_000.0, 0.7)
                .with_length_ratio(100.0)
                .with_aspect_ratio(0.5),
            3.388_736_875_000_000_6,
        ),
        (
            CorrelationId::RectangularDuctLaminarChf,
            CorrelationInputs::forced(1_000.0, 0.7)
                .with_length_ratio(100.0)
                .with_aspect_ratio(0.5),
            4.125_812_203_124_999,
        ),
        (
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            rectangular_developing_inputs(20.0),
            4.79,
        ),
        (
            CorrelationId::DittusBoelter,
            CorrelationInputs::forced(100_000.0, 0.7).with_length_ratio(100.0),
            199.419_237_807_658_48,
        ),
        (
            CorrelationId::Gnielinski,
            CorrelationInputs::forced(100_000.0, 0.7).with_length_ratio(100.0),
            178.622_951_779_291_2,
        ),
        (
            CorrelationId::SiederTateTurbulent,
            CorrelationInputs::forced(100_000.0, 7.0)
                .with_length_ratio(100.0)
                .with_viscosity_ratio(4.0),
            627.121_239_206_940_3,
        ),
        (
            CorrelationId::FlatPlateLaminarAverage,
            CorrelationInputs::forced(100_000.0, 0.7),
            186.437_852_875_226_2,
        ),
        (
            CorrelationId::FlatPlateTurbulentAverage,
            CorrelationInputs::forced(1_000_000.0, 0.7),
            1_299.484_953_525_734_2,
        ),
        (
            CorrelationId::ChurchillBernsteinCylinder,
            CorrelationInputs::forced(10_000.0, 0.7),
            53.327_788_670_209_97,
        ),
        (
            CorrelationId::ChurchillChuVerticalPlate,
            CorrelationInputs::natural(1.0e6, 0.7),
            16.530_366_876_407_225,
        ),
    ];

    for (id, inputs, expected) in cases {
        let observed = evaluate(id, inputs).unwrap_or_else(|error| panic!("{id:?}: {error}"));
        close(observed.evidence().value, expected, 3.0e-13);
    }
}

#[test]
fn rectangular_developing_card_retains_its_narrow_source_authority() {
    let card = correlation_catalog()
        .into_iter()
        .find(|card| card.id == CorrelationId::RectangularDuctLaminarCwtDevelopingPr072)
        .expect("rectangular developing card");

    assert_eq!(
        card.discrepancy_basis,
        DiscrepancyBasis::MeasuredLevelBCrossCode
    );
    assert_eq!(card.model.version, "1.2.0");
    let level_b = fs_vvreg::convection_level_b::convection_level_b_case(
        "convection-b-shah-london-lbm-fv-v1",
    )
    .expect("Level-B Shah-London LBM+FV case registered in fs-vvreg");
    assert_eq!(level_b.card_name, card.id.name());
    assert_eq!(
        card.model.discrepancy_rel.to_bits(),
        level_b.measured_discrepancy_band_rel.to_bits(),
        "card discrepancy_rel must bind bit-identically to the retained fs-vvreg Level-B band"
    );
    let rungs = fs_vvreg::convection_level_b::verified_convection_level_b_rungs()
        .expect("retained Level-B manifest verifies");
    assert_eq!(rungs.len(), 3);
    for rung in &rungs {
        let evaluated = evaluate(
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            CorrelationInputs::forced(rung.re, level_b.prandtl)
                .with_length_ratio(rung.re * level_b.prandtl / rung.gz)
                .with_aspect_ratio(level_b.aspect_ratio),
        )
        .expect("Level-B ladder rung point admitted by Table 52 card");
        assert_eq!(
            evaluated.source_region(),
            EvaluationSourceRegion::TableSliceInterpolation
        );
        close(evaluated.evidence().value, rung.nu_card, 1.0e-5);
        assert!(
            rung.discrepancy_rel.abs() <= card.model.discrepancy_rel,
            "rung {} discrepancy {:+.4} exceeds measured card band {:.4}",
            rung.rung,
            rung.discrepancy_rel,
            card.model.discrepancy_rel
        );
    }
    assert!(card.source.citation.contains("Chapter VII, Table 52"));
    assert!(card.source.citation.contains("alpha*=0.5, Pr=0.72"));
    assert_eq!(
        card.source.identifier,
        "doi:10.1016/C2013-0-06152-X; ISBN 978-0-12-020051-1"
    );
    assert!(
        card.model
            .assumptions
            .iter()
            .any(|assumption| assumption.contains("simultaneously developing"))
    );
    assert!(
        card.model
            .assumptions
            .iter()
            .any(|assumption| assumption.contains("channel-average"))
    );
    const BRIDGE_DISCLOSURE: &str = "Gz < 10 uses a declared linear-in-Gz engineering bridge from the fully developed CWT limit to the first Table 52 knot; that bridge is not represented as a source-published curve";
    assert!(
        card.model
            .assumptions
            .iter()
            .any(|assumption| assumption == BRIDGE_DISCLOSURE),
        "the machine-retained card must preserve the bridge no-claim disclosure"
    );
    assert!(
        card.model
            .known_failures
            .iter()
            .any(|failure| failure.contains("array-interference"))
    );
}

#[test]
fn rectangular_developing_three_source_knots_and_one_interpolation_are_spot_checked() {
    // Test-owned transcriptions from Shah & London, Chapter VII, Table 52,
    // alpha*=0.5 and Pr=0.72. These cover 3 of the implementation's 14 knots;
    // the other eleven are not independently transcribed in this repository.
    for (graetz, expected_nusselt) in [(10.0, 4.20), (20.0, 4.79), (100.0, 7.42)] {
        let evaluated = evaluate(
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            rectangular_developing_inputs(graetz),
        )
        .expect("source point is admitted");
        close(evaluated.groups()["Gz"], graetz, 3.0e-15);
        close(evaluated.evidence().value, expected_nusselt, 3.0e-15);
        assert_eq!(
            evaluated.source_region(),
            EvaluationSourceRegion::TableSliceInterpolation
        );
    }

    // This midpoint is an implementation interpolation check, not a fourth
    // source-transcribed Table 52 row.
    let midpoint = evaluate(
        CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
        rectangular_developing_inputs(15.0),
    )
    .expect("interpolation midpoint is admitted");
    close(midpoint.evidence().value, 4.495, 3.0e-15);
    assert_eq!(
        midpoint.source_region(),
        EvaluationSourceRegion::TableSliceInterpolation
    );
}

#[test]
fn rectangular_developing_source_region_separates_bridge_from_table_slice() {
    for graetz in [0.01, 1.0, 9.0] {
        let evaluated = evaluate(
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            rectangular_developing_inputs(graetz),
        )
        .expect("declared lower-Gz bridge point is admitted");
        assert_eq!(
            evaluated.source_region(),
            EvaluationSourceRegion::DeclaredEngineeringBridge,
            "Gz={graetz} must not masquerade as a Table 52 evaluation"
        );
    }
    for graetz in [10.0, 15.0, 220.0] {
        let evaluated = evaluate(
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            rectangular_developing_inputs(graetz),
        )
        .expect("declared Table 52 slice point is admitted");
        assert_eq!(
            evaluated.source_region(),
            EvaluationSourceRegion::TableSliceInterpolation,
            "Gz={graetz} must execute the declared table-slice path"
        );
    }

    let analytic = evaluate(
        CorrelationId::RectangularDuctLaminarCwt,
        rectangular_developing_inputs(10.0),
    )
    .expect("analytic CWT limit admits the shared point");
    assert_eq!(
        analytic.source_region(),
        EvaluationSourceRegion::CitedFormula
    );
}

#[test]
fn rectangular_developing_card_converges_to_cwt_and_reynolds_is_load_bearing() {
    let mut previous_gap = None;
    for graetz in [8.0, 4.0, 2.0, 1.0] {
        let inputs = rectangular_developing_inputs(graetz);
        let developed = evaluate(CorrelationId::RectangularDuctLaminarCwt, inputs)
            .expect("fully developed limit admits shared point");
        let developing = evaluate(
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            inputs,
        )
        .expect("developing table card admits shared point");
        assert_eq!(
            developing.source_region(),
            EvaluationSourceRegion::DeclaredEngineeringBridge
        );
        let gap = developing.evidence().value - developed.evidence().value;
        assert!(gap > 0.0);
        if let Some(previous) = previous_gap {
            close(gap / previous, 0.5, 2.0e-14);
        }
        previous_gap = Some(gap);
    }

    let lower_re = CorrelationInputs::forced(500.0, 0.72)
        .with_length_ratio(36.0)
        .with_aspect_ratio(0.5);
    let higher_re = CorrelationInputs::forced(1_000.0, 0.72)
        .with_length_ratio(36.0)
        .with_aspect_ratio(0.5);
    let lower = evaluate(
        CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
        lower_re,
    )
    .expect("Gz=10");
    let higher = evaluate(
        CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
        higher_re,
    )
    .expect("Gz=20");
    close(lower.evidence().value, 4.20, 3.0e-15);
    close(higher.evidence().value, 4.79, 3.0e-15);
    assert_ne!(lower.evidence().provenance, higher.evidence().provenance);
}

#[test]
fn rectangular_developing_card_refuses_outside_its_source_slice() {
    fn refused_axes(inputs: CorrelationInputs) -> Vec<String> {
        let error = evaluate(
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            inputs,
        )
        .expect_err("point outside the source slice must refuse");
        let CorrelationError::OutOfDomain { violations, .. } = error else {
            panic!("expected structured domain refusal, got {error:?}");
        };
        violations
            .into_iter()
            .map(|violation| violation.axis)
            .collect()
    }

    let at_pr = |prandtl| {
        CorrelationInputs::forced(1_000.0, prandtl)
            .with_length_ratio(36.0)
            .with_aspect_ratio(0.5)
    };
    assert_eq!(refused_axes(at_pr(0.719)), ["Pr"]);
    assert_eq!(refused_axes(at_pr(0.721)), ["Pr"]);

    let at_aspect = |aspect_ratio| {
        CorrelationInputs::forced(1_000.0, 0.72)
            .with_length_ratio(36.0)
            .with_aspect_ratio(aspect_ratio)
    };
    assert_eq!(refused_axes(at_aspect(0.49)), ["aspect_ratio"]);
    assert_eq!(refused_axes(at_aspect(0.51)), ["aspect_ratio"]);

    assert_eq!(
        refused_axes(
            CorrelationInputs::forced(1.0, 0.72)
                .with_length_ratio(100.0)
                .with_aspect_ratio(0.5)
        ),
        ["Gz"]
    );
    assert_eq!(
        refused_axes(
            CorrelationInputs::forced(1_000.0, 0.72)
                .with_length_ratio(3.0)
                .with_aspect_ratio(0.5)
        ),
        ["Gz"]
    );
    assert_eq!(
        refused_axes(CorrelationInputs::forced(1_000.0, 0.72).with_aspect_ratio(0.5)),
        ["Gz"]
    );
    assert_eq!(
        refused_axes(CorrelationInputs::forced(1_000.0, 0.72).with_length_ratio(36.0)),
        ["aspect_ratio"]
    );
    assert_eq!(
        refused_axes(
            CorrelationInputs::forced(2_400.0, 0.72)
                .with_length_ratio(86.4)
                .with_aspect_ratio(0.5)
        ),
        ["Re"]
    );
}

#[test]
fn validity_edges_are_inclusive_and_missing_or_outside_axes_refuse() {
    evaluate(
        CorrelationId::DittusBoelter,
        CorrelationInputs::forced(10_000.0, 0.7).with_length_ratio(10.0),
    )
    .expect("inclusive lower edge");
    evaluate(
        CorrelationId::DittusBoelter,
        CorrelationInputs::forced(120_000.0, 120.0).with_length_ratio(1.0e6),
    )
    .expect("inclusive upper edge");

    let missing = evaluate(
        CorrelationId::DittusBoelter,
        CorrelationInputs::forced(100_000.0, 0.7),
    )
    .expect_err("L/Dh is mandatory");
    match missing {
        CorrelationError::OutOfDomain { violations, .. } => {
            assert_eq!(violations.len(), 1);
            assert_eq!(violations[0].axis, "L_over_Dh");
            assert_eq!(violations[0].value, None);
        }
        other => panic!("unexpected refusal: {other}"),
    }

    let outside = evaluate(
        CorrelationId::DittusBoelter,
        CorrelationInputs::forced(9_999.0, 0.69).with_length_ratio(9.0),
    )
    .expect_err("three axes are outside");
    match outside {
        CorrelationError::OutOfDomain { violations, .. } => {
            let axes = violations
                .iter()
                .map(|violation| violation.axis.as_str())
                .collect::<Vec<_>>();
            assert_eq!(axes, ["L_over_Dh", "Pr", "Re"]);
        }
        other => panic!("unexpected refusal: {other}"),
    }

    assert!(matches!(
        evaluate(
            CorrelationId::FlatPlateLaminarAverage,
            CorrelationInputs::forced(f64::NAN, 0.7)
        ),
        Err(CorrelationError::InvalidGroup { axis: "Re", .. })
    ));
}

#[test]
fn cylinder_card_checks_the_product_constraint_through_a_named_peclet_axis() {
    let accepted = evaluate(
        CorrelationId::ChurchillBernsteinCylinder,
        CorrelationInputs::forced(1.0, 0.2),
    )
    .expect("Pe=0.2 is inclusive");
    assert_eq!(accepted.groups().get("Pe"), Some(&0.2));

    let refused = evaluate(
        CorrelationId::ChurchillBernsteinCylinder,
        CorrelationInputs::forced(1.0, 0.199),
    )
    .expect_err("Pe and Pr are outside");
    let CorrelationError::OutOfDomain { violations, .. } = refused else {
        panic!("expected domain refusal");
    };
    assert!(violations.iter().any(|violation| violation.axis == "Pe"));
    assert!(violations.iter().any(|violation| violation.axis == "Pr"));
}

#[test]
fn typed_h_retains_model_evidence_and_empirical_result_cannot_certify() {
    fn require_htc(_: &fs_evidence::Evidence<HeatTransferCoefficient>) {}

    let evaluated = evaluate(
        CorrelationId::Gnielinski,
        CorrelationInputs::forced(100_000.0, 0.7).with_length_ratio(100.0),
    )
    .expect("in domain");
    let coefficient = evaluated
        .heat_transfer_coefficient(ThermalConductivity::new(0.026), Length::new(0.010))
        .expect("typed h");
    require_htc(&coefficient);
    close(
        coefficient.value.value(),
        evaluated.evidence().value * 0.026 / 0.010,
        1.0e-15,
    );
    assert_eq!(coefficient.numerical.kind, NumericalKind::Estimate);
    assert_eq!(coefficient.model.cards, [CorrelationId::Gnielinski.name()]);
    assert!(coefficient.model.in_domain);
    assert_eq!(coefficient.model.discrepancy_rel, 0.10);
    assert!(matches!(
        coefficient.certified(),
        Err(CertifyError::NotRigorous {
            kind: NumericalKind::Estimate
        })
    ));
}

#[test]
fn g3_coherent_unit_rescaling_leaves_nu_and_h_invariant() {
    let evaluated = evaluate(
        CorrelationId::FlatPlateLaminarAverage,
        CorrelationInputs::forced(100_000.0, 0.7),
    )
    .expect("in domain");
    let si = evaluated
        .heat_transfer_coefficient(ThermalConductivity::new(0.026), Length::new(0.1))
        .expect("SI");
    // The same k supplied as 26 mW/(m K), and L as 100 mm, normalized
    // explicitly at the boundary before entering the coherent-SI types.
    let rescaled = evaluated
        .heat_transfer_coefficient(
            ThermalConductivity::new(26.0 * 1.0e-3),
            Length::new(100.0 * 1.0e-3),
        )
        .expect("rescaled");
    close(si.value.value(), rescaled.value.value(), 1.0e-15);
    assert_eq!(si.model, rescaled.model);
}

#[test]
fn dittus_boelter_direction_is_semantic_and_provenance_bearing() {
    let heating = evaluate(
        CorrelationId::DittusBoelter,
        CorrelationInputs::forced(100_000.0, 0.7)
            .with_length_ratio(100.0)
            .with_direction(ThermalDirection::HeatingFluid),
    )
    .expect("heating");
    let cooling = evaluate(
        CorrelationId::DittusBoelter,
        CorrelationInputs::forced(100_000.0, 0.7)
            .with_length_ratio(100.0)
            .with_direction(ThermalDirection::CoolingFluid),
    )
    .expect("cooling");
    close(cooling.evidence().value, 206.660_391_611_847_25, 3.0e-13);
    assert_ne!(
        heating.evidence().value.to_bits(),
        cooling.evidence().value.to_bits()
    );
    assert_ne!(heating.evidence().provenance, cooling.evidence().provenance);
}

#[test]
fn dimensional_inputs_refuse_zero_negative_nan_and_overflow() {
    let evaluated = evaluate(
        CorrelationId::FlatPlateLaminarAverage,
        CorrelationInputs::forced(100_000.0, 0.7),
    )
    .expect("in domain");
    for conductivity in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            evaluated.heat_transfer_coefficient(
                ThermalConductivity::new(conductivity),
                Length::new(0.1)
            ),
            Err(CorrelationError::InvalidDimensionalInput {
                field: "fluid thermal conductivity",
                ..
            })
        ));
    }
    for length in [0.0, -1.0, f64::INFINITY] {
        assert!(matches!(
            evaluated
                .heat_transfer_coefficient(ThermalConductivity::new(0.026), Length::new(length)),
            Err(CorrelationError::InvalidDimensionalInput {
                field: "characteristic length",
                ..
            })
        ));
    }
    assert!(matches!(
        evaluated.heat_transfer_coefficient(
            ThermalConductivity::new(f64::MAX),
            Length::new(f64::MIN_POSITIVE)
        ),
        Err(CorrelationError::NonFiniteResult {
            stage: "Nu-to-h conversion",
            ..
        })
    ));
}

// ---------------------------------------------------------------------------
// Limiting-behavior checks for the NONCONSTANT cards.
//
// The Level-A rows above freeze the two constant-Nu duct values. Those cards
// return their literal unconditionally, so a value comparison against the
// registry constant exercises no arithmetic: it proves the domain gate admits
// the point and that nobody typo'd a constant, and nothing more. The tests
// below are the limiting-behavior half. Each one asserts a relation that is
// derivable from the cards' own published coefficients rather than from this
// implementation's output, so a drifted coefficient fails them.
// ---------------------------------------------------------------------------

/// Graetz-number ladder shared by [`CorrelationId::CircularDuctHausen`] and
/// [`CorrelationId::CircularDuctLaminarCwt`].
///
/// Hausen admits `L_over_Dh` in `[0.05, 1000]`; the fully-developed card admits
/// `[50, 1e6]`. Their Reynolds and Prandtl boxes are identical, so on the
/// intersection `[50, 1000]` both cards evaluate the SAME point with no
/// refusal. The ratios below are exact successive halvings of `Gz`.
const SHARED_DUCT_LENGTH_RATIOS: [f64; 5] = [62.5, 125.0, 250.0, 500.0, 1_000.0];

#[test]
fn hausen_converges_to_the_fully_developed_duct_limit_as_graetz_vanishes() {
    // Hausen is the thermally developing relation
    //     Nu = 3.66 + 0.0668 Gz / (1 + 0.04 Gz^(2/3)),   Gz = Re Pr / (L/Dh),
    // whose Gz -> 0 limit is precisely the fully-developed constant-wall-
    // temperature value returned by CircularDuctLaminarCwt. That makes the
    // constant an actual LIMIT of a nonconstant card rather than a frozen
    // literal.
    //
    // Gz = 0 is not admissible -- insert_group refuses non-positive groups and
    // L_over_Dh is bounded above -- so the limit is established by the
    // approach: a strictly positive gap that shrinks under the analytic
    // bracket and halves when Gz halves.
    const REYNOLDS: f64 = 1.0;
    const PRANDTL: f64 = 0.6;

    let mut previous_gap = f64::INFINITY;
    let mut previous_ratio_checked = false;
    for length_ratio in SHARED_DUCT_LENGTH_RATIOS {
        let point = CorrelationInputs::forced(REYNOLDS, PRANDTL).with_length_ratio(length_ratio);
        let developed = evaluate(CorrelationId::CircularDuctLaminarCwt, point)
            .expect("fully-developed card admits the shared point")
            .evidence()
            .value;
        let developing = evaluate(CorrelationId::CircularDuctHausen, point)
            .expect("Hausen card admits the shared point")
            .evidence()
            .value;

        let graetz = REYNOLDS * PRANDTL / length_ratio;
        let gap = developing - developed;

        // Entry-length enhancement is strictly positive: the developing
        // solution never falls below its own fully-developed limit.
        assert!(
            gap > 0.0,
            "L/Dh={length_ratio}: developing Nu={developing:.17e} must exceed \
             the fully-developed limit {developed:.17e}"
        );
        // Since 1 + 0.04 Gz^(2/3) >= 1 for every admissible Gz, the enhancement
        // is bounded above by the bare numerator. This bracket comes from the
        // published form, not from this implementation's output.
        assert!(
            gap <= 0.0668 * graetz,
            "L/Dh={length_ratio}: gap={gap:.9e} exceeds the analytic bracket \
             {:.9e}",
            0.0668 * graetz
        );
        // Monotone approach to the limit.
        assert!(
            gap < previous_gap,
            "L/Dh={length_ratio}: gap={gap:.9e} did not shrink below \
             {previous_gap:.9e}"
        );
        // First-order approach: halving Gz halves the residual gap. This is the
        // quantitative content of "the constant is the limit" -- a card that
        // merely stayed near 3.66 without converging would fail here.
        if previous_gap.is_finite() {
            let ratio = previous_gap / gap;
            assert!(
                (1.99..=2.01).contains(&ratio),
                "L/Dh={length_ratio}: gap ratio {ratio:.6} is not the \
                 first-order value 2 for a halved Graetz number"
            );
            previous_ratio_checked = true;
        }
        previous_gap = gap;
    }
    assert!(
        previous_ratio_checked,
        "the ladder must contain at least one halving"
    );
    // At the smallest admissible Graetz number the developing card has settled
    // onto the fully-developed constant to ~1.1e-5 relative.
    assert!(
        previous_gap / 3.66 < 2.0e-5,
        "residual relative gap {:.6e} at the smallest admissible Graetz number",
        previous_gap / 3.66
    );
}

#[test]
fn flat_plate_cards_are_continuous_across_their_shared_transition_reynolds_number() {
    // Re = 5e5 is simultaneously the INCLUSIVE upper bound of the laminar
    // average card and the INCLUSIVE lower bound of the mixed
    // laminar-to-turbulent card, so both admit exactly that point.
    //
    // The mixed card's leading-edge constant is not free: it is the offset that
    // makes the turbulent form reproduce the laminar average at transition,
    //     0.037 Re_c^0.8 - 0.664 Re_c^0.5 = 871.3234750958699,
    // rounded to 871 in the published relation. So the two cards must agree at
    // Re_c to within that rounding, and -- because both carry the same
    // Pr^(1/3) factor -- the relative disagreement must be EXACTLY independent
    // of Pr.
    const TRANSITION_REYNOLDS: f64 = 5.0e5;
    // Prandtl window shared by both cards: laminar [0.6, 50], mixed [0.6, 60].
    const SHARED_PRANDTL: [f64; 5] = [0.6, 0.7, 1.0, 10.0, 50.0];

    let mut relative_gaps = Vec::new();
    for prandtl in SHARED_PRANDTL {
        let point = CorrelationInputs::forced(TRANSITION_REYNOLDS, prandtl);
        let laminar = evaluate(CorrelationId::FlatPlateLaminarAverage, point)
            .expect("laminar card admits its inclusive upper Reynolds bound")
            .evidence()
            .value;
        let mixed = evaluate(CorrelationId::FlatPlateTurbulentAverage, point)
            .expect("mixed card admits its inclusive lower Reynolds bound")
            .evidence()
            .value;
        // The mixed card subtracts a constant; positivity at the transition
        // point is the boundary of where that subtraction stays physical. Its
        // zero crossing, Re = (871/0.037)^1.25 = 291588.6, sits below the
        // card's floor, so it can never return a non-positive Nu in-domain.
        assert!(
            mixed > 0.0,
            "Pr={prandtl}: mixed card returned a non-positive Nu at transition"
        );
        relative_gaps.push((mixed - laminar) / laminar);
    }

    // The two independent relations agree at transition to better than 0.1%.
    for (prandtl, gap) in SHARED_PRANDTL.iter().zip(&relative_gaps) {
        assert!(
            gap.abs() < 1.0e-3,
            "Pr={prandtl}: transition discontinuity {gap:.6e} exceeds 0.1%"
        );
    }
    // And the disagreement is Pr-independent, because the shared Pr^(1/3)
    // factor cancels in the ratio. A Prandtl exponent that drifted apart
    // between the two cards would break this even if each card stayed
    // plausible on its own.
    for (prandtl, gap) in SHARED_PRANDTL.iter().zip(&relative_gaps) {
        close(*gap, relative_gaps[0], 1.0e-12);
        assert!(gap.is_finite(), "Pr={prandtl}: non-finite relative gap");
    }

    // Pin the rounded constant itself. At Pr = 1 the Pr^(1/3) factors are
    // exactly one, so the raw difference between the cards is
    //     (0.037 Re_c^0.8 - 871) - 0.664 Re_c^0.5 = 871.3234750958699 - 871,
    // i.e. it measures the rounding residue of the published 871 directly.
    // Substituting 872 would move this to -0.6765: a sign flip.
    let unit_prandtl = CorrelationInputs::forced(TRANSITION_REYNOLDS, 1.0);
    let laminar = evaluate(CorrelationId::FlatPlateLaminarAverage, unit_prandtl)
        .expect("laminar at unit Prandtl")
        .evidence()
        .value;
    let mixed = evaluate(CorrelationId::FlatPlateTurbulentAverage, unit_prandtl)
        .expect("mixed at unit Prandtl")
        .evidence()
        .value;
    close(mixed - laminar, 0.323_475_095_869_866_9, 1.0e-9);
}

#[test]
fn dittus_boelter_direction_exponents_degenerate_at_unit_prandtl() {
    // Pr = 1 lies inside the card's [0.7, 120] window. The heating and cooling
    // forms differ ONLY in the Prandtl exponent (0.4 versus 0.3), and
    // 1^0.4 = 1^0.3 = 1 exactly, so at that point the two directions must
    // return bit-identical Nusselt numbers equal to the bare 0.023 Re^0.8
    // factor. The existing direction test evaluates at Pr = 0.7, where it can
    // only assert that the two differ; this pins the point where they must not.
    for reynolds in [10_000.0, 50_000.0, 120_000.0] {
        let heating = evaluate(
            CorrelationId::DittusBoelter,
            CorrelationInputs::forced(reynolds, 1.0)
                .with_length_ratio(100.0)
                .with_direction(ThermalDirection::HeatingFluid),
        )
        .expect("heating at unit Prandtl");
        let cooling = evaluate(
            CorrelationId::DittusBoelter,
            CorrelationInputs::forced(reynolds, 1.0)
                .with_length_ratio(100.0)
                .with_direction(ThermalDirection::CoolingFluid),
        )
        .expect("cooling at unit Prandtl");

        assert_eq!(
            heating.evidence().value.to_bits(),
            cooling.evidence().value.to_bits(),
            "Re={reynolds}: the direction exponents must degenerate at Pr = 1"
        );
        // The declared direction is still recorded even where it cannot move
        // the number: provenance tracks the input, not merely the output.
        assert_ne!(
            heating.evidence().provenance,
            cooling.evidence().provenance,
            "Re={reynolds}: provenance must retain the declared direction"
        );
    }
}

#[test]
fn gnielinski_correction_denominator_collapses_at_unit_prandtl() {
    // At Pr = 1 the correction denominator
    //     1 + 12.7 sqrt(f/8) (Pr^(2/3) - 1)
    // has a vanishing second term, so the relation reduces exactly to
    //     Nu = (f/8)(Re - 1000),   f = (0.79 ln Re - 1.64)^-2,
    // with no Prandtl dependence at all. Pr = 1 is inside the card's
    // [0.5, 2000] window, so this reduction is reachable through evaluate().
    // The reduced form is rebuilt here from the published coefficients using
    // the same deterministic primitives the crate evaluates with, so the
    // comparison isolates the correction structure rather than fs-math's
    // rounding.
    for reynolds in [3_000.0, 10_000.0, 100_000.0, 5.0e6] {
        let observed = evaluate(
            CorrelationId::Gnielinski,
            CorrelationInputs::forced(reynolds, 1.0).with_length_ratio(100.0),
        )
        .expect("Gnielinski at unit Prandtl")
        .evidence()
        .value;

        let friction = 1.0 / det::pow(0.79_f64.mul_add(det::ln(reynolds), -1.64), 2.0);
        let reduced = (friction / 8.0) * (reynolds - 1_000.0);

        assert_eq!(
            observed.to_bits(),
            reduced.to_bits(),
            "Re={reynolds}: Nu={observed:.17e} must collapse to the \
             Prandtl-free reduced form {reduced:.17e} at Pr = 1"
        );
    }
}

#[test]
fn churchill_chu_recovers_its_inadmissible_zero_rayleigh_intercept() {
    // The relation is
    //     Nu = (0.825 + 0.387 Ra^(1/6) / D(Pr))^2,
    // so sqrt(Nu) is AFFINE in x = Ra^(1/6) with intercept exactly 0.825 --
    // the Ra -> 0 pure-conduction limit.
    //
    // That endpoint is doubly inadmissible: insert_group refuses non-positive
    // groups, and the card floor is Ra >= 0.1. It therefore cannot be reached
    // through evaluate() at any tolerance. But two IN-DOMAIN points determine
    // the line, and its intercept recovers the endpoint exactly with no
    // refusal. This is the technique for the crate's several inadmissible
    // endpoints; without it they can only be read off the source.
    //
    // The Rayleigh values are exact sixth powers, so the abscissae 1 and 100
    // are exact in the test and introduce no rounding of their own.
    const PRANDTL: f64 = 0.7;
    const LOW_RAYLEIGH: f64 = 1.0;
    const HIGH_RAYLEIGH: f64 = 1.0e12;
    const LOW_ABSCISSA: f64 = 1.0; // LOW_RAYLEIGH^(1/6)
    const HIGH_ABSCISSA: f64 = 100.0; // HIGH_RAYLEIGH^(1/6)

    let root_nusselt = |rayleigh: f64| {
        det::sqrt(
            evaluate(
                CorrelationId::ChurchillChuVerticalPlate,
                CorrelationInputs::natural(rayleigh, PRANDTL),
            )
            .expect("Churchill-Chu admits the in-domain Rayleigh point")
            .evidence()
            .value,
        )
    };

    let high = root_nusselt(HIGH_RAYLEIGH);
    let low = root_nusselt(LOW_RAYLEIGH);
    let slope = (high - low) / (HIGH_ABSCISSA - LOW_ABSCISSA);
    let intercept = low - slope * LOW_ABSCISSA;

    // A drifted leading constant moves the intercept one-for-one, so this
    // recovers 0.825 to far better than any plausible perturbation.
    close(intercept, 0.825, 1.0e-9);
    // The fitted slope is 0.387/D(Pr) > 0: the relation is genuinely
    // increasing in Ra^(1/6) rather than accidentally flat.
    assert!(
        slope > 0.0,
        "fitted slope {slope:.17e} must be positive over 12 decades of Rayleigh"
    );
}
