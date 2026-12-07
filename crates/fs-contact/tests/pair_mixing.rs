//! Gauntlet G0 contact-pair laws, admission, and evidence provenance.

use fs_contact::interface_binding::pair_mixing::{
    ComplianceMixRule, ComplianceParam, ContactDamping, ContactFriction, ContactImpedance,
    ContactStiffness, FrictionMixRule, MIN_MU, MixedContactReceipt, PairContactParameters,
    PairMixSource, PairMixingError, PairMixingPolicy, SurfaceContactSpec, bind_pair_contact_card,
};
use fs_evidence::{ColorRank, ValidityDomain, color_of};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId, PropertyClaim,
    PropertyKey, PropertyValue, Provenance, QueryPoint, SurfaceSpec, SystemContext,
    UncertaintyModel,
};
use fs_material::state_point::MaterialPropertySelection;
use fs_qty::{Dimensionless, Dims, Force, Length, Mass, Time};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:.17e} != {expected:.17e}"
    );
}

fn direct(k: f64, c: f64) -> ComplianceParam {
    ComplianceParam::DirectStiffnessDamping {
        k: ContactStiffness::new(k),
        c: ContactDamping::new(c),
    }
}

fn timed(tau: f64, zeta: f64) -> ComplianceParam {
    ComplianceParam::TimeConstDampRatio {
        tau_s: Time::new(tau),
        zeta: Dimensionless::new(zeta),
    }
}

fn policy(compliance: ComplianceMixRule, friction: FrictionMixRule) -> PairMixingPolicy {
    PairMixingPolicy {
        compliance,
        friction,
        reference_mass_kg: None,
    }
}

fn series() -> PairMixingPolicy {
    policy(ComplianceMixRule::Series, FrictionMixRule::Geometric)
}

fn surface(name: &str, stiffness: f64, damping: f64) -> SurfaceContactSpec {
    SurfaceContactSpec {
        surface: SurfaceSpec {
            material: MaterialStateId {
                chemistry: name.to_owned(),
                phase: "solid".to_owned(),
                process: "test fixture".to_owned(),
                revision: 0,
            },
            texture_frame: format!("{name}/contact"),
        },
        priority: 0,
        parameters: PairContactParameters {
            condim: 6,
            friction_5: ContactFriction::from_si([0.8, 0.6, 0.02, 0.008, 0.004]),
            compliance_ref: direct(stiffness, damping),
            impedance: ContactImpedance {
                d0: Dimensionless::new(1e-4),
                dwidth: Dimensionless::new(0.9),
                width_m: Length::new(0.008),
                midpoint: Dimensionless::new(0.25),
                power: Dimensionless::new(2.0),
            },
            margin_m: Length::new(0.003),
            gap_m: Length::new(0.011),
            adhesion_n: Force::new(2.0),
        },
    }
}

fn bits(receipt: &MixedContactReceipt<'_>) -> Vec<u64> {
    let p = receipt.parameters();
    let mut result = vec![u64::from(p.condim)];
    result.extend(p.friction_5.to_si().map(f64::to_bits));
    let compliance = match p.compliance_ref {
        ComplianceParam::TimeConstDampRatio { tau_s, zeta } => {
            [0, tau_s.value().to_bits(), zeta.value().to_bits()]
        }
        ComplianceParam::DirectStiffnessDamping { k, c } => {
            [1, k.value().to_bits(), c.value().to_bits()]
        }
    };
    result.extend(compliance);
    let s = p.impedance;
    result.extend(
        [
            s.d0.value(),
            s.dwidth.value(),
            s.width_m.value(),
            s.midpoint.value(),
            s.power.value(),
            p.margin_m.value(),
            p.gap_m.value(),
            p.adhesion_n.value(),
            receipt.includemargin_m().value(),
            receipt.detection_reach_m().value(),
        ]
        .map(f64::to_bits),
    );
    result
}

#[test]
fn equal_priority_rules_are_bitwise_symmetric() {
    let mut a = surface("rubber", 1e4, 12.0);
    let mut b = surface("steel", 1e12, 135.0);
    a.parameters.friction_5 = ContactFriction::from_si([-0.0, 1e-6, 0.07, 0.005, 1e-50]);
    b.parameters.friction_5 = ContactFriction::from_si([0.25, 0.6, 0.02, -0.0, 0.002]);
    b.parameters.impedance.d0 = Dimensionless::new(0.99);
    b.parameters.impedance.dwidth = Dimensionless::new(0.99);
    b.parameters.impedance.midpoint = Dimensionless::new(0.81);
    b.parameters.impedance.width_m = Length::new(0.0);
    b.parameters.condim = 3;
    b.parameters.margin_m = Length::new(0.002);
    b.parameters.gap_m = Length::new(0.006);
    for (a_ref, b_ref) in [
        (direct(1e4, 12.0), direct(1e12, 135.0)),
        (direct(3e4, 12.0), direct(3e4, 135.0)),
        (timed(0.015, 0.5), timed(0.037, 1.2)),
        (timed(0.125, 1.0), timed(0.25, 0.5)),
        (timed(0.015, 0.5), direct(1e8, 135.0)),
        (direct(0.0, 12.0), direct(0.0, 135.0)),
    ] {
        a.parameters.compliance_ref = a_ref;
        b.parameters.compliance_ref = b_ref;
        for compliance in [ComplianceMixRule::Series, ComplianceMixRule::Average] {
            for friction in [
                FrictionMixRule::Min,
                FrictionMixRule::Geometric,
                FrictionMixRule::Max,
            ] {
                let p = PairMixingPolicy {
                    reference_mass_kg: Some(Mass::new(2.0)),
                    ..policy(compliance, friction)
                };
                let ab = p.resolve(&a, &b, None, None).unwrap();
                let ba = p.resolve(&b, &a, None, None).unwrap();
                assert_eq!(bits(&ab), bits(&ba));
                assert_eq!(
                    ab.source(),
                    PairMixSource::EqualPriority(compliance, friction)
                );
                assert_eq!(ab.color(), ColorRank::Estimated);
                assert_eq!(ab.parameters().condim, 6);
            }
        }
    }
}

#[test]
fn physical_series_retains_the_soft_spring_and_smooth_onset() {
    let rubber = surface("rubber", 1e4, 10.0);
    let mut steel = surface("steel", 1e12, 200.0);
    steel.parameters.impedance.d0 = Dimensionless::new(0.99);
    steel.parameters.impedance.dwidth = Dimensionless::new(0.6);
    steel.parameters.impedance.width_m = Length::new(0.0);
    steel.parameters.impedance.midpoint = Dimensionless::new(0.75);
    steel.parameters.impedance.power = Dimensionless::new(3.0);
    let mixed = series().resolve(&rubber, &steel, None, None).unwrap();
    let ComplianceParam::DirectStiffnessDamping { k, c } = mixed.parameters().compliance_ref else {
        panic!("direct stiffness expected");
    };
    close(k.value(), 1e16 / (1e4 + 1e12), 1e-11);
    close(k.value(), 1e4, 1.01e-4);
    close(c.value(), 10.0, 1e-6);
    let impedance = mixed.parameters().impedance;
    close(impedance.d0.value(), 2.0 / (1e4 + 1.0 / 0.99), 1e-18);
    close(
        impedance.dwidth.value(),
        2.0 / (1.0 / 0.9 + 1.0 / 0.6),
        1e-15,
    );
    close(impedance.width_m.value(), 0.004, 0.0);
    close(impedance.midpoint.value(), 0.5, 0.0);
    close(impedance.power.value(), 2.5, 0.0);
    let average = policy(ComplianceMixRule::Average, FrictionMixRule::Max)
        .resolve(&rubber, &steel, None, None)
        .unwrap();
    let ComplianceParam::DirectStiffnessDamping { k, .. } = average.parameters().compliance_ref
    else {
        panic!("direct stiffness expected");
    };
    assert!(k.value() > 1e11);
    close(
        average.parameters().impedance.d0.value(),
        (0.0001 + 0.99) / 2.0,
        0.0,
    );

    let mut smooth = rubber.clone();
    smooth.parameters.impedance.d0 = Dimensionless::new(0.0);
    let onset = series()
        .resolve(&steel, &smooth, None, None)
        .unwrap()
        .parameters()
        .impedance;
    assert_eq!(onset.d0.value().to_bits(), 0);
    assert!(onset.width_m.value() > 0.0);
}

#[test]
fn typed_time_and_direct_references_describe_the_same_springs() {
    let mut a = surface("a", 0.0, 0.0);
    let mut b = surface("b", 0.0, 0.0);
    a.parameters.compliance_ref = timed(0.02, 0.5);
    b.parameters.compliance_ref = timed(0.01, 0.4);
    let t = series().resolve(&a, &b, None, None).unwrap();
    let ComplianceParam::TimeConstDampRatio { tau_s, zeta } = t.parameters().compliance_ref else {
        panic!("time reference expected");
    };
    let time_k = 2.0 / (tau_s.value() * zeta.value()).powi(2);
    let time_c = 4.0 / tau_s.value();
    close(
        zeta.value(),
        (0.5 * 0.01_f64.powi(2) + 0.4 * 0.004_f64.powi(2)) / (0.01_f64.powi(2) + 0.004_f64.powi(2)),
        1e-15,
    );
    let same_format_average = policy(ComplianceMixRule::Average, FrictionMixRule::Max)
        .resolve(&a, &b, None, None)
        .unwrap();
    let ComplianceParam::TimeConstDampRatio { tau_s, zeta } =
        same_format_average.parameters().compliance_ref
    else {
        panic!("time reference expected");
    };
    close(tau_s.value(), 0.015, 1e-17);
    close(zeta.value(), 0.45, 1e-16);

    b.parameters.compliance_ref = direct(125_000.0, 400.0);
    assert_eq!(
        series().resolve(&a, &b, None, None),
        Err(PairMixingError::MissingReferenceMass)
    );
    let p = PairMixingPolicy {
        reference_mass_kg: Some(Mass::new(2.0)),
        ..series()
    };
    let mixed = p.resolve(&a, &b, None, None).unwrap();
    let ComplianceParam::DirectStiffnessDamping { k, c } = mixed.parameters().compliance_ref else {
        panic!("direct stiffness expected");
    };
    close(k.value(), time_k, 1e-10);
    close(c.value(), time_c, 1e-11);
    a.parameters.compliance_ref = direct(20_000.0, 200.0);
    let expected = series().resolve(&a, &b, None, None).unwrap();
    let ComplianceParam::DirectStiffnessDamping {
        k: expected_k,
        c: expected_c,
    } = expected.parameters().compliance_ref
    else {
        panic!("direct stiffness expected");
    };
    close(k.value(), expected_k.value(), 1e-10);
    close(c.value(), expected_c.value(), 1e-11);
}

#[test]
fn pure_dampers_obey_the_harmonic_rule_and_exact_zero() {
    let mut a = surface("a", 0.0, 4.0);
    let mut b = surface("b", 0.0, 12.0);
    let mixed = |a: &SurfaceContactSpec, b: &SurfaceContactSpec| {
        series()
            .resolve(a, b, None, None)
            .unwrap()
            .parameters()
            .compliance_ref
    };
    assert_eq!(mixed(&a, &b), direct(0.0, 6.0));
    a.parameters.compliance_ref = direct(0.0, 0.0);
    assert_eq!(mixed(&a, &b), direct(0.0, 0.0));
    a.parameters.compliance_ref = direct(0.0, 4.0);
    b.parameters.compliance_ref = direct(100.0, 12.0);
    assert_eq!(mixed(&a, &b), direct(0.0, 4.0));
}

#[test]
fn friction_mix_is_componentwise_and_never_promotes_exact_zero() {
    let mut a = surface("a", 10.0, 0.0);
    let mut b = surface("b", 100.0, 0.0);
    a.parameters.friction_5 = ContactFriction::from_si([0.0, 0.04, 1e-6, 0.09, 0.01]);
    b.parameters.friction_5 = ContactFriction::from_si([0.0, 0.16, 1e-6, 0.01, 0.04]);
    for (rule, expected) in [
        (FrictionMixRule::Min, [0.0, 0.04, MIN_MU, 0.01, 0.01]),
        (FrictionMixRule::Geometric, [0.0, 0.08, MIN_MU, 0.03, 0.02]),
        (FrictionMixRule::Max, [0.0, 0.16, MIN_MU, 0.09, 0.04]),
    ] {
        let p = policy(ComplianceMixRule::Series, rule)
            .resolve(&a, &b, None, None)
            .unwrap();
        let actual = p.parameters().friction_5.to_si();
        assert_eq!(actual[0].to_bits(), 0);
        for (observed, expected) in actual.into_iter().zip(expected) {
            close(observed, expected, 1e-16);
        }
    }
    a.parameters.friction_5 = ContactFriction::from_si([f64::MAX, 0.0, 0.0, 0.0, 0.0]);
    b.parameters.friction_5 = ContactFriction::from_si([f64::MAX, 0.0, 0.0, 0.0, 0.0]);
    let mixed = series()
        .resolve(&a, &b, None, None)
        .unwrap()
        .parameters()
        .friction_5;
    close(mixed.slide[0].value() / f64::MAX, 1.0, 5e-16);
}

#[test]
fn priority_and_explicit_pair_keep_their_law_and_reach() {
    let mut a = surface("a", 10.0, 0.0);
    let mut b = surface("b", 100.0, 0.0);
    a.priority = 3;
    b.priority = -4;
    a.parameters.condim = 3;
    b.parameters.margin_m = Length::new(0.007);
    b.parameters.gap_m = Length::new(0.040);
    let p = series();
    let high = p.resolve(&a, &b, None, None).unwrap();
    let high_swapped = p.resolve(&b, &a, None, None).unwrap();
    assert_eq!(high.source(), PairMixSource::HigherPriority(3));
    assert_eq!(bits(&high), bits(&high_swapped));
    assert_eq!(
        high.parameters().compliance_ref,
        a.parameters.compliance_ref
    );
    assert_eq!(high.parameters().impedance, a.parameters.impedance);
    assert_eq!(high.parameters().friction_5, a.parameters.friction_5);
    assert_eq!(high.parameters().condim, a.parameters.condim);
    assert_eq!(high.parameters().adhesion_n, a.parameters.adhesion_n);
    let margin = a.parameters.margin_m + b.parameters.margin_m;
    let gap = a.parameters.gap_m + b.parameters.gap_m;
    assert_eq!(high.includemargin_m(), margin);
    assert_eq!(high.detection_reach_m(), margin + gap);
    assert_eq!(high.color(), ColorRank::Estimated);
    b.priority = a.priority;
    let equal = p.resolve(&b, &a, None, None).unwrap();
    assert_eq!(equal.includemargin_m(), margin);
    assert_eq!(equal.detection_reach_m(), margin + gap);
    assert_eq!(
        equal.parameters().adhesion_n,
        a.parameters.adhesion_n + b.parameters.adhesion_n
    );
    b.priority = 100;
    let pair = p.resolve(&a, &b, Some(a.parameters), None).unwrap();
    assert_eq!(pair.source(), PairMixSource::ExplicitPair);
    assert_eq!(*pair.parameters(), a.parameters);
    assert_eq!(
        pair.detection_reach_m(),
        a.parameters.margin_m + a.parameters.gap_m
    );
    assert_eq!(pair.color(), ColorRank::Estimated);
}

type CardDatum = (&'static str, Dims, f64);

fn card(
    a: &SurfaceContactSpec,
    b: &SurfaceContactSpec,
    medium: &str,
    additional_fields: &[CardDatum],
    adjust: impl Fn(&mut CardDatum) -> bool,
) -> InterfaceSystemCard {
    let dimensionless = Dimensionless::DIMS;
    let length = Length::DIMS;
    let base = [
        ("pair-condim", dimensionless, 4.0),
        ("pair-slide-1", dimensionless, 0.0),
        ("pair-slide-2", dimensionless, 0.12),
        ("pair-spin", length, 1e-7),
        ("pair-roll-1", length, 0.03),
        ("pair-roll-2", length, 0.04),
        ("pair-impedance-onset", dimensionless, 0.1),
        ("pair-impedance-end", dimensionless, 0.5),
        ("pair-impedance-width", length, 0.008),
        ("pair-impedance-midpoint", dimensionless, 0.4),
        ("pair-impedance-power", dimensionless, 3.0),
        ("pair-margin", length, 0.027),
        ("pair-gap", length, 0.036),
        ("pair-adhesion", Force::DIMS, 3.2),
    ];
    let mut claims = ClaimSet::new();
    for mut datum in base.into_iter().chain(additional_fields.iter().copied()) {
        if !adjust(&mut datum) {
            continue;
        }
        let (name, dims, value) = datum;
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained().with("T", 280.0, 320.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: Vec::new(),
                provenance: Provenance {
                    source: "G0 synthetic contact pair parameter fixture".to_owned(),
                    license: "CC0-1.0".to_owned(),
                    artifact: None,
                },
            })
            .unwrap();
    }
    InterfaceSystemCard::assemble(
        a.surface.clone(),
        b.surface.clone(),
        SystemContext {
            medium: medium.to_owned(),
            third_body: None,
            environment: "test lab".to_owned(),
            history: "clean surfaces".to_owned(),
        },
        claims,
        Vec::new(),
    )
    .unwrap()
}

const DIRECT: [CardDatum; 2] = [
    ("pair-normal-stiffness", ContactStiffness::DIMS, 26_000.0),
    ("pair-normal-damping", ContactDamping::DIMS, 33.0),
];
const TIME: [CardDatum; 2] = [
    ("pair-time-constant", Time::DIMS, 0.08),
    ("pair-damping-ratio", Dimensionless::DIMS, 0.4),
];

#[test]
fn ordered_card_beats_explicit_pair_and_priority_and_replays_every_receipt() {
    let a = surface("a", 1000.0, 17.0);
    let mut b = surface("b", 2000.0, 12.0);
    b.priority = 100;
    let point = QueryPoint::new().with("T", 300.0).unwrap();
    let p = series();
    for (fields, expected) in [(&DIRECT, direct(26_000.0, 33.0)), (&TIME, timed(0.08, 0.4))] {
        let source = card(&a, &b, "dry", fields, |_| true);
        let bound =
            bind_pair_contact_card(&source, &point, MaterialPropertySelection::SingleClaimOnly)
                .unwrap();
        let result = p.resolve(&a, &b, Some(a.parameters), Some(&bound)).unwrap();
        assert_eq!(result.source(), PairMixSource::Card(&bound));
        assert_eq!(bound.state().card_identity(), source.content_hash());
        assert_eq!(bound.card(), &source);
        assert_eq!(bound.state().query_point(), &[("T".to_owned(), 300.0)]);
        assert_eq!(bound.usage_receipts().count(), 16);
        for receipt in bound.usage_receipts() {
            source.claims().verify_receipt(receipt).unwrap();
        }
        let min_color = bound
            .state()
            .properties()
            .iter()
            .map(|property| {
                let evidence = &property.answer().evidence;
                color_of(&evidence.numerical, &evidence.model).rank()
            })
            .min()
            .unwrap();
        assert_eq!(result.color(), min_color);
        assert_eq!(result.parameters().condim, 4);
        assert_eq!(
            result.parameters().friction_5.to_si(),
            [0.0, 0.12, 1e-7, 0.03, 0.04]
        );
        assert_eq!(result.parameters().compliance_ref, expected);
        assert_eq!(result.parameters().adhesion_n, Force::new(3.2));
        assert_eq!(result.includemargin_m(), Length::new(0.027));
        assert_eq!(result.detection_reach_m(), Length::new(0.027 + 0.036));
        assert_eq!(
            p.resolve(&b, &a, Some(a.parameters), Some(&bound)),
            Err(PairMixingError::CardSurfaceMismatch)
        );
        let mut different_texture = b.clone();
        different_texture
            .surface
            .texture_frame
            .push_str("/different");
        assert_eq!(
            p.resolve(&a, &different_texture, None, Some(&bound)),
            Err(PairMixingError::CardSurfaceMismatch)
        );
    }
}

#[test]
fn card_binding_refuses_incompatible_dimensions_state_or_schema() {
    let a = surface("a", 10.0, 0.0);
    let b = surface("b", 100.0, 0.0);
    let point = QueryPoint::new().with("T", 300.0).unwrap();
    let bind = |card: &InterfaceSystemCard, point: &QueryPoint| {
        bind_pair_contact_card(card, point, MaterialPropertySelection::SingleClaimOnly)
    };
    let source = card(&a, &b, "dry", &DIRECT, |datum| {
        if datum.0 == "pair-spin" {
            datum.1 = Dimensionless::DIMS;
        }
        true
    });
    assert!(matches!(
        bind(&source, &point),
        Err(PairMixingError::CardProperty(_))
    ));
    let source = card(&a, &b, "dry", &DIRECT, |datum| datum.0 != "pair-slide-2");
    assert!(matches!(
        bind(&source, &point),
        Err(PairMixingError::CardProperty(_))
    ));
    let source = card(&a, &b, "dry", &DIRECT, |_| true);
    let off_domain = QueryPoint::new().with("T", 345.0).unwrap();
    assert!(matches!(
        bind(&source, &off_domain),
        Err(PairMixingError::CardProperty(_))
    ));
    let source = card(&a, &b, "oil", &DIRECT, |_| true);
    assert_eq!(
        bind(&source, &point),
        Err(PairMixingError::UnsupportedMedium)
    );
    let both = [DIRECT, TIME].concat();
    let source = card(&a, &b, "dry", &both, |_| true);
    assert_eq!(
        bind(&source, &point),
        Err(PairMixingError::AmbiguousCardCompliance)
    );
}

#[test]
fn rejects_nonphysical_and_nonfinite_parameters_atomically() {
    let a = surface("a", 10.0, 0.0);
    let b = surface("b", 100.0, 0.0);
    let admit = |pair| series().resolve(&a, &b, Some(pair), None);
    let p = a.parameters;
    for (input, field) in [
        (
            PairContactParameters {
                compliance_ref: direct(-1.0, 0.0),
                ..p
            },
            "stiffness",
        ),
        (
            PairContactParameters {
                compliance_ref: direct(1.0, f64::INFINITY),
                ..p
            },
            "damping",
        ),
        (
            PairContactParameters {
                compliance_ref: timed(1.0, f64::NAN),
                ..p
            },
            "damping-ratio",
        ),
        (
            PairContactParameters {
                compliance_ref: timed(0.0, 0.5),
                ..p
            },
            "time-constant",
        ),
        (
            PairContactParameters {
                margin_m: Length::new(-0.01),
                ..p
            },
            "margin",
        ),
        (
            PairContactParameters {
                gap_m: Length::new(-0.01),
                ..p
            },
            "gap",
        ),
        (
            PairContactParameters {
                friction_5: ContactFriction::from_si([-0.1, 0.0, 0.0, 0.0, 0.0]),
                ..p
            },
            "slide1",
        ),
        (
            PairContactParameters {
                friction_5: ContactFriction::from_si([0.0, 0.0, f64::NAN, 0.0, 0.0]),
                ..p
            },
            "spin",
        ),
        (PairContactParameters { condim: 2, ..p }, "condim"),
        (
            PairContactParameters {
                adhesion_n: Force::new(f64::INFINITY),
                ..p
            },
            "adhesion",
        ),
        (
            PairContactParameters {
                impedance: ContactImpedance {
                    d0: Dimensionless::new(1.5),
                    ..p.impedance
                },
                ..p
            },
            "impedance-d0",
        ),
        (
            PairContactParameters {
                margin_m: Length::new(f64::MAX),
                gap_m: Length::new(f64::MAX),
                ..p
            },
            "detection-reach",
        ),
    ] {
        assert!(
            matches!(admit(input), Err(PairMixingError::InvalidParameter { field: actual, .. }) if actual == field)
        );
    }
    let mut invalid_surface = a.clone();
    invalid_surface.parameters.margin_m = Length::new(-1.0);
    assert!(matches!(
        series().resolve(&invalid_surface, &b, None, None),
        Err(PairMixingError::InvalidParameter {
            field: "margin",
            ..
        })
    ));
    assert_eq!(
        series()
            .resolve(&invalid_surface, &b, Some(p), None)
            .unwrap()
            .source(),
        PairMixSource::ExplicitPair
    );
}
