//! G1/G3: canonical source data reaches actual kit operators and live pressure.
//! Manufactured coefficients establish causal wiring, not a measured instrument.

use super::*;
use crate::materials::{
    EDGE_LOSS_STATED_UNKNOWN_RECEIPT, FILM_LOSS_REFUSAL, FILM_LOSS_STATED_UNKNOWN_RECEIPT,
    HERTZ_HALF_SPACE_CAVEAT, KitMaterials, TIP_ANISOTROPY, axial_indentation_modulus,
};
use fs_blake3::hash_domain;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialStateId, NormalizedMaterialCardPack, NormalizedPack,
    ObservationDataset, PropertyClaim, PropertyKey, PropertyValue, Provenance, UncertaintyModel,
};
use fs_qty::{
    Density, Dims, DynViscosity, Frequency, Pressure, QuantitySpec,
    semantic::{FrequencyConvention, QuantityKind, SemanticType, ValueForm},
};

fn pack(name: &str, rho: f64, young: f64, poisson: Option<f64>) -> NormalizedMaterialCardPack {
    pack_with_viscosity(name, rho, young, poisson, None)
}

fn pack_with_viscosity(
    name: &str,
    rho: f64,
    young: f64,
    poisson: Option<f64>,
    viscosity: Option<([f64; 6], (f64, f64), bool)>,
) -> NormalizedMaterialCardPack {
    manufactured_pack(name, rho, young, poisson, viscosity, &[], None)
}

/// `extra` adds dimensionless scalar claims with the same validity. A held
/// environment adds manufactured density/modulus curves and elastic frequency
/// support; the reduced viscosity stays an independently declared constant.
fn manufactured_pack(
    name: &str,
    rho: f64,
    young: f64,
    poisson: Option<f64>,
    viscosity: Option<([f64; 6], (f64, f64), bool)>,
    extra: &[(&str, f64)],
    environment: Option<QuantityKind>,
) -> NormalizedMaterialCardPack {
    let temperature = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let mut claims = ClaimSet::new();
    // Retain the actual manufactured inputs, including the frequency-curve
    // prescription. These are numerical fixtures, not measured material data.
    let mut raw = format!(
        "{name}\ndensity={rho:?}\nyoung_modulus={young:?}\npoisson_ratio={poisson:?}\nviscosity={viscosity:?}\n"
    );
    if !extra.is_empty() {
        raw.push_str(&format!("extra={extra:?}\n"));
    }
    if let Some(kind) = environment {
        raw.push_str(&format!("environment={kind:?}; density multiplier=1.25; modulus multiplier=0.5\n"));
    }
    let artifact = hash_domain("frankensim.kit.material-test", raw.as_bytes());
    let observation = claims
        .register_observation(ObservationDataset {
            specimen: name.into(),
            method: "manufactured SI coefficients supplied by this test".into(),
            artifact,
            caveats: raw,
            provenance: Provenance {
                source: format!("manufactured kit test {name}"),
                license: "CC0-1.0".into(),
                artifact: Some(artifact),
            },
        })
        .unwrap();
    for (key, value, dims) in [
        ("density", Some(rho), Density::DIMS),
        ("young_modulus", Some(young), Pressure::DIMS),
        ("poisson_ratio", poisson, Dims::NONE),
    ]
    .into_iter()
    .chain(
        extra
            .iter()
            .map(|&(key, value)| (key, Some(value), Dims::NONE)),
    ) {
        if let Some(value) = value {
            let mut validity = ValidityDomain::unconstrained()
                .with_quantity("T", temperature, 273.15, 323.15);
            let mut model = PropertyValue::Scalar { value, dims };
            let mut interpolation = InterpolationPolicy::ConstantWithinValidity;
            if let Some(kind) = environment {
                let quantity = QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
                validity = validity.with_quantity("material_environment", quantity, 100_000.0, 200_000.0);
                if matches!(key, "density" | "young_modulus") {
                    let factor = if key == "density" { 1.25 } else { 0.5 };
                    model = PropertyValue::Curve {
                        abscissa: "material_environment".into(),
                        abscissa_dims: quantity.dims(),
                        knots: vec![(100_000.0, value), (200_000.0, factor * value)],
                        dims,
                    };
                    interpolation = InterpolationPolicy::LinearInside;
                }
                if let Some((_, (lo, hi), _)) = viscosity {
                    validity = validity.with_quantity(
                        "frequency",
                        QuantitySpec::semantic(SemanticType::new(
                            QuantityKind::Frequency(FrequencyConvention::Cyclic),
                            ValueForm::Static,
                        )),
                        lo,
                        hi,
                    );
                }
            }
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::new(key, dims),
                    value: model,
                    validity,
                    uncertainty: UncertaintyModel::Unstated,
                    interpolation,
                    observations: vec![observation],
                    provenance: Provenance {
                        source: format!("manufactured kit test {name}/{key}"),
                        license: "CC0-1.0".into(),
                        artifact: Some(artifact),
                    },
                })
                .unwrap();
        }
    }
    if let Some((values, (lo, hi), frequency_curve)) = viscosity {
        let frequency = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Frequency(FrequencyConvention::Cyclic),
            ValueForm::Static,
        ));
        for (i, (key, value)) in
            fs_material::plane_stress_viscosity::PLANE_STRESS_VISCOSITY_PROPERTIES
                .into_iter()
                .zip(values)
                .enumerate()
        {
            let curve = frequency_curve && i == 0;
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::new(key, DynViscosity::DIMS),
                    value: if curve {
                        PropertyValue::Curve {
                            abscissa: "frequency".into(),
                            abscissa_dims: Frequency::DIMS,
                            knots: vec![(lo, value), (hi, value * 2.0)],
                            dims: DynViscosity::DIMS,
                        }
                    } else {
                        PropertyValue::Scalar {
                            value,
                            dims: DynViscosity::DIMS,
                        }
                    },
                    validity: ValidityDomain::unconstrained()
                        .with_quantity("T", temperature, 273.15, 323.15)
                        .with_quantity("frequency", frequency, lo, hi),
                    uncertainty: UncertaintyModel::Unstated,
                    interpolation: if curve {
                        InterpolationPolicy::LinearInside
                    } else {
                        InterpolationPolicy::ConstantWithinValidity
                    },
                    observations: vec![observation],
                    provenance: Provenance {
                        source: format!("manufactured {name}/{key}"),
                        license: "CC0-1.0".into(),
                        artifact: Some(artifact),
                    },
                })
                .unwrap();
        }
    }
    let claims = NormalizedPack::new(
        name,
        "manufactured-kit-g1-g3",
        artifact,
        "CC0-1.0 synthetic test data",
        claims,
        vec![],
        vec![],
    )
    .unwrap();
    NormalizedMaterialCardPack::new(
        MaterialStateId {
            chemistry: name.into(),
            phase: "solid".into(),
            process: "manufactured numerical test".into(),
            revision: 0,
        },
        claims,
    )
    .unwrap()
}

/// These manufactured cards make no loss claim, so the binding declares the
/// head film loss a stated unknown; without that a drum refuses to build.
fn binding(
    primary: &NormalizedMaterialCardPack,
    secondary: &NormalizedMaterialCardPack,
    striker: &NormalizedMaterialCardPack,
) -> KitMaterials {
    KitMaterials::from_packs_at_temperature(
        &primary.to_bytes(),
        &secondary.to_bytes(),
        &striker.to_bytes(),
        "T",
        293.15,
        9e-6,
        0.005,
        0.05,
    )
    .and_then(KitMaterials::with_stated_unknown_film_loss)
    .unwrap()
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 2e-11 * expected.abs().max(1e-20),
        "{actual} != {expected}"
    );
}

fn impact_k(ins: &Instrument) -> f64 {
    let Law::Power { k, .. } = ins.contacts.last().unwrap().law;
    k
}

#[test]
fn g1_g3_one_material_swap_changes_mass_radiation_and_pair_contact_at_fixed_geometry() {
    let film = pack("film", 1390.0, 4e9, Some(0.38));
    let dense = pack("dense film", 2780.0, 4e9, Some(0.38));
    let stiff = pack("stiff film", 1390.0, 8e9, Some(0.38));
    let stick = pack("elastic impactor", 800.0, 12e9, Some(0.3));
    let heavy_stick = pack("denser impactor", 1600.0, 12e9, Some(0.3));
    let base = binding(&film, &film, &stick);
    let mut spec = kit::snare_wires_off();
    spec.grid *= 6.0;
    let build = |m: &KitMaterials| {
        kit::drum_with_materials(&spec, &[], standard_gas(), m)
            .unwrap()
            .instrument
    };
    let a = build(&base);
    let b = build(&binding(&dense, &film, &stick));
    let c = build(&binding(&stiff, &film, &stick));
    let d = build(&binding(&film, &film, &heavy_stick));
    assert_eq!(a.bodies[0].xy, b.bodies[0].xy);
    assert_eq!(a.bodies[0].tension, b.bodies[0].tension);
    for (&mass, &changed) in a.bodies[0].mass.iter().zip(&b.bodies[0].mass) {
        near(changed, 2.0 * mass);
    }
    assert_eq!(a.bodies[1].mass, b.bodies[1].mass);
    near(b.rads[0].resistance, 0.5 * a.rads[0].resistance);
    near(impact_k(&b), impact_k(&a)); // Density is not Hertz elasticity.
    let e_star = 1.0 / ((1.0 - 0.3_f64.powi(2)) / 12e9 + (1.0 - 0.38_f64.powi(2)) / 8e9);
    near(impact_k(&c), 4.0 / 3.0 * e_star * 0.005_f64.sqrt());
    assert!(impact_k(&c) > impact_k(&a));
    near(a.bodies.last().unwrap().mass[0], 800.0 * 9e-6);
    near(
        d.bodies.last().unwrap().mass[0],
        2.0 * a.bodies.last().unwrap().mass[0],
    );
    near(impact_k(&d), impact_k(&a));
    assert_eq!(
        a.materials().unwrap().primary().resolved().card_identity(),
        film.card().content_hash()
    );
    assert_ne!(
        a.materials().unwrap().primary().resolved().identity(),
        b.materials().unwrap().primary().resolved().identity()
    );
}

#[test]
fn g1_plate_bending_frequency_follows_elasticity_and_density_from_the_same_card() {
    let film = pack("base plate", 1390.0, 4e9, Some(0.3));
    let stiff = pack("twice modulus", 1390.0, 8e9, Some(0.3));
    let dense = pack("twice density", 2780.0, 4e9, Some(0.3));
    let stick = pack("impactor", 800.0, 12e9, Some(0.3));
    let mut spec = kit::kick();
    spec.grid *= 8.0;
    spec.batter.tension = 0.0;
    spec.reso.tension = 0.0;
    spec.muffle = None;
    let build = |primary| {
        kit::drum_with_materials(&spec, &[], standard_gas(), &binding(primary, &film, &stick))
            .unwrap()
            .instrument
    };
    let mut a = build(&film);
    let mut b = build(&stiff);
    let mut c = build(&dense);
    let lambda = a.bodies[0].max_rate2();
    assert!(lambda > 0.0);
    near(b.bodies[0].max_rate2(), 2.0 * lambda);
    near(c.bodies[0].max_rate2(), 0.5 * lambda);
    // Image export retains the same source bundle used by downstream steppers.
    let image = b.image();
    assert_eq!(image.materials.as_deref(), b.materials());
}

#[test]
fn g3_imported_cards_reach_live_pressure_clones_and_overlapping_impacts() {
    let film = pack("live film", 1390.0, 4e9, Some(0.38));
    let stiff = pack("live alternative", 1390.0, 8e9, Some(0.38));
    let stick = pack("live striker", 800.0, 12e9, Some(0.3));
    let material = binding(&film, &film, &stick);
    assert_eq!(
        material.source_packs()[0].content_hash(),
        film.content_hash()
    );
    let mut a = live::Live::with_materials_record("kick", 6.0, "293.15 101325 0", material.clone())
        .unwrap();
    let mut b = live::Live::with_materials_record(
        "kick",
        6.0,
        "293.15 101325 0",
        binding(&stiff, &film, &stick),
    )
    .unwrap();
    for player in [&mut a, &mut b] {
        let before = player.ins.bodies.len();
        player.strike(0.04, 0.01, 1.0);
        player.strike(0.06, 0.02, 0.7);
        assert_eq!(player.ins.bodies.len(), before + 1);
        near(
            player.ins.bodies.last().unwrap().mass[0],
            material.striker_mass_kg(),
        );
    }
    let mut copy = a.clone();
    let (mut first, mut changed, mut cloned) = ([0.0f32; 1024], [0.0f32; 1024], [0.0f32; 1024]);
    a.render(&mut first, 1.0);
    b.render(&mut changed, 1.0);
    copy.render(&mut cloned, 1.0);
    assert!(first.iter().any(|x| x.abs() > 1e-9));
    assert!(first.iter().chain(&changed).all(|x| x.is_finite()));
    assert_eq!(first, cloned);
    assert_ne!(first, changed);
    assert_eq!(a.ins.materials(), copy.ins.materials());
    assert_eq!(a.ins.materials().unwrap().source_packs().len(), 3);
}

#[test]
fn g3_hihat_declared_striker_overrides_default_tip_and_survives_overlapping_impacts() {
    let bronze = pack("hi-hat bronze", 8800.0, 110e9, Some(0.34));
    let stick = pack("hi-hat striker", 800.0, 12e9, Some(0.3));
    // The existing binding declares a 5 mm striker, distinct from the 4 mm default.
    let material = binding(&bronze, &bronze, &stick);
    let coefficients = |law| {
        let Law::Power { k, alpha, mu } = law;
        (k, alpha, mu)
    };
    let expected = coefficients(material.impact_law());
    assert_ne!(expected, coefficients(kit::hertz_stick(0.004, 110e9, 0.34)));
    for name in ["hihat", "hihat-open", "hihat-closed"] {
        let mut player = live::Live::with_materials_record(
            name, 7.0, "293.15 101325 0", material.clone(),
        ).unwrap();
        assert_eq!(coefficients(player.ins.contacts.last().unwrap().law), expected, "{name}");
        let before = player.ins.bodies.len();
        player.strike(0.85 * player.radius, 0.0, 2.5);
        player.strike(0.8 * player.radius, 0.0, 1.5);
        assert_eq!(player.ins.bodies.len(), before + 1, "{name}");
        assert_eq!(coefficients(player.ins.contacts.last().unwrap().law), expected, "{name}");
        near(player.ins.bodies.last().unwrap().mass[0], material.striker_mass_kg());
        let copy = player.clone();
        assert_eq!(coefficients(copy.ins.contacts.last().unwrap().law), expected, "{name}");
        assert_eq!(copy.ins.materials(), player.ins.materials());
    }
}

#[test]
fn g0_material_pack_admission_refuses_incomplete_out_of_domain_and_malformed_sources() {
    let film = pack("complete", 1390.0, 4e9, Some(0.38)).to_bytes();
    let missing = pack("no poisson claim", 1390.0, 4e9, None).to_bytes();
    let admit = |primary: &[u8], axis, temperature| {
        KitMaterials::from_packs_at_temperature(
            primary,
            &[],
            &film,
            axis,
            temperature,
            9e-6,
            0.005,
            0.05,
        )
    };
    assert_eq!(
        admit(&film, "T", 293.15).unwrap().primary(),
        admit(&film, "T", 293.15).unwrap().secondary()
    );
    assert!(admit(&missing, "T", 293.15).is_err());
    assert!(admit(&film, "wrong_axis", 293.15).is_err());
    for temperature in [0.0, -1.0, f64::NAN, 600.0] {
        assert!(admit(&film, "T", temperature).is_err());
    }
    assert!(admit(b"not a material card", "T", 293.15).is_err());
    let mut trailing = film.clone();
    trailing.push(0);
    assert!(admit(&trailing, "T", 293.15).is_err());
    assert!(
        KitMaterials::from_packs_at_temperature(&film, &[], &film, "T", 293.15, 0.0, 0.005, 0.05)
            .is_err()
    );
}

fn viscous_binding(source: &NormalizedMaterialCardPack, angle: f64) -> KitMaterials {
    let striker = pack("viscous-test striker", 800.0, 12e9, Some(0.3)).to_bytes();
    KitMaterials::from_packs_with_bending_loss(
        &source.to_bytes(),
        &[],
        &striker,
        "T",
        293.15,
        9e-6,
        0.005,
        0.05,
        "frequency",
        1000.0,
        [angle, 0.0],
    )
    .unwrap()
}

fn viscous_binding_at(
    source: &NormalizedMaterialCardPack,
    point: &fs_matdb::QueryPoint,
) -> Result<KitMaterials, String> {
    use fs_material::plane_stress_viscosity::{MaterialPlane, PLANE_STRESS_VISCOSITY_PROPERTIES};
    use fs_material::state_point::{
        MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
        resolve_material_state_point,
    };
    let striker = pack("held-environment striker", 800.0, 12e9, Some(0.3)).to_bytes();
    let materials = KitMaterials::from_card_packs(
        &source.to_bytes(), &[], &striker, point, 9e-6, 0.005, 0.05,
    )?;
    let requirements = PLANE_STRESS_VISCOSITY_PROPERTIES.iter().map(|name| {
        ScalarPropertyRequirement::try_new(*name, DynViscosity::DIMS, ScalarAdmissibility::Finite)
    }).collect::<Result<Vec<_>, _>>().map_err(|error| error.to_string())?;
    let state = resolve_material_state_point(
        source.card(), point, &requirements, MaterialPropertySelection::SingleClaimOnly,
    ).map_err(|error| error.to_string())?;
    let law = PlaneStressViscosity::from_material(
        state, MaterialPlane::Axes12, PLANE_STRESS_VISCOSITY_PROPERTIES,
    ).map_err(|error| error.to_string())?;
    materials.with_bending_viscosity(law.clone(), law, [0.0; 2])
}

fn held_environment_point(kind: QuantityKind, value: f64) -> fs_matdb::QueryPoint {
    materials::temperature_frequency_point("T", 293.15, "frequency", 1000.0).unwrap()
        .with_quantity(
            "material_environment",
            QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static)),
            value,
        ).unwrap()
}

#[test]
fn g1_g3_held_material_pressure_reaches_plate_operators_and_live_pressure() {
    let source = manufactured_pack(
        "held-pressure film", 1390.0, 4e9, Some(0.38),
        Some(([1e6, 1e6, 4e5, 2e5, 0.0, 0.0], (0.0, 1e6), false)),
        &[], Some(QuantityKind::Pressure),
    );
    let striker = pack("pressure ingress striker", 800.0, 12e9, Some(0.3)).to_bytes();
    let point = materials::temperature_frequency_point("T", 293.15, "frequency", 1000.0).unwrap();
    let bind = |pressure| {
        let environment = [("material_environment".into(), pressure)];
        KitMaterials::from_card_packs_with_held_environment(
            &source.to_bytes(), &[], &striker, &point, [&environment, &environment, &[]],
            9e-6, 0.005, 0.05,
        ).unwrap().with_card_bending_viscosity([0.0; 2]).unwrap()
    };
    let low = bind(100_000.0);
    let high = bind(200_000.0);
    assert_eq!(low.primary().resolved().card_identity(), high.primary().resolved().card_identity());
    assert_ne!(low.primary().resolved().identity(), high.primary().resolved().identity());
    let modulus = high.primary().resolved().property("young_modulus").unwrap();
    assert_eq!(modulus.source_axes(), &[("material_environment".into(), Pressure::DIMS)]);
    assert!(matches!(modulus.answer().receipt.decision, fs_matdb::EvaluationDecision::ExactTabulated { .. }));

    // Only the declared material state changes. Geometry, supports, tension,
    // gas, forcing and the independently prescribed viscous tensor stay fixed.
    let mut a = viscous_plate(&low, Edge::Clamped);
    let mut b = viscous_plate(&high, Edge::Clamped);
    assert_eq!(a.xy, b.xy);
    assert_eq!(a.tension, b.tension);
    for (&original, &changed) in a.mass.iter().zip(&b.mass) {
        near(changed, 1.25 * original);
    }
    near(b.max_rate2(), 0.4 * a.max_rate2());
    assert_eq!(a.viscosity.as_ref().unwrap().c.val, b.viscosity.as_ref().unwrap().c.val);

    let mut original = live::Live::with_materials_record("kick", 6.0, "293.15 101325 0", low)
        .unwrap();
    let mut changed = live::Live::with_materials_record("kick", 6.0, "293.15 101325 0", high)
        .unwrap();
    assert_eq!(original.ins.gas, changed.ins.gas);
    assert!(impact_k(&changed.ins) < impact_k(&original.ins));
    for player in [&mut original, &mut changed] {
        player.strike(0.03, 0.01, 1.0);
    }
    let (mut first, mut second) = ([0.0; 2048], [0.0; 2048]);
    original.render(&mut first, 1.0);
    changed.render(&mut second, 1.0);
    assert!(first.iter().chain(&second).all(|value| value.is_finite()));
    assert!(first.iter().any(|value| value.abs() > 1e-9));
    assert_ne!(first, second);
    assert!(original.ins.bodies[0].bending_loss_dissipated_j() > 0.0);
    assert!(changed.ins.bodies[0].bending_loss_dissipated_j() > 0.0);
}

#[test]
fn g1_material_environment_ingress_preserves_independent_surface_and_striker_queries() {
    let source = manufactured_pack(
        "independent pressure sources", 1390.0, 4e9, Some(0.38),
        Some(([1e6, 1e6, 4e5, 2e5, 0.0, 0.0], (0.0, 1e6), false)),
        &[], Some(QuantityKind::Pressure),
    ).to_bytes();
    let point = materials::temperature_frequency_point("T", 293.15, "frequency", 1000.0).unwrap();
    let primary = [("material_environment".into(), 100_000.0)];
    let secondary = [("material_environment".into(), 200_000.0)];
    let striker = [("material_environment".into(), 150_000.0)];
    let materials = KitMaterials::from_card_packs_with_held_environment(
        &source, &[], &source, &point, [&primary, &secondary, &striker], 9e-6, 0.005, 0.05,
    ).unwrap().with_card_bending_viscosity([0.2, -0.1]).unwrap();
    near(materials.primary().density_kg_m3(), 1390.0);
    near(materials.secondary().density_kg_m3(), 1.25 * 1390.0);
    near(materials.striker_mass_kg(), 1.125 * 1390.0 * 9e-6);
    near(materials.primary().young_modulus_pa(), 4e9);
    near(materials.secondary().young_modulus_pa(), 2e9);
    near(materials.striker().young_modulus_pa(), 3e9);
    let Law::Power { k, .. } = materials.impact_law();
    let reduced_modulus = 1.0 / ((1.0 - 0.38 * 0.38) * (1.0 / 3e9 + 1.0 / 4e9));
    near(k, (4.0 / 3.0) * reduced_modulus * 0.005_f64.sqrt());
    for (elastic, (loss, _)) in [
        (materials.primary(), materials.primary_bending_loss().unwrap()),
        (materials.secondary(), materials.secondary_bending_loss().unwrap()),
    ] {
        assert_eq!(loss.source().query(), elastic.resolved().query());
        assert_eq!(elastic.resolved().axis_quantities().get("material_environment"),
            Some(&QuantitySpec::semantic(SemanticType::new(QuantityKind::Pressure, ValueForm::Static))));
    }
    assert_eq!(materials.primary().resolved().card_identity(), materials.secondary().resolved().card_identity());
    assert_ne!(materials.primary().resolved().identity(), materials.secondary().resolved().identity());

    // Reusing a card does not fill a missing state from a different solid or gas.
    let missing = KitMaterials::from_card_packs_with_held_environment(
        &source, &[], &source, &point, [&primary, &[], &striker], 9e-6, 0.005, 0.05,
    ).unwrap_err();
    assert!(missing.contains("secondary material"), "{missing}");
    for environment in [
        vec![("T".into(), 300.0)], vec![("absent".into(), 1.0)],
        vec![("material_environment".into(), 300_000.0)],
        vec![("material_environment".into(), 100_000.0); 2],
    ] {
        assert!(KitMaterials::from_card_packs_with_held_environment(
            &source, &[], &source, &point, [&environment, &secondary, &striker], 9e-6, 0.005, 0.05,
        ).is_err());
    }
    let stress = manufactured_pack("unowned stress", 1390.0, 4e9, Some(0.38), None, &[], Some(QuantityKind::Stress)).to_bytes();
    assert!(KitMaterials::from_card_packs_with_held_environment(
        &stress, &[], &source, &point, [&primary, &secondary, &striker], 9e-6, 0.005, 0.05,
    ).unwrap_err().contains("static pressure, composition, moisture or concentration"));
}

#[test]
fn g0_held_material_environment_keeps_dynamic_axes_and_clock_limits() {
    let make = |kind, band| manufactured_pack(
        "environment admission", 1390.0, 4e9, Some(0.38),
        Some(([1e6, 1e6, 4e5, 2e5, 0.0, 0.0], band, false)), &[], Some(kind),
    );
    // Stress has the same dimensions as pressure, but cannot be frozen while
    // this mechanical owner evolves stress. The shared viscosity is constant;
    // it is the elastic source dependence that must refuse here.
    let stress = make(QuantityKind::Stress, (0.0, 1e6));
    let error = viscous_binding_at(&stress, &held_environment_point(QuantityKind::Stress, 150_000.0))
        .unwrap_err();
    assert!(error.contains("held environment"), "{error}");
    for band in [(100.0, 1e6), (0.0, 2000.0)] {
        let source = make(QuantityKind::Pressure, band);
        let material = viscous_binding_at(
            &source, &held_environment_point(QuantityKind::Pressure, 150_000.0),
        ).unwrap();
        assert!(material.validate_bending_loss_clock(48_000.0).is_err());
    }
    let low = viscous_binding_at(
        &make(QuantityKind::Pressure, (0.0, 1e6)),
        &held_environment_point(QuantityKind::Pressure, 100_000.0),
    ).unwrap();
    let high = viscous_binding_at(
        &make(QuantityKind::Pressure, (0.0, 1e6)),
        &held_environment_point(QuantityKind::Pressure, 200_000.0),
    ).unwrap();
    let (foreign, _) = high.primary_bending_loss().unwrap();
    assert!(low.with_bending_viscosity(foreign.clone(), foreign.clone(), [0.0; 2]).is_err());
}

fn viscous_plate(materials: &KitMaterials, edge: Edge) -> Body {
    let (law, angle) = materials.primary_bending_loss().unwrap();
    Body::plate_with_viscosity(
        "material-loss plate",
        &PlateSpec {
            radius: 0.06,
            hole: 0.0,
            grid: 0.012,
            edge,
            thickness: &|_| 0.001,
            rest_height: &|_| 0.0,
            young: materials.primary().young_modulus_pa(),
            poisson: materials.primary().poisson_ratio(),
            density: materials.primary().density_kg_m3(),
            tension: 0.0,
            bending: true,
            nonlinear: Nonlinear::None,
            t60: [(500.0, 0.2), (10000.0, 0.1)],
            support: None,
            muffle: None,
        },
        law,
        angle,
    )
    .unwrap()
}

#[test]
fn g1_bending_viscosity_has_the_sourced_tensor_power_and_physical_orientation() {
    let source = pack_with_viscosity(
        "anisotropic reduced viscosity",
        1390.0,
        4e9,
        Some(0.3),
        Some(([4e4, 7e4, 3e4, 1e4, 5e3, -4e3], (0.0, 1e6), false)),
    );
    for angle in [0.0, PI / 2.0] {
        let materials = viscous_binding(&source, angle);
        let body = viscous_plate(&materials, Edge::Free);
        assert_eq!(
            body.loss(),
            (0.0, 0.0),
            "source loss replaces the T60 prescription"
        );
        let v: Vec<f64> = body
            .xy
            .iter()
            .map(|[x, y]| 0.2 * x * x - 0.35 * y * y + 0.6 * x * y)
            .collect();
        let law = &body.viscosity.as_ref().unwrap().source;
        let local_curvature = if angle == 0.0 {
            [0.4, -0.7, 1.2]
        } else {
            [-0.7, 0.4, -1.2]
        };
        let (_, power_density) = law.stress_and_power(local_curvature).unwrap();
        let root = &body.viscosity.as_ref().unwrap().root;
        let points = root.ptr.windows(2).filter(|p| p[0] != p[1]).count() / BENDING_ROOT_ROWS_PER_NODE;
        let expected = power_density * 0.001_f64.powi(3) / 12.0 * points as f64 * body.h.powi(2);
        let mut rates = vec![0.0; root.n];
        root.mul_add(&v, 1.0, &mut rates);
        near(dot(&rates, &rates), expected);
        near(body.viscosity.as_ref().unwrap().c.quad(&v), expected);
    }
}

#[test]
fn g0_substeps_check_the_candidate_band_before_changing_the_clock() {
    let source = pack_with_viscosity(
        "band-limited plate", 1390.0, 4e9, Some(0.3),
        Some(([8e4, 6e4, 3e4, 1e4, 4e3, -3e3], (0.0, 2e5), false)),
    );
    let mut ins = Instrument::new(48_000.0);
    ins.add(viscous_plate(&viscous_binding(&source, 0.23), Edge::Clamped));
    ins.validate_bending_loss_clock().unwrap();
    // The source uses cyclic Hz. The 192 kHz Nyquist fits, 384 kHz does not.
    assert_eq!(ins.select_substeps(48_000.0, &[8, 16], 0.6).unwrap(), 8);
    let error = ins.select_substeps(48_000.0, &[16], 0.6).unwrap_err();
    assert!(error.contains("Nyquist 384000 Hz"), "{error}");
    assert_eq!(ins.rate, 48_000.0);
}

#[test]
fn g0_centered_material_dissipation_closes_the_actual_staggered_energy() {
    let source = pack_with_viscosity(
        "passive viscosity",
        1390.0,
        4e9,
        Some(0.3),
        Some(([8e4, 6e4, 3e4, 1e4, 4e3, -3e3], (0.0, 1e6), false)),
    );
    let mut body = viscous_plate(&viscous_binding(&source, 0.23), Edge::Clamped);
    for (i, p) in body.xy.iter().enumerate() {
        body.w[i] = 1e-5 * (1.0 - (p[0] * p[0] + p[1] * p[1]) / 0.06_f64.powi(2)).powi(2);
        body.wp[i] = body.w[i];
    }
    body.sync();
    let mut ins = Instrument::new(384000.0);
    ins.add(body);
    ins.validate_bending_loss_clock().unwrap();
    assert!(ins.stability().0 < 0.6);
    let initial = ins.bodies[0].discrete_energy(ins.k());
    let mut previous = initial;
    for _ in 0..512 {
        ins.step(&mut []);
        let body = &ins.bodies[0];
        let energy = body.discrete_energy(ins.k());
        assert!(body.viscosity.as_ref().unwrap().last_j >= 0.0);
        assert!(energy <= previous + 2e-12 * initial);
        assert!((energy + body.bending_loss_dissipated_j() - initial).abs() < 2e-10 * initial);
        previous = energy;
    }
    assert!(ins.bodies[0].bending_loss_dissipated_j() > initial * 0.01);
    let mut copy = ins.clone();
    for _ in 0..64 {
        ins.step(&mut []);
        copy.step(&mut []);
    }
    assert_eq!(ins.bodies[0].w, copy.bodies[0].w);
    assert_eq!(
        ins.bodies[0].bending_loss_dissipated_j(),
        copy.bodies[0].bending_loss_dissipated_j()
    );
}

#[test]
fn g1_kelvin_voigt_bending_converges_to_the_analytic_damped_mode() {
    let (young, nu, tau) = (4e9, 0.3, 2e-5);
    let eta = tau * young / (1.0 - nu * nu);
    let source = pack_with_viscosity(
        "proportional manufactured viscosity",
        1390.0,
        young,
        Some(nu),
        Some((
            [eta, eta, eta * (1.0 - nu) / 2.0, eta * nu, 0.0, 0.0],
            (0.0, 1e7),
            false,
        )),
    );
    let body = viscous_plate(&viscous_binding(&source, 0.0), Edge::Clamped);
    // A reference eigenvector of the actual elastic grid; the independent
    // time solution is q'' + tau*lambda*q' + lambda*q=0, not another stepper.
    let mut mode: Vec<f64> = (0..body.n)
        .map(|i| ((i * 17 % 13) as f64 - 6.0) / 6.0)
        .collect();
    for _ in 0..700 {
        let mut next = vec![0.0; body.n];
        body.stiff.mul_add(&mode, 1.0, &mut next);
        for (v, m) in next.iter_mut().zip(&body.mass) {
            *v /= m;
        }
        let norm = dot(&next, &next).sqrt();
        for v in &mut next {
            *v /= norm;
        }
        mode = next;
    }
    let modal_mass = body
        .mass
        .iter()
        .zip(&mode)
        .map(|(m, v)| m * v * v)
        .sum::<f64>();
    let lambda = body.stiff.quad(&mode) / modal_mass;
    near(
        body.viscosity.as_ref().unwrap().c.quad(&mode) / modal_mass,
        tau * lambda,
    );
    let gamma = tau * lambda / 2.0;
    let omega = (lambda - gamma * gamma).sqrt();
    assert!(omega.is_finite() && omega > 0.0);
    let exact =
        |t: f64| (-gamma * t).exp() * ((omega * t).cos() + gamma / omega * (omega * t).sin());
    let end = PI / (2.0 * lambda.sqrt());
    let mut errors = Vec::new();
    for steps in [40, 80, 160] {
        let k = end / steps as f64;
        let mut ins = Instrument::new(1.0 / k);
        let mut b = body.clone();
        for (i, v) in mode.iter().enumerate() {
            b.w[i] = *v;
            b.wp[i] = *v * exact(-k);
        }
        b.sync();
        ins.add(b);
        ins.validate_bending_loss_clock().unwrap();
        assert!(ins.stability().0 < 0.6);
        for _ in 0..steps {
            ins.step(&mut []);
        }
        let amplitude = ins.bodies[0]
            .w
            .iter()
            .zip(&mode)
            .zip(&body.mass)
            .map(|((w, v), m)| w * v * m)
            .sum::<f64>()
            / modal_mass;
        errors.push((amplitude - exact(end)).abs());
    }
    for pair in errors.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(
            (1.8..2.2).contains(&ratio),
            "backward viscous velocity is first-order: {errors:?}"
        );
    }
}

#[test]
fn g3_source_loss_changes_live_pressure_without_preset_decay_or_hidden_fallback() {
    let values = [1e6, 1e6, 4e5, 2e5, 0.0, 0.0];
    let source = pack_with_viscosity(
        "live loss",
        1390.0,
        4e9,
        Some(0.38),
        Some((values, (0.0, 1e6), false)),
    );
    let changed = pack_with_viscosity(
        "live doubled loss",
        1390.0,
        4e9,
        Some(0.38),
        Some((values.map(|v| 2.0 * v), (0.0, 1e6), false)),
    );
    let make = |source| {
        live::Live::with_materials_record(
            "kick",
            6.0,
            "293.15 101325 0",
            viscous_binding(source, 0.0),
        )
        .unwrap()
    };
    let mut a = make(&source);
    let mut b = make(&changed);
    assert_eq!(a.ins.bodies[0].mass, b.ins.bodies[0].mass);
    assert_eq!(a.ins.bodies[0].stiff.val, b.ins.bodies[0].stiff.val);
    assert_eq!(a.ins.bodies[0].s1, 0.0);
    assert_eq!(b.ins.bodies[0].s1, 0.0);
    // Air loading does not depend on the film-loss source: the sourced route
    // carries the head radiation too.
    assert!(a.ins.bodies[0].head_radiation().is_some());
    for player in [&mut a, &mut b] {
        player.strike(0.03, 0.01, 1.0);
    }
    let mut copy = a.clone();
    let (mut pa, mut pb, mut pc) = ([0.0; 2048], [0.0; 2048], [0.0; 2048]);
    a.render(&mut pa, 1.0);
    b.render(&mut pb, 1.0);
    copy.render(&mut pc, 1.0);
    assert!(pa.iter().chain(&pb).all(|x| x.is_finite()));
    assert!(pa.iter().any(|x| x.abs() > 1e-9));
    assert_ne!(pa, pb);
    assert_eq!(pa, pc);
    assert!(a.ins.bodies[0].bending_loss_dissipated_j() > 0.0);
    assert_eq!(
        a.ins.bodies[0].bending_loss_dissipated_j(),
        copy.ins.bodies[0].bending_loss_dissipated_j()
    );

    let zero = pack_with_viscosity(
        "explicit zero loss",
        1390.0,
        4e9,
        Some(0.3),
        Some(([0.0; 6], (0.0, 1e6), false)),
    );
    assert_eq!(
        viscous_plate(&viscous_binding(&zero, 0.0), Edge::Clamped).loss(),
        (0.0, 0.0)
    );
    for (band, curve) in [
        ((100.0, 1e6), false),
        ((0.0, 2000.0), false),
        ((0.0, 1e6), true),
    ] {
        let unsupported = pack_with_viscosity(
            "unsupported loss domain",
            1390.0,
            4e9,
            Some(0.3),
            Some((values, band, curve)),
        );
        let bytes = unsupported.to_bytes();
        let result = KitMaterials::from_packs_with_bending_loss(
            &bytes,
            &[],
            &bytes,
            "T",
            293.15,
            9e-6,
            0.005,
            0.05,
            "frequency",
            1000.0,
            [0.0; 2],
        )
        .and_then(|m| live::Live::with_materials_record("kick", 6.0, "293.15 101325 0", m));
        assert!(result.is_err());
    }
}

#[test]
fn g0_source_viscosity_participates_in_the_real_kit_clock_admission() {
    let source = |name, values| {
        pack_with_viscosity(
            name,
            1390.0,
            4e9,
            Some(0.3),
            Some((values, (0.0, 1e7), false)),
        )
    };
    let zero = source("clock zero loss", [0.0; 6]);
    let too_stiff = source(
        "clock excessive viscosity",
        [1e15, 1e15, 4e14, 2e14, 0.0, 0.0],
    );
    let mut spec = kit::kick();
    spec.grid *= 8.0;
    let admitted =
        kit::drum_with_materials(&spec, &[], standard_gas(), &viscous_binding(&zero, 0.0)).unwrap();
    assert_eq!(admitted.oversample, spec.oversample);
    // Identical inertia, elasticity, geometry and source band. The enormous
    // viscosity alone exceeds every supported clock; silently retaining the
    // old T60 or checking elastic CFL alone would incorrectly admit this kit.
    let result = kit::drum_with_materials(
        &spec,
        &[],
        standard_gas(),
        &viscous_binding(&too_stiff, 0.0),
    );
    let error = result.err().expect("excessive viscosity must refuse every supported clock");
    assert!(error.contains("material bending viscosity"), "{error}");
    assert!(error.contains("32x oversampling"), "{error}");
}

#[test]
fn g3_ported_drum_keeps_the_same_opening_across_film_loss_laws() {
    let film = pack("declared film", 1390.0, 4e9, Some(0.38));
    let stick = pack("declared striker", 800.0, 12e9, Some(0.3));
    let viscous = pack_with_viscosity(
        "film with bending loss",
        1390.0,
        4e9,
        Some(0.38),
        Some(([1.0, 1.0, 0.4, 0.2, 0.0, 0.0], (0.0, 1e7), false)),
    );
    let mut spec = kit::kick();
    spec.grid *= 6.0;
    spec.port = Some(0.045);
    let reference = kit::drum(&spec, &[]).unwrap();
    for cards in [binding(&film, &film, &stick), viscous_binding(&viscous, 0.0)] {
        let mut piece = kit::drum_with_materials(&spec, &[], standard_gas(), &cards).unwrap();
        let head = &piece.instrument.bodies[1];
        let port = piece.instrument.cavities[0].port.as_ref().unwrap();
        assert!(head.node_at(port.pos[0], port.pos[1]).is_none());
        assert_eq!(head.xy, reference.instrument.bodies[1].xy);
        assert!(head.head_radiation.is_some());
        let mut output = vec![0.0; piece.instrument.mics.len()];
        piece.instrument.try_step(&mut output).unwrap();
    }
}

#[test]
fn g0_imported_head_films_without_a_loss_claim_refuse_by_name_instead_of_keeping_the_fitted_t60() {
    let film = pack("film card without loss", 1390.0, 4e9, Some(0.38)).to_bytes();
    let stick = pack("striker card", 800.0, 12e9, Some(0.3)).to_bytes();
    let undeclared =
        KitMaterials::from_packs_at_temperature(&film, &[], &stick, "T", 293.15, 9e-6, 0.005, 0.05)
            .unwrap();
    assert!(!undeclared.film_loss_is_stated_unknown());
    assert!(
        undeclared
            .info_json()
            .contains("\"filmLossStatedUnknown\":null")
    );
    let mut spec = kit::kick();
    spec.grid *= 6.0;
    assert_eq!(
        kit::drum_with_materials(&spec, &[], standard_gas(), &undeclared)
            .err()
            .as_deref(),
        Some(FILM_LOSS_REFUSAL)
    );
    for piece in ["kick", "snare", "snare-off", "tom-12", "tom-14"] {
        let live =
            live::Live::with_materials_record(piece, 8.0, "293.15 101325 0", undeclared.clone());
        assert_eq!(live.err().as_deref(), Some(FILM_LOSS_REFUSAL), "{piece}");
    }
    // Cymbal and hi-hat loss is a separate bead: the same binding still builds them.
    assert!(live::Live::with_materials_record("crash", 8.0, "293.15 101325 0", undeclared).is_ok());

    // A sourced bending law and the declaration exclude each other in either order.
    let source = pack_with_viscosity(
        "film card with loss",
        1390.0,
        4e9,
        Some(0.38),
        Some(([1e4, 1e4, 4e3, 2e3, 0.0, 0.0], (0.0, 1e7), false)),
    );
    let viscous = viscous_binding(&source, 0.0);
    assert!(viscous.clone().with_stated_unknown_film_loss().is_err());
    let (law, angle) = viscous.primary_bending_loss().unwrap();
    let declared = KitMaterials::from_packs_at_temperature(
        &source.to_bytes(),
        &[],
        &stick,
        "T",
        293.15,
        9e-6,
        0.005,
        0.05,
    )
    .and_then(KitMaterials::with_stated_unknown_film_loss)
    .unwrap();
    assert!(matches!(
        declared.with_bending_viscosity(law.clone(), law.clone(), [angle; 2]),
        Err(error) if error.contains("exclusive")
    ));
}

#[test]
fn g1_a_stated_unknown_film_loss_is_zero_surface_loss_with_its_receipt_and_the_declared_muffle() {
    let film = pack("declared film", 1390.0, 4e9, Some(0.38));
    let stick = pack("declared striker", 800.0, 12e9, Some(0.3));
    let declared = binding(&film, &film, &stick);
    assert!(declared.film_loss_is_stated_unknown());
    assert!(declared.info_json().contains(&format!(
        "\"filmLossStatedUnknown\":\"{FILM_LOSS_STATED_UNKNOWN_RECEIPT}\""
    )));
    // The kick declares a muffle on both heads; its dashpot is not film loss.
    let mut spec = kit::kick();
    spec.grid *= 6.0;
    let piece = kit::drum_with_materials(&spec, &[], standard_gas(), &declared).unwrap();
    assert!(
        piece
            .notes
            .iter()
            .any(|note| note == FILM_LOSS_STATED_UNKNOWN_RECEIPT)
    );
    // The preset's Mylar has this card's density and elasticity, so the two
    // builds differ only in the recording-fitted loss the declaration withholds.
    let preset = kit::drum_with_gas(&spec, &[], standard_gas()).unwrap();
    assert!(
        preset
            .notes
            .iter()
            .all(|note| note != FILM_LOSS_STATED_UNKNOWN_RECEIPT)
    );
    for head in 0..2 {
        let (body, fitted) = (
            &piece.instrument.bodies[head],
            &preset.instrument.bodies[head],
        );
        assert_eq!(body.mass, fitted.mass);
        assert_eq!(body.stiff.val, fitted.stiff.val);
        assert_eq!(body.loss(), (0.0, 0.0));
        assert_ne!(fitted.loss(), (0.0, 0.0));
        let floor = fitted.loss().0;
        for (s, f) in body.s0.iter().zip(&fitted.s0) {
            assert!(
                (s - (f - floor)).abs() <= 1e-12 * f,
                "{s} against {f} - {floor}"
            );
        }
        assert!(
            body.s0.iter().any(|&s| s > 0.0),
            "the muffle dashpot remains"
        );
        // The withheld fit is replaced by the baked exterior load, not by nothing.
        assert!(body.head_radiation().is_some());
        assert!(fitted.head_radiation().is_none());
    }
    for label in ["batter head radiation:", "resonant head radiation:"] {
        assert!(
            piece.notes.iter().any(|note| note.starts_with(label)),
            "{label}"
        );
    }
    let mut live =
        live::Live::with_materials_record("tom-12", 8.0, "293.15 101325 0", declared).unwrap();
    live.strike(0.03, 0.01, 1.0);
    let mut out = [0.0f32; 1024];
    live.render(&mut out, 1.0);
    assert!(out.iter().all(|x| x.is_finite()) && out.iter().any(|x| x.abs() > 1e-9));
}

/// The head-film card compiled from data/matdb/seed-v1/head-film-pet-mylar-dupont-matsuzawa1959.
const HEAD_FILM: &[u8] =
    include_bytes!("../packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");

#[test]
fn g1_the_sourced_head_film_card_supplies_density_and_modulus_and_claims_no_loss() {
    let stick = pack("film-card striker", 800.0, 12e9, Some(0.3)).to_bytes();
    let at = |temperature| {
        KitMaterials::from_packs_at_temperature(
            HEAD_FILM,
            &[],
            &stick,
            "T",
            temperature,
            9e-6,
            0.005,
            0.05,
        )
    };
    let film = at(293.15).unwrap();
    near(film.primary().density_kg_m3(), 1390.0);
    near(film.primary().young_modulus_pa(), 4903.325e6);
    // The isotropic reduction and its directional spread are stated, then
    // the (isotropic) striker tip with the Hertz half-space caveat.
    let notes = film.isotropic_reduction_notes();
    assert_eq!(
        notes[..2],
        ["batter", "resonant"].map(|label| format!(
            "isotropic {label} head: E = mean(MD, TD) = 4903.3 MPa; MD/TD = 4805.3 / 5001.4 MPa (+/- 2.0 %)"
        ))
    );
    assert_eq!(
        notes[2..],
        [format!(
            "striker tip: isotropic, E / (1 - nu^2) = 13.187 GPa, E* on the batter film 3.995 GPa; {HERTZ_HALF_SPACE_CAVEAT}"
        )]
    );
    near(film.primary().poisson_ratio(), 0.38);
    // The datasheet states no test temperature; the card admits 20 to 23 C only.
    assert!(at(296.15).is_ok());
    for temperature in [293.0, 296.2, 288.15] {
        assert!(at(temperature).is_err(), "{temperature} K");
    }
    let loss = KitMaterials::from_packs_with_bending_loss(
        HEAD_FILM,
        &[],
        &stick,
        "T",
        293.15,
        9e-6,
        0.005,
        0.05,
        "frequency",
        1000.0,
        [0.0; 2],
    );
    assert!(loss.is_err(), "the card makes no bending-viscosity claim");
    let mut spec = kit::tom(12.0);
    spec.grid *= 6.0;
    assert_eq!(
        kit::drum_with_materials(&spec, &[], standard_gas(), &film)
            .err()
            .as_deref(),
        Some(FILM_LOSS_REFUSAL)
    );
    let declared = film.with_stated_unknown_film_loss().unwrap();
    let piece = kit::drum_with_materials(&spec, &[], standard_gas(), &declared).unwrap();
    assert!(
        piece
            .notes
            .iter()
            .any(|note| note == FILM_LOSS_STATED_UNKNOWN_RECEIPT)
    );
    assert!(
        piece
            .notes
            .iter()
            .any(|note| note.starts_with("isotropic batter head: E = mean(MD, TD)"))
    );
    assert_eq!(piece.instrument.bodies[0].loss(), (0.0, 0.0));
}

/// The stick card compiled from data/matdb/seed-v1/stick-hickory-shagbark-fpl-gtr282.
const HICKORY: &[u8] = include_bytes!("../packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk");

fn hickory_point(temperature_k: f64) -> Result<fs_matdb::QueryPoint, String> {
    crate::materials::temperature_point("T", temperature_k)?
        .with_quantity("moisture_content", QuantitySpec::dimensional(Dims::NONE), 0.12)
        .map_err(|error| error.to_string())
}

#[test]
fn g1_the_hickory_stick_card_sets_the_striker_mass_and_its_hertz_pair_with_the_film() {
    let at = |primary: &[u8], temperature| {
        KitMaterials::from_card_packs(
            primary,
            &[],
            HICKORY,
            &hickory_point(temperature)?,
            9e-6,
            0.005,
            0.05,
        )
    };
    let sticks = at(HEAD_FILM, 293.15).unwrap();
    // Table 5-3a, shagbark at 12%: SG 0.72 -> 806.4 kg/m^3; E_L = 1.1 x 14,900 MPa.
    near(sticks.striker().density_kg_m3(), 806.4);
    near(sticks.striker().young_modulus_pa(), 16_390e6);
    near(sticks.striker().poisson_ratio(), 0.371);
    near(sticks.striker_mass_kg(), 806.4 * 9e-6);
    // Ruling 6441: the card's composition-proxy elastic ratios (hardwood
    // means of Tables 5-1 and 5-2) make the tip transversely isotropic about
    // the grain, and its Hertz modulus is the axial indentation modulus.
    let e_l = 16_390e6;
    let tip = closed_form_axial_modulus(e_l, 0.05693 * e_l, 0.06657 * e_l, 0.4668, 0.518);
    near(sticks.striker_tip_modulus_pa(), tip);
    let e_star = 1.0 / (1.0 / tip + (1.0 - 0.38_f64.powi(2)) / 4_903.325e6);
    let Law::Power { k, .. } = sticks.impact_law();
    near(k, 4.0 / 3.0 * e_star * 0.005_f64.sqrt());
    // The receipt prints both ends of the bracket and the half-space caveat.
    assert_eq!(
        sticks.isotropic_reduction_notes().last().map(String::as_str),
        Some(
            format!(
                "striker tip: axial indentation modulus (Delafargue-Ulm 2004, transversely isotropic about the grain from E_L and the card's E_T/E_L, G_LT/E_L, nu_LT, nu_P) 7.245 GPa, E* on the batter film 3.200 GPa; isotropic-E_L end 19.006 GPa, E* 4.403 GPa; contact time 1.136 x the isotropic end; {HERTZ_HALF_SPACE_CAVEAT}"
            )
            .as_str()
        )
    );
    // The stick card alone admits 15 to 25 C (Table 5-15 bounds the MOE change).
    let wide = pack("wide-band film", 1390.0, 4e9, Some(0.38)).to_bytes();
    for temperature in [288.15, 298.15] {
        assert!(at(&wide, temperature).is_ok(), "{temperature} K");
    }
    for temperature in [287.9, 298.4] {
        assert!(at(&wide, temperature).is_err(), "{temperature} K");
    }
}

/// Delafargue and Ulm's M3 from the closed-form stiffnesses of a solid
/// transversely isotropic about axis 3: an oracle independent of the
/// compliance inversion in `axial_indentation_modulus`.
fn closed_form_axial_modulus(e_l: f64, e_p: f64, g_lp: f64, nu_lp: f64, nu_p: f64) -> f64 {
    let d = 1.0 - nu_p - 2.0 * nu_lp * nu_lp * e_p / e_l;
    let c11 = e_p * (1.0 - nu_lp * nu_lp * e_p / e_l) / ((1.0 + nu_p) * d);
    let (c13, c33) = (e_p * nu_lp / d, e_l * (1.0 - nu_p) / d);
    2.0 * ((c11 * c33 - c13 * c13) / c11 / (1.0 / g_lp + 2.0 / ((c11 * c33).sqrt() + c13))).sqrt()
}

#[test]
fn g1_the_axial_indentation_modulus_reduces_to_e_over_one_minus_nu_squared_when_isotropic() {
    let e = 12e9;
    for nu in [0.0, 0.25, 0.371, 0.45] {
        let m = axial_indentation_modulus(e, e, e / (2.0 * (1.0 + nu)), nu, nu).unwrap();
        near(m, e / (1.0 - nu * nu));
    }
    let e_l = 16_390e6;
    let hardwood = (0.05693 * e_l, 0.06657 * e_l, 0.4668, 0.518);
    near(
        axial_indentation_modulus(e_l, hardwood.0, hardwood.1, hardwood.2, hardwood.3).unwrap(),
        closed_form_axial_modulus(e_l, hardwood.0, hardwood.1, hardwood.2, hardwood.3),
    );
    // Constants that are not positive definite refuse.
    for (nu_lp, nu_p) in [(hardwood.2, 1.0), (5.0, hardwood.3)] {
        assert!(axial_indentation_modulus(e_l, hardwood.0, hardwood.1, nu_lp, nu_p).is_err());
    }
}

/// A striker card carries all of TIP_ANISOTROPY or none. Its isotropic values
/// (E_T = E_L, G = E / 2(1 + nu), nu_LT = nu_P = nu) reproduce the isotropic
/// Hertz pair; a partial set refuses instead of leaving the tip isotropic.
#[test]
fn g1_a_striker_tip_takes_all_four_anisotropy_claims_or_none() {
    let film = pack("tip film", 1390.0, 4.9e9, Some(0.38));
    let nu = 0.3;
    let striker = |claims: &[(&str, f64)]| {
        manufactured_pack("tip striker", 800.0, 12e9, Some(nu), None, claims, None)
    };
    let isotropic = [1.0, 1.0 / (2.0 * (1.0 + nu)), nu, nu];
    let claims: Vec<_> = TIP_ANISOTROPY.into_iter().zip(isotropic).collect();
    let plain = binding(&film, &film, &striker(&[]));
    let limit = binding(&film, &film, &striker(&claims));
    let Law::Power { k: k_plain, .. } = plain.impact_law();
    let Law::Power { k: k_limit, .. } = limit.impact_law();
    near(k_limit, k_plain);
    near(limit.striker_tip_modulus_pa(), 12e9 / (1.0 - nu * nu));
    assert!(plain.isotropic_reduction_notes()[0].starts_with("striker tip: isotropic"));
    assert!(
        limit.isotropic_reduction_notes()[0].starts_with("striker tip: axial indentation modulus")
    );
    let bind = |claims: &[(&str, f64)]| {
        KitMaterials::from_packs_at_temperature(
            &film.to_bytes(),
            &[],
            &striker(claims).to_bytes(),
            "T",
            293.15,
            9e-6,
            0.005,
            0.05,
        )
    };
    for missing in 0..4 {
        let mut partial = claims.clone();
        partial.remove(missing);
        let refused = bind(&partial).err();
        assert!(
            refused
                .as_deref()
                .is_some_and(|e| e.contains("only part of")),
            "{missing}: {refused:?}"
        );
    }
    let mut singular = claims.clone();
    singular[3].1 = 1.0;
    assert!(bind(&singular).is_err());
}

/// Ruling 6433 (b): on the card route the kick keeps its preset felt beater,
/// whose receipt replaces the card striker's tip note; the same spec through
/// `drum_with_materials` strikes with the card's hickory sphere.
#[test]
fn g1_the_card_built_kick_keeps_its_preset_beater_and_says_so() {
    let cards = KitMaterials::from_card_packs(
        HEAD_FILM,
        &[],
        HICKORY,
        &hickory_point(293.15).unwrap(),
        9e-6,
        0.005,
        0.05,
    )
    .and_then(KitMaterials::with_stated_unknown_film_loss)
    .unwrap();
    let mut spec = kit::kick();
    spec.grid *= 4.0;
    let striker = |piece: &kit::Piece| {
        let body = piece
            .instrument
            .bodies
            .iter()
            .find(|b| b.name == "striker")
            .unwrap();
        (body.mass[0], impact_k(&piece.instrument))
    };
    let kick = kit::kick_with_materials(&spec, &[], standard_gas(), &cards).unwrap();
    let (mass, Law::Power { k, .. }, _) = spec.striker;
    assert_eq!(striker(&kick), (mass, k));
    assert!(
        kick.notes
            .iter()
            .any(|note| note == kit::KICK_BEATER_PRESET_RECEIPT)
    );
    assert!(
        !kick
            .notes
            .iter()
            .any(|note| note.starts_with("striker tip:"))
    );
    assert!(
        kick.notes
            .iter()
            .any(|note| note == FILM_LOSS_STATED_UNKNOWN_RECEIPT)
    );
    let sphere = kit::drum_with_materials(&spec, &[], standard_gas(), &cards).unwrap();
    let Law::Power { k: card_k, .. } = cards.impact_law();
    assert_eq!(striker(&sphere), (cards.striker_mass_kg(), card_k));
    assert!(
        sphere
            .notes
            .iter()
            .any(|note| note == &cards.striker_tip_note())
    );
    assert!(
        !sphere
            .notes
            .iter()
            .any(|note| note == kit::KICK_BEATER_PRESET_RECEIPT)
    );
}

/// .370 DONE-WHEN 4: a data-only film swap (7.5 mil -> 10 mil resonant head of
/// the 12" tom, same card, same tension) changes the computed decay in the
/// predicted direction, inside a band derived before the run.
///
/// The (1,1) shape loses energy only by radiation here (stated-unknown film
/// loss; no uniform-cavity coupling). With T60 = 13.8 (M + Ma) / R, a fixed
/// stiffness K and omega^2 = K / (M + Ma), Ma about constant at small ka and
/// R ~ omega^n: T60_thick / T60_thin = q^(1 + n/2), q = (r M1 + Ma) / (M1 + Ma).
/// r = 2.54e-4 / 1.9e-4 = 1.3368; the thin head's receipt (5d6f99ed7) gives
/// M1 = 1.769e-2 kg and Ma = 4.052e-3 kg, so q = 1.2741. n is 4 in the dipole
/// limit and bounded to [3.4, 4] at ka 0.61; bending changes K by under 0.5 %.
/// Prediction [1.923, 2.068]; with 10 % for the time-domain measurement the
/// declared band is [1.73, 2.28]. It excludes "no change" (1) and the
/// mass-only effect (1.34), and asserts the direction: thicker rings longer.
#[test]
fn g1_a_thicker_film_lengthens_the_radiation_decay_inside_its_predicted_band() {
    let materials = KitMaterials::from_card_packs(
        HEAD_FILM,
        &[],
        HICKORY,
        &hickory_point(293.15).unwrap(),
        9e-6,
        0.005,
        0.05,
    )
    .and_then(KitMaterials::with_stated_unknown_film_loss)
    .unwrap();
    let shape = crate::radiation::ModeShape::new(1, 1);
    let t60 = |thickness: f64| {
        let mut spec = kit::tom(12.0);
        spec.grid *= 4.0;
        spec.reso.thickness = thickness;
        let mut ins = kit::drum_with_materials(&spec, &[], standard_gas(), &materials)
            .unwrap()
            .instrument;
        let reso = &mut ins.bodies[1];
        for i in 0..reso.n {
            let [x, y] = reso.xy[i];
            reso.w[i] = 1e-5 * shape.value(x / spec.radius, y / spec.radius, false);
            reso.wp[i] = reso.w[i];
        }
        reso.sync();
        let k = ins.k();
        let mut out = vec![0.0; ins.mics.len()];
        let initial = ins.bodies[1].discrete_energy(k);
        let steps = (0.25 / k) as usize;
        for _ in 0..steps {
            ins.step(&mut out);
        }
        // The batter is not driven: the shape has no net volume on the grid.
        assert!(ins.bodies[0].discrete_energy(k) < 1e-9 * initial);
        let rate = -(ins.bodies[1].discrete_energy(k) / initial).ln() / (steps as f64 * k);
        2.0 * 6.907755 / rate
    };
    let (thin, thick) = (t60(1.9e-4), t60(2.54e-4));
    let ratio = thick / thin;
    assert!(
        (1.73..=2.28).contains(&ratio),
        "T60 thin {thin:.3} s, thick {thick:.3} s: ratio {ratio:.4} outside the predicted [1.73, 2.28]"
    );
}

/// The snare wires' cards as the card route ships them (crate README), each at its own state.
fn snare_wire_binding(m: KitMaterials) -> Result<KitMaterials, String> {
    let steel = include_bytes!("../packs/steel-music-wire-string-heptonstall-ligo-p1400229.fsmatpk");
    let shear = include_bytes!("../packs/music-wire-spring-moduli-fuchs-1968.fsmatpk");
    let shear_point = fs_matdb::QueryPoint::new().with("temperature", 293.0).unwrap();
    m.with_snare_wire(
        steel,
        &crate::materials::temperature_frequency_point("T", 293.15, "frequency", 1000.0).unwrap(),
        shear,
        &shear_point,
    )
}

// Eighteen strands at y = (+/-2, +/-6, ..., +/-34) mm on a 21 mm grid.
// These independent counts also cover unequal groups at the edge of the wire bed.
fn snare_scale_six_row_strands(wire: &Body) -> f64 {
    match wire.name.as_str() {
        "wire -2" | "wire 2" => 1.0,
        "wire -1" | "wire 1" => 5.0,
        "wire 0" => 6.0,
        name => panic!("unexpected snare row {name}"),
    }
}

#[test]
fn card_snare_takes_its_coils_printed_strand_count() {
    use crate::coil::{CANOPUS_VINTAGE, CANOPUS_VINTAGE_STRANDS, COIL_ENDS_NOTE};
    // Canopus prints 20 strands for its Vintage Snare Wire, the cards' coil (MB 14839); the preset
    // keeps its fitted 18, and the length and spacing stay declared.
    assert_eq!(CANOPUS_VINTAGE_STRANDS, 20);
    let preset = kit::snare();
    let card = kit::card_drum(&preset).unwrap();
    let (p, c) = (preset.wires.unwrap(), card.wires.unwrap());
    assert_eq!((p.strands, c.strands), (18, 20));
    assert_eq!(c.coil, CANOPUS_VINTAGE);
    assert_eq!((c.length, c.spacing), (p.length, p.spacing));
    assert_eq!((c.length, c.spacing), (0.36, 0.004));
    assert!(kit::card_drum(&kit::snare_wires_off()).unwrap().wires.is_none());
    assert!(card.provenance.contains("20 strands, the count Canopus prints for its Vintage Snare Wire"));
    assert!(card.provenance.contains("0.36 m length and 4 mm spacing are declared (the maker prints neither)"));
    assert!(card.provenance.contains("the per-strand 2.0 N tension and 0.25 N/m preload are kept, so the total tension and preload of the wires rise 11 % (20/18)"));
    assert_eq!((c.tension, c.preload_per_m), (2.0, 0.25));
    let mut other = kit::snare();
    other.wires = other.wires.map(|w| kit::Wires { coil: crate::coil::CoilGeometry { pitch_m: 3.0e-3, ..w.coil }, ..w });
    match kit::card_drum(&other) {
        Err(e) => assert!(e.contains("another coil than Canopus Vintage"), "{e}"),
        Ok(_) => panic!("card_drum took wires of another coil"),
    }
    assert!(!COIL_ENDS_NOTE.contains("strand count, spacing"));
    // The snare line names the count's source on the card route and calls the preset's declared.
    let film = pack("declared film", 1390.0, 4e9, Some(0.38));
    let stick = pack("declared striker", 800.0, 12e9, Some(0.3));
    let cards = snare_wire_binding(binding(&film, &film, &stick)).unwrap();
    for (mut spec, line) in [(card, "snare: 20 strands (the count Canopus prints for the coil, MB 14839) in "), (preset, "snare: 18 strands (declared) in ")] {
        spec.grid *= 6.0;
        let piece = kit::drum_with_materials(&spec, &[], standard_gas(), &cards).unwrap();
        assert_eq!(piece.notes.iter().filter(|n| n.starts_with(line)).count(), 1, "{line}");
        assert!(piece.notes.iter().any(|n| n == COIL_ENDS_NOTE));
    }
}

#[test]
fn g1_card_snare_wires_are_coils_of_the_sourced_steel_and_say_what_is_declared() {
    use crate::coil::{CANOPUS_VINTAGE, COIL_ENDS_NOTE, CoilGeometry, CoilWire};
    let film = pack("declared film", 1390.0, 4e9, Some(0.38));
    let stick = pack("declared striker", 800.0, 12e9, Some(0.3));
    let cards = snare_wire_binding(binding(&film, &film, &stick)).unwrap();
    let steel = cards.snare_wire().unwrap();
    // Independent arithmetic from the card values (Heptonstall rho 7800 kg/m^3, E 212 GPa;
    // Fuchs G 79.29 GPa) and the maker's wire 0.5 mm, outer 1.35 mm (mean 0.85), pitch 3.4 mm.
    let (d, dm, p) = (0.5e-3_f64, 0.85e-3_f64, 3.4e-3_f64);
    let alpha = (p / (PI * dm)).atan();
    let (sin, cos2) = (alpha.sin(), alpha.cos().powi(2));
    let i = PI * d.powi(4) / 64.0;
    let (bend, twist) = ((1.0 + sin * sin) / (212e9 * i), cos2 / (79.29e9 * 2.0 * i));
    let wire = CoilWire::new(&CANOPUS_VINTAGE, steel, &standard_gas()).unwrap();
    near(wire.bending_n_m2(), 2.0 * sin / (bend + twist));
    near(wire.mass_per_m(), 7800.0 * PI * d * d / 4.0 / sin);
    near(wire.wire_bending_share(), bend / (bend + twist));
    // Pulled lengthwise: per metre of coil 1/sin a of wire turns on the arm D/2.
    let arm = dm / 2.0;
    near(wire.stretch_n(), sin / (arm * arm * (cos2 / (79.29e9 * 2.0 * i) + sin * sin / (212e9 * i))));
    // A close-wound spring is the textbook's G d^4 / (8 D^3 N).
    let close = CoilGeometry { wire_diameter_m: 0.5e-3, outer_diameter_m: 8.5e-3, pitch_m: 0.6e-3, source: "a made-up spring" };
    let spring = CoilWire::new(&close, steel, &standard_gas()).unwrap().stretch_n();
    let textbook = 79.29e9 * d.powi(4) * 0.6e-3 / (8.0 * 8e-3_f64.powi(3));
    assert!((spring / textbook - 1.0).abs() < 1e-3, "{spring} N beside {textbook} N");
    // Material loss: fs-material's exact thermoelastic series of the same state, plus the card's
    // 1.4e-4 excess only inside its 8-3000 Hz band, on the wire-bending share of the mode's
    // bending energy; a pure-tension mode has none.
    let section = fs_material::section::ConcentricElasticSection::try_new(
        0.0,
        vec![fs_material::section::ConcentricMaterialLayer {
            outer_radius_m: d / 2.0,
            material: steel.steel().clone(),
        }],
    )
    .unwrap()
    .with_thermoelastic_bending()
    .unwrap();
    let (inside, outside) = (2.0 * PI * 1000.0, 2.0 * PI * 5000.0);
    let s_w = wire.wire_bending_share();
    near(
        wire.material_rate(inside, 0.4),
        0.5 * inside * 0.4 * s_w * (section.loss_tangent(inside) + 1.4e-4),
    );
    near(
        wire.material_rate(outside, 0.4),
        0.5 * outside * 0.4 * s_w * section.loss_tangent(outside),
    );
    assert_eq!(wire.material_rate(inside, 0.0), 0.0);
    let gas = wire.gas_rate(inside).unwrap();
    assert!(gas > 0.0);
    near(wire.decay_rate(inside, 0.4).unwrap(), wire.material_rate(inside, 0.4) + gas);

    let mut spec = kit::snare();
    spec.grid *= 6.0;
    let piece = kit::drum_with_materials(&spec, &[], standard_gas(), &cards).unwrap();
    let wires: Vec<&Body> = piece
        .instrument
        .bodies
        .iter()
        .filter(|b| b.name.starts_with("wire "))
        .collect();
    assert_eq!(wires.len(), 5);
    let declared = spec.wires.unwrap();
    for w in &wires {
        let copies = snare_scale_six_row_strands(w);
        assert!(w.modal.is_some(), "{} is not a coil", w.name);
        assert!(w.s0.iter().all(|&s| s == 0.0));
        for &m in &w.mass {
            near(m, copies * wire.mass_per_m() * w.h);
        }
        near(w.tension, copies * declared.tension / w.h);
        for &f in &w.bias { near(f, -copies * declared.preload_per_m * w.h); }
        // Grouping preserves each physical partial and its material/gas decay, while the
        // actual assembled mass, bending and damping operators carry all of the strands.
        for j in [1, w.n / 2, w.n] {
            let shape: Vec<f64> = (1..=w.n)
                .map(|i| (PI * (i * j) as f64 / (w.n + 1) as f64).sin()).collect();
            let modal_mass: f64 = w.mass.iter().zip(&shape).map(|(m, q)| m * q * q).sum();
            let beta2 = 4.0 / w.h.powi(2) * (PI * j as f64 / (2 * (w.n + 1)) as f64).sin().powi(2);
            let omega2 = (declared.tension * beta2 + wire.bending_n_m2() * beta2 * beta2) / wire.mass_per_m();
            let share = wire.bending_n_m2() * beta2 / (declared.tension + wire.bending_n_m2() * beta2);
            near((w.tension * w.lap.quad(&shape) + w.stiff.quad(&shape)) / modal_mass, omega2);
            near(w.modal.as_ref().unwrap().c.quad(&shape) / modal_mass,
                2.0 * wire.decay_rate(omega2.sqrt(), share).unwrap());
        }
    }
    near(wires.iter().flat_map(|w| &w.mass).sum(),
        declared.strands as f64 * wire.mass_per_m() * wires[0].h * wires[0].n as f64);
    assert!(piece.notes.iter().any(|n| n.starts_with("snare wires: sourced coils")));
    assert!(piece.notes.iter().any(|n| n == COIL_ENDS_NOTE));
    assert!(!piece.notes.iter().any(|n| n == kit::FITTED_WIRES_RECEIPT));
    // The wire's contact (ruling 7520 L12 (a)): elliptical Hertz of a turn's surface on the film,
    // the wire's radius across it and the helix's radius of curvature plus that along it (steel
    // nu 0.3 assumed), grid / pitch turns per node at one approach; the spec's loss kept.
    let (rm, lead) = (dm / 2.0, p / (2.0 * PI));
    let turn = crate::hertz::EllipticHertz::isotropic((212e9, 0.3), (4e9, 0.38), d / 2.0, (rm * rm + lead * lead) / rm + d / 2.0).unwrap();
    let Law::Power { mu: declared_loss, .. } = spec.wires.unwrap().contact;
    let on_wires = |c: &&Contact| c.b.iter().any(|&(b, _, _)| piece.instrument.bodies[b].name.starts_with("wire "));
    let contacts: Vec<&Contact> = piece.instrument.contacts.iter().filter(on_wires).collect();
    assert!(!contacts.is_empty());
    for c in contacts {
        let copies = snare_scale_six_row_strands(&piece.instrument.bodies[c.b[0].0]);
        let Law::Power { k, alpha, mu } = c.law;
        near(k, copies * turn.k() * (spec.grid / p));
        assert_eq!((alpha, mu), (1.5, declared_loss));
    }
    assert!(piece.notes.iter().any(|n| n.starts_with("snare wire contact: computed from the cards (Hertz, elliptical, helix)")));

    // A wire card without the thermal and loss data refuses; absent loss is not a lossless wire.
    let refused = binding(&film, &film, &stick)
        .with_snare_wire(
            &film.to_bytes(),
            &crate::materials::temperature_frequency_point("T", 293.15, "frequency", 1000.0)
                .unwrap(),
            include_bytes!("../packs/music-wire-spring-moduli-fuchs-1968.fsmatpk"),
            &fs_matdb::QueryPoint::new().with("temperature", 293.0).unwrap(),
        )
        .err()
        .unwrap();
    assert!(refused.starts_with("snare wire steel:"), "{refused}");
}

#[test]
fn g1_thin_parts_of_another_solid_keep_their_size_and_pull_and_take_its_mass_stiffness_and_loss() {
    use crate::coil::{CANOPUS_VINTAGE, CoilWire};
    use crate::materials::ThinSolid;
    // A bar at 10 Hz with a loss tangent of a thousandth: ln(1000) / (pi 0.01) seconds to a thousandth.
    let gold = ThinSolid::from_numbers(&[8e10, 0.35, 13_600.0, 1e-3]).unwrap();
    near(gold.t60_s(10.0), 219.880_679_663_828_3);
    for wrong in [&[8e10, 0.35, 13_600.0][..], &[8e10, 0.5, 13_600.0, 1e-3], &[-1.0, 0.3, 1.0, 1e-3], &[8e10, 0.35, 13_600.0, 0.0]] {
        assert!(ThinSolid::from_numbers(wrong).is_err(), "{wrong:?}");
    }
    let film = pack("declared film", 1390.0, 4e9, Some(0.38));
    let stick = pack("declared striker", 800.0, 12e9, Some(0.3));
    let bare = snare_wire_binding(binding(&film, &film, &stick)).unwrap();
    // It takes the place of a film loss curve, so there must be one.
    assert!(bare.clone().all_thin_parts_of(gold).is_err());

    // A coil drawn from the numbers of its own steel (Heptonstall's E and density, Fuchs' G) is the same coil.
    let coil = CoilWire::new(&CANOPUS_VINTAGE, bare.snare_wire().unwrap(), &standard_gas()).unwrap();
    let again = coil.clone().drawn_from(&ThinSolid { young_pa: 212e9, poisson: 212.0 / (2.0 * 79.29) - 1.0, density_kg_m3: 7800.0, loss_tangent: 1e-3 });
    near(again.bending_n_m2(), coil.bending_n_m2());
    near(again.mass_per_m(), coil.mass_per_m());
    near(again.wire_bending_share(), coil.wire_bending_share());
    near(again.material_rate(1000.0, 0.4), 0.5 * 1000.0 * 0.4 * 1e-3);

    // A drum on its cards, and the same drum with both heads and its wires of the other solid.
    let mut spec = kit::snare();
    spec.grid *= 6.0;
    let build = |spec: &kit::DrumSpec| crate::kit_cards::drum(spec, 1.0, &[], false, false).unwrap();
    let (own, other) = (build(&spec), build(&kit::DrumSpec { thin_parts: Some(gold), ..spec }));
    let cards = own.instrument.materials.as_ref().unwrap();
    let (young, poisson, density) = cards.surface_elastic(0);
    assert_eq!(other.instrument.materials.as_ref().unwrap().surface_elastic(1), (8e10, 0.35, 13_600.0));
    for (a, b) in own.instrument.bodies.iter().zip(&other.instrument.bodies) {
        assert_eq!((&a.name, a.n, a.tension), (&b.name, b.n, b.tension));
        let wire = a.name.starts_with("wire ");
        if !(wire || a.name.contains("batter") || a.name.contains("resonant")) {
            assert_eq!(a.mass, b.mass, "{}", a.name);
            continue;
        }
        let ratio = if wire { 13_600.0 / 7800.0 } else { 13_600.0 / density };
        for (m, heavier) in a.mass.iter().zip(&b.mass) {
            near(*heavier, m * ratio);
        }
        if wire { continue; }
        let stiffer = 8e10 / (1.0 - 0.35 * 0.35) / (young / (1.0 - poisson * poisson));
        // Free of the edges' Poisson terms, a clamped plate's bending energy goes with its flexural rigidity.
        let bump: Vec<f64> = a.xy.iter().map(|&[x, y]| (1.0 - (x * x + y * y) / spec.radius.powi(2)).max(0.0).powi(2)).collect();
        let got = b.stiff.quad(&bump) / a.stiff.quad(&bump);
        assert!((got / stiffer - 1.0).abs() < 0.02, "{}: {got} against {stiffer}", a.name);
    }
    assert!(other.notes.iter().any(|n| n.starts_with("both heads and the wires drawn from another solid")));
    assert!(!other.notes.iter().any(|n| n == crate::kit_cards::FILM_LOSS_SOURCE_NOTE));
}

#[test]
fn g1_a_sheet_with_its_own_loss_keeps_its_card_in_all_else() {
    let film = pack("declared film", 1390.0, 4e9, Some(0.38));
    let stick = pack("declared striker", 800.0, 12e9, Some(0.3));
    // It takes the place of a film loss curve, so there must be one.
    assert!(binding(&film, &film, &stick).heads_lose([Some(0.1), None]).is_err());
    let mut spec = kit::snare();
    spec.grid *= 6.0;
    let build = |spec: &kit::DrumSpec| crate::kit_cards::drum(spec, 1.0, &[], false, false).unwrap();
    let (own, coated) = (build(&spec), build(&kit::DrumSpec { head_losses: [Some(0.12), None], ..spec }));
    let (cards, coat) = (own.instrument.materials.as_ref().unwrap(), coated.instrument.materials.as_ref().unwrap());
    let (lo, hi) = cards.film_band_hz(0).unwrap();
    let middle = (lo * hi).sqrt();
    for hz in [lo, middle, hi] {
        assert_eq!(coat.film_tan_delta(0, hz).unwrap(), Some(0.12));
        assert_eq!(coat.film_tan_delta(1, hz).unwrap(), cards.film_tan_delta(1, hz).unwrap());
    }
    assert!(cards.film_tan_delta(0, middle).unwrap().unwrap() < 0.04);
    assert_eq!(coat.film_tan_delta(0, 2.0 * hi).unwrap(), None);
    assert_eq!(coat.film_band_hz(0).unwrap(), (lo, hi));
    for (a, b) in own.instrument.bodies.iter().zip(&coated.instrument.bodies) {
        let bump: Vec<f64> = a.xy.iter().map(|&[x, y]| 1.0 + x - 0.5 * y * y).collect();
        assert_eq!((&a.name, &a.mass, a.tension, a.stiff.quad(&bump)), (&b.name, &b.mass, b.tension, b.stiff.quad(&bump)));
    }
    for wrong in [0.0, -0.1, 1.0, f64::NAN] {
        assert!(KitMaterials::clone(&cards).heads_lose([None, Some(wrong)]).is_err(), "{wrong}");
    }
    assert!(coated.notes.iter().any(|n| n.starts_with("the struck head loses as a sheet of the loss tangent 0.12")));
    assert!(!coated.notes.iter().any(|n| n.starts_with("the other head loses")));
}

#[test]
fn g1_snare_wires_without_a_sourced_steel_stay_the_fitted_strings_and_say_so() {
    let film = pack("declared film", 1390.0, 4e9, Some(0.38));
    let stick = pack("declared striker", 800.0, 12e9, Some(0.3));
    let mut spec = kit::snare();
    spec.grid *= 6.0;
    // the preset (and so live and GPU), and a card drum bound without the wire cards
    for piece in [
        kit::drum(&spec, &[]).unwrap(),
        kit::drum_with_materials(&spec, &[], standard_gas(), &binding(&film, &film, &stick))
            .unwrap(),
    ] {
        let wires: Vec<&Body> = piece
            .instrument
            .bodies
            .iter()
            .filter(|b| b.name.starts_with("wire "))
            .collect();
        assert_eq!(wires.len(), 5);
        for w in &wires {
            let copies = snare_scale_six_row_strands(w);
            assert!(w.modal.is_none());
            assert!(w.s0.iter().all(|&s| s == 6.907755 / 0.35));
            assert!(w.mass.iter().all(|&m| m == copies * 0.004 * w.h));
        }
        assert!(piece.notes.iter().any(|n| n == kit::FITTED_WIRES_RECEIPT));
        assert!(!piece.notes.iter().any(|n| n.starts_with("snare wires: sourced coils")));
        // the spec's contact law, not a computed one
        let on_wires = |c: &&Contact| c.b.iter().any(|&(b, _, _)| piece.instrument.bodies[b].name.starts_with("wire "));
        let Law::Power { k: k0, alpha: a0, mu: m0 } = spec.wires.unwrap().contact;
        assert!(piece.instrument.contacts.iter().filter(on_wires).all(|c| {
            let copies = snare_scale_six_row_strands(&piece.instrument.bodies[c.b[0].0]);
            let Law::Power { k, alpha, mu } = c.law;
            (k, alpha, mu) == (copies * k0, a0, m0)
        }));
        assert!(!piece.notes.iter().any(|n| n.starts_with("snare wire contact:")));
    }
}

#[test]
fn g2_card_drums_keep_no_value_graded_against_a_recording_and_presets_say_theirs_were() {
    // Ruling 7486: 88cccbb78's head ratios, strike points, wires and kick beater; the presets (so
    // live and GPU) keep 96ccf8f1b's and carry FITTED_DRUM_RECEIPT.
    let ratio = |s: &kit::DrumSpec| s.reso.tension / s.batter.tension;
    let declared = [
        (kit::snare(), 2080.0 / 1330.0, (0.06, 0.02)),
        (kit::snare_wires_off(), 2080.0 / 1330.0, (0.06, 0.02)),
        (kit::kick(), 253.0 / 358.0, (0.0, 0.02)),
        (kit::tom(12.0), 950.0 / 1270.0, (0.35 * 0.146, 0.0)),
        (kit::tom(14.0), 175.0 / 330.0, (0.35 * 0.1703, 0.0)),
    ];
    for (preset, head_ratio, strike_xy) in declared {
        assert_eq!(preset.provenance, kit::FITTED_DRUM_RECEIPT);
        let card = kit::card_drum(&preset).unwrap();
        assert!(card.provenance.starts_with("drum (card route, ruling 7486): tensions tuned to the recording's pitch"), "{}", preset.name);
        near(ratio(&card), head_ratio);
        assert_eq!(card.strike_xy, strike_xy, "{}", preset.name);
        assert_eq!((card.radius, card.depth, card.grid, card.mic, card.floor), (preset.radius, preset.depth, preset.grid, preset.mic, preset.floor));
        assert_eq!(card.wires.is_some(), preset.wires.is_some());
        if let Some(w) = card.wires {
            let Law::Power { k, alpha, mu } = w.contact;
            assert_eq!((w.tension, w.preload_per_m, k, alpha, mu), (2.0, 0.25, 2.0e7, 1.5, 2.0));
        }
        if preset.name == "kick 18x18" {
            let (m, Law::Power { k, alpha, mu }, foot) = card.striker;
            assert_eq!((m, k, alpha, mu, foot), (0.12, 1.0e8, 2.5, 0.3, 0.03));
            assert_eq!(card.muffle.map(|m| m.3), Some(25.0));
        }
    }
    assert!(kit::card_drum(&kit::DrumSpec { name: "tom 16", ..kit::tom(14.0) }).is_err());

    let film = pack("declared film", 1390.0, 4e9, Some(0.38));
    let stick = pack("declared striker", 800.0, 12e9, Some(0.3));
    let mut spec = kit::tom(12.0);
    spec.grid *= 4.0;
    let preset = kit::drum(&spec, &[]).unwrap();
    assert!(preset.notes.iter().any(|n| n == kit::FITTED_DRUM_RECEIPT));
    let card = kit::card_drum(&spec).unwrap();
    let piece = kit::drum_with_materials(&card, &[], standard_gas(), &binding(&film, &film, &stick)).unwrap();
    assert!(piece.notes.iter().any(|n| n == card.provenance));
    assert!(!piece.notes.iter().any(|n| n == kit::FITTED_DRUM_RECEIPT));
}

#[test]
fn g1_the_kick_overhead_hears_the_batter_only_and_says_so() {
    // Ruling 8318: the kick lies on its side over a floor tangent to its hoops, and its overhead and
    // the overhead's floor image both lie on the batter's side of the resonant head. The snare and
    // toms stand on their axes; their floor image is beyond the resonant head, which they hear.
    let hears_batter_only = |mut s: kit::DrumSpec| {
        s.grid *= 4.0;
        kit::drum(&s, &[]).unwrap().notes.iter().any(|n| n == kit::OVERHEAD_HEARS_BATTER_ONLY_RECEIPT)
    };
    assert!(hears_batter_only(kit::kick()));
    assert!(hears_batter_only(kit::card_drum(&kit::kick()).unwrap()));
    for s in [kit::snare_wires_off(), kit::tom(12.0), kit::tom(14.0)] {
        assert!(!hears_batter_only(s), "{}", s.name);
    }
}

#[test]
fn card_crash_and_ride_weigh_their_printed_weights() {
    // MB 14574: one listing's 18" Innovations Medium Crash (1472 g) and Bonedo 2011's first-generation
    // 20" PST 5 Medium Ride (2375 g) set the card shells' thickness scale; their shapes stay declared.
    let (crash, ride) = (kit::card_crash(), kit::card_ride());
    let (crash_kg, ride_kg) = (kit::shell_mass(&crash), kit::shell_mass(&ride));
    assert!((crash_kg / 1.472 - 1.0).abs() < 1.0e-3, "crash {crash_kg} kg");
    assert!((ride_kg / 2.375 - 1.0).abs() < 1.0e-3, "ride {ride_kg} kg");
    // origin's thicknesses, the preset's 0.95 mm / 1.60 mm crash and 88cccbb78's 1.60 mm / 2.20 mm ride,
    // weighed 1568 g and 3133 g: a scale of 0.939 and 0.758
    let old_crash = kit::shell_mass(&kit::CymbalSpec { bow_thickness: 0.95e-3, bell_thickness: 1.6e-3, ..kit::card_crash() });
    let old_ride = kit::shell_mass(&kit::CymbalSpec { bow_thickness: 1.6e-3, bell_thickness: 2.2e-3, ..kit::card_ride() });
    assert!((old_crash / 1.568 - 1.0).abs() < 1.0e-3 && (old_ride / 3.133 - 1.0).abs() < 1.0e-3, "{old_crash} {old_ride}");
    assert!((crash.bow_thickness / 0.95e-3 - 0.939).abs() < 1.0e-3 && (ride.bow_thickness / 1.6e-3 - 0.758).abs() < 1.0e-3);
    // the shape is the preset's: only the two thicknesses move
    let (preset_crash, preset_ride) = (kit::crash(), kit::ride());
    assert_eq!((crash.radius, crash.bell_radius, crash.bow_rise, crash.bell_rise, crash.grid),
               (preset_crash.radius, preset_crash.bell_radius, preset_crash.bow_rise, preset_crash.bell_rise, preset_crash.grid));
    assert_eq!((ride.radius, ride.bell_radius, ride.bow_rise, ride.bell_rise, ride.grid),
               (preset_ride.radius, preset_ride.bell_radius, preset_ride.bow_rise, preset_ride.bell_rise, preset_ride.grid));
    assert_eq!(crash.provenance, Some(kit::CARD_CRASH_RECEIPT));
    assert!(kit::CARD_CRASH_RECEIPT.contains("one source, one specimen") && kit::CARD_CRASH_RECEIPT.contains("1472 g"));
    let ride_receipt = ride.provenance.unwrap();
    assert!(ride_receipt.contains("knapp 2,4 kg") && ride_receipt.contains("2308-2435 g") && ride_receipt.contains("2375 g"));
}

#[test]
fn card_splash_weighs_its_printed_weight() {
    // Bonedo's 2014 test: 155 g for the Paiste 8" PST 5 Splash, the model the recorded kit's README names.
    let (card, preset) = (kit::card_splash(), kit::splash());
    let kg = kit::shell_mass(&card);
    assert!((kg / 0.155 - 1.0).abs() < 1.0e-3, "splash {kg} kg");
    // the preset's thicknesses weighed 254 g in B20, 1.6 times the real one: one scale brings both down
    let preset_kg = kit::shell_mass(&preset);
    assert!((preset_kg / 0.2536 - 1.0).abs() < 1.0e-3, "preset splash {preset_kg} kg");
    for (thin, thick) in [(card.bow_thickness, preset.bow_thickness), (card.bell_thickness, preset.bell_thickness)] {
        assert!((thin / thick - 0.597).abs() < 1.0e-3, "{thin} / {thick}");
    }
    assert_eq!((card.radius, card.bell_radius, card.bow_rise, card.bell_rise, card.grid),
               (preset.radius, preset.bell_radius, preset.bow_rise, preset.bell_rise, preset.grid));
    assert_eq!((card.elastic, card.t60), (*kit::CUSN8, [(500.0, 2.4), (10000.0, 2.4)]));
    let receipt = card.provenance.unwrap();
    assert!(receipt.contains("155 g") && receipt.contains("one source, one specimen") && receipt.contains("fitted to the recording"));
}

#[test]
fn card_hats_weigh_their_printed_weights() {
    // MB 14574, 14839: one retailer's printed weights for a Stagg 14" SH Regular Medium pair, 1100 g top and
    // 1300 g bottom, set each card shell's thickness scale; the shapes stay the preset pair's, in B20.
    let ((top, bottom), (preset_top, preset_bottom)) = (kit::card_hihat_spec(), kit::hihat_spec());
    let (top_kg, bottom_kg) = (kit::shell_mass(&top), kit::shell_mass(&bottom));
    assert!((top_kg / 1.100 - 1.0).abs() < 1.0e-3, "top {top_kg} kg");
    assert!((bottom_kg / 1.300 - 1.0).abs() < 1.0e-3, "bottom {bottom_kg} kg");
    // origin's 0.85 mm / 1.40 mm top and 1.10 mm / 1.40 mm bottom weighed 820 g and 1012 g: scales of 1.342 and 1.284
    let (old_top, old_bottom) = (kit::shell_mass(&preset_top), kit::shell_mass(&preset_bottom));
    assert!((old_top / 0.820 - 1.0).abs() < 1.0e-3 && (old_bottom / 1.012 - 1.0).abs() < 1.0e-3, "{old_top} {old_bottom}");
    for (card, preset, scale) in [(&top, &preset_top, 1.342), (&bottom, &preset_bottom, 1.284)] {
        assert!((card.bow_thickness / preset.bow_thickness - scale).abs() < 1.0e-3, "{}", card.name);
        assert!((card.bell_thickness / preset.bell_thickness - scale).abs() < 1.0e-3, "{}", card.name);
        // only the two thicknesses move
        assert_eq!((card.name, card.radius, card.bell_radius, card.bow_rise, card.bell_rise, card.grid, card.t60, card.elastic),
                   (preset.name, preset.radius, preset.bell_radius, preset.bow_rise, preset.bell_rise, preset.grid, preset.t60, preset.elastic));
        assert_eq!(card.provenance, Some(kit::CARD_HIHAT_RECEIPT));
    }
    assert_eq!(top.elastic, *kit::BRONZE);
    for s in ["1100 g", "1300 g", "timmermuziek.nl", "one source", "SH-HM14R is assumed", "B20", "rim contact"] {
        assert!(kit::CARD_HIHAT_RECEIPT.contains(s), "{s}");
    }
}

#[test]
fn g2_card_cymbals_and_hats_take_the_declared_interface_and_presets_say_theirs_was_fitted() {
    let coarse = |c: kit::CymbalSpec| kit::CymbalSpec { grid: c.grid * 3.0, ..c };
    let stick_mu = |p: &kit::Piece| {
        let c = p.instrument.contacts.iter().find(|c| c.b.iter().any(|&(b, _, _)| p.instrument.bodies[b].name == "stick")).unwrap();
        let Law::Power { mu, .. } = c.law;
        mu
    };
    let hit = [(0.0, 1.0, 0.6, 0.004)];
    let fitted = kit::cymbal(&coarse(kit::ride()), &hit).unwrap();
    assert!(fitted.notes.iter().any(|n| n == kit::FITTED_CYMBAL_INTERFACE.cymbal_receipt));
    assert!(fitted.notes.iter().any(|n| n.starts_with("ride: fitted to a recording (96ccf8f1b)")));
    assert_eq!(stick_mu(&fitted), 0.05);
    let ride = kit::card_ride();
    assert_eq!((ride.bow_thickness, ride.bell_thickness, ride.t60[1], ride.grid), (1.213e-3, 1.668e-3, (10000.0, 3.0), kit::ride().grid));
    let card = kit::cymbal_with_interface(&coarse(ride), &hit, &kit::DECLARED_CYMBAL_INTERFACE).unwrap();
    assert!(card.notes.iter().any(|n| n == kit::DECLARED_CYMBAL_INTERFACE.cymbal_receipt));
    assert!(!card.notes.iter().any(|n| n.contains("fitted to a recording")));
    assert_eq!(stick_mu(&card), *kit::DECLARED_STICK_LOSS_S_M);

    // The hi-hat's rim gaps: the presets' two-lobe waviness, the card route's flat rims.
    let rim_gaps = |p: &kit::Piece| p.instrument.contacts.iter()
        .filter(|c| !c.b.iter().any(|&(b, _, _)| p.instrument.bodies[b].name == "stick"))
        .map(|c| c.gap).collect::<Vec<_>>();
    let spread = |g: &[f64]| g.iter().cloned().fold(f64::MIN, f64::max) - g.iter().cloned().fold(f64::MAX, f64::min);
    let fitted = kit::hihat(0.002, 0.0, &[(0.0, 1.0)]).unwrap();
    assert!(fitted.notes.iter().any(|n| n == kit::FITTED_CYMBAL_INTERFACE.hat_receipt));
    assert_eq!(stick_mu(&fitted), 0.05);
    // the card route's build (drum_cards::hihat): the declared interface on the card shells
    let card = kit::hihat_with_interface_and_specs(0.002, 0.0, &[(0.0, 1.0)], *kit::DECLARED_HIHAT_RIM_LAW, &kit::DECLARED_CYMBAL_INTERFACE, kit::card_hihat_spec()).unwrap();
    assert!(card.notes.iter().any(|n| n == kit::DECLARED_CYMBAL_INTERFACE.hat_receipt));
    assert_eq!(card.notes.iter().filter(|n| n.as_str() == kit::CARD_HIHAT_RECEIPT).count(), 1, "the shells' one receipt, once");
    assert_eq!(stick_mu(&card), *kit::DECLARED_STICK_LOSS_S_M);
    let (fitted_gaps, card_gaps) = (rim_gaps(&fitted), rim_gaps(&card));
    assert!(!card_gaps.is_empty() && card_gaps.len() == fitted_gaps.len());
    // the shells' rest shapes vary the gap a little either way; the waviness adds up to 0.15 mm
    assert!(spread(&fitted_gaps) > spread(&card_gaps) + 1.0e-4, "{} {}", spread(&fitted_gaps), spread(&card_gaps));
    for c in card.instrument.contacts.iter().filter(|c| !c.b.iter().any(|&(b, _, _)| card.instrument.bodies[b].name == "stick")) {
        // ruling 7865: the card rims carry no contact loss; the friction below is their dissipation
        let Law::Power { mu, .. } = c.law;
        assert_eq!(mu, 0.0);
    }
    assert!(kit::DECLARED_CYMBAL_INTERFACE.hat_receipt.contains("no rim contact loss (ruling 7865)"));
    // Rim friction (rulings 7520 G1 and 10862): both routes take the measured tin bronze on
    // itself, and both receipts cite it; no route keeps the 0.5 picked by grade.
    let rubs = |p: &kit::Piece| p.instrument.frictions.iter().map(|f| f.mu).collect::<Vec<_>>();
    assert_eq!(*kit::BRONZE_RIM_FRICTION, 0.6);
    assert!(rubs(&fitted).len() == fitted_gaps.len() && rubs(&fitted).iter().all(|&m| m == *kit::BRONZE_RIM_FRICTION));
    assert!(rubs(&card).len() == card_gaps.len() && rubs(&card).iter().all(|&m| m == *kit::BRONZE_RIM_FRICTION));
    assert!(kit::FITTED_CYMBAL_INTERFACE.hat_receipt.contains("rim friction 0.6 (Buckley, Cu-10Sn self-mated; ruling 10862)"));
    assert!(kit::FITTED_CYMBAL_INTERFACE.hat_receipt.contains("a kinetic average only, with no static limit or micro-slip data"));
    assert!(!kit::FITTED_CYMBAL_INTERFACE.hat_receipt.contains("picked by grade"));
    assert!(kit::DECLARED_CYMBAL_INTERFACE.hat_receipt.contains("rim friction 0.6 (Buckley, Cu-10Sn self-mated; ruling 7520)"));
}

/// The value between `before` and the next `after` in a receipt line.
fn receipt_number(line: &str, before: &str, after: &str) -> f64 {
    let rest = &line[line.find(before).unwrap_or_else(|| panic!("{before:?} in {line}")) + before.len()..];
    rest[..rest.find(after).unwrap()].parse().unwrap()
}

/// A manufactured two-axis loss surface: frequency is the film owner's
/// response coordinate, while pressure or moisture selects the held section.
/// The elastic card is unchanged, isolating the environmental loss response.
fn film_environment_pack(
    name: &str,
    axis: &str,
    kind: QuantityKind,
    range: (f64, f64),
) -> NormalizedMaterialCardPack {
    let elastic = pack(name, 1390.0, 4e9, Some(0.38));
    let mut claims = elastic.claims_pack().claims().clone();
    let raw = format!(
        "{name}; elastic={}; film loss surface: frequency 20..20000 Hz; {axis} {kind:?} {range:?}; tan_delta 0.02..0.04",
        elastic.content_hash()
    );
    let artifact = hash_domain("frankensim.kit.film-environment-test", raw.as_bytes());
    let provenance = Provenance {
        source: format!("manufactured environmental film response {name}"),
        license: "CC0-1.0".into(),
        artifact: Some(artifact),
    };
    let observation = claims.register_observation(ObservationDataset {
        specimen: name.into(),
        method: "manufactured two-axis film loss; not measured material data".into(),
        artifact,
        caveats: raw,
        provenance: provenance.clone(),
    }).unwrap();
    let quantity = QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
    let (lo, hi) = range;
    claims.insert_claim(PropertyClaim {
        key: PropertyKey::new(materials::FILM_LOSS_TANGENT, Dims::NONE),
        value: PropertyValue::Surface2D {
            axes: ["frequency".into(), axis.into()],
            axis_dims: [Frequency::DIMS, quantity.dims()],
            samples: vec![
                ([20.0, lo], 0.02),
                ([20000.0, lo], 0.02),
                ([20.0, hi], 0.04),
                ([20000.0, hi], 0.04),
            ],
            triangles: vec![[0, 1, 2], [1, 3, 2]],
            dims: Dims::NONE,
        },
        validity: ValidityDomain::unconstrained()
            .with_quantity("T", QuantitySpec::semantic(SemanticType::new(
                QuantityKind::AbsoluteTemperature, ValueForm::Static,
            )), 273.15, 323.15)
            .with_quantity("frequency", QuantitySpec::semantic(SemanticType::new(
                QuantityKind::Frequency(FrequencyConvention::Cyclic), ValueForm::Static,
            )), 20.0, 20000.0)
            .with_quantity(axis, quantity, lo, hi),
        uncertainty: UncertaintyModel::Unstated,
        interpolation: InterpolationPolicy::LinearInside,
        observations: vec![observation],
        provenance,
    }).unwrap();
    let claims = NormalizedPack::new(
        name, "manufactured-film-environment", artifact,
        "CC0-1.0 synthetic test data", claims, vec![], vec![],
    ).unwrap();
    NormalizedMaterialCardPack::new(MaterialStateId {
        chemistry: name.into(),
        phase: "solid".into(),
        process: "manufactured environmental film response".into(),
        revision: 0,
    }, claims).unwrap()
}

fn film_environment_point(pressure: f64, water: f64) -> fs_matdb::QueryPoint {
    materials::temperature_point("T", 293.15).unwrap()
        .with_quantity("pressure", QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Pressure, ValueForm::Static,
        )), pressure).unwrap()
        .with_quantity("water", QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Moisture(fs_qty::semantic::MoistureBasis::DryMass),
            ValueForm::Static,
        )), water).unwrap()
}

#[test]
fn g1_material_environment_ingress_drives_distinct_pressure_and_moisture_film_laws() {
    let pressure = film_environment_pack("pressure ingress", "pressure", QuantityKind::Pressure,
        (100_000.0, 200_000.0)).to_bytes();
    let moisture = film_environment_pack("moisture ingress", "water",
        QuantityKind::Moisture(fs_qty::semantic::MoistureBasis::DryMass), (0.1, 0.2)).to_bytes();
    let striker = pack("plain striker ingress", 800.0, 12e9, Some(0.3)).to_bytes();
    let primary_environment = [("pressure".into(), 200_000.0)];
    let secondary_environment = [("water".into(), 0.15)];
    let materials = KitMaterials::from_card_packs_with_held_environment(
        &pressure, &moisture, &striker, &materials::temperature_point("T", 293.15).unwrap(),
        [&primary_environment, &secondary_environment, &[]], 9e-6, 0.005, 0.05,
    ).unwrap().with_film_loss_curve("T", "frequency", 293.15).unwrap();
    for hz in [20.0, 1000.0, 20000.0] {
        near(materials.film_tan_delta(0, hz).unwrap().unwrap(), 0.04);
        near(materials.film_tan_delta(1, hz).unwrap().unwrap(), 0.03);
    }
    assert_eq!(materials.primary().resolved().state_coordinate("water"), None);
    assert_eq!(materials.secondary().resolved().state_coordinate("pressure"), None);
    assert_eq!(materials.striker().resolved().query_point().len(), 1);
    assert_eq!(materials.secondary().resolved().axis_quantities().get("water"),
        Some(&QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Moisture(fs_qty::semantic::MoistureBasis::DryMass), ValueForm::Static,
        ))));
}

#[test]
fn g1_g3_film_loss_retains_each_heads_pressure_and_moisture_in_native_laws() {
    let pressure = film_environment_pack(
        "pressure-dependent head loss", "pressure", QuantityKind::Pressure,
        (100_000.0, 200_000.0),
    ).to_bytes();
    let moisture = film_environment_pack(
        "moisture-dependent head loss", "water",
        QuantityKind::Moisture(fs_qty::semantic::MoistureBasis::DryMass),
        (0.1, 0.2),
    ).to_bytes();
    let striker = pack("film environment striker", 800.0, 12e9, Some(0.3)).to_bytes();
    let bind = |point: &fs_matdb::QueryPoint| {
        KitMaterials::from_card_packs(
            &pressure, &moisture, &striker, point, 9e-6, 0.005, 0.05,
        ).unwrap()
    };
    let point = film_environment_point(100_000.0, 0.1);
    let elastic = bind(&point);
    let base = elastic.clone().with_film_loss_curve("T", "frequency", 293.15).unwrap();
    let high_pressure = bind(&film_environment_point(200_000.0, 0.1))
        .with_film_loss_curve("T", "frequency", 293.15).unwrap();
    let high_moisture = bind(&film_environment_point(100_000.0, 0.2))
        .with_film_loss_curve("T", "frequency", 293.15).unwrap();
    let middle = bind(&film_environment_point(150_000.0, 0.15))
        .with_film_loss_curve("T", "frequency", 293.15).unwrap();
    assert_eq!(base.primary(), elastic.primary());
    assert_eq!(base.secondary(), elastic.secondary());
    assert_eq!(base.primary().resolved().query(), point);
    for hz in [20.0, 632.0, 1000.0, 5000.0, 20000.0] {
        for (source, expected) in [
            (&base, [0.02, 0.02]),
            (&high_pressure, [0.04, 0.02]),
            (&high_moisture, [0.02, 0.04]),
            (&middle, [0.03, 0.03]),
        ] {
            for (head, loss) in expected.into_iter().enumerate() {
                near(source.film_tan_delta(head, hz).unwrap().unwrap(), loss);
            }
        }
    }
    assert_eq!(base.film_tan_delta(0, 19.0), Ok(None));
    assert_eq!(base.film_tan_delta(1, 20001.0), Ok(None));
    // The environmental coordinates belong to the actual loss claims, not
    // merely unused context on an otherwise temperature-only fixture.
    let no_water = materials::temperature_point("T", 293.15).unwrap()
        .with_quantity("pressure", QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Pressure, ValueForm::Static,
        )), 100_000.0).unwrap();
    assert!(bind(&no_water).with_film_loss_curve("T", "frequency", 293.15).is_err());
    let wrong_water_basis = point.clone().with_quantity("water", QuantitySpec::semantic(
        SemanticType::new(
            QuantityKind::Moisture(fs_qty::semantic::MoistureBasis::WetMass),
            ValueForm::Static,
        ),
    ), 0.1).unwrap();
    assert!(bind(&wrong_water_basis)
        .with_film_loss_curve("T", "frequency", 293.15).is_err());

    let mut spec = kit::tom(12.0);
    spec.grid *= 6.0;
    let build = |source: &KitMaterials| {
        kit::drum_with_materials(&spec, &[(0.002, 3.5)], standard_gas(), source)
            .unwrap().instrument
    };
    let mut instruments = [build(&base), build(&high_pressure), build(&high_moisture)];
    for head in 0..2 {
        let original = &instruments[0].bodies[head];
        for changed in &instruments[1..] {
            assert_eq!(original.mass, changed.bodies[head].mass);
            assert_eq!(original.xy, changed.bodies[head].xy);
            assert_eq!(original.tension, changed.bodies[head].tension);
        }
        for (index, expected) in [0.02, if head == 0 { 0.04 } else { 0.02 },
            if head == 1 { 0.04 } else { 0.02 }].into_iter().enumerate()
        {
            let law = instruments[index].bodies[head].film_law().unwrap();
            assert!(law.sup_rel_tan_delta_err < 0.02);
            assert!((law.tan_delta(1000.0) / expected - 1.0).abs() < 0.02);
        }
    }
    // Both independently fitted laws are attached to their native bending
    // operators and dissipate physical heat during the scheduled strike.
    for instrument in &mut instruments {
        let mut output = vec![0.0; instrument.mics.len()];
        for _ in 0..(0.03 / instrument.k()) as usize {
            instrument.step(&mut output);
            assert!(output.iter().all(|sample| sample.is_finite()));
        }
        for head in 0..2 {
            assert!(instrument.bodies[head].film_heat_j() > 0.0);
        }
    }
}

#[test]
fn g0_film_loss_keeps_temperature_coordinate_meanings_and_owned_response_axes() {
    let source = film_environment_pack(
        "film query admission", "pressure", QuantityKind::Pressure,
        (100_000.0, 200_000.0),
    ).to_bytes();
    let striker = pack("film query striker", 800.0, 12e9, Some(0.3)).to_bytes();
    let point = film_environment_point(150_000.0, 0.15);
    let bind = |bytes: &[u8], point: &fs_matdb::QueryPoint| {
        KitMaterials::from_card_packs(bytes, &[], &striker, point, 9e-6, 0.005, 0.05)
            .unwrap()
    };
    // Both temperatures are inside the source's domain, but the film cannot
    // be evaluated at a different state from the already-bound elastic head.
    let error = bind(&source, &point)
        .with_film_loss_curve("T", "frequency", 296.15).unwrap_err();
    assert!(error.contains("temperature must match"), "{error}");
    let cyclic = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::Frequency(FrequencyConvention::Cyclic), ValueForm::Static,
    ));
    let existing = point.clone().with_quantity("frequency", cyclic, 1000.0).unwrap();
    let film = bind(&source, &existing)
        .with_film_loss_curve("T", "frequency", 293.15).unwrap();
    near(film.film_tan_delta(0, 5000.0).unwrap().unwrap(), 0.03);
    assert_eq!(film.primary().resolved().query(), existing);
    let angular = point.clone().with_quantity("frequency", QuantitySpec::semantic(
        SemanticType::new(
            QuantityKind::Frequency(FrequencyConvention::Angular), ValueForm::Static,
        ),
    ), 1000.0).unwrap();
    let error = bind(&source, &angular)
        .with_film_loss_curve("T", "frequency", 293.15).unwrap_err();
    assert!(error.contains("cyclic-frequency convention"), "{error}");
    let no_pressure = materials::temperature_point("T", 293.15).unwrap();
    assert!(bind(&source, &no_pressure)
        .with_film_loss_curve("T", "frequency", 293.15).is_err());

    // Equal SI dimensions do not make evolving mechanical stress a held
    // thermodynamic pressure; only frequency is owned by the film fit.
    let stress = film_environment_pack(
        "unowned stress-dependent film", "pressure", QuantityKind::Stress,
        (100_000.0, 200_000.0),
    ).to_bytes();
    let stress_point = point.with_quantity("pressure", QuantitySpec::semantic(
        SemanticType::new(QuantityKind::Stress, ValueForm::Static),
    ), 150_000.0).unwrap();
    let error = bind(&stress, &stress_point)
        .with_film_loss_curve("T", "frequency", 293.15).unwrap_err();
    assert!(error.contains("supported held environment"), "{error}");
}

#[test]
fn g1_the_film_card_curve_gives_each_head_mode_the_loss_tangent_at_its_own_frequency() {
    let cards = || {
        KitMaterials::from_card_packs(
            HEAD_FILM, &[], HICKORY, &hickory_point(293.15).unwrap(), 9e-6, 0.005, 0.05,
        )
    };
    let film = cards()
        .and_then(|m| m.with_film_loss_curve("T", "frequency", 293.15))
        .unwrap();
    // The card's knots, linear between them, and nothing outside 20 Hz to 20 kHz.
    for head in 0..2 {
        for (hz, knot) in [(20.0, 0.0158), (1000.0, 0.0254), (20000.0, 0.0372)] {
            near(film.film_tan_delta(head, hz).unwrap().unwrap(), knot);
        }
        near(film.film_tan_delta(head, 1125.0).unwrap().unwrap(), 0.5 * (0.0254 + 0.0266));
        for hz in [19.9, 20000.5] {
            assert_eq!(film.film_tan_delta(head, hz), Ok(None), "{hz} Hz");
        }
    }
    assert!(film.film_tan_delta(0, f64::NAN).is_err());
    // The curve is derived at 20 C only; a film loss is one declaration.
    assert!(cards().and_then(|m| m.with_film_loss_curve("T", "frequency", 296.15)).is_err());
    assert!(film.clone().with_stated_unknown_film_loss().is_err());
    let declared = cards().and_then(KitMaterials::with_stated_unknown_film_loss).unwrap();
    assert!(declared.clone().with_film_loss_curve("T", "frequency", 293.15).is_err());
    let plain = pack("declared film", 1390.0, 4e9, Some(0.38)).to_bytes();
    let refused = KitMaterials::from_card_packs(&plain, &[], HICKORY, &hickory_point(293.15).unwrap(), 9e-6, 0.005, 0.05)
        .and_then(|m| m.with_film_loss_curve("T", "frequency", 293.15))
        .err()
        .unwrap();
    assert!(refused.contains("exactly one loss_tangent_tensile claim, not 0"), "{refused}");
    assert!(film.info_json().contains("\"filmLossCurve\":{\"property\":\"loss_tangent_tensile\",\"temperatureK\":293.15,\"bandHz\":[[20,20000],[20,20000]]"));

    let mut spec = kit::tom(12.0);
    spec.grid *= 4.0;
    let hits = [(0.002, 3.5)];
    let piece = kit::drum_with_materials(&spec, &hits, standard_gas(), &film).unwrap();
    let notes = &piece.notes;
    assert!(notes.contains(&film.film_loss_note().unwrap()));
    assert!(notes.iter().any(|n| n == EDGE_LOSS_STATED_UNKNOWN_RECEIPT));
    assert!(!notes.iter().any(|n| n == FILM_LOSS_STATED_UNKNOWN_RECEIPT));
    assert_eq!(piece.instrument.bodies[0].loss(), (0.0, 0.0));
    // Each head carries its own generalized-Maxwell law on its bending operator, fitted to the
    // card's curve alone. Its tan delta is the card's to within the measured certificate, at
    // the knots and between them, so every grid mode reads the curve at its own frequency.
    // Its storage modulus is the card's E at the anchor, and rises with frequency (causality).
    for head in 0..2 {
        let law = piece.instrument.bodies[head]
            .film_law()
            .expect("each head carries the film law");
        assert!(
            law.sup_rel_tan_delta_err < 0.02,
            "certificate {}",
            law.sup_rel_tan_delta_err
        );
        for hz in [20.0, 100.0, 632.0, 1000.0, 1125.0, 4000.0, 16000.0, 20000.0] {
            let card = film.film_tan_delta(head, hz).unwrap().unwrap();
            assert!(
                (law.tan_delta(hz) / card - 1.0).abs() <= law.sup_rel_tan_delta_err + 1e-12,
                "{hz} Hz"
            );
        }
        assert!((law.storage(crate::film::matsuzawa_anchor_hz()) - 1.0).abs() < 1e-12);
        assert!(
            law.storage(20.0) < 1.0
                && 1.0 < law.storage(20000.0)
                && law.storage(20000.0) < law.glassy()
        );
    }
    for head in ["batter", "resonant"] {
        let starts = |prefix: &str| {
            notes
                .iter()
                .filter(|n| n.starts_with(&format!("{head} {prefix}")))
                .count()
        };
        assert_eq!(starts("film law: generalized Maxwell"), 1, "{head}");
        assert_eq!(
            starts("film law on the bending operator: every grid mode carries it"),
            1,
            "{head}"
        );
        let line = notes
            .iter()
            .find(|n| n.starts_with(&format!("{head} film law on the bending operator")))
            .unwrap();
        let top = receipt_number(line, "the highest at ", " Hz");
        assert!(
            top > 1000.0 && top < 20000.0 && line.contains("inside the curve's band"),
            "{line}"
        );
    }
    // The radiation load retains every shape the grid resolves, carries no film, and states
    // the stiffness its shapes' frequencies are read at against the law's E' at its top shape.
    for (head, label) in ["batter", "resonant"].into_iter().enumerate() {
        let law = piece.instrument.bodies[head].film_law().unwrap();
        assert!(
            notes
                .iter()
                .any(|n| n.starts_with(&format!("{label} head radiation:"))
                    && n.contains("extended to every shape the grid resolves"))
        );
        let scope = notes
            .iter()
            .find(|n| n.starts_with(&format!("{label} head radiation scope:")))
            .unwrap();
        assert!(
            scope.contains(
                "the film law is this head's own, on its bending operator, not in this load"
            ),
            "{scope}"
        );
        let low = receipt_number(scope, "at the lowest retained shape (", " Hz)");
        let high = receipt_number(scope, "at the highest (", " Hz)");
        let at_low = receipt_number(scope, "which is ", " % against it");
        let at_high = receipt_number(scope, " Hz) and ", " % at the highest");
        let shift = receipt_number(scope, "at most ", " % (pure bending)");
        assert!(low < high, "{scope}");
        for (hz, percent) in [(low, at_low), (high, at_high)] {
            assert!(
                (percent - 100.0 * (law.storage(hz) - 1.0)).abs() <= 0.05 + 1e-9,
                "{scope}"
            );
        }
        let bound = (law.storage(low).sqrt() - 1.0)
            .abs()
            .max((law.storage(high).sqrt() - 1.0).abs());
        assert!((shift - 100.0 * bound).abs() <= 0.05 + 1e-9, "{scope}");
    }
    // The film's heat is the plates' own.
    let mut ins = piece.instrument;
    let mut out = vec![0.0; ins.mics.len()];
    for _ in 0..(0.03 / ins.k()) as usize {
        ins.step(&mut out);
    }
    assert!(ins.bodies[0].film_heat_j() > 0.0 && ins.bodies[1].film_heat_j() > 0.0);
    // Without a film law the viscous layer alone is the head's own loss, and still extends.
    let stated_piece = kit::drum_with_materials(&spec, &hits, standard_gas(), &declared).unwrap();
    assert!(
        stated_piece
            .notes
            .iter()
            .any(|n| n.starts_with("batter head radiation:")
                && n.contains("extended to every shape the grid resolves"))
    );
    assert!(
        !stated_piece
            .notes
            .iter()
            .any(|n| n.contains("the film law is this head's own"))
    );
    let mut stated = stated_piece.instrument;
    for _ in 0..(0.03 / stated.k()) as usize {
        stated.step(&mut out);
    }
    assert!(stated.bodies[0].film_law().is_none());
    assert_eq!(stated.bodies[0].film_heat_j(), 0.0);

    // The card kick says that no pillow is modelled.
    let mut kick = kit::kick();
    kick.grid *= 6.0;
    let kick = kit::kick_with_materials(&kick, &[], standard_gas(), &film).unwrap();
    assert!(kick.notes.iter().any(|n| n.starts_with(kit::KICK_PILLOW_RECEIPT) && n.contains("muffle dashpot (22 N s/m^3 over a 70 mm radius")));
}

#[test]
fn g1_the_card_kick_takes_the_pillow_in_place_of_its_dashpot() {
    use crate::pillow::{Backing, Pillow, PillowCard};
    let film = KitMaterials::from_card_packs(HEAD_FILM, &[], HICKORY, &hickory_point(293.15).unwrap(), 9e-6, 0.005, 0.05)
        .and_then(|m| m.with_film_loss_curve("T", "frequency", 293.15))
        .unwrap();
    let mut preset = kit::kick();
    preset.grid *= 6.0;
    let pillow = Pillow { card: PillowCard::PintaFleeceFoam02, thickness_m: 0.10, backing: Backing::Air, patch: (0.0, -0.16, 0.0766) };
    let plain = kit::card_drum(&preset).unwrap();
    assert_eq!(plain.muffle, Some((0.0, -0.16, 0.07, 25.0)));
    let card = kit::card_drum(&kit::DrumSpec { pillow: Some(pillow), ..preset }).unwrap();
    assert!(card.muffle.is_none() && card.pillow == Some(pillow), "the pillow replaces the dashpot");
    let kick = kit::kick_with_materials(&card, &[], standard_gas(), &film).unwrap();
    assert!(kick.notes.iter().any(|n| n.starts_with(kit::KICK_PILLOW_LAYER_RECEIPT)));
    assert!(kick.notes.iter().any(|n| n.starts_with("pillow law: a dashpot of")));
    assert!(kick.notes.iter().any(|n| n.starts_with("pillow, dropped and declared:")));
    assert!(!kick.notes.iter().any(|n| n.starts_with(kit::KICK_PILLOW_RECEIPT)));
    assert_eq!(kick.instrument.bodies.iter().filter(|b| b.pillow_nodes() > 0).count(), 2, "the pillow lies on each head");
    // Struck, with the film law, the head radiation and the air sharing each step, the pillow's
    // branches take heat on both heads and the output stays finite.
    let struck = kit::kick_with_materials(&card, &[(0.002, 3.5)], standard_gas(), &film).unwrap();
    let mut ins = struck.instrument;
    assert!(ins.bodies.iter().filter(|b| b.pillow_nodes() > 0).all(|b| b.film_law().is_some()));
    let mut out = vec![0.0; ins.mics.len()];
    for _ in 0..(0.03 / ins.k()) as usize {
        ins.step(&mut out);
        assert!(out.iter().all(|x| x.is_finite()));
    }
    let heads: Vec<_> = ins.bodies.iter().filter(|b| b.pillow_nodes() > 0).collect();
    assert!(heads.len() == 2 && heads.iter().all(|b| b.pillow_heat_j() > 0.0 && b.film_heat_j() > 0.0));
    // Beside the dashpot, off the kick and on the fitted route, refused.
    let both = kit::DrumSpec { pillow: Some(pillow), ..plain };
    let error = kit::kick_with_materials(&both, &[], standard_gas(), &film).err().unwrap();
    assert!(error.contains("refused together"), "{error}");
    let snare = kit::card_drum(&kit::DrumSpec { pillow: Some(pillow), ..kit::snare() }).err().unwrap();
    assert!(snare.contains("kick only"), "{snare}");
    let direct = kit::drum_with_materials(&kit::DrumSpec { pillow: Some(pillow), muffle: None, ..kit::tom(12.0) }, &[], standard_gas(), &film).err().unwrap();
    assert!(direct.contains("kick only"), "{direct}");
    let fitted = kit::drum(&kit::DrumSpec { pillow: Some(pillow), muffle: None, ..preset }, &[]).err().unwrap();
    assert!(fitted.contains("card route"), "{fitted}");
}

#[test]
fn g1_the_crash_shaft_is_the_hickory_card_across_its_grain_on_bronze() {
    use crate::hertz::EllipticHertz;
    use crate::shaft::{
        SHAFT_CONTACT_LOSS_S_M, SHAFT_UNMODELLED_NOTE, SHOULDER_STATION_M,
        ShaftStrike, Z5A_GRIP_M, Z5A_PROFILE, across_grain_compliances, effective_volume_m3,
        profile_radius_m,
    };
    let point = hickory_point(293.15).unwrap();
    let bronze = (kit::BRONZE.0, kit::BRONZE.1);
    let shaft =
        ShaftStrike::from_card(HICKORY, &point, SHOULDER_STATION_M, 0.475e-3, bronze).unwrap();
    // The card's density on the Z5A estimate's own pivot inertia, heavier than the tip.
    near(
        shaft.mass_kg,
        806.4 * effective_volume_m3(&Z5A_PROFILE, Z5A_GRIP_M, SHOULDER_STATION_M).unwrap(),
    );
    assert!(shaft.mass_kg > 806.4 / 800.0 * *kit::STICK_TIP_KG);
    // The two across-grain compliances from the closed-form stiffnesses of the card's
    // transversely isotropic solid, independent of the compliance inversion.
    let e_l = 16_390e6;
    let (e_p, g, nu_lp, nu_p) = (0.05693 * e_l, 0.06657 * e_l, 0.4668, 0.518);
    let d = 1.0 - nu_p - 2.0 * nu_lp * nu_lp * e_p / e_l;
    let c11 = e_p * (1.0 - nu_lp * nu_lp * e_p / e_l) / ((1.0 + nu_p) * d);
    let c12 = e_p * (nu_p + nu_lp * nu_lp * e_p / e_l) / ((1.0 + nu_p) * d);
    let (c13, c33) = (e_p * nu_lp / d, e_l * (1.0 - nu_p) / d);
    let plane = c11 / (PI * (c11 * c11 - c12 * c12));
    let grain = (c33 / (c11 * c33 - c13 * c13) * (1.0 / g + 2.0 / (c13 + (c11 * c33).sqrt())))
        .sqrt()
        / (2.0 * PI);
    let (p, gr) = across_grain_compliances(e_l, e_p, g, nu_lp, nu_p).unwrap();
    near(p, plane);
    near(gr, grain);
    // Softer across the grain, in both planes, than along it (the tip's axial modulus).
    let along = axial_indentation_modulus(e_l, e_p, g, nu_lp, nu_p).unwrap();
    assert!(plane > grain && 1.0 / (PI * grain) < along);
    // The law is that contact's K: the edge and the shaft summed with the bronze.
    let target = (1.0 - bronze.1 * bronze.1) / (PI * bronze.0);
    let radius = profile_radius_m(&Z5A_PROFILE, SHOULDER_STATION_M).unwrap();
    let contact =
        EllipticHertz::solve(plane + target, grain + target, 0.5 / radius, 0.5 / 0.475e-3).unwrap();
    let Law::Power { k, alpha, mu } = shaft.law;
    // the card route's declared stick loss, not the presets' fitted one (ruling 7486)
    assert_eq!((alpha, mu, *SHAFT_CONTACT_LOSS_S_M), (1.5, 0.2, *kit::DECLARED_STICK_LOSS_S_M));
    assert!(
        (k / contact.k() - 1.0).abs() < 1e-9,
        "{k} vs {}",
        contact.k()
    );
    // The crush: GTR-282 Table 5-3a's shagbark side hardness, 8,400 N to embed the 11.28 mm ball to
    // half its diameter, over the ball's projected area, on that contact's Hertz area; fresh wood.
    near(shaft.crush.pressure, 8400.0 / (PI * 5.64e-3 * 5.64e-3));
    assert!((shaft.crush.pressure * 1e-6 - 84.06).abs() < 0.01);
    near(shaft.crush.area, contact.area_per_approach());
    assert_eq!(shaft.crush.deepest, 0.0);
    // the card's compression perpendicular to the grain (12,100 kPa) is stated, not used
    assert!(shaft.notes.iter().any(|n| n.starts_with("stick crush across the grain") && n.contains("84.1 MPa") && n.contains("12.1 MPa")));
    // long round the shaft, short along it; far softer than the presets' 5 mm tip
    assert!(shaft.contact.aspect() < 1.0);
    let Law::Power { k: tip, .. } = kit::hertz_stick(0.005, bronze.0, bronze.1);
    assert!(k < 0.1 * tip, "{k} vs {tip}");
    // the ellipse scales as F^(1/3): eight times the force, twice the mean pressure
    near(
        shaft.contact.mean_pressure_pa(800.0),
        2.0 * shaft.contact.mean_pressure_pa(100.0),
    );
    assert!(shaft.notes[0].starts_with("stick: the shaft across the edge at 0.330 m"));
    assert!(shaft.notes.iter().any(|n| n == SHAFT_UNMODELLED_NOTE));
    // A card without the transverse constants refuses: there is no isotropic fallback.
    let plain = pack("isotropic stick", 800.0, 12e9, Some(0.3)).to_bytes();
    let refused = ShaftStrike::from_card(&plain, &point, SHOULDER_STATION_M, 0.475e-3, bronze)
        .err()
        .unwrap();
    assert!(refused.starts_with("shaft stick card:"), "{refused}");
    // The cymbal is struck by that mass with that law and crush, and says what is not modelled
    // in place of a stick receipt.
    let mut spec = kit::crash();
    spec.grid *= 4.0;
    let mut piece = kit::cymbal_struck_by(
        &spec,
        &[(0.002, 2.0, 1.0)],
        standard_gas(),
        (shaft.mass_kg, shaft.law, Some(shaft.crush)),
        &shaft.notes,
    )
    .unwrap();
    let bodies = &piece.instrument.bodies;
    let stick = bodies.iter().position(|b| b.name == "stick").unwrap();
    assert_eq!(bodies[stick].mass[0], shaft.mass_kg);
    let strike = |piece: &kit::Piece| {
        piece.instrument.contacts.iter().find(|c| c.b.iter().any(|&(b, _, _)| b == stick)).unwrap().clone()
    };
    let Law::Power { k: struck, .. } = strike(&piece).law;
    assert_eq!(struck, k);
    assert_eq!(strike(&piece).crush, Some(shaft.crush));
    assert!(piece.notes.iter().any(|n| n == SHAFT_UNMODELLED_NOTE));
    assert!(!piece.notes.iter().any(|n| n == kit::DECLARED_CYMBAL_INTERFACE.cymbal_receipt));
    // Through the solver: at 2 m/s the edge crushes the shaft and leaves a permanent set.
    kit::render(&mut piece, 0.006, |_| {});
    let hit = strike(&piece);
    let crush = hit.crush.unwrap();
    assert!(hit.peak_force > 0.0);
    assert!(crush.deepest > 2.0 * crush.onset(k), "crushed to {:e} m, onset {:e} m", crush.deepest, crush.onset(k));
    assert!(crush.set(k) > 0.0);
}

/// The dipole's own-head share comes off every volume shape's baffled load, so a shape's own resistance plus that share
/// is what it was without the dipole; the shapes, their air mass and the monopole do not move. A ported drum refuses it.
#[test]
fn the_head_dipole_takes_its_own_head_share_off_the_baffled_load() {
    let film = pack("declared film", 1390.0, 4e9, Some(0.38));
    let stick = pack("declared striker", 800.0, 12e9, Some(0.3));
    let declared = binding(&film, &film, &stick);
    let mut spec = kit::tom(12.0);
    spec.grid *= 6.0;
    let off = kit::drum_with_materials(&spec, &[], standard_gas(), &declared).unwrap();
    assert!(off.instrument.rad_dipole.is_none());
    spec.head_dipole = Some(kit::HeadDipole { length_m: 0.3675, air_modes_f_max: None });
    let on = kit::drum_with_materials(&spec, &[], standard_gas(), &declared).unwrap();
    let dipole = on.instrument.rad_dipole.as_ref().expect("the spec asked for the dipole");
    assert!(on.notes.iter().any(|n| n.starts_with("head dipole (opt-in, an estimate)")), "{:?}", on.notes);
    assert!(off.notes.iter().all(|n| !n.starts_with("head dipole")));
    let f_ref = kit::lower_hybrid_hz(&spec, (1390.0, 1390.0), &standard_gas(), None).unwrap();
    assert_eq!(dipole.resistance.to_bits(), RadDipole::compact_resistance(0.3675, f_ref, &standard_gas()).to_bits());
    assert_eq!(on.instrument.rads[0].resistance.to_bits(), off.instrument.rads[0].resistance.to_bits());
    let share = RadDipole::OWN_HEAD_SHARE * dipole.resistance;
    for head in [dipole.heads.0, dipole.heads.1] {
        let (a, b) = (&off.instrument.bodies[head], &on.instrument.bodies[head]);
        let (la, lb) = (a.head_radiation.as_deref().unwrap(), b.head_radiation.as_deref().unwrap());
        assert_eq!(la.cols.len(), lb.cols.len(), "the share dropped a shape from the load");
        assert_eq!(la.mass.iter().map(|m| m.to_bits()).collect::<Vec<_>>(), lb.mass.iter().map(|m| m.to_bits()).collect::<Vec<_>>());
        let h2 = a.h * a.h;
        // A shape's own resistance from the load: the modal rate of that shape alone, projected, through B.
        let own = |load: &crate::radiation::ModalAirLoad, j: usize| -> f64 {
            let v: Vec<f64> = load.cols[j].iter().map(|c| c / h2).collect();
            let p: Vec<f64> = load.cols.iter().map(|c| dot(c, &v)).collect();
            let n = p.len();
            (0..n).map(|s| (0..n).map(|t| p[s] * load.damping[s * n + t] * p[t]).sum::<f64>()).sum()
        };
        let mut volume_shapes = 0;
        for j in 0..la.cols.len() {
            let volume: f64 = la.cols[j].iter().sum();
            let (before, after) = (own(la, j), own(lb, j));
            assert!(
                (after + share * volume * volume - before).abs() <= 1e-9 * before.abs().max(1e-30),
                "shape {j}: {before} without the dipole, {after} with it and share {}", share * volume * volume
            );
            if share * volume * volume > 1e-6 * before {
                volume_shapes += 1;
            }
        }
        assert!(volume_shapes > 0, "no shape carried a share: the test is vacuous");
    }
    let mut ported = kit::kick();
    ported.grid *= 6.0;
    ported.port = Some(0.05);
    ported.head_dipole = spec.head_dipole;
    let error = kit::drum_with_materials(&ported, &[], standard_gas(), &declared).err().expect("a port is not in the law's hybrid");
    assert!(error.contains("port"), "{error}");
}

/// Two plates on one rod shut by a pull that stays: on springs with the dashpot of a rattle they go on bobbing, on felt
/// that loses a quarter of a radian they come to rest, and they rest where the felts' slow stiffness puts them.
#[test]
fn a_shut_pair_comes_to_rest_on_its_felts() {
    use crate::kit_cards::{playable, Setup};
    let swing = |felts: Option<[f64; 3]>| {
        let mut live = playable("hihat", 5.0, &Setup { felts, ..Setup::default() }).unwrap();
        live.set_hihat_pedal(80.0, 0.03).unwrap();
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for frame in 0..8_640 {
            live.read_pressure(&mut [0.0f32]).unwrap();
            let rod = live.instrument().bodies[2].w[0];
            assert!(rod.is_finite());
            if frame >= 4_800 { (low, high) = (low.min(rod), high.max(rod)); }
        }
        high - low
    };
    let (springs, felts) = (swing(None), swing(Some([1.0e5, 8.0e6, 0.25])));
    assert!(springs > 5e-4, "the declared springs bob on: {springs}");
    assert!(felts < 0.5 * springs, "{felts} against {springs}");
}

#[test]
fn a_setting_that_would_do_nothing_or_mislead_is_refused() {
    use crate::kit_cards::{assemble, Setup};
    let refusal = |name: &str, setup: Setup| match assemble(name, 6.0, &setup) {
        Err(why) => why,
        Ok(_) => panic!("{name} took it"),
    };
    assert!(refusal("ride", Setup { filled_to_m: Some(-0.1), ..Setup::default() }).contains("filled-to is a drum's"));
    assert!(refusal("hihat", Setup { wall_shares: Some([0.04; 6]), ..Setup::default() }).contains("wall-absorbs is a drum's"));
    assert!(refusal("splash", Setup { head_losses: [Some(0.05), None], ..Setup::default() }).contains("head-loss is a drum's"));
    assert!(refusal("kick", Setup { rim_places: Some(40), ..Setup::default() }).contains("no second one"));
    assert!(refusal("crash", Setup { felts: Some([1e5, 2e5, 0.25]), ..Setup::default() }).contains("no such pair"));
    assert!(refusal("hihat", Setup { felts: Some([1e5, 2e5, 0.0]), ..Setup::default() }).contains("loss tangent"));
    assert!(refusal("kick", Setup { filled_to_m: Some(0.0), ..Setup::default() }).contains("50 % full"));
    assert!(refusal("tom-12", Setup { plates_lose_every_wave: true, ..Setup::default() }).contains("air-loss all is for a cymbal"));
    assert!(refusal("ride", Setup { plates_lose_every_wave: true, plates_silent: true, ..Setup::default() }).contains("not beside air-loss off"));
    assert!(refusal("snare", Setup { waves_matched: true, ..Setup::default() }).contains("wave-speed sheet is for a cymbal"));
    assert!(refusal("hihat", Setup { held_clock_hz: Some(48_000.0), ..Setup::default() }).contains("a single plate only"));
}

/// The bell of a small cymbal is steep, and a handful of shapes inside it ask for twice the clock that the rest needs.
/// Held to the slower one, the cymbal keeps its other shapes and takes a hard blow; held to half of that, it is refused.
#[test]
fn a_cymbal_held_to_a_clock_gives_up_only_the_few_shapes_of_its_bell() {
    use crate::kit_cards::{assemble, Setup};
    use crate::shell_radiation::rest_modes;
    let set = |held_clock_hz: Option<f64>| Setup { held_clock_hz, waves_matched: true, plates_silent: true, ..Setup::default() };
    let (mut plain, mut held) = (assemble("splash", 2.5, &set(None)).unwrap(), assemble("splash", 2.5, &set(Some(48_000.0))).unwrap());
    assert_eq!((plain.piece.instrument.rate, held.piece.instrument.rate), (96_000.0, 48_000.0));
    let note = held.piece.notes.iter().find(|n| n.contains("follow their force")).expect("it says so");
    assert!(held.piece.notes.iter().any(|n| n.contains("stepped at 48 kHz")), "{note}");
    // Slowing takes nothing from the stiffness or the nodal mass: the shapes at rest are the same bits.
    let shapes = |a: &mut crate::kit_cards::Assembly| rest_modes(&mut a.piece.instrument.bodies[0], 2.0 * std::f64::consts::PI * 10_000.0).unwrap().modes;
    let (a, b) = (shapes(&mut plain), shapes(&mut held));
    assert!(a.len() > 200 && a.iter().zip(&b).all(|(x, y)| x.0.to_bits() == y.0.to_bits() && x.1 == y.1), "{}", a.len());
    // A blow of the stick on the bow, both ways.
    let struck = |assembly: crate::kit_cards::Assembly| {
        let mut ins = assembly.piece.instrument;
        let every = (ins.rate / 48_000.0) as usize;
        let node = ins.bodies[0].footprint(0.07, 0.0, 0.0);
        let force: Vec<(f64, f64)> = vec![(0.0, 0.0), (1.5e-4, 150.0), (3.0e-4, 0.0)];
        for (n, share) in node {
            ins.drives.push(crate::Drive { body: 0, node: n, knots: force.iter().map(|(t, f)| (*t, f * share)).collect() });
        }
        let mut out = vec![0.0; ins.mics.len()];
        let mut most = 0.0_f64;
        for _ in 0..(960 * every) {
            ins.try_step(&mut out).unwrap();
            most = most.max(ins.bodies[0].w.iter().fold(0.0_f64, |a, w| a.max(w.abs())));
        }
        (most, ins.bodies[0].w.clone())
    };
    let ((far, _), (held_far, _)) = (struck(plain), struck(held));
    assert!(far > 1e-4 && (held_far / far - 1.0).abs() < 0.02, "it bends by {far} m, held to the clock by {held_far}");
    let refused = assemble("splash", 2.5, &set(Some(24_000.0))).err().expect("too many");
    assert!(refused.contains("Only a few may be slowed"), "{refused}");
}

/// A plate whose waves are matched to its sheet's speed turns faster at the top of its lattice, by up to 1.29 times, and at
/// the bottom as it did. The clock is chosen for the plate that is there.
#[test]
fn a_matched_cymbal_keeps_its_lowest_modes_and_gets_the_clock_it_needs() {
    use crate::kit_cards::{assemble, Setup};
    use crate::shell_radiation::rest_modes;
    let build = |waves_matched: bool| assemble("splash", 2.5, &Setup { waves_matched, plates_silent: true, ..Setup::default() }).unwrap().piece;
    let (mut plain, mut matched) = (build(false), build(true));
    assert!(matched.notes.iter().any(|n| n.contains("fourth order")) && !plain.notes.iter().any(|n| n.contains("fourth order")));
    let top = |piece: &mut kit::Piece| piece.instrument.bodies[0].max_rate2_with_shell().sqrt();
    let (slow, fast) = (top(&mut plain), top(&mut matched));
    // Where a light cell at the rim is the fastest thing, nothing changes: matching leaves the edge alone.
    assert!((0.999..1.30).contains(&(fast / slow)), "the fastest motion turns {} times as fast", fast / slow);
    assert!(fast / matched.instrument.rate < 2.0, "{} steps a second for {fast} rad/s", matched.instrument.rate);
    let lowest = |piece: &mut kit::Piece| rest_modes(&mut piece.instrument.bodies[0], f64::INFINITY).unwrap().modes[..4].iter().map(|m| m.0).collect::<Vec<f64>>();
    for (a, b) in lowest(&mut plain).iter().zip(lowest(&mut matched)) {
        assert!(b / a > 0.999_999 && b / a < 1.06, "{} Hz became {} Hz", a / std::f64::consts::TAU, b / std::f64::consts::TAU);
    }
}
