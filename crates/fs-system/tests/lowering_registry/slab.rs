//! G1: a one-cell slab between two held faces passes `A / L` times the area under its card's
//! curve. The cards are analytic fixtures, not materials, and every expected heat is a hand sum.

use super::*;

/// 100 W/(m K) at 250 K, 60 at 450 K and 20 at 850 K, straight between them, filed under `axis`.
fn falling(axis: &str) -> PropertyClaim {
    PropertyClaim {
        value: PropertyValue::Curve {
            abscissa: axis.into(),
            abscissa_dims: TEMPERATURE,
            knots: vec![(250.0, 100.0), (450.0, 60.0), (850.0, 20.0)],
            dims: THERMAL_COND,
        },
        validity: ValidityDomain::unconstrained().with(axis, 250.0, 850.0),
        interpolation: InterpolationPolicy::LinearInside,
        ..scalar_claim("thermal_conductivity", 1.0, THERMAL_COND, "analytic curve")
    }
}

/// The heat [W] into face `a` of a slab 20 mm thick and 0.5 m square whose card is asked at
/// 293.15 K under `axis`, and the names of the slab's recorded parameters.
fn heat(claim: PropertyClaim, axis: &str, a: f64, b: f64) -> (Result<f64, String>, Vec<String>) {
    let mut claims = ClaimSet::new();
    claims.insert_claim(claim).unwrap();
    let card = MaterialCard::assemble(tim_paste_card().id().clone(), claims, Vec::new()).unwrap();
    let (mut cards, mut catalog) = (CardStore::new(), EntityCatalog::new());
    let mut material = mat_ref(cards.insert_material(card));
    material.query_point = vec![(
        ParameterKey::new(axis, TEMPERATURE),
        QtyAny::new(293.15, TEMPERATURE),
    )];
    let root = catalog.declare(EntityDeclaration::assembly("s")).unwrap();
    let slab = catalog
        .declare(EntityDeclaration::part(root, "slab"))
        .unwrap();
    let mut part = box_part(
        "slab",
        slab,
        DraftPartKind::Solid,
        material.card,
        &[PhysicsDomain::Thermal],
    );
    part.geometry = DraftGeometrySource::Primitive(PrimitiveShape::Box {
        lx: QtyAny::new(0.02, LENGTH),
        ly: QtyAny::new(0.5, LENGTH),
        lz: QtyAny::new(0.5, LENGTH),
    });
    part.materials = vec![material];
    part.fidelity = policy_rungs(vec![FidelityRung::OneDField { cells: 1 }]);
    let face = |name: &str, port: &str, kelvin: f64| {
        let held = TimeHistory::Constant(QtyAny::new(kelvin, TEMPERATURE));
        port_src(name, slab, port, held)
    };
    let sources = vec![face("warm", "a", a), face("cold", "b", b)];
    let input = empty_draft("s", root, catalog, vec![part], sources);
    let draft = DraftAssembly::admit(input, &base_scenario("s")).unwrap();
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .unwrap();
    lowered.receipt.verify_completeness().unwrap();
    let recorded = lowered.receipt.components[0]
        .parameter_sources
        .iter()
        .map(|source| source.parameter.clone())
        .collect();
    let stepped = with_cx(&CancelGate::new(), |cx| {
        lowered.system.step(0.1, cx).map(|_| ())
    });
    let heat = stepped.map_err(|error| format!("{error:?}")).map(|()| {
        match lowered.observers[&slab](&lowered.system) {
            Some(fs_system::lowering::Observed::HeatRate(watts)) => watts,
            _ => panic!("a slab observes the heat through it"),
        }
    });
    (heat, recorded)
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1.0e-12 * expected.abs(),
        "{actual:e} is not {expected:e}"
    );
}

#[test]
fn a_slab_passes_the_area_under_its_card_s_curve() {
    // 90 to 60 W/(m K) over the 150 K below the bend, 60 to 25 over the 350 K above it.
    let area = 0.5 * (90.0 + 60.0) * 150.0 + 0.5 * (60.0 + 25.0) * 350.0;
    for (a, b, sign) in [(800.0, 300.0, 1.0), (300.0, 800.0, -1.0)] {
        let (watts, recorded) = heat(falling("T"), "T", a, b);
        close(watts.unwrap(), sign * 12.5 * area);
        assert!(recorded.contains(&"thermal_conductance.reference".to_owned()));
        assert!(!recorded.contains(&"thermal_conductance".to_owned()));
    }
    // The one value at 293.15 K would pass 75 % more.
    assert!(91.37 * 500.0 > 1.74 * area);
}

#[test]
fn a_face_beyond_the_card_is_refused_and_not_answered() {
    let (refused, _) = heat(falling("T"), "T", 900.0, 300.0);
    let refused = refused.unwrap_err();
    assert!(
        refused.contains("from 250 K to 850 K") && refused.contains("900 K and 300 K"),
        "{refused}"
    );
}

#[test]
fn a_card_of_mean_temperatures_is_read_at_the_mean_of_the_faces() {
    let axis = "mean-temperature";
    let (watts, _) = heat(falling(axis), axis, 500.0, 300.0);
    // 70 W/(m K) at 400 K. The area under the same curve would give 176.6 kW.
    close(watts.unwrap(), 12.5 * 70.0 * 200.0);
}

#[test]
fn a_value_known_at_one_temperature_is_held_as_before() {
    let mut claim = scalar_claim("thermal_conductivity", 4.0, THERMAL_COND, "one point");
    claim.validity = ValidityDomain::unconstrained().with("T", 293.15, 293.15);
    let (watts, recorded) = heat(claim, "T", 800.0, 300.0);
    close(watts.unwrap(), 12.5 * 4.0 * 500.0);
    assert!(recorded.contains(&"thermal_conductance".to_owned()));
}
