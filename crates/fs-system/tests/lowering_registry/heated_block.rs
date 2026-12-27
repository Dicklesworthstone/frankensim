//! G1: a body heated as one temperature takes up its mass times the area under its card's
//! heat-capacity curve. The cards are analytic fixtures, not materials, and the expected heat
//! and temperatures are hand sums.

use super::*;

/// 400 J/(kg K) at 250 K, 600 at 450 K and 500 at 850 K, straight between them.
fn bent() -> PropertyClaim {
    curve_claim(
        "specific_heat_capacity",
        "T",
        vec![(250.0, 400.0), (450.0, 600.0), (850.0, 500.0)],
        SPECIFIC_HEAT,
        "analytic curve",
    )
}

/// The temperature of a block of 8 kg after `heat_j` in 1 s, as a purely thermal solid or as a
/// rigid body that could also move, and its recorded parameters. The card is asked at 293.15 K.
fn heated(
    claim: PropertyClaim,
    kind: DraftPartKind,
    start_kelvin: f64,
    heat_j: f64,
) -> Result<(f64, BTreeMap<String, f64>), String> {
    let mut claims = ClaimSet::new();
    claims.insert_claim(claim).unwrap();
    claims
        .insert_claim(scalar_claim("density", 8000.0, DENSITY, "one density"))
        .unwrap();
    let card = MaterialCard::assemble(tim_paste_card().id().clone(), claims, Vec::new()).unwrap();
    let (mut cards, mut catalog) = (CardStore::new(), EntityCatalog::new());
    let material = cards.insert_material(card);
    let root = catalog.declare(EntityDeclaration::assembly("b")).unwrap();
    let block = catalog
        .declare(EntityDeclaration::part(root, "block"))
        .unwrap();
    let (physics, node): (&[PhysicsDomain], &str) = if kind == DraftPartKind::RigidBody {
        (
            &[PhysicsDomain::Mechanics, PhysicsDomain::Thermal],
            "block.thermal",
        )
    } else {
        (&[PhysicsDomain::Thermal], "block")
    };
    let part = box_part("block", block, kind, material, physics);
    let power = TimeHistory::Constant(QtyAny::new(heat_j, POWER));
    let heater = port_src("heater", block, "thermal", power);
    let mut input = empty_draft("b", root, catalog, vec![part], vec![heater]);
    input.environment.base.ambient_temperature = QtyAny::new(start_kelvin, TEMPERATURE);
    let scenario = Scenario::new("b", 112, input.environment.base.clone());
    let draft = DraftAssembly::admit(input, &scenario).unwrap();
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&draft, &cards)
        .map_err(|error| error.to_string())?;
    lowered.receipt.verify_completeness().unwrap();
    let recorded = lowered.receipt.components[0]
        .parameter_sources
        .iter()
        .map(|source| (source.parameter.clone(), source.value))
        .collect();
    with_cx(&CancelGate::new(), |cx| {
        for _ in 0..8 {
            lowered
                .system
                .step(0.125, cx)
                .map_err(|error| error.to_string())?;
        }
        Ok::<(), String>(())
    })?;
    let ledger = lowered.system.ledger();
    assert!(ledger.energy_residual_j().abs() <= 1.0e-12 * heat_j.abs());
    let body = lowered.node_map[node];
    Ok((*lowered.system.state::<f64>(body).unwrap(), recorded))
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1.0e-12 * expected.abs(),
        "{actual:e} is not {expected:e}"
    );
}

#[test]
fn a_block_takes_up_the_area_under_its_card_s_curve() {
    // Per kilogram from 300 to 450 K, where 450 J/(kg K) rise to 600, and on to 650 K, where
    // they have fallen to 550.
    let area = 0.5 * (450.0 + 600.0) * 150.0 + 0.5 * (600.0 + 550.0) * 200.0;
    for kind in [DraftPartKind::Solid, DraftPartKind::RigidBody] {
        let (kelvin, recorded) = heated(bent(), kind, 300.0, 8.0 * area).unwrap();
        close(kelvin, 650.0);
        close(recorded["heat_capacity.reference"], 8.0 * 443.15);
        close(recorded["heat_capacity.least"], 8.0 * 400.0);
        assert!(!recorded.contains_key("heat_capacity"));
        // Cooling gives the same heat back.
        let (kelvin, _) = heated(bent(), kind, 650.0, -8.0 * area).unwrap();
        close(kelvin, 300.0);
    }
    // The one value at 293.15 K would make 737 K of it.
    assert!(300.0 + area / 443.15 > 730.0);
}

#[test]
fn a_block_is_refused_beyond_its_card_and_not_answered() {
    for (start, heat_j) in [(300.0, 3.0e6), (300.0, -3.0e5), (900.0, 1.0)] {
        let refused = heated(bent(), DraftPartKind::Solid, start, heat_j).unwrap_err();
        assert!(refused.contains("from 250 K to 850 K"), "{refused}");
    }
}

#[test]
fn one_value_at_one_temperature_is_held_as_before() {
    let mut claim = scalar_claim("specific_heat_capacity", 500.0, SPECIFIC_HEAT, "one point");
    claim.validity = ValidityDomain::unconstrained().with("T", 293.15, 293.15);
    let (kelvin, recorded) = heated(claim, DraftPartKind::Solid, 300.0, 4.0e6).unwrap();
    close(kelvin, 1300.0);
    close(recorded["heat_capacity"], 4000.0);
    close(recorded["specific_heat_capacity"], 500.0);
}
