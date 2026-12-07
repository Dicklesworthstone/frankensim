//! G1/G2: live card properties in a two-body thermal contact, with an
//! independent implicit-midpoint energy solve. Values are analytic fixtures.

use super::*;

fn fixture(resistance: bool, high: f64) -> (DraftAssemblyInput, CardStore) {
    let mut cards = CardStore::new();
    let mut material_claims = ClaimSet::new();
    for (name, value, dims) in [
        ("density", 1.0, DENSITY),
        ("specific_heat_capacity", 10.0, SPECIFIC_HEAT),
        ("thermal_conductivity", 2.0, THERMAL_COND),
    ] {
        material_claims
            .insert_claim(scalar_claim(name, value, dims, "analytic contact fixture"))
            .unwrap();
    }
    let material = cards.insert_material(
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic-thermal-storage".into(),
                phase: "solid".into(),
                process: "analytic-fixture".into(),
                revision: 0,
            },
            material_claims,
            Vec::new(),
        )
        .unwrap(),
    );
    let (property, dims, scale) = if resistance {
        (
            "area-specific-thermal-contact-resistance",
            Dims([0, -1, 3, 1, 0, 0]),
            0.1,
        )
    } else {
        ("thermal_conductance", CONDUCTANCE, 1.0)
    };
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(property, dims),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: TEMPERATURE,
                knots: vec![(250.0, scale), (650.0, 5.0 * scale)],
                dims,
            },
            validity: ValidityDomain::unconstrained().with("T", 250.0, high),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: Vec::new(),
            provenance: prov("authored contact curve, not a material measurement"),
        })
        .unwrap();
    let family = if resistance {
        "thermal-contact-resistance"
    } else {
        "thermal-conductance"
    };
    let card = cards
        .insert_interface(family, interface_card(claims, "synthetic-contact"))
        .unwrap();
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("live_contact"))
        .unwrap();
    let mut parts = Vec::new();
    let mut faces = Vec::new();
    for (name, width, temperature) in [("hot", 1.0, 500.0), ("cold", 2.0, 300.0)] {
        let entity = catalog
            .declare(EntityDeclaration::part(root, name))
            .unwrap();
        faces.push(
            catalog
                .declare(EntityDeclaration::surface(entity, "contact"))
                .unwrap(),
        );
        let mut part = box_part(
            name,
            entity,
            DraftPartKind::Solid,
            material,
            &[PhysicsDomain::Thermal],
        );
        part.geometry = DraftGeometrySource::Primitive(PrimitiveShape::Box {
            lx: QtyAny::new(width, LENGTH),
            ly: QtyAny::new(1.0, LENGTH),
            lz: QtyAny::new(1.0, LENGTH),
        });
        part.initial = Some(DraftInitialState {
            position: [QtyAny::new(0.0, LENGTH); 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
            linear_velocity: [QtyAny::new(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
            angular_velocity: [QtyAny::new(0.0, FREQUENCY); 3],
            temperature: Some(QtyAny::new(temperature, TEMPERATURE)),
            fission_power: None,
        });
        parts.push(part);
    }
    let interface = catalog
        .declare(EntityDeclaration::interface(
            root,
            "contact",
            InterfacePair::ordered(faces[0], faces[1]),
        ))
        .unwrap();
    let mut input = empty_draft("live_contact", root, catalog, parts, Vec::new());
    input.time_plan = fixed_time_plan(10.0, 0.1);
    input.interfaces.push(DraftInterfaceDecl {
        name: "contact".into(),
        entity: interface,
        feature_a: faces[0],
        feature_b: faces[1],
        kind: DraftInterfaceKind::ThermalContact {
            law_card: card,
            third_body: None,
            state: vec![(ParameterKey::new("area", AREA), QtyAny::new(0.2, AREA))],
        },
    });
    (input, cards)
}

fn admit(input: DraftAssemblyInput) -> DraftAssembly {
    DraftAssembly::admit(input, &base_scenario("live_contact")).unwrap()
}

#[test]
fn card_contact_curves_follow_live_temperature_and_conserve_energy() {
    let gate = CancelGate::new_clock_free();
    for resistance in [false, true] {
        for series in [false, true] {
            for policy in [
                BlockSolverPolicy::InterfaceNewton,
                BlockSolverPolicy::MonolithicNewtonKrylov(MonolithicConfig::default()),
            ] {
                let (mut input, cards) = fixture(resistance, 650.0);
                if series {
                    let material_card = input.parts[0].materials[0].card;
                    let DraftInterfaceKind::ThermalContact { third_body, .. } =
                        &mut input.interfaces[0].kind
                    else {
                        unreachable!()
                    };
                    *third_body = Some(ThirdBodyDecl {
                        material_card,
                        film_thickness: QtyAny::new(0.1, LENGTH),
                        query_point: Vec::new(),
                    });
                }
                let mut lowered = LoweringRegistry::with_kernel_defaults()
                    .lower(&admit(input), &cards)
                    .unwrap();
                lowered.receipt.verify_completeness().unwrap();
                assert!(
                    lowered.receipt.interfaces[0]
                        .parameter_sources
                        .iter()
                        .any(|p| {
                            p.parameter.ends_with(".reference")
                                && matches!(p.source, ParameterSource::MatDbClaim { .. })
                        })
                );
                if series {
                    let film_area = lowered.receipt.interfaces[0]
                        .parameter_sources
                        .iter()
                        .find(|p| p.parameter == "contact_area")
                        .unwrap();
                    assert_eq!(film_area.value, 0.2);
                    assert!(matches!(
                        &film_area.source,
                        ParameterSource::DeclaredAssemblyField { field, .. }
                            if field == "state.area"
                    ));
                }
                lowered.system.set_solver_policy(policy);
                let nodes = [lowered.node_map["hot"], lowered.node_map["cold"]];
                let mut expected = [500.0_f64, 300.0];
                with_cx(&gate, |cx| {
                    for _ in 0..20 {
                        // Independently solve for heat Q over the whole step:
                        // Q = dt G((T_a_mid+T_b_mid)/2) (T_a_mid-T_b_mid).
                        let (mut lo, mut hi) = (0.0, 10.0 * (expected[0] - expected[1]));
                        for _ in 0..80 {
                            let q = 0.5 * (lo + hi);
                            let a = expected[0] - q / 20.0;
                            let b = expected[1] + q / 40.0;
                            let value = 1.0 + 0.01 * (0.5 * (a + b) - 250.0);
                            let g = if resistance {
                                0.2 / (0.1 * value)
                            } else {
                                value
                            };
                            let g = if series { 4.0 * g / (4.0 + g) } else { g };
                            if q > 0.1 * g * (a - b) {
                                hi = q;
                            } else {
                                lo = q;
                            }
                        }
                        let q = 0.5 * (lo + hi);
                        expected[0] -= q / 10.0;
                        expected[1] += q / 20.0;
                        lowered.system.step(0.1, cx).unwrap();
                        for (node, temperature) in nodes.into_iter().zip(expected) {
                            assert!(
                                (lowered.system.state::<f64>(node).unwrap() - temperature).abs()
                                    < 1.0e-7
                            );
                        }
                    }
                });
                let energy = 10.0 * lowered.system.state::<f64>(nodes[0]).unwrap()
                    + 20.0 * lowered.system.state::<f64>(nodes[1]).unwrap();
                assert!((energy - 11_000.0).abs() < 1.0e-8);
                assert!(lowered.system.ledger().energy_residual_j().abs() < 1.0e-8);
                assert!(lowered.system.ledger().entropy_generated_j_per_k() > 0.0);
            }
        }
    }
}

#[test]
fn a_live_third_body_requires_an_explicit_dimensioned_area() {
    for area in [None, Some(QtyAny::new(0.2, LENGTH))] {
        let (mut input, cards) = fixture(false, 650.0);
        let material_card = input.parts[0].materials[0].card;
        let DraftInterfaceKind::ThermalContact {
            third_body, state, ..
        } = &mut input.interfaces[0].kind
        else {
            unreachable!()
        };
        *third_body = Some(ThirdBodyDecl {
            material_card,
            film_thickness: QtyAny::new(0.1, LENGTH),
            query_point: Vec::new(),
        });
        state.clear();
        if let Some(value) = area {
            state.push((ParameterKey::new("area", value.dims), value));
        }
        let error = LoweringRegistry::with_kernel_defaults()
            .lower(&admit(input), &cards)
            .err()
            .expect("missing or wrong-dimension film area must refuse");
        assert!(matches!(
            error,
            LoweringError::Invalid { item, detail }
                if item == "interface:contact"
                    && detail.contains("contact_area or area [m^2]")
        ));
    }
}

#[test]
fn contact_domain_exit_refuses_without_publishing_heat_or_state() {
    let (mut input, cards) = fixture(false, 401.0);
    input.sources.push(port_src(
        "heater",
        input.parts[0].entity,
        "thermal",
        TimeHistory::Constant(QtyAny::new(2000.0, POWER)),
    ));
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&admit(input), &cards)
        .unwrap();
    lowered
        .system
        .set_solver_policy(BlockSolverPolicy::InterfaceNewton);
    let nodes = [lowered.node_map["hot"], lowered.node_map["cold"]];
    let before = nodes.map(|n| lowered.system.state::<f64>(n).unwrap().to_bits());
    let clock = lowered.system.time_s().to_bits();
    let gate = CancelGate::new_clock_free();
    let error = with_cx(&gate, |cx| lowered.system.step(0.1, cx)).unwrap_err();
    assert!(error.to_string().contains("contact"), "{error}");
    assert_eq!(
        nodes.map(|n| lowered.system.state::<f64>(n).unwrap().to_bits()),
        before
    );
    assert_eq!(lowered.system.time_s().to_bits(), clock);
    assert_eq!(lowered.system.steps(), 0);
    assert_eq!(lowered.system.ledger().energy_residual_j(), 0.0);
}

#[test]
fn pressure_indexed_contact_curve_lowers_at_declared_clamping_pressure() {
    let (mut input, mut cards) = fixture(true, 650.0);
    let rpp_dims = Dims([0, -1, 3, 1, 0, 0]);
    let pressure_dims = Dims([-1, 1, -2, 0, 0, 0]);
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("area-specific-thermal-contact-resistance", rpp_dims),
            value: PropertyValue::Curve {
                abscissa: "P".into(),
                abscissa_dims: pressure_dims,
                knots: vec![(100_000.0, 4.0e-4), (500_000.0, 2.0e-4)],
                dims: rpp_dims,
            },
            validity: ValidityDomain::unconstrained()
                .with("P", 100_000.0, 500_000.0)
                .with("T", 250.0, 650.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: Vec::new(),
            provenance: prov("analytic pressure-indexed thermal contact fixture"),
        })
        .unwrap();
    let p_card = cards
        .insert_interface(
            "thermal-contact-resistance",
            interface_card(claims, "synthetic-pressure-contact"),
        )
        .unwrap();
    let DraftInterfaceKind::ThermalContact {
        law_card, state, ..
    } = &mut input.interfaces[0].kind
    else {
        unreachable!()
    };
    *law_card = p_card;
    state.push((
        ParameterKey::new("P", pressure_dims),
        QtyAny::new(300_000.0, pressure_dims),
    ));
    let mut lowered = LoweringRegistry::with_kernel_defaults()
        .lower(&admit(input), &cards)
        .expect("pressure-indexed R''(P) contact curve must lower at declared clamping pressure");
    lowered.receipt.verify_completeness().unwrap();
    // At P = 300 kPa midpoint: R'' = 3.0e-4 m^2*K/W, area = 0.2 m^2 -> G = 0.2 / 3e-4.
    let g = lowered.receipt.interfaces[0]
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "thermal_conductance")
        .unwrap()
        .value;
    assert!((g - (0.2 / 3.0e-4)).abs() < 1.0e-9, "got G={g}");
    // No live sample: the element stays that constant G while T moves.
    assert!(
        !lowered.receipt.interfaces[0]
            .parameter_sources
            .iter()
            .any(|p| p.parameter.ends_with(".reference"))
    );
    lowered
        .system
        .set_solver_policy(BlockSolverPolicy::InterfaceNewton);
    let g = 0.2 / 3.0e-4;
    let nodes = [lowered.node_map["hot"], lowered.node_map["cold"]];
    let mut expected = [500.0_f64, 300.0];
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        for _ in 0..20 {
            // Implicit midpoint with constant G in closed form (C = 10, 20 J/K):
            // Q = dt G (T_a - T_b - Q/20 - Q/40).
            let q =
                0.1 * g * (expected[0] - expected[1]) / (1.0 + 0.1 * g * (1.0 / 20.0 + 1.0 / 40.0));
            expected[0] -= q / 10.0;
            expected[1] += q / 20.0;
            lowered.system.step(0.1, cx).unwrap();
            for (node, temperature) in nodes.into_iter().zip(expected) {
                let actual = lowered.system.state::<f64>(node).unwrap();
                assert!(
                    (actual - temperature).abs() < 1.0e-7,
                    "{actual} vs {temperature}"
                );
            }
        }
    });
    let energy = 10.0 * lowered.system.state::<f64>(nodes[0]).unwrap()
        + 20.0 * lowered.system.state::<f64>(nodes[1]).unwrap();
    assert!((energy - 11_000.0).abs() < 1.0e-8);
    assert!(lowered.system.ledger().energy_residual_j().abs() < 1.0e-8);
}
