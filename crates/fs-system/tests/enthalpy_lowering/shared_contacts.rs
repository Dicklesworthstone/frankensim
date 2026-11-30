//! Physical owner composition: one cell receives both radiative exchange
//! and the dissipation of two actual rigid bodies joined by a bushing.

use fs_scenario::entity::EntityId;
use fs_system::lowering::owners::VISCOUS_BUSHING_FAMILY;

use super::*;

pub(super) fn add_bushing_heat_route(
    input: &mut DraftAssemblyInput,
    cards: &mut CardStore,
    sample_face: EntityId,
) {
    let root = input.root;
    let mut faces = Vec::new();
    for (name, velocity, position) in [("left", 1.0, -2.0), ("right", -1.0, -1.0)] {
        let entity = input
            .catalog
            .declare(EntityDeclaration::part(root, name))
            .unwrap();
        let face = input
            .catalog
            .declare(EntityDeclaration::surface(entity, "face"))
            .unwrap();
        faces.push(face);
        // One-metre cubes at density 1 have mass 1 kg. Their relative
        // translation is axial, so this bushing excites no rotation.
        let mut body = input.parts[0].clone();
        body.name = name.to_owned();
        body.entity = entity;
        body.kind = DraftPartKind::RigidBody;
        body.physics = [PhysicsDomain::Mechanics].into();
        let initial = body.initial.as_mut().unwrap();
        initial.position[0] = QtyAny::new(position, LENGTH);
        initial.linear_velocity[0] = QtyAny::new(velocity, Dims([1, 0, -1, 0, 0, 0]));
        initial.temperature = None;
        input.parts.push(body);
    }
    let surface = SurfaceSpec {
        material: MaterialStateId {
            chemistry: "synthetic-calorimeter".to_owned(),
            phase: "declared-equilibrium-solid-liquid".to_owned(),
            process: "analytic-fixture".to_owned(),
            revision: 0,
        },
        texture_frame: "axial-bushing".to_owned(),
    };
    let damping = Dims([0, 1, -1, 0, 0, 0]);
    let torsional_damping = Dims([2, 1, -1, 0, 0, 0]);
    let card = InterfaceSystemCard::assemble(
        surface.clone(),
        surface,
        SystemContext {
            medium: "synthetic viscous bushing".to_owned(),
            third_body: None,
            environment: "isolated axial motion".to_owned(),
            history: "constant damping".to_owned(),
        },
        scalar_claims(&[
            ("damping_x", 1.0, damping),
            ("damping_y", 0.0, damping),
            ("damping_z", 0.0, damping),
            ("damping_rx", 0.0, torsional_damping),
            ("damping_ry", 0.0, torsional_damping),
            ("damping_rz", 0.0, torsional_damping),
        ]),
        Vec::new(),
    )
    .unwrap();
    let law_card = cards
        .insert_interface(VISCOUS_BUSHING_FAMILY, card)
        .unwrap();
    let pair = InterfacePair::ordered(faces[0], faces[1]);
    let entity = input
        .catalog
        .declare(EntityDeclaration::interface(root, "bushing", pair))
        .unwrap();
    input.interfaces.push(DraftInterfaceDecl {
        name: "bushing".to_owned(),
        entity,
        feature_a: faces[0],
        feature_b: faces[1],
        kind: DraftInterfaceKind::MechanicalContact {
            law_card,
            third_body: None,
            state: Vec::new(),
        },
    });
    let pair = InterfacePair::ordered(faces[0], sample_face);
    let entity = input
        .catalog
        .declare(EntityDeclaration::interface(root, "loss-to-sample", pair))
        .unwrap();
    input.interfaces.push(DraftInterfaceDecl {
        name: "loss-to-sample".to_owned(),
        entity,
        feature_a: faces[0],
        feature_b: sample_face,
        kind: DraftInterfaceKind::HeatRoute {
            state: vec![(
                ParameterKey::new("fraction", Dims::NONE),
                QtyAny::dimensionless(1.0),
            )],
        },
    });
}

#[test]
fn radiation_and_bushing_loss_share_owner_cells_without_connection_conflicts() {
    let mut run = lower_case(
        model(),
        305.0,
        0.0,
        TimeScheme::Explicit,
        Case::RadiationWithLoss,
    )
    .unwrap();
    run.receipt.verify_completeness().unwrap();
    let node = run.node_map["thermal-timeline"];
    // Stefan-Boltzmann exchange of equal 1 m^2 surfaces with emissivities
    // 0.8 and 0.6. This bound uses only their actual end temperatures, not
    // the composition solver's heat or temperature guesses.
    let coefficient = 5.670_374_419e-8 / (1.0 / 0.8 + 1.0 / 0.6 - 1.0);
    let initial_rate = coefficient * (315.0_f64.powi(4) - 305.0_f64.powi(4));
    with_cx(|cx| {
        for step in 1..=10 {
            run.system.step(0.1, cx).unwrap();
            let time = f64::from(step) * 0.1;
            let state = run.system.state::<TimelineState<'static>>(node).unwrap();
            let sim = state.simulation();
            let sample_k = sim.temperature_k(CellId(0)).unwrap();
            let neighbour_k = sim.temperature_k(CellId(1)).unwrap();
            let exchanged_j = 40_000.0 - sim.cells()[&CellId(1)].specific_h_j_kg;
            assert!(sample_k > 305.0 && neighbour_k < 315.0);
            let final_rate = coefficient * (neighbour_k.powi(4) - sample_k.powi(4));
            // The hotter cell cools monotonically while the colder cell
            // warms from radiation and damping. Its integrated radiative
            // heat lies between the endpoint rates times elapsed time.
            assert!(exchanged_j / time >= final_rate - 1e-6);
            assert!(exchanged_j / time <= initial_rate + 1e-6);
            // Two free 1 kg masses at +/-1 m/s have E0 = 1 J. With c = 1
            // N s/m, their relative speed decays exp(-2t), so their exact
            // dissipated energy is 1 - exp(-4t). All of it reaches sample;
            // radiation only redistributes the cells' initial 45 kJ.
            let dissipated_j = 1.0 - (-4.0 * time).exp();
            assert!((sim.energy_j() - 45_000.0 - dissipated_j).abs() < 1e-6);
            assert!(run.system.ledger().energy_residual_j().abs() < 1e-7);
        }
    });
}
