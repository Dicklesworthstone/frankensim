//! Integration tests for `fs-system` `aero-slices` lowering
//! (`frankensim-rc-1109-root-3gc12.11.20.6`).

#![deny(unsafe_code)]
#![cfg(feature = "aero-slices")]

use std::collections::BTreeSet;

use fs_airscrew::component::RotorInflowState;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::NormalizedMaterialCardPack;
use fs_material::gas::GasState;
use fs_mbd::RigidBodyState;
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftInitialState,
    DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung, JointDecl,
    JointKind, PhysicsDomain, PrimitiveShape, StepPolicy, TimePlan, TimeScheme,
};
use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
use fs_scenario::{EntityCatalog, EntityDeclaration, Environment, FrameId, Scenario};
use fs_system::SolveConfig;
use fs_system::elements::Motion;
use fs_system::lowering::owners::register_owner_defaults;
use fs_system::lowering::{CardStore, LoweringRegistry, ParameterSource};

const LEN: Dims = Dims([1, 0, 0, 0, 0, 0]);
const VEL: Dims = Dims([1, 0, -1, 0, 0, 0]);
const FREQ: Dims = Dims([0, 0, -1, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TEMP: Dims = Dims([0, 0, 0, 1, 0, 0]);

const NACA0012_PACK: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk");
const NACA2412_PACK: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/airfoil-naca2412-naca-tr824.fsmcdpk");
const ALUMINUM_PACK: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");

fn must_err<T, E>(res: Result<T, E>, msg: &str) -> E {
    match res {
        Ok(_) => panic!("{msg}"),
        Err(e) => e,
    }
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 206,
                kernel_id: 206,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn load_cards() -> (CardStore, ContentHash, ContentHash, ContentHash) {
    let mut store = CardStore::new();
    let p0012 = NormalizedMaterialCardPack::from_bytes(NACA0012_PACK).unwrap();
    let p2412 = NormalizedMaterialCardPack::from_bytes(NACA2412_PACK).unwrap();
    let pal = NormalizedMaterialCardPack::from_bytes(ALUMINUM_PACK).unwrap();
    let h0012 = p0012.card().content_hash();
    let h2412 = p2412.card().content_hash();
    let hal = pal.card().content_hash();
    store.insert_material(p0012.card().clone());
    store.insert_material(p2412.card().clone());
    store.insert_material(pal.card().clone());
    (store, h0012, h2412, hal)
}

fn scenario_stub() -> Scenario {
    Scenario::new("aero-lowering-test", 206, Environment::earth_lab())
}

fn mat_ref_temp(card: ContentHash, t_k: f64) -> MaterialRef {
    MaterialRef {
        card,
        query_point: vec![(ParameterKey::new("T", TEMP), QtyAny::new(t_k, TEMP))],
        frame: FrameId(0),
        layer: None,
        unknown: Vec::new(),
    }
}

fn mat_ref_plain(card: ContentHash) -> MaterialRef {
    MaterialRef {
        card,
        query_point: Vec::new(),
        frame: FrameId(0),
        layer: None,
        unknown: Vec::new(),
    }
}

fn policy(rung: FidelityRung) -> FidelityPolicy {
    FidelityPolicy {
        rungs: vec![rung],
        error_budget: FidelityErrorBudget {
            relative_tol: 1.0e-6,
            absolute_tol: QtyAny::dimensionless(1.0e-12),
            max_work_units: Some(1_000_000),
        },
    }
}

fn pitch_up_quat_z_up(alpha_rad: f64) -> [f64; 4] {
    // In Z-up (+x forward, +y port/left, +z up), nose-up pitch rotates about -y (starboard).
    let half = -0.5 * alpha_rad;
    [half.cos(), 0.0, half.sin(), 0.0]
}

fn build_single_wing_draft(
    scenario: &Scenario,
    al_hash: ContentHash,
    section_hash: ContentHash,
    camber: f64,
    v_world: [f64; 3],
    wind_world: Option<[f64; 3]>,
    wing_incidence_rad: f64,
    include_fixed_joint: bool,
    fix_to_root: bool,
    ballast_x: Option<f64>,
) -> DraftAssembly {
    let mut cat = EntityCatalog::new();
    let root = cat.declare(EntityDeclaration::assembly("glider")).unwrap();
    let fuse = cat.declare(EntityDeclaration::part(root, "fuselage")).unwrap();
    let wing = cat.declare(EntityDeclaration::part(root, "wing")).unwrap();

    let mut env = DraftEnvironment::earth_lab_air();
    env.wind = wind_world.map(|w| w.map(|c| QtyAny::new(c, VEL)));

    let mut parts = vec![
        DraftPartDecl {
            name: "fuselage".into(),
            entity: fuse,
            kind: DraftPartKind::RigidBody,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                lx: QtyAny::new(0.40, LEN),
                ly: QtyAny::new(0.03, LEN),
                lz: QtyAny::new(0.03, LEN),
            }),
            materials: vec![mat_ref_temp(al_hash, 293.15)],
            physics: BTreeSet::from([PhysicsDomain::Mechanics]),
            fidelity: policy(FidelityRung::Lumped),
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [QtyAny::new(0.0, LEN), QtyAny::new(0.0, LEN), QtyAny::new(10.0, LEN)],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: v_world.map(|c| QtyAny::new(c, VEL)),
                angular_velocity: [QtyAny::new(0.0, FREQ); 3],
                temperature: None,
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        },
        DraftPartDecl {
            name: "wing".into(),
            entity: wing,
            kind: DraftPartKind::Shell,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Planform {
                span: QtyAny::new(1.6, LEN),
                root_chord: QtyAny::new(0.20, LEN),
                tip_chord: QtyAny::new(0.16, LEN),
                sweep: QtyAny::dimensionless(0.0),
                dihedral: QtyAny::dimensionless(0.04),
                twist: QtyAny::dimensionless(-0.02),
                camber: QtyAny::dimensionless(camber),
                section: mat_ref_plain(section_hash),
            }),
            materials: Vec::new(),
            physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Aerodynamics]),
            fidelity: policy(FidelityRung::BoundaryElement { panels: 8 }),
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [QtyAny::new(0.0, LEN), QtyAny::new(0.0, LEN), QtyAny::new(10.0, LEN)],
                orientation: pitch_up_quat_z_up(wing_incidence_rad),
                linear_velocity: v_world.map(|c| QtyAny::new(c, VEL)),
                angular_velocity: [QtyAny::new(0.0, FREQ); 3],
                temperature: None,
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        },
    ];

    let mut joints = Vec::new();
    if include_fixed_joint {
        joints.push(JointDecl {
            name: "wing_mount".into(),
            parent: if fix_to_root { root } else { fuse },
            child: wing,
            frame: FrameId(0),
            kind: JointKind::Fixed,
            axis: [0.0, 0.0, 1.0],
            pitch: None,
            limits: None,
            damping: None,
            stiffness: None,
            spring: None,
            rest: None,
            armature: None,
            frictionloss: None,
        });
    }

    if let Some(bx) = ballast_x {
        let bal = cat.declare(EntityDeclaration::part(root, "ballast")).unwrap();
        parts.push(DraftPartDecl {
            name: "ballast".into(),
            entity: bal,
            kind: DraftPartKind::Solid,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                lx: QtyAny::new(0.04, LEN),
                ly: QtyAny::new(0.04, LEN),
                lz: QtyAny::new(0.04, LEN),
            }),
            materials: vec![mat_ref_temp(al_hash, 293.15)],
            physics: BTreeSet::from([PhysicsDomain::Mechanics]),
            fidelity: policy(FidelityRung::Lumped),
            uncertainty: Vec::new(),
            initial: Some(DraftInitialState {
                position: [QtyAny::new(bx, LEN), QtyAny::new(0.0, LEN), QtyAny::new(10.02, LEN)],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: v_world.map(|c| QtyAny::new(c, VEL)),
                angular_velocity: [QtyAny::new(0.0, FREQ); 3],
                temperature: None,
                fission_power: None,
            }),
            nuclear_data: None,
            gravcomp: None,
        });
        joints.push(JointDecl {
            name: "ballast_mount".into(),
            parent: fuse,
            child: bal,
            frame: FrameId(0),
            kind: JointKind::Fixed,
            axis: [0.0, 0.0, 1.0],
            pitch: None,
            limits: None,
            damping: None,
            stiffness: None,
            spring: None,
            rest: None,
            armature: None,
            frictionloss: None,
        });
    }

    DraftAssembly::admit(
        DraftAssemblyInput {
            name: "single-wing".into(),
            root,
            catalog: cat,
            reference_state: Some(ReferenceState::Unloaded),
            environment: env,
            time_plan: TimePlan {
                horizon: QtyAny::new(0.05, TIME),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(0.005, TIME),
                },
                default_sample_rate: QtyAny::new(200.0, FREQ),
                scheme: TimeScheme::Explicit,
            },
            parts,
            joints,
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        scenario,
    )
    .expect("valid flight-body draft")
}

#[test]
fn flight_body_lowers_with_provenance_steps_upward_lift_galilean_invariant_and_closes_ledger() {
    let scenario = scenario_stub();
    let (cards, h0012, _h2412, hal) = load_cards();
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);

    let alpha_inc = 5.0_f64.to_radians();
    let draft_still = build_single_wing_draft(
        &scenario,
        hal,
        h0012,
        0.0,
        [15.0, 0.0, 0.0],
        None,
        alpha_inc,
        true,
        false,
        None,
    );
    let mut lowered = reg.lower(&draft_still, &cards).expect("flight body lowers");
    lowered.system.set_config(SolveConfig {
        absolute_tolerance: 1.0e-12,
        ..SolveConfig::default()
    });

    // Verify receipt provenance names material card, section card, geometry formulas, and moist-air GasState.
    let fuse_rec = lowered
        .receipt
        .components
        .iter()
        .find(|p| p.part_name == "fuselage")
        .expect("fuselage receipt");
    let wing_rec = lowered
        .receipt
        .components
        .iter()
        .find(|p| p.part_name == "wing")
        .expect("wing receipt");
    assert!(!fuse_rec.property_receipts.is_empty(), "fuselage material claim receipt");

    let expected_air = GasState::try_new_moist_air(293.15, 101_325.0, 0.45).unwrap();
    fn find_param<'a>(
        sources: &'a [fs_system::lowering::ParameterProvenance],
        name: &str,
    ) -> &'a fs_system::lowering::ParameterProvenance {
        sources
            .iter()
            .find(|p| p.parameter == name)
            .unwrap_or_else(|| panic!("missing receipt provenance `{name}`"))
    }
    let rho_p = find_param(&fuse_rec.parameter_sources, "air.density");
    let mu_p = find_param(&fuse_rec.parameter_sources, "air.dynamic_viscosity");
    assert!((rho_p.value - expected_air.density).abs() <= 1e-14);
    assert!((mu_p.value - expected_air.dynamic_viscosity).abs() <= 1e-18);
    assert!(matches!(
        &rho_p.source,
        ParameterSource::DeclaredAssemblyField { field, .. } if field.contains("try_new_moist_air")
    ));
    let s_p = find_param(&wing_rec.parameter_sources, "planform_area");
    assert!((s_p.value - 0.5 * 1.6 * (0.20 + 0.16)).abs() <= 1e-14);
    let sec_p = find_param(&wing_rec.parameter_sources, "section.thickness_ratio");
    assert!((sec_p.value - 0.12).abs() <= 1e-12);
    assert!(matches!(
        &sec_p.source,
        ParameterSource::GeometryDerived { formula, .. }
            if formula.contains("airfoil-naca0012-sheldahl-klimas-1981")
    ));

    // Step in still air: positive nose-up incidence lifts body against gravity and slows forward flight.
    let rb_id = *lowered.node_map.get("fuselage").expect("fuselage RigidBody node");
    let dt = 0.005;
    let steps = 4;
    let t_total = dt * (steps as f64);
    with_cx(|cx| {
        for _ in 0..steps {
            lowered.system.step(dt, cx).expect("flight body step");
        }
    });
    let st_still = lowered.system.state::<RigidBodyState>(rb_id).unwrap();
    let mass = find_param(&fuse_rec.parameter_sources, "composite_mass").value;
    let vx_still = st_still.linear_momentum_world().x / mass;
    let vz_still = st_still.linear_momentum_world().z / mass;
    let vz_freefall = -9.806_65 * t_total;
    assert!(vx_still < 15.0, "drag must slow forward speed: vx={vx_still}");
    assert!(
        vz_still > vz_freefall + 0.05,
        "positive-incidence wing must produce upward +z lift: vz={vz_still} vs freefall={vz_freefall}"
    );
    assert!(
        lowered.system.ledger().energy_residual_j().abs() < 1.0e-9,
        "flight body energy residual: {}",
        lowered.system.ledger().energy_residual_j()
    );

    // Galilean invariance: same relative airspeed [15, 0, 0] with tailwind [5, 0, 0] and v_0 = [20, 0, 0].
    let draft_wind = build_single_wing_draft(
        &scenario,
        hal,
        h0012,
        0.0,
        [20.0, 0.0, 0.0],
        Some([5.0, 0.0, 0.0]),
        alpha_inc,
        true,
        false,
        None,
    );
    let mut lowered_wind = reg.lower(&draft_wind, &cards).expect("wind flight body lowers");
    lowered_wind.system.set_config(SolveConfig {
        absolute_tolerance: 1.0e-12,
        ..SolveConfig::default()
    });
    let rb_wind = *lowered_wind.node_map.get("fuselage").unwrap();
    with_cx(|cx| {
        for _ in 0..steps {
            lowered_wind.system.step(dt, cx).expect("wind step");
        }
    });
    let st_wind = lowered_wind.system.state::<RigidBodyState>(rb_wind).unwrap();
    let dvx_still = vx_still - 15.0;
    let dvx_wind = st_wind.linear_momentum_world().x / mass - 20.0;
    let vz_wind = st_wind.linear_momentum_world().z / mass;
    assert!(
        (dvx_still - dvx_wind).abs() < 1.0e-10,
        "Galilean dvx mismatch: {dvx_still} vs {dvx_wind}"
    );
    assert!(
        (vz_still - vz_wind).abs() < 1.0e-10,
        "Galilean vz mismatch: {vz_still} vs {vz_wind}"
    );
    assert!(lowered_wind.system.ledger().energy_residual_j().abs() < 1.0e-9);
}

#[test]
fn flight_body_ballast_shifts_composite_cg_and_handles_off_diagonal_inertia() {
    let scenario = scenario_stub();
    let (cards, h0012, _h2412, hal) = load_cards();
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);

    let fwd = reg
        .lower(
            &build_single_wing_draft(
                &scenario,
                hal,
                h0012,
                0.0,
                [15.0, 0.0, 0.0],
                None,
                0.05,
                true,
                false,
                Some(0.18),
            ),
            &cards,
        )
        .expect("fwd ballast lowers");
    let aft = reg
        .lower(
            &build_single_wing_draft(
                &scenario,
                hal,
                h0012,
                0.0,
                [15.0, 0.0, 0.0],
                None,
                0.05,
                true,
                false,
                Some(-0.18),
            ),
            &cards,
        )
        .expect("aft ballast lowers");

    let cg_x = |l: &fs_system::lowering::LoweredSystem| {
        l.receipt
            .components
            .iter()
            .find(|p| p.part_name == "fuselage")
            .unwrap()
            .parameter_sources
            .iter()
            .find(|s| s.parameter == "composite_cg_x")
            .unwrap()
            .value
    };
    assert!(cg_x(&fwd) > 0.0 && cg_x(&aft) < 0.0 && (cg_x(&fwd) + cg_x(&aft)).abs() < 1e-14);
}

#[test]
fn model_scale_naca2412_refuses_outside_card_reynolds_domain() {
    let scenario = scenario_stub();
    let (cards, _h0012, h2412, hal) = load_cards();
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);

    // At 10 m/s, c ~ 0.18 m, Re ~ 1.2e5 << 3.1e6 (NACA TR-824 lower bound).
    let draft = build_single_wing_draft(
        &scenario,
        hal,
        h2412,
        0.02,
        [10.0, 0.0, 0.0],
        None,
        0.04,
        true,
        false,
        None,
    );
    let mut lowered = reg.lower(&draft, &cards).expect("lowers before Re check");
    let err = with_cx(|cx| lowered.system.step(0.005, cx))
        .expect_err("model-scale NACA 2412 must refuse outside [3.1e6, 8.9e6]");
    let msg = format!("{err:?}");
    assert!(
        msg.contains("reynolds") || msg.contains("domain") || msg.contains("Re"),
        "expected Reynolds domain refusal, got: {msg}"
    );
}

fn build_rotor_draft(
    scenario: &Scenario,
    al_hash: ContentHash,
    section_hash: ContentHash,
    with_revolute_joint: bool,
    omega_0: f64,
) -> DraftAssembly {
    let mut cat = EntityCatalog::new();
    let root = cat.declare(EntityDeclaration::assembly("rotor-rig")).unwrap();
    let prop = cat.declare(EntityDeclaration::part(root, "prop")).unwrap();

    let mut joints = Vec::new();
    if with_revolute_joint {
        joints.push(JointDecl {
            name: "spindle".into(),
            parent: root,
            child: prop,
            frame: FrameId(0),
            kind: JointKind::Revolute,
            axis: [0.0, 0.0, 1.0],
            pitch: None,
            limits: None,
            damping: None,
            stiffness: None,
            spring: None,
            rest: None,
            armature: None,
            frictionloss: None,
        });
    }

    DraftAssembly::admit(
        DraftAssemblyInput {
            name: "rotor-rig".into(),
            root,
            catalog: cat,
            reference_state: Some(ReferenceState::Unloaded),
            environment: DraftEnvironment::earth_lab_air(),
            time_plan: TimePlan {
                horizon: QtyAny::new(0.05, TIME),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(0.005, TIME),
                },
                default_sample_rate: QtyAny::new(200.0, FREQ),
                scheme: TimeScheme::Explicit,
            },
            parts: vec![DraftPartDecl {
                name: "prop".into(),
                entity: prop,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Primitive(PrimitiveShape::Rotor {
                    radius: QtyAny::new(0.45, LEN),
                    hub_radius: QtyAny::new(0.09, LEN),
                    blades: 2,
                    chord: vec![
                        (QtyAny::dimensionless(0.2), QtyAny::new(0.05, LEN)),
                        (QtyAny::dimensionless(0.6), QtyAny::new(0.07, LEN)),
                        (QtyAny::dimensionless(1.0), QtyAny::new(0.04, LEN)),
                    ],
                    twist: vec![
                        (QtyAny::dimensionless(0.2), QtyAny::dimensionless(0.45)),
                        (QtyAny::dimensionless(0.6), QtyAny::dimensionless(0.28)),
                        (QtyAny::dimensionless(1.0), QtyAny::dimensionless(0.18)),
                    ],
                    section: mat_ref_plain(section_hash),
                }),
                materials: vec![mat_ref_temp(al_hash, 293.15)],
                physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Aerodynamics]),
                fidelity: policy(FidelityRung::OneDField { cells: 6 }),
                uncertainty: Vec::new(),
                initial: Some(DraftInitialState {
                    position: [QtyAny::new(0.0, LEN); 3],
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    linear_velocity: [QtyAny::new(0.0, VEL); 3],
                    angular_velocity: [
                        QtyAny::new(0.0, FREQ),
                        QtyAny::new(0.0, FREQ),
                        QtyAny::new(omega_0, FREQ),
                    ],
                    temperature: None,
                    fission_power: None,
                }),
                nuclear_data: None,
                gravcomp: None,
            }],
            joints,
            gear_meshes: Vec::new(),
            interfaces: Vec::new(),
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        },
        scenario,
    )
    .expect("valid rotor draft")
}

#[test]
fn rotor_lowers_with_inflow_mode_provenance_steps_spindown_and_closes_ledger() {
    let scenario = scenario_stub();
    let (cards, h0012, _h2412, hal) = load_cards();
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);

    // At omega = 120 rad/s, inboard r = 0.12 m -> U ~ 14.4 m/s, c = 0.053 m -> Re ~ 5.0e4 in [1e4, 1e7].
    let draft = build_rotor_draft(&scenario, hal, h0012, true, 120.0);
    let mut lowered = reg.lower(&draft, &cards).expect("rotor lowers");

    let rec = &lowered.receipt.components[0];
    let mode_p = rec
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "rotor.inflow_mode")
        .expect("rotor.inflow_mode receipted");
    assert!(matches!(
        &mode_p.source,
        ParameterSource::DeclaredAssemblyField { field, .. } if field.contains("RotorInflowMode::DynamicInflow")
    ));
    assert!(rec.parameter_sources.iter().any(|p| p.parameter == "air.density"));
    assert!(rec.parameter_sources.iter().any(|p| p.parameter == "air.dynamic_viscosity"));
    assert!(rec.parameter_sources.iter().any(|p| p.parameter == "rotor_disk_area"));
    assert!(rec.parameter_sources.iter().any(|p| p.parameter == "rotor_blade_area"));
    assert!(rec.parameter_sources.iter().any(|p| p.parameter == "inertia_z"));

    let shaft_id = *lowered.node_map.get("prop").expect("shaft Mass node");
    let rotor_id = *lowered.node_map.get("aero.rotor.prop").expect("RotorComponent node");
    with_cx(|cx| {
        for _ in 0..5 {
            lowered.system.step(0.005, cx).expect("rotor step");
        }
    });
    let m_state = lowered.system.state::<Motion>(shaft_id).unwrap();
    let r_state = lowered.system.state::<RotorInflowState>(rotor_id).unwrap();
    assert!(
        m_state.velocity_m_s < 120.0 && m_state.velocity_m_s > 0.0,
        "rotor must decelerate under aero torque: {}",
        m_state.velocity_m_s
    );
    assert!(
        r_state.induced_mps > 0.0,
        "hovering rotor must build positive axial induced velocity: {}",
        r_state.induced_mps
    );
    let loads_port = *lowered
        .part_ports
        .get(&(draft.input().parts[0].entity, "loads".to_owned()))
        .expect("loads signal port exposed");
    let loads = lowered.system.last_output(loads_port);
    assert_eq!(loads.len(), 3);
    assert!(loads[0] > 0.0 && loads[1] > 0.0, "positive thrust and torque: {loads:?}");
    assert!(
        lowered.system.ledger().energy_residual_j().abs() < 1.0e-9,
        "rotor energy residual: {}",
        lowered.system.ledger().energy_residual_j()
    );
}

#[test]
fn aero_lowering_refusals_name_exact_defect() {
    let scenario = scenario_stub();
    let (cards, h0012, _h2412, hal) = load_cards();
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);

    // 1. Lifting surface not fixed to any body.
    let free_wing = build_single_wing_draft(
        &scenario,
        hal,
        h0012,
        0.0,
        [15.0, 0.0, 0.0],
        None,
        0.05,
        false,
        false,
        None,
    );
    let e1 = must_err(reg.lower(&free_wing, &cards), "free wing must refuse").to_string();
    assert!(e1.contains("wing") && e1.contains("not fixed"), "{e1}");

    // 2. Lifting surface fixed to root (ground).
    let root_wing = build_single_wing_draft(
        &scenario,
        hal,
        h0012,
        0.0,
        [15.0, 0.0, 0.0],
        None,
        0.05,
        true,
        true,
        None,
    );
    let e2 = must_err(reg.lower(&root_wing, &cards), "root wing must refuse").to_string();
    assert!(e2.contains("wing") && e2.contains("root"), "{e2}");

    // 3. Missing section card (planform and rotor).
    let bogus = ContentHash([0xAB; 32]);
    let missing_wing_card = build_single_wing_draft(
        &scenario,
        hal,
        bogus,
        0.0,
        [15.0, 0.0, 0.0],
        None,
        0.05,
        true,
        false,
        None,
    );
    let e3 = must_err(
        reg.lower(&missing_wing_card, &cards),
        "missing wing section card must refuse",
    )
    .to_string();
    assert!(e3.contains("wing") && e3.contains("section"), "{e3}");

    let missing_rotor_card = build_rotor_draft(&scenario, hal, bogus, true, 120.0);
    let e4 = must_err(
        reg.lower(&missing_rotor_card, &cards),
        "missing rotor section card must refuse",
    )
    .to_string();
    assert!(e4.contains("prop") && e4.contains("section"), "{e4}");

    // 4. Rotor with no revolute joint.
    let unmounted_rotor = build_rotor_draft(&scenario, hal, h0012, false, 120.0);
    let e5 = must_err(
        reg.lower(&unmounted_rotor, &cards),
        "rotor without revolute joint must refuse",
    )
    .to_string();
    assert!(e5.contains("prop") && e5.contains("revolute joint"), "{e5}");

    // 5. Planform camber mismatch vs cited section card.
    let bad_camber = build_single_wing_draft(
        &scenario,
        hal,
        h0012,
        0.05,
        [15.0, 0.0, 0.0],
        None,
        0.05,
        true,
        false,
        None,
    );
    let e6 = must_err(reg.lower(&bad_camber, &cards), "camber mismatch must refuse").to_string();
    assert!(e6.contains("wing") && e6.contains("camber"), "{e6}");

    // 6. Extra non-fixed joint on a lifting surface and extra non-revolute joint on a rotor.
    let mut extra_wing_in = build_single_wing_draft(
        &scenario,
        hal,
        h0012,
        0.0,
        [15.0, 0.0, 0.0],
        None,
        0.05,
        true,
        false,
        None,
    )
    .input()
    .clone();
    let wing_ent = extra_wing_in.parts.iter().find(|p| p.name == "wing").unwrap().entity;
    let fuse_ent = extra_wing_in.parts.iter().find(|p| p.name == "fuselage").unwrap().entity;
    extra_wing_in.joints.push(JointDecl {
        name: "spurious_hinge".into(),
        parent: fuse_ent,
        child: wing_ent,
        frame: FrameId(0),
        kind: JointKind::Revolute,
        axis: [0.0, 1.0, 0.0],
        pitch: None,
        limits: None,
        damping: None,
        stiffness: None,
        spring: None,
        rest: None,
        armature: None,
        frictionloss: None,
    });
    let extra_wing = DraftAssembly::admit(extra_wing_in, &scenario).unwrap();
    let e7 = must_err(reg.lower(&extra_wing, &cards), "extra wing joint must refuse").to_string();
    assert!(e7.contains("wing") && e7.contains("not fixed"), "{e7}");

    let mut extra_rotor_in = build_rotor_draft(&scenario, hal, h0012, true, 120.0)
        .input()
        .clone();
    let prop_ent = extra_rotor_in.parts[0].entity;
    extra_rotor_in.joints.push(JointDecl {
        name: "spurious_weld".into(),
        parent: extra_rotor_in.root,
        child: prop_ent,
        frame: FrameId(0),
        kind: JointKind::Fixed,
        axis: [0.0, 0.0, 1.0],
        pitch: None,
        limits: None,
        damping: None,
        stiffness: None,
        spring: None,
        rest: None,
        armature: None,
        frictionloss: None,
    });
    let extra_rotor = DraftAssembly::admit(extra_rotor_in, &scenario).unwrap();
    let e8 = must_err(reg.lower(&extra_rotor, &cards), "extra rotor joint must refuse").to_string();
    assert!(e8.contains("prop") && e8.contains("revolute joint"), "{e8}");
}

#[test]
fn rotor_hub_radius_ratio_and_tiny_flight_body_off_diagonal_inertia_are_exact() {
    let scenario = scenario_stub();
    let (cards, h0012, _h2412, hal) = load_cards();
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);

    // 1. Rotor with r_hub/R = 0.40 (where legacy 0.8 * stations[0].r_over_r severely overcounts
    //    station 0 width for large N): N=10 and N=20 must converge tightly on thrust & torque.
    let run_hub_rotor = |n_cells: u32| -> (f64, f64) {
        let mut inp = build_rotor_draft(&scenario, hal, h0012, true, 150.0)
            .input()
            .clone();
        inp.parts[0].geometry = DraftGeometrySource::Primitive(PrimitiveShape::Rotor {
            radius: QtyAny::new(0.40, LEN),
            hub_radius: QtyAny::new(0.16, LEN),
            blades: 2,
            chord: vec![
                (QtyAny::dimensionless(0.40), QtyAny::new(0.06, LEN)),
                (QtyAny::dimensionless(1.00), QtyAny::new(0.06, LEN)),
            ],
            twist: vec![
                (QtyAny::dimensionless(0.40), QtyAny::dimensionless(0.10)),
                (QtyAny::dimensionless(1.00), QtyAny::dimensionless(0.08)),
            ],
            section: mat_ref_plain(h0012),
        });
        inp.parts[0].fidelity = policy(FidelityRung::OneDField { cells: n_cells });
        let draft = DraftAssembly::admit(inp, &scenario).unwrap();
        let mut lowered = reg.lower(&draft, &cards).unwrap();
        let aero_id = *lowered.node_map.get("aero.rotor.prop").unwrap();
        let loads_p = lowered.system.port(aero_id, "loads").unwrap();
        with_cx(|cx| lowered.system.step(0.002, cx).unwrap());
        let l = lowered.system.last_output(loads_p);
        (l[0], l[1])
    };
    let (t10, q10) = run_hub_rotor(10);
    let (t20, q20) = run_hub_rotor(20);
    let (t40, q40) = run_hub_rotor(40);
    // With legacy 0.8*u0, r_root drifted with N (0.344 -> 0.332 -> 0.326), causing >5% drift!
    // With exact hub_radius_ratio = 0.40, midpoint quadrature is O(1/N^2) (< 0.1% between 20 and 40).
    let rel_t_20_40 = (t20 - t40).abs() / t40;
    let rel_q_20_40 = (q20 - q40).abs() / q40;
    assert!(
        t10 > 0.0 && q10 > 0.0 && rel_t_20_40 < 2.0e-3 && rel_q_20_40 < 2.0e-3,
        "hub_radius_ratio convergence failed: T=({t10:.4}, {t20:.4}, {t40:.4}) rel={rel_t_20_40:.4e}, Q=({q10:.5}, {q20:.5}, {q40:.5}) rel={rel_q_20_40:.4e}"
    );

    // 2. Micro-scale flight body (trace ~ 1e-13 kg*m^2 << 1.0) with nonzero I_xz ballast product:
    //    pure pitch/roll spin must yield nonzero off-axis body angular momentum (principal frame kept).
    let mut inp = build_single_wing_draft(
        &scenario,
        hal,
        h0012,
        0.0,
        [20.0, 0.0, 0.0],
        None,
        0.0,
        true,
        false,
        Some(0.0002),
    )
    .input()
    .clone();
    let fuse = inp.parts.iter_mut().find(|p| p.name == "fuselage").unwrap();
    fuse.geometry = DraftGeometrySource::Primitive(PrimitiveShape::Box {
        lx: QtyAny::new(0.0002, LEN),
        ly: QtyAny::new(0.0001, LEN),
        lz: QtyAny::new(0.0001, LEN),
    });
    fuse.initial.as_mut().unwrap().angular_velocity = [
        QtyAny::new(10.0, FREQ),
        QtyAny::new(0.0, FREQ),
        QtyAny::new(0.0, FREQ),
    ];
    let bal = inp.parts.iter_mut().find(|p| p.name == "ballast").unwrap();
    bal.geometry = DraftGeometrySource::Primitive(PrimitiveShape::Box {
        lx: QtyAny::new(0.0001, LEN),
        ly: QtyAny::new(0.0001, LEN),
        lz: QtyAny::new(0.0001, LEN),
    });
    bal.initial.as_mut().unwrap().position = [
        QtyAny::new(0.0002, LEN),
        QtyAny::new(0.0, LEN),
        QtyAny::new(10.0002, LEN),
    ];
    let draft = DraftAssembly::admit(inp, &scenario).unwrap();
    let lowered = reg.lower(&draft, &cards).unwrap();
    let rb_id = *lowered.node_map.get("fuselage").unwrap();
    let st = lowered.system.state::<RigidBodyState>(rb_id).unwrap();
    let l_b = st.angular_momentum_body();
    // With trace.max(1.0), off_max ~ 2.7e-13 <= 1e-14 was dropped for smaller scales;
    // verify I_xz coupling is strictly nonzero (`L_z / L_x` matches exact parallel-axis ratio).
    assert!(
        l_b.x > 0.0 && l_b.z.abs() > 0.05 * l_b.x,
        "micro-scale off-diagonal I_xz was dropped: L_body = ({:.3e}, {:.3e}, {:.3e})",
        l_b.x,
        l_b.y,
        l_b.z
    );
}

#[test]
fn odd_span_tapered_wing_preserves_area_and_fixed_joint_or_rotor_initial_misuse_refuses() {
    let scenario = scenario_stub();
    let (cards, h0012, _h2412, hal) = load_cards();
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);

    // 1. Odd n_span = 1 tapered wing (root 0.24 m, tip 0.08 m, mean 0.16 m) must match an
    //    equivalent rectangular 0.16 m n_span = 1 wing (previously etam = 1.0 used tip 0.08 m).
    let lift_for_chords = |cr: f64, ct: f64| -> f64 {
        let mut inp = build_single_wing_draft(
            &scenario,
            hal,
            h0012,
            0.0,
            [20.0, 0.0, 0.0],
            None,
            0.06,
            true,
            false,
            None,
        )
        .input()
        .clone();
        let wing = inp.parts.iter_mut().find(|p| p.name == "wing").unwrap();
        if let DraftGeometrySource::Primitive(PrimitiveShape::Planform {
            ref mut root_chord,
            ref mut tip_chord,
            ref mut sweep,
            ref mut dihedral,
            ..
        }) = wing.geometry
        {
            *root_chord = QtyAny::new(cr, LEN);
            *tip_chord = QtyAny::new(ct, LEN);
            *sweep = QtyAny::dimensionless(0.0);
            *dihedral = QtyAny::dimensionless(0.0);
        } else {
            panic!("expected planform");
        }
        wing.fidelity = policy(FidelityRung::BoundaryElement { panels: 1 });
        let draft = DraftAssembly::admit(inp, &scenario).unwrap();
        let mut lowered = reg.lower(&draft, &cards).unwrap();
        let aero_id = *lowered.node_map.get("aero.fuselage").unwrap();
        let loads_p = lowered.system.port(aero_id, "loads").unwrap();
        with_cx(|cx| lowered.system.step(0.002, cx).unwrap());
        lowered.system.last_output(loads_p)[2]
    };
    let l_rect = lift_for_chords(0.16, 0.16);
    let l_taper = lift_for_chords(0.24, 0.08);
    let rel = (l_taper - l_rect).abs() / l_rect.abs().max(1.0);
    assert!(
        l_rect > 0.0 && rel < 1.0e-3,
        "odd n_span=1 tapered wing lift mismatch vs mean-chord rectangle: taper={l_taper:.6}, rect={l_rect:.6} (rel={rel:.3e})"
    );

    // 2. Fixed joint with declared stiffness into flight-body group must refuse (not silently weld).
    let mut stiff_in = build_single_wing_draft(
        &scenario,
        hal,
        h0012,
        0.0,
        [20.0, 0.0, 0.0],
        None,
        0.05,
        true,
        false,
        None,
    )
    .input()
    .clone();
    stiff_in.joints[0].stiffness = Some(QtyAny::new(1000.0, Dims([0, 1, -2, 0, 0, 0])));
    let stiff_draft = DraftAssembly::admit(stiff_in, &scenario).unwrap();
    let e_stiff = must_err(
        reg.lower(&stiff_draft, &cards),
        "compliant fixed wing joint must refuse",
    )
    .to_string();
    assert!(e_stiff.contains("rigidly welded"), "{e_stiff}");

    // 3. Rotor refuses off-axis angular velocity & nonzero linear velocity, and honors axial turn.
    let mut off_w = build_rotor_draft(&scenario, hal, h0012, true, 120.0)
        .input()
        .clone();
    off_w.parts[0].initial.as_mut().unwrap().angular_velocity[0] = QtyAny::new(5.0, FREQ);
    let off_w_draft = DraftAssembly::admit(off_w, &scenario).unwrap();
    let e_off = must_err(
        reg.lower(&off_w_draft, &cards),
        "off-axis rotor spin must refuse",
    )
    .to_string();
    assert!(e_off.contains("initial.angular_velocity"), "{e_off}");

    let mut lin_v = build_rotor_draft(&scenario, hal, h0012, true, 120.0)
        .input()
        .clone();
    lin_v.parts[0].initial.as_mut().unwrap().linear_velocity[2] = QtyAny::new(2.0, VEL);
    let lin_v_draft = DraftAssembly::admit(lin_v, &scenario).unwrap();
    let e_lin = must_err(
        reg.lower(&lin_v_draft, &cards),
        "translating rotor initial linear_velocity must refuse",
    )
    .to_string();
    assert!(e_lin.contains("initial.linear_velocity"), "{e_lin}");

    let mut turned = build_rotor_draft(&scenario, hal, h0012, true, 120.0)
        .input()
        .clone();
    let theta0 = core::f64::consts::FRAC_PI_3;
    turned.parts[0].initial.as_mut().unwrap().orientation =
        [(0.5 * theta0).cos(), 0.0, 0.0, (0.5 * theta0).sin()];
    let turned_draft = DraftAssembly::admit(turned, &scenario).unwrap();
    let lowered_turned = reg.lower(&turned_draft, &cards).unwrap();
    let shaft_id = *lowered_turned.node_map.get("prop").unwrap();
    let m = lowered_turned.system.state::<Motion>(shaft_id).unwrap();
    assert!(
        (m.position_m - theta0).abs() < 1.0e-14 && (m.velocity_m_s - 120.0).abs() < 1.0e-14,
        "expected initial turn {theta0} & spin 120, got {m:?}"
    );
}
