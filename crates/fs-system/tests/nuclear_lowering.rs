//! Integration tests for `fs-system --features nuclear-slices` lumped nuclear
//! fuel lowering (`frankensim-rc-1109-root-3gc12.11.21.5`).

#![cfg(feature = "nuclear-slices")]
#![deny(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, MaterialCard, MaterialStateId, NormalizedMaterialCardPack, PropertyClaim,
    PropertyValue,
};
use fs_nuclear::component::{
    POWER_DECAY_W, POWER_ESCAPED_W, POWER_FISSION_W, POWER_NEUTRON_POP,
};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftInitialState,
    DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung,
    PhysicsDomain, PrimitiveShape, SourceDecl, SourceTarget, StepPolicy, TimeHistory, TimePlan,
    TimeScheme,
};
use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, Scenario};
use fs_system::lowering::ParameterSource;
use fs_system::lowering::owners::nuclear::{FEEDBACK_LAW_AXIS, RESERVOIR_EQUILIBRIUM_AXIS};
use fs_system::lowering::owners::try_register_owner_defaults;
use fs_system::{CardStore, LoweredSystem, LoweringError, LoweringRegistry, SolveConfig};

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const RATE: Dims = Dims([0, 0, -1, 0, 0, 0]);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn load_material_pack(filename: &str) -> MaterialCard {
    let path = repo_root().join("examples/assemblies/packs").join(filename);
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let pack = NormalizedMaterialCardPack::from_bytes(&bytes)
        .unwrap_or_else(|e| panic!("decode {}: {e}", path.display()));
    pack.card().clone()
}

fn must_err<T, E>(res: Result<T, E>, msg: &str) -> E {
    match res {
        Ok(_) => panic!("{msg}"),
        Err(err) => err,
    }
}

fn load_nuclear_cards() -> (CardStore, ContentHash, ContentHash) {
    let uo2 = load_material_pack("uo2-solid-fink2000-iaea1496.fsmcdpk");
    let spert = load_material_pack("point-reactor-spert3-ecore-u235-thermal.fsmcdpk");
    let mut cards = CardStore::new();
    let uo2_hash = cards.insert_material(uo2);
    let spert_hash = cards.insert_material(spert);
    (cards, uo2_hash, spert_hash)
}

fn build_pin_input(
    uo2_hash: ContentHash,
    spert_hash: Option<ContentHash>,
    t_init_k: Option<f64>,
    p0_w: Option<f64>,
    ambient_k: f64,
    nuc_query_extra: Vec<(ParameterKey, QtyAny)>,
    sources: Vec<(String, TimeHistory)>,
) -> DraftAssemblyInput {
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("uo2-pin"))
        .expect("assembly entity");
    let pin_entity = catalog
        .declare(EntityDeclaration::part(root, "pin"))
        .expect("part entity");
    let mut environment = DraftEnvironment::earth_lab_air();
    environment.base.ambient_temperature = QtyAny::new(ambient_k, TEMPERATURE);

    let part = DraftPartDecl {
        name: "pin".into(),
        entity: pin_entity,
        kind: DraftPartKind::Solid,
        geometry: DraftGeometrySource::Primitive(PrimitiveShape::Cylinder {
            radius: QtyAny::new(4.096e-3, LENGTH),
            height: QtyAny::new(0.10, LENGTH),
        }),
        materials: vec![MaterialRef {
            card: uo2_hash,
            query_point: vec![(
                ParameterKey::new("theoretical_density_fraction", Dims::NONE),
                QtyAny::dimensionless(0.95),
            )],
            frame: FrameId(0),
            layer: None,
            unknown: Vec::new(),
        }],
        physics: [PhysicsDomain::Thermal, PhysicsDomain::Nuclear].into(),
        fidelity: FidelityPolicy {
            rungs: vec![FidelityRung::Lumped],
            error_budget: FidelityErrorBudget {
                relative_tol: 1.0e-6,
                absolute_tol: QtyAny::dimensionless(1.0e-12),
                max_work_units: Some(1_000_000),
            },
        },
        uncertainty: Vec::new(),
        initial: Some(DraftInitialState {
            position: [QtyAny::new(0.0, LENGTH); 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
            linear_velocity: [QtyAny::new(0.0, Dims([1, 0, -1, 0, 0, 0])); 3],
            angular_velocity: [QtyAny::new(0.0, RATE); 3],
            temperature: t_init_k.map(|t| QtyAny::new(t, TEMPERATURE)),
            fission_power: p0_w.map(|p| QtyAny::new(p, POWER)),
        }),
        nuclear_data: spert_hash.map(|card| MaterialRef {
            card,
            query_point: nuc_query_extra,
            frame: FrameId(0),
            layer: None,
            unknown: Vec::new(),
        }),
        gravcomp: None,
    };

    let source_decls = sources
        .into_iter()
        .map(|(name, history)| SourceDecl {
            name,
            target: SourceTarget::Port {
                entity: pin_entity,
                port: "reactivity".into(),
            },
            history,
        })
        .collect();

    DraftAssemblyInput {
        name: "uo2-pin".into(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Assembled),
        environment,
        time_plan: TimePlan {
            horizon: QtyAny::new(0.5, TIME),
            step_policy: StepPolicy::Fixed {
                dt: QtyAny::new(0.01, TIME),
            },
            default_sample_rate: QtyAny::new(100.0, RATE),
            scheme: TimeScheme::BackwardEuler,
        },
        parts: vec![part],
        interfaces: Vec::new(),
        sources: source_decls,
        joints: Vec::new(),
        gear_meshes: Vec::new(),
        controllers: Vec::new(),
        probes: Vec::new(),
    }
}

fn lower_pin(input: DraftAssemblyInput, cards: &CardStore) -> Result<LoweredSystem, LoweringError> {
    let scenario = Scenario::new(&input.name, 42, input.environment.base.clone());
    let draft = DraftAssembly::admit(input, &scenario).expect("admit draft");
    let mut registry = LoweringRegistry::with_kernel_defaults();
    try_register_owner_defaults(&mut registry).expect("verified owner registration");
    registry.lower(&draft, cards)
}

fn step_once(lowered: &mut LoweredSystem, dt_s: f64) {
    let mut cfg = SolveConfig::default();
    cfg.absolute_tolerance = 1.0e-9;
    lowered.system.set_config(cfg);
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 42,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        let target = lowered.system.time_s() + dt_s;
        lowered
            .system
            .step_toward(target, dt_s, &cx)
            .expect("nuclear step accepted");
        let residual = lowered.system.ledger().energy_residual_j();
        assert!(
            residual.is_finite() && residual.abs() <= 1.0e-3,
            "unexpectedly large ledger energy residual: {residual}"
        );
    });
}

#[test]
fn lowering_receipt_records_cards_formulas_assumptions_inventory_and_no_double_count() {
    let (cards, uo2_hash, spert_hash) = load_nuclear_cards();
    let input = build_pin_input(
        uo2_hash,
        Some(spert_hash),
        Some(580.0),
        Some(1_000.0),
        580.0,
        Vec::new(),
        Vec::new(),
    );
    let mut lowered = lower_pin(input, &cards).expect("lower lumped UO2 pin");
    assert_eq!(lowered.receipt.components.len(), 1);
    let part_rec = &lowered.receipt.components[0];
    assert_eq!(part_rec.created_nodes, vec!["pin.thermal", "pin.reactor"]);

    // Receipt references both card hashes.
    let mut saw_uo2_card = false;
    let mut saw_spert_card = false;
    for p in &part_rec.parameter_sources {
        if let ParameterSource::MatDbClaim {
            card_hash,
            property,
            ..
        } = &p.source
        {
            if *card_hash == uo2_hash {
                saw_uo2_card = true;
            }
            if *card_hash == spert_hash {
                saw_spert_card = true;
            }
            // Flag == 1: MT458 delayed terms MUST NOT be queried or summed.
            assert!(
                !matches!(
                    property.as_str(),
                    "fission_energy_delayed_beta"
                        | "fission_energy_delayed_gamma"
                        | "fission_energy_delayed_recoverable_mt458"
                        | "fission_energy_total_recoverable_mt458"
                ),
                "double-count guard tripped: queried `{property}` while delayed-source flag == 1"
            );
        }
    }
    assert!(saw_uo2_card, "receipt missing UO2 material card hash");
    assert!(saw_spert_card, "receipt missing SPERT-III nuclear card hash");

    // Check explicit formulas and initial-state assumptions.
    let find_param = |name: &str| {
        part_rec
            .parameter_sources
            .iter()
            .find(|p| p.parameter == name)
            .unwrap_or_else(|| panic!("missing parameter `{name}` in receipt"))
    };
    let check_formula = |name: &str, needle: &str| {
        let p = find_param(name);
        match &p.source {
            ParameterSource::GeometryDerived { formula, .. } => {
                assert!(
                    formula.contains(needle),
                    "`{name}` formula `{formula}` missing `{needle}`"
                );
            }
            other => panic!("expected GeometryDerived for `{name}`, got {other:?}"),
        }
    };
    check_formula("volume", "radius");
    check_formula("mass", "density * volume");
    check_formula("heat_capacity", "mass * specific_heat_capacity");
    check_formula("nuclear.feedback.initial_shift", "alpha_lin * (T - T_ref)");
    check_formula("nuclear.initial_u235_nuclei", "6.02214076e23");
    check_formula(
        "nuclear.decay_heat_deposited_per_fission_j",
        "decay_heat_group_alpha",
    );

    // Explicit precursor & delayed-energy reservoir assumptions recorded.
    let prec = find_param("nuclear.initial_precursors_assumption");
    assert_eq!(prec.value, 1.0);
    let ParameterSource::DeclaredAssemblyField { field: prec_f, .. } = &prec.source else {
        panic!("expected DeclaredAssemblyField for precursor assumption");
    };
    assert!(prec_f.contains("equilibrium precursors"));

    let res = find_param("nuclear.initial_delayed_reservoirs_assumption");
    assert_eq!(res.value, 1.0);
    let ParameterSource::DeclaredAssemblyField { field: res_f, .. } = &res.source else {
        panic!("expected DeclaredAssemblyField for reservoir assumption");
    };
    assert!(res_f.contains("equilibrium delayed-energy reservoirs"));

    // Analytic check on fuel inventory N_U235.
    let rho = find_param("fuel.density").value;
    let molar_mass = find_param("fuel.molar_mass").value;
    let vol = core::f64::consts::PI * (4.096e-3_f64).powi(2) * 0.10;
    let expected_mass = rho * vol;
    let expected_u235 = expected_mass * ((molar_mass - 2.0 * 0.015_999) / molar_mass) * 0.0480;
    let expected_n = (expected_u235 / 0.235_043_929_9) * 6.022_140_76e23;
    let got_n = find_param("nuclear.initial_u235_nuclei").value;
    assert!(
        ((got_n - expected_n) / expected_n).abs() < 1.0e-12,
        "N_U235 mismatch: got={got_n:.12e} expected={expected_n:.12e}"
    );

    // Total deposited energy = prompt + ANS-5.1 sum (~3.115104858e-11 J/fission).
    let q_dep = find_param("nuclear.total_deposited_energy_per_fission_j").value;
    let expected_q = 2.903_896_639_494_33e-11 + 2.112_082_188_687_43e-12;
    assert!(
        ((q_dep - expected_q) / expected_q).abs() < 1.0e-12,
        "Q_dep mismatch: got={q_dep:.15e} expected={expected_q:.15e}"
    );

    // Step with baseline trim reactivity canceling feedback at 580 K and verify equilibrium heat.
    step_once(&mut lowered, 0.005);
    let reactor_node = *lowered.node_map.get("pin.reactor").expect("pin.reactor node");
    let power_port = lowered
        .system
        .port(reactor_node, "power")
        .expect("power port");
    let out = lowered.system.last_output(power_port);
    assert_eq!(out.len(), 4);
    assert!(out[POWER_FISSION_W] > 0.0 && out[POWER_FISSION_W].is_finite());
    assert!(out[POWER_DECAY_W] > 50.0 && out[POWER_DECAY_W].is_finite());
    assert!(out[POWER_NEUTRON_POP] > 0.0 && out[POWER_NEUTRON_POP].is_finite());
    assert!(out[POWER_ESCAPED_W] > 0.0 && out[POWER_ESCAPED_W].is_finite());
}

#[test]
fn fresh_reservoirs_logarithmic_feedback_and_additive_reactivity_sources() {
    let (cards, uo2_hash, spert_hash) = load_nuclear_cards();
    let extra = vec![
        (
            ParameterKey::new(RESERVOIR_EQUILIBRIUM_AXIS, Dims::NONE),
            QtyAny::dimensionless(0.0),
        ),
        (
            ParameterKey::new(FEEDBACK_LAW_AXIS, Dims::NONE),
            QtyAny::dimensionless(2.0),
        ),
    ];
    let rho_trim = 0.015_626_072_989_749_4 * (580.0_f64 / 533.0).ln();
    let sources = vec![
        (
            "trim".into(),
            TimeHistory::Constant(QtyAny::dimensionless(rho_trim)),
        ),
        (
            "step_up".into(),
            TimeHistory::Step {
                t_switch: QtyAny::new(0.01, TIME),
                before: QtyAny::dimensionless(0.0),
                after: QtyAny::dimensionless(0.2 * 0.0065),
            },
        ),
    ];
    let input = build_pin_input(
        uo2_hash,
        Some(spert_hash),
        Some(580.0),
        Some(1_000.0),
        580.0,
        extra,
        sources,
    );
    let mut lowered = lower_pin(input, &cards).expect("lower fresh log-feedback pin");
    let part_rec = &lowered.receipt.components[0];
    let res = part_rec
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "nuclear.initial_delayed_reservoirs_assumption")
        .expect("reservoir assumption");
    assert_eq!(res.value, 0.0);
    let fb = part_rec
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "nuclear.feedback.initial_shift")
        .expect("feedback shift");
    assert!(matches!(
        &fb.source,
        ParameterSource::GeometryDerived { formula, .. } if formula.contains("ln(T / T_ref)")
    ));
    assert_eq!(lowered.receipt.sources.len(), 2);

    // Before step (t = 0..0.005): fresh fuel starts with near-zero decay power.
    step_once(&mut lowered, 0.005);
    let reactor_node = *lowered.node_map.get("pin.reactor").expect("pin.reactor node");
    let power_port = lowered
        .system
        .port(reactor_node, "power")
        .expect("power port");
    let p_before = lowered.system.last_output(power_port).to_vec();
    assert!(
        p_before[POWER_DECAY_W] < 5.0,
        "fresh fuel decay power should start tiny, got {}",
        p_before[POWER_DECAY_W]
    );
    // Advance across the +0.2 beta step at t = 0.01 s; tau_p = Lambda / (0.8 * beta) ~= 3.46 ms,
    // so after ~25 ms (~7.2 tau_p) the prompt jump settles cleanly to ~beta / (beta - rho_eff) ~= 1.25.
    step_once(&mut lowered, 0.005); // 0.005 -> 0.010 s (hits scheduled step)
    for _ in 0..5 {
        step_once(&mut lowered, 0.005); // 0.010 -> 0.035 s
    }
    let p_after = lowered.system.last_output(power_port);
    let ratio = p_after[POWER_FISSION_W] / p_before[POWER_FISSION_W];
    assert!(
        (ratio - 1.25).abs() < 0.02,
        "expected additive +0.2 beta prompt jump ~1.25, got ratio={ratio:.4} (before={}, after={})",
        p_before[POWER_FISSION_W],
        p_after[POWER_FISSION_W]
    );
}

#[test]
fn named_refusals_missing_nuclear_data_out_of_domain_temp_missing_power_and_bad_flag() {
    let (cards, uo2_hash, spert_hash) = load_nuclear_cards();

    // 1a. No nuclear-data card declared -> refused at draft admission by name.
    let no_nuc_input = build_pin_input(
        uo2_hash,
        None,
        Some(580.0),
        Some(1_000.0),
        580.0,
        Vec::new(),
        Vec::new(),
    );
    let scenario = Scenario::new(&no_nuc_input.name, 1, no_nuc_input.environment.base.clone());
    let err = DraftAssembly::admit(no_nuc_input, &scenario)
        .expect_err("missing nuclear_data must refuse");
    let msg = format!("{err}");
    assert!(
        msg.contains("nuclear_data"),
        "expected refusal naming nuclear_data, got: {msg}"
    );

    // 1b. nuclear-data hash missing from CardStore -> MissingCard { card_kind: "nuclear-data" }.
    let mut only_uo2 = CardStore::new();
    let uo2_only_hash = only_uo2.insert_material(load_material_pack("uo2-solid-fink2000-iaea1496.fsmcdpk"));
    let missing_pack_input = build_pin_input(
        uo2_only_hash,
        Some(spert_hash),
        Some(580.0),
        Some(1_000.0),
        580.0,
        Vec::new(),
        Vec::new(),
    );
    let err = must_err(
        lower_pin(missing_pack_input, &only_uo2),
        "absent nuclear-data pack must refuse",
    );
    assert!(
        matches!(
            err,
            LoweringError::MissingCard {
                card_kind: "nuclear-data",
                card_hash,
                ..
            } if card_hash == spert_hash
        ),
        "expected MissingCard(nuclear-data), got: {err:?}"
    );

    // 2. Initial temperature below and above SPERT-III feedback domain [533, 1200] K.
    for bad_t in [400.0, 1400.0] {
        let bad_t_input = build_pin_input(
            uo2_hash,
            Some(spert_hash),
            Some(bad_t),
            Some(1_000.0),
            580.0,
            Vec::new(),
            Vec::new(),
        );
        let err = must_err(
            lower_pin(bad_t_input, &cards),
            "out-of-domain initial temperature must refuse",
        );
        assert!(
            matches!(
                &err,
                LoweringError::Invalid { detail, .. }
                    if detail.contains("initial temperature")
                        && detail.contains("outside feedback temperature domain")
            ),
            "unexpected refusal for T={bad_t}: {err:?}"
        );
    }

    // 2b. Omitted initial temperature falling back to out-of-domain ambient (300 K < 533 K).
    let bad_amb_input = build_pin_input(
        uo2_hash,
        Some(spert_hash),
        None,
        Some(1_000.0),
        300.0,
        Vec::new(),
        Vec::new(),
    );
    let err = must_err(
        lower_pin(bad_amb_input, &cards),
        "out-of-domain ambient fallback temperature must refuse",
    );
    assert!(
        matches!(
            &err,
            LoweringError::Invalid { detail, .. }
                if detail.contains("initial temperature")
                    && detail.contains("outside feedback temperature domain")
        ),
        "unexpected refusal for ambient 300 K: {err:?}"
    );

    // 3. Missing initial fission power.
    let no_power_input = build_pin_input(
        uo2_hash,
        Some(spert_hash),
        Some(580.0),
        None,
        580.0,
        Vec::new(),
        Vec::new(),
    );
    let err = must_err(
        lower_pin(no_power_input, &cards),
        "missing initial fission power must refuse",
    );
    assert!(
        matches!(
            &err,
            LoweringError::Invalid { detail, .. }
                if detail.contains("missing initial fission power")
        ),
        "unexpected refusal for missing power: {err:?}"
    );

    // 4. Unsupported fission_energy_delayed_source_flag.
    let spert = load_material_pack("point-reactor-spert3-ecore-u235-thermal.fsmcdpk");
    let mut patched_claims = ClaimSet::new();
    for (_, claim) in spert.claims().claims_ordered() {
        let mut c: PropertyClaim = claim.clone();
        if c.key.name() == "fission_energy_delayed_source_flag" {
            c.value = PropertyValue::Scalar {
                value: 99.0,
                dims: Dims::NONE,
            };
        }
        c.observations.clear();
        patched_claims.insert_claim(c).expect("insert claim");
    }
    let bad_flag_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "point-reactor-bad-flag-test".into(),
            phase: "solid".into(),
            process: "synthetic-negative-fixture".into(),
            revision: 0,
        },
        patched_claims,
        Vec::new(),
    )
    .expect("assemble bad flag card");
    let mut bad_cards = CardStore::new();
    let u_h = bad_cards.insert_material(load_material_pack("uo2-solid-fink2000-iaea1496.fsmcdpk"));
    let b_h = bad_cards.insert_material(bad_flag_card);
    let bad_flag_input = build_pin_input(
        u_h,
        Some(b_h),
        Some(580.0),
        Some(1_000.0),
        580.0,
        Vec::new(),
        Vec::new(),
    );
    let err = must_err(
        lower_pin(bad_flag_input, &bad_cards),
        "invalid delayed source flag must refuse",
    );
    assert!(
        matches!(
            &err,
            LoweringError::Invalid { detail, .. }
                if detail.contains("fission_energy_delayed_source_flag")
        ),
        "unexpected refusal for bad flag: {err:?}"
    );
}
