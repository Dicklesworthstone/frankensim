//! G0/G1 acoustic initial-state checks: projected geometry, midpoint motion,
//! signed cavity pressure, initial storage and power-accounted source attachment.

use super::*;
use fs_system::elements::ModalBankState;

fn plucked_string(modes: usize, height: Option<f64>, fraction: f64) -> AcousticAssemblySpec {
    let mut parameters = BTreeMap::from([
        ("length_m".to_owned(), (0.65, LENGTH)),
        ("tension_n".to_owned(), (72.0, FORCE)),
        ("linear_density_kg_m".to_owned(), (0.0004, Dims([-1, 1, 0, 0, 0, 0]))),
        ("modal_damping_n_s_m".to_owned(), (0.012, DAMPING)),
        ("mode_count".to_owned(), (modes as f64, Dims([0; 6]))),
        ("pluck_fraction".to_owned(), (fraction, Dims([0; 6]))),
    ]);
    if let Some(value) = height {
        parameters.insert("pluck_displacement_m".to_owned(), (value, LENGTH));
    }
    AcousticAssemblySpec {
        name: "initial_pluck".to_owned(),
        sample_rate_hz: 48_000,
        ambient_temperature_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        members: vec![AcousticMemberSpec {
            name: "string".to_owned(),
            family: "string".to_owned(),
            material_card: None,
            parameters,
            coupled_to: None,
        }],
    }
}

fn lower(spec: &AcousticAssemblySpec) -> fs_system::LoweredSystem {
    LoweringRegistry::with_kernel_defaults()
        .lower_acoustic_spec(spec, &CardStore::new())
        .unwrap()
}

fn refused(spec: &AcousticAssemblySpec) -> String {
    LoweringRegistry::with_kernel_defaults()
        .lower_acoustic_spec(spec, &CardStore::new())
        .err()
        .expect("invalid initial state must refuse")
        .to_string()
}

#[test]
fn triangular_pluck_projects_geometry_and_releases_without_source_work() {
    let h = 0.001;
    let q1 = 8.0 * h / std::f64::consts::PI.powi(2);
    let expected = [q1, 0.0, -q1 / 9.0];
    let mass = 0.5 * 0.0004 * 0.65;
    let k1 = 0.5 * std::f64::consts::PI.powi(2) * 72.0 / 0.65;
    let dt = 1.0 / 48_000.0;
    for modes in [1, 3] {
        let mut lowered = lower(&plucked_string(modes, Some(h), 0.5));
        let node = lowered.node_map[if modes == 1 { "string.mass" } else { "string.modal_bank" }];
        if modes == 1 {
            let motion = lowered.system.state::<Motion>(node).unwrap();
            assert!((motion.position_m - q1).abs() < 1.0e-15);
            assert_eq!(motion.velocity_m_s, 0.0);
            let extension = lowered.system.state::<f64>(lowered.node_map["string.spring"]).unwrap();
            assert!((*extension + q1).abs() < 1.0e-15);
        } else {
            let state = lowered.system.state::<ModalBankState>(node).unwrap();
            for (&q, reference) in state.displacement.iter().zip(expected) {
                assert!((q - reference).abs() < 1.0e-15);
            }
            assert!(state.velocity.iter().all(|&v| v == 0.0));
        }
        let initial_energy: f64 = expected[..modes].iter().enumerate().map(|(i, q)| {
            0.5 * k1 * ((i + 1) as f64).powi(2) * q * q
        }).sum();
        assert_eq!(lowered.system.ledger().stored_change_j(), 0.0);
        assert_eq!(lowered.system.ledger().boundary_energy_in_j(), 0.0);
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| lowered.system.step(dt, cx).unwrap());
        let mut final_energy = 0.0;
        for (i, &q0) in expected[..modes].iter().enumerate() {
            let k = k1 * ((i + 1) as f64).powi(2);
            let v_mid = -k * q0 / (2.0 * mass / dt + 0.012 + 0.5 * dt * k);
            let (q, v) = if modes == 1 {
                let state = lowered.system.state::<Motion>(node).unwrap();
                (state.position_m, state.velocity_m_s)
            } else {
                let state = lowered.system.state::<ModalBankState>(node).unwrap();
                (state.displacement[i], state.velocity[i])
            };
            assert!((q - (q0 + dt * v_mid)).abs() < 2.0e-11);
            assert!((v - 2.0 * v_mid).abs() < 2.0e-9);
            final_energy += 0.5 * mass * v * v + 0.5 * k * q * q;
        }
        assert!((final_energy - initial_energy - lowered.system.ledger().stored_change_j()).abs() < 2.0e-11);
        assert!((final_energy + lowered.system.ledger().sink_heat_j() - initial_energy).abs() < 2.0e-11);
        assert_eq!(lowered.system.ledger().boundary_energy_in_j(), 0.0);
    }
}

#[test]
fn pluck_reflection_and_near_endpoint_limits_preserve_modal_geometry() {
    let h = 0.001;
    let left = lower(&plucked_string(3, Some(h), 0.25));
    let right = lower(&plucked_string(3, Some(h), 0.75));
    let a = left.system.state::<ModalBankState>(left.node_map["string.modal_bank"]).unwrap();
    let b = right.system.state::<ModalBankState>(right.node_map["string.modal_bank"]).unwrap();
    let scale = h / std::f64::consts::PI.powi(2);
    let expected = [16.0 * 2.0_f64.sqrt() * scale / 3.0, 8.0 * scale / 3.0,
        16.0 * 2.0_f64.sqrt() * scale / 27.0];
    for (i, reference) in expected.into_iter().enumerate() {
        assert!((a.displacement[i] - reference).abs() < 1.0e-15);
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        assert!((b.displacement[i] - sign * reference).abs() < 1.0e-15);
    }
    let near_end = lower(&plucked_string(3, Some(h), f64::MIN_POSITIVE));
    let state = near_end.system.state::<ModalBankState>(near_end.node_map["string.modal_bank"]).unwrap();
    for (i, &q) in state.displacement.iter().enumerate() {
        let limit = 2.0 * h / (std::f64::consts::PI * (i + 1) as f64);
        assert!(q.is_finite() && (q - limit).abs() < 1.0e-15);
    }
    let omitted = lower(&plucked_string(3, None, 0.5));
    let zero = lower(&plucked_string(3, Some(0.0), 0.5));
    let state = |s: &fs_system::LoweredSystem| {
        s.system.state::<ModalBankState>(s.node_map["string.modal_bank"]).unwrap().clone()
    };
    assert_eq!(state(&omitted), state(&zero));
}

#[test]
fn plucked_bridge_starts_with_the_actual_attachment_extension() {
    let mut spec = plucked_string(3, Some(0.001), 0.5);
    spec.members[0].coupled_to = Some("plate".to_owned());
    spec.members[0].parameters.insert("bridge_fraction".to_owned(), (0.1, Dims([0; 6])));
    spec.members.insert(0, AcousticMemberSpec {
        name: "plate".to_owned(),
        family: "plate".to_owned(),
        material_card: None,
        parameters: BTreeMap::from([
            ("modal_mass_kg".to_owned(), (0.045, Dims([0, 1, 0, 0, 0, 0]))),
            ("modal_frequency_hz".to_owned(), (220.0, FREQUENCY)),
            ("modal_damping_n_s_m".to_owned(), (0.8, DAMPING)),
        ]),
        coupled_to: None,
    });
    let lowered = lower(&spec);
    let state = lowered.system.state::<ModalBankState>(lowered.node_map["string.modal_bank"]).unwrap();
    let displacement: f64 = state.displacement.iter().enumerate().map(|(i, &q)| {
        ((i + 1) as f64 * std::f64::consts::PI * 0.1).sin() * q
    }).sum();
    let extension = *lowered.system.state::<f64>(lowered.node_map["string.bridge_spring"]).unwrap();
    assert!((extension + displacement).abs() < 1.0e-15);
    assert!(extension < 0.0);
}

fn pressurized_cavity(pressure: f64) -> AcousticAssemblySpec {
    AcousticAssemblySpec {
        name: "initial_pressure".to_owned(),
        sample_rate_hz: 48_000,
        ambient_temperature_k: 293.15,
        ambient_pressure_pa: 101_325.0,
        members: vec![
            AcousticMemberSpec {
                name: "cavity".to_owned(),
                family: "cavity".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    ("acoustic_compliance_m5_n".to_owned(), (1.2e-7, Dims([4, -1, 2, 0, 0, 0]))),
                    ("initial_pressure_pa".to_owned(), (pressure, Dims([-1, 1, -2, 0, 0, 0]))),
                ]),
                coupled_to: None,
            },
            AcousticMemberSpec {
                name: "duct".to_owned(),
                family: "duct".to_owned(),
                material_card: None,
                parameters: BTreeMap::from([
                    ("acoustic_inertance_kg_m4".to_owned(), (18.0, Dims([-4, 1, 0, 0, 0, 0]))),
                    ("viscothermal_resistance".to_owned(), (500.0, Dims([-4, 1, -1, 0, 0, 0]))),
                ]),
                coupled_to: Some("cavity".to_owned()),
            },
        ],
    }
}

#[test]
fn signed_cavity_pressure_drives_the_helmholtz_pair_and_closes_energy() {
    let (compliance, inertance, resistance, dt) = (1.2e-7, 18.0, 500.0, 1.0 / 48_000.0);
    for pressure in [100.0, -100.0] {
        let mut lowered = lower(&pressurized_cavity(pressure));
        let cavity = lowered.node_map["cavity.compliance"];
        let duct = lowered.node_map["duct.inertance"];
        let q0 = compliance * pressure;
        assert_eq!(*lowered.system.state::<f64>(cavity).unwrap(), q0);
        assert_eq!(lowered.system.ledger().boundary_energy_in_j(), 0.0);
        let u_mid = (0.5 * dt * pressure)
            / (inertance + 0.5 * dt * resistance + 0.25 * dt * dt / compliance);
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| lowered.system.step(dt, cx).unwrap());
        let q = *lowered.system.state::<f64>(cavity).unwrap();
        let u = lowered.system.state::<Motion>(duct).unwrap().velocity_m_s;
        assert!((q - (q0 - dt * u_mid)).abs() < 2.0e-13);
        assert!((u - 2.0 * u_mid).abs() < 2.0e-11);
        assert!(u * pressure > 0.0);
        let final_energy = 0.5 * q * q / compliance + 0.5 * inertance * u * u;
        let initial_energy = 0.5 * compliance * pressure * pressure;
        assert!((final_energy + lowered.system.ledger().sink_heat_j() - initial_energy).abs() < 2.0e-11);
    }
}

#[test]
fn initial_states_refuse_wrong_units_overflow_and_ambiguous_coupling() {
    let mut spec = plucked_string(3, Some(0.001), 0.5);
    spec.members[0].parameters.insert("pluck_displacement_m".to_owned(), (0.001, FORCE));
    assert!(refused(&spec).contains("dimensions"));
    for height in [f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(!refused(&plucked_string(3, Some(height), 0.5)).is_empty());
    }
    let mut spec = plucked_string(3, Some(0.001), 0.5);
    let mut follower = plucked_string(1, None, 0.5).members.remove(0);
    follower.name = "follower".to_owned();
    follower.coupled_to = Some("string".to_owned());
    spec.members.push(follower);
    assert!(refused(&spec).contains("initial attachment-coordinate"));
    let mut spec = plucked_string(3, Some(0.001), 0.5);
    spec.members[0].parameters.insert("pluck_fraction".to_owned(), (0.5, LENGTH));
    assert!(refused(&spec).contains("dimensionless"));
    let mut cavity = pressurized_cavity(100.0);
    cavity.members[0].parameters.insert("initial_pressure_pa".to_owned(), (100.0, FORCE));
    assert!(refused(&cavity).contains("dimensions"));
    let mut cavity = pressurized_cavity(100.0);
    cavity.members[0].parameters.insert("mode_count".to_owned(), (3.0, Dims([0; 6])));
    assert!(refused(&cavity).contains("spatial pressure projection"));
    assert!(!refused(&pressurized_cavity(f64::MAX)).is_empty());
}

fn driven_string(
    modes: usize,
    force_n: f64,
    declared_force_n: f64,
) -> Result<fs_system::LoweredSystem, LoweringError> {
    let spec = plucked_string(modes, None, 0.3);
    LoweringRegistry::with_kernel_defaults().lower_acoustic_spec_with_sources(
        &spec,
        &CardStore::new(),
        |graph, ports| {
            let name = "source.force";
            let node = graph.add_with_tangent_and_residual(
                name,
                None,
                Force::new(Waveform::constant(force_n).unwrap()),
                SourceAccount::default(),
            )?;
            let source = graph.port(node, "p")?;
            graph.attach_common_flow(ports["string"], source, 1.0);
            let mut recorder = ProvenanceRecorder::default();
            recorder.record_declared_field(
                "force_n", declared_force_n, FORCE, name, "force_n",
            );
            let (_, parameter_sources) = recorder.finish();
            Ok(vec![fs_system::lowering::SourceLoweringReceipt {
                source_name: name.to_owned(),
                target_description: "string.primary".to_owned(),
                created_nodes: vec![name.to_owned()],
                parameter_sources,
            }])
        },
    )
}

#[test]
fn acoustic_sources_join_modal_and_fundamental_power_junctions() {
    let force_n = 0.2;
    let mass = 0.5 * 0.0004 * 0.65;
    let k1 = 0.5 * std::f64::consts::PI.powi(2) * 72.0 / 0.65;
    let dt = 1.0 / 48_000.0;
    let gate = CancelGate::new_clock_free();
    for modes in [1, 3] {
        let mut lowered = driven_string(modes, force_n, force_n).unwrap();
        with_cx(&gate, |cx| lowered.system.step(dt, cx).unwrap());
        let node = lowered.node_map[if modes == 1 { "string.mass" } else { "string.modal_bank" }];
        let mut energy_j = 0.0;
        let mut port_displacement = 0.0;
        for index in 0..modes {
            let n = (index + 1) as f64;
            // The fundamental port is the generalized coordinate; modal p0
            // carries the actual displacement at the declared pluck fraction.
            let phi = if modes == 1 { 1.0 } else { (n * std::f64::consts::PI * 0.3).sin() };
            let k = n * n * k1;
            let v_mid = phi * force_n / (2.0 * mass / dt + 0.012 + 0.5 * dt * k);
            let (q, v) = if modes == 1 {
                let state = lowered.system.state::<Motion>(node).unwrap();
                (state.position_m, state.velocity_m_s)
            } else {
                let state = lowered.system.state::<ModalBankState>(node).unwrap();
                (state.displacement[index], state.velocity[index])
            };
            assert!((q - dt * v_mid).abs() < 2.0e-11);
            assert!((v - 2.0 * v_mid).abs() < 2.0e-9);
            energy_j += 0.5 * mass * v * v + 0.5 * k * q * q;
            port_displacement += phi * q;
        }
        let source = lowered.system.state::<SourceAccount>(lowered.node_map["source.force"]).unwrap();
        assert!(source.energy_in_j < 0.0);
        assert!((source.energy_in_j + force_n * port_displacement).abs() < 2.0e-11);
        assert!((energy_j + lowered.system.ledger().sink_heat_j() + source.energy_in_j).abs() < 2.0e-11);
        assert!(lowered.system.ledger().energy_residual_j().abs() < 2.0e-11);
    }
}

#[test]
fn acoustic_source_receipts_bind_identity_and_refuse_invalid_provenance() {
    let first = driven_string(3, 0.2, 0.2).unwrap();
    let repeat = driven_string(3, 0.2, 0.2).unwrap();
    let changed = driven_string(3, 0.3, 0.3).unwrap();
    assert_eq!(first.receipt, repeat.receipt);
    assert_ne!(first.receipt.assembly_hash, changed.receipt.assembly_hash);
    assert_ne!(first.receipt.receipt_hash, changed.receipt.receipt_hash);
    assert_eq!(first.receipt.scenario_ir_hash, first.receipt.assembly_hash);
    assert_eq!(first.receipt.sources.len(), 1);
    assert_eq!(first.receipt.sources[0].target_description, "string.primary");
    assert_eq!(first.receipt.sources[0].parameter_sources[0].value, 0.2);
    first.receipt.verify_completeness().unwrap();
    assert!(matches!(
        driven_string(3, 0.2, f64::NAN),
        Err(LoweringError::MissingParameterSource { .. })
    ));
    let spec = plucked_string(3, None, 0.3);
    let refusal = LoweringRegistry::with_kernel_defaults().lower_acoustic_spec_with_sources(
        &spec,
        &CardStore::new(),
        |_, _| Err(LoweringError::Invalid {
            item: "input:unknown".to_owned(),
            detail: "unknown acoustic member".to_owned(),
        }),
    );
    assert!(refusal.err().unwrap().to_string().contains("input:unknown"));
}

#[test]
fn acoustic_empty_source_hook_retains_undriven_graph_and_samples() {
    let spec = plucked_string(3, Some(0.001), 0.3);
    let mut fallback = lower(&spec);
    let mut explicit_zero = LoweringRegistry::with_kernel_defaults()
        .lower_acoustic_spec_with_sources(&spec, &CardStore::new(), |graph, ports| {
            // Reconstruct the former prescribed-zero primary port. The new
            // fallback must leave both its graph and accepted samples intact.
            graph.bind_zero_boundary(ports["string"]);
            Ok(Vec::new())
        })
        .unwrap();
    assert_eq!(fallback.receipt, explicit_zero.receipt);
    assert_eq!(fallback.node_map, explicit_zero.node_map);
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        for _ in 0..16 {
            fallback.system.step(1.0 / 48_000.0, cx).unwrap();
            explicit_zero.system.step(1.0 / 48_000.0, cx).unwrap();
            let state = |s: &fs_system::LoweredSystem| {
                let state = s.system.state::<ModalBankState>(s.node_map["string.modal_bank"]).unwrap();
                state.displacement.iter().chain(&state.velocity)
                    .map(|value| value.to_bits()).collect::<Vec<_>>()
            };
            assert_eq!(state(&fallback), state(&explicit_zero));
        }
    });
}
