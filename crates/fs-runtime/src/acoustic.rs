//! Execute built-in acoustic registry descriptions on the shared runtime.
//!
//! Probes read accepted endpoint states. Mechanical coordinates are metres;
//! fluid coordinates are volume displacement and volume flow. They are not
//! calibrated microphone pressure. No integrator or checkpoint state lives here.

use std::collections::BTreeSet;

use fs_qty::Dims;
use fs_system::elements::{ModalBankState, Motion};
use fs_system::{AcousticAssemblySpec, AcousticMemberSpec, CardStore, LoweringRegistry, NodeId};

use crate::{AssemblyRuntime, CustomProbeFn, ProbeBinding, ProbeDescriptor, RuntimeRefusal, dims_to_unit};

const NONE: Dims = Dims([0; 6]);
const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);
const VOLUME: Dims = Dims([3, 0, 0, 0, 0, 0]);
const VOLUME_FLOW: Dims = Dims([3, 0, -1, 0, 0, 0]);
const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const FREQUENCY: Dims = Dims([0, 0, -1, 0, 0, 0]);
const DAMPING: Dims = Dims([0, 1, -1, 0, 0, 0]);
const STIFFNESS: Dims = Dims([0, 1, -2, 0, 0, 0]);
const INERTANCE: Dims = Dims([-4, 1, 0, 0, 0, 0]);
const RESISTANCE: Dims = Dims([-4, 1, -1, 0, 0, 0]);
const COMPLIANCE: Dims = Dims([4, -1, 2, 0, 0, 0]);

fn refusal(message: impl Into<String>) -> RuntimeRefusal {
    RuntimeRefusal::new("acoustic-load-refused", "load", message)
}

// These are the inputs consumed by the built-in constructors. Refuse ignored
// declarations at this production boundary rather than describe an input as
// applied when the selected owner's rung never reads it.
fn parameter_dims(member: &AcousticMemberSpec, name: &str, modal: bool) -> Option<Dims> {
    let coupled = member.coupled_to.is_some();
    match (member.family.as_str(), name) {
        (_, "mode_count") => Some(NONE),
        ("string", "length_m" | "pluck_displacement_m") => Some(LENGTH),
        ("string", "tension_n") => Some(Dims([1, 1, -2, 0, 0, 0])),
        ("string", "linear_density_kg_m") => Some(Dims([-1, 1, 0, 0, 0, 0])),
        ("string" | "plate", "modal_damping_n_s_m") => Some(DAMPING),
        ("string", "pluck_fraction") => Some(NONE),
        ("string", "bridge_fraction") if modal && coupled => Some(NONE),
        ("string", "bridge_stiffness_n_m") if modal && coupled => Some(STIFFNESS),
        ("string", "bending_stiffness_n_m2") if modal => Some(Dims([3, 1, -2, 0, 0, 0])),
        ("string", "inharmonicity_b") if modal => Some(NONE),
        ("string" | "plate", "stiffness_damping_s") if modal => Some(Dims([0, 0, 1, 0, 0, 0])),
        ("plate", "modal_mass_kg") => Some(Dims([0, 1, 0, 0, 0, 0])),
        ("plate", "modal_frequency_hz") => Some(FREQUENCY),
        ("plate", "aspect_ratio" | "strike_x_fraction" | "strike_y_fraction") if modal => Some(NONE),
        ("plate", "bridge_x_fraction" | "bridge_y_fraction") if modal && coupled => Some(NONE),
        ("plate", "coupling_stiffness_n_m") if modal && coupled => Some(STIFFNESS),
        ("duct", "acoustic_inertance_kg_m4") => Some(INERTANCE),
        ("duct", "viscothermal_resistance") => Some(RESISTANCE),
        ("duct" | "cavity", "fundamental_frequency_hz") if modal => Some(FREQUENCY),
        ("duct", "end_condition" | "viscothermal_sqrt_scaling") if modal => Some(NONE),
        ("cavity", "acoustic_compliance_m5_n") => Some(COMPLIANCE),
        ("cavity", "initial_pressure_pa") => Some(PRESSURE),
        ("cavity", "modal_damping") if modal => Some(RESISTANCE),
        _ => None,
    }
}

fn admit_member(member: &AcousticMemberSpec) -> Result<(), RuntimeRefusal> {
    if !matches!(member.family.as_str(), "string" | "plate" | "duct" | "cavity") {
        return Err(refusal(format!("member '{}' has unsupported family '{}'", member.name, member.family)));
    }
    if member.material_card.is_some() {
        return Err(refusal(format!(
            "member '{}': built-in acoustic families require explicit parameters; material_card is not resolved",
            member.name
        )));
    }
    let modal = member.parameters.get("mode_count").is_some_and(|&(count, _)| count >= 2.0);
    if member.coupled_to.is_some() && (member.family == "cavity" || (member.family == "plate" && !modal)) {
        return Err(refusal(format!(
            "member '{}': this family/rung does not consume coupled_to", member.name
        )));
    }
    for (name, &(value, dims)) in &member.parameters {
        let expected = parameter_dims(member, name, modal).ok_or_else(|| refusal(format!(
            "member '{}': parameter '{name}' is not consumed by the selected family/rung", member.name
        )))?;
        if dims != expected || !value.is_finite() {
            return Err(refusal(format!(
                "member '{}': parameter '{name}' requires finite SI value with dimensions {expected:?}", member.name
            )));
        }
        if matches!(name.as_str(),
            "length_m" | "tension_n" | "linear_density_kg_m" | "modal_mass_kg"
            | "modal_frequency_hz" | "fundamental_frequency_hz" | "aspect_ratio"
            | "acoustic_inertance_kg_m4" | "acoustic_compliance_m5_n"
        ) && value <= 0.0 {
            return Err(refusal(format!("member '{}': parameter '{name}' must be positive", member.name)));
        }
    }
    Ok(())
}

fn binding(
    member: &str,
    quantity: &str,
    dims: Dims,
    len: usize,
    vector: bool,
    reader: CustomProbeFn,
) -> ProbeBinding {
    ProbeBinding {
        descriptor: ProbeDescriptor {
            index: 0,
            name: format!("{member}.{quantity}"),
            kind: "acoustic-state".to_owned(),
            target: member.to_owned(),
            quantity: quantity.to_owned(),
            unit: dims_to_unit(dims).unwrap_or("SI").to_owned(),
            dims: dims.0,
            offset: 0,
            len,
            shape: if vector { vec![len] } else { Vec::new() },
        },
        reader,
    }
}

fn modal_reader(node: NodeId, velocity: bool) -> CustomProbeFn {
    Box::new(move |system, out| {
        if let Some(state) = system.state::<ModalBankState>(node) {
            let values = if velocity { &state.velocity } else { &state.displacement };
            if values.len() == out.len() {
                out.copy_from_slice(values);
                return;
            }
        }
        out.fill(f64::NAN);
    })
}

fn motion_reader(node: NodeId, velocity: bool) -> CustomProbeFn {
    Box::new(move |system, out| {
        out[0] = system.state::<Motion>(node).map_or(f64::NAN, |state| {
            if velocity { state.velocity_m_s } else { state.position_m }
        });
    })
}

impl AssemblyRuntime {
    /// Lower a built-in acoustic registry description into the shared runtime.
    ///
    /// The string, plate, duct and cavity families use their existing kernel
    /// components. Initial plucks and lumped pressure perturbations are part of
    /// the description; no post-lowering state mutation is required.
    ///
    /// Each member contributes two probes in declaration order:
    ///
    /// - Modal mechanical owners: modal-displacement [m], modal-velocity [m/s].
    /// - Modal fluid owners: modal-volume-displacement [m^3], modal-volume-flow [m^3/s].
    /// - Fundamental strings/plates: displacement [m], velocity [m/s].
    /// - Lumped ducts: volume-displacement [m^3], volume-flow [m^3/s].
    /// - Lumped cavities: volume-displacement [m^3], pressure-perturbation [Pa].
    ///
    /// Names are member.quantity. Modal probes are vectors; all others are
    /// scalars. These are accepted endpoint coordinates, not step-mean port
    /// values. A fundamental displacement is its retained modal coordinate,
    /// and a fluid volume displacement is not absolute geometric volume.
    ///
    /// Use step(1.0 / f64::from(spec.sample_rate_hz)) for the declared clock.
    /// The usual read_probes, render_f32, checkpoint and restore methods apply.
    /// render_f32 accepts scalar channels only; no audio normalization or
    /// microphone radiation model is implied by exporting a physical signal.
    ///
    /// # Errors
    /// Unknown families, unused/incorrectly dimensioned parameters, unresolved
    /// material-card declarations, invalid initial states or kernel admission
    /// failures refuse before a runtime is returned. This is the built-in
    /// registry path, not a legacy AcousticAssembly backend-parity claim.
    pub fn from_acoustic_spec(
        spec: &AcousticAssemblySpec,
        cards: &CardStore,
        seed: u64,
    ) -> Result<Self, RuntimeRefusal> {
        if !(spec.ambient_temperature_k.is_finite() && spec.ambient_temperature_k > 0.0
            && spec.ambient_pressure_pa.is_finite() && spec.ambient_pressure_pa > 0.0)
        {
            return Err(refusal("ambient temperature and absolute pressure must be positive finite"));
        }
        let mut names = BTreeSet::new();
        for member in &spec.members {
            if member.name.trim().is_empty() || !names.insert(member.name.as_str()) {
                return Err(refusal(format!("empty or duplicate acoustic member name '{}'", member.name)));
            }
            admit_member(member)?;
        }
        let lowered = LoweringRegistry::with_kernel_defaults()
            .lower_acoustic_spec(spec, cards)
            .map_err(|error| refusal(error.to_string()))?;
        let mut probes = Vec::new();
        for member in &spec.members {
            let mechanical = matches!(member.family.as_str(), "string" | "plate");
            let (position_dims, velocity_dims) = if mechanical {
                (LENGTH, VELOCITY)
            } else {
                (VOLUME, VOLUME_FLOW)
            };
            if let Some(&node) = lowered.node_map.get(&format!("{}.modal_bank", member.name)) {
                let state = lowered.system.state::<ModalBankState>(node)
                    .ok_or_else(|| refusal(format!("member '{}': missing modal state", member.name)))?;
                let len = state.displacement.len();
                if len == 0 || state.velocity.len() != len
                    || state.displacement.iter().chain(&state.velocity).any(|value| !value.is_finite())
                {
                    return Err(refusal(format!("member '{}': invalid modal state", member.name)));
                }
                let quantities = if mechanical {
                    ["modal-displacement", "modal-velocity"]
                } else {
                    ["modal-volume-displacement", "modal-volume-flow"]
                };
                probes.push(binding(&member.name, quantities[0], position_dims, len, true, modal_reader(node, false)));
                probes.push(binding(&member.name, quantities[1], velocity_dims, len, true, modal_reader(node, true)));
                continue;
            }
            let suffix = match member.family.as_str() {
                "string" => "mass",
                "plate" => "modal_mass",
                "duct" => "inertance",
                "cavity" => "compliance",
                _ => unreachable!("family admitted above"),
            };
            let node_name = format!("{}.{suffix}", member.name);
            let &node = lowered.node_map.get(&node_name)
                .ok_or_else(|| refusal(format!("missing lowered owner '{node_name}'")))?;
            if member.family == "cavity" {
                let &(compliance, _) = member.parameters.get("acoustic_compliance_m5_n")
                    .ok_or_else(|| refusal(format!("member '{}': missing compliance", member.name)))?;
                let &q = lowered.system.state::<f64>(node)
                    .ok_or_else(|| refusal(format!("member '{}': missing cavity state", member.name)))?;
                if !q.is_finite() || !(q / compliance).is_finite() {
                    return Err(refusal(format!("member '{}': invalid cavity state", member.name)));
                }
                probes.push(binding(&member.name, "volume-displacement", VOLUME, 1, false,
                    Box::new(move |system, out| {
                        out[0] = system.state::<f64>(node).copied().unwrap_or(f64::NAN);
                    })));
                probes.push(binding(&member.name, "pressure-perturbation", PRESSURE, 1, false,
                    Box::new(move |system, out| {
                        out[0] = system.state::<f64>(node).map_or(f64::NAN, |q| *q / compliance);
                    })));
            } else {
                let state = lowered.system.state::<Motion>(node)
                    .ok_or_else(|| refusal(format!("member '{}': missing motion state", member.name)))?;
                if !state.position_m.is_finite() || !state.velocity_m_s.is_finite() {
                    return Err(refusal(format!("member '{}': invalid motion state", member.name)));
                }
                let quantities = if mechanical {
                    ["displacement", "velocity"]
                } else {
                    ["volume-displacement", "volume-flow"]
                };
                probes.push(binding(&member.name, quantities[0], position_dims, 1, false, motion_reader(node, false)));
                probes.push(binding(&member.name, quantities[1], velocity_dims, 1, false, motion_reader(node, true)));
            }
        }
        Self::from_system(spec.name.clone(), lowered.system, Vec::new(), probes, seed)
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::f64::consts::PI;

    fn member(family: &str, modes: usize) -> AcousticMemberSpec {
        let mut parameters = match family {
            "string" => BTreeMap::from([
                ("length_m".to_owned(), (0.65, LENGTH)),
                ("tension_n".to_owned(), (72.0, Dims([1, 1, -2, 0, 0, 0]))),
                ("linear_density_kg_m".to_owned(), (0.0004, Dims([-1, 1, 0, 0, 0, 0]))),
                ("modal_damping_n_s_m".to_owned(), (0.012, DAMPING)),
                ("pluck_displacement_m".to_owned(), (0.001, LENGTH)),
            ]),
            "plate" => BTreeMap::from([
                ("modal_mass_kg".to_owned(), (0.045, Dims([0, 1, 0, 0, 0, 0]))),
                ("modal_frequency_hz".to_owned(), (220.0, FREQUENCY)),
                ("modal_damping_n_s_m".to_owned(), (0.8, DAMPING)),
            ]),
            "duct" => BTreeMap::from([
                ("acoustic_inertance_kg_m4".to_owned(), (18.0, INERTANCE)),
                ("viscothermal_resistance".to_owned(), (500.0, RESISTANCE)),
            ]),
            "cavity" => BTreeMap::from([
                ("acoustic_compliance_m5_n".to_owned(), (1.2e-7, COMPLIANCE)),
            ]),
            _ => unreachable!(),
        };
        parameters.insert("mode_count".to_owned(), (modes as f64, NONE));
        if modes >= 2 && matches!(family, "duct" | "cavity") {
            parameters.insert("fundamental_frequency_hz".to_owned(), (220.0, FREQUENCY));
        }
        AcousticMemberSpec {
            name: family.to_owned(),
            family: family.to_owned(),
            material_card: None,
            parameters,
            coupled_to: None,
        }
    }

    fn spec(members: Vec<AcousticMemberSpec>) -> AcousticAssemblySpec {
        AcousticAssemblySpec {
            name: "runtime_acoustics".to_owned(),
            sample_rate_hz: 48_000,
            ambient_temperature_k: 293.15,
            ambient_pressure_pa: 101_325.0,
            members,
        }
    }

    fn load(spec: &AcousticAssemblySpec) -> AssemblyRuntime {
        AssemblyRuntime::from_acoustic_spec(spec, &CardStore::new(), 7).unwrap()
    }

    fn scalar(runtime: &AssemblyRuntime, name: &str) -> f64 {
        let offset = runtime.probes().probe(name).unwrap().offset;
        let mut values = vec![0.0; runtime.snapshot_len()];
        runtime.read_probes(&mut values).unwrap();
        values[offset]
    }

    #[test]
    fn pluck_probes_are_initial_and_endpoint_coordinates() {
        let mut runtime = load(&spec(vec![member("string", 1)]));
        let displacement = runtime.probes().probe("string.displacement").unwrap();
        assert_eq!(displacement.dims, LENGTH.0);
        assert_eq!(displacement.len, 1);
        assert!(displacement.shape.is_empty());
        assert_eq!(runtime.probes().probe("string.velocity").unwrap().dims, VELOCITY.0);
        assert_eq!(runtime.snapshot_len(), 2);
        let q0 = 8.0 * 0.001 / PI.powi(2);
        assert!((scalar(&runtime, "string.displacement") - q0).abs() < 1.0e-15);
        assert_eq!(scalar(&runtime, "string.velocity"), 0.0);
        let (m, k, c, dt) = (0.5 * 0.0004 * 0.65, 0.5 * PI.powi(2) * 72.0 / 0.65, 0.012, 1.0 / 48_000.0);
        let v_mid = -k * q0 / (2.0 * m / dt + c + 0.5 * dt * k);
        runtime.step(dt).unwrap();
        assert!((scalar(&runtime, "string.displacement") - (q0 + dt * v_mid)).abs() < 2.0e-11);
        assert!((scalar(&runtime, "string.velocity") - 2.0 * v_mid).abs() < 2.0e-9);
        assert_eq!(runtime.ledger().boundary_energy_in_j(), 0.0);
    }

    #[test]
    fn every_modal_family_exports_typed_vectors_and_vector_render_refuses() {
        for family in ["string", "plate", "duct", "cavity"] {
            let mut runtime = load(&spec(vec![member(family, 3)]));
            let mechanical = matches!(family, "string" | "plate");
            assert_eq!(runtime.snapshot_len(), 6);
            assert_eq!(runtime.probes().probes[0].shape, vec![3]);
            assert_eq!(runtime.probes().probes[1].offset, 3);
            assert_eq!(runtime.probes().probes[0].dims, if mechanical { LENGTH.0 } else { VOLUME.0 });
            assert_eq!(runtime.probes().probes[1].dims, if mechanical { VELOCITY.0 } else { VOLUME_FLOW.0 });
            let mut values = [f64::NAN; 6];
            runtime.read_probes(&mut values).unwrap();
            assert!(values.iter().all(|value| value.is_finite()));
            runtime.step(1.0 / 48_000.0).unwrap();
            runtime.read_probes(&mut values).unwrap();
            assert!(values.iter().all(|value| value.is_finite()));
            let mut audio = [1.0; 4];
            assert_eq!(runtime.render_f32(0, 1.0 / 48_000.0, 1, &mut audio), 0);
            assert_eq!(audio, [0.0; 4]);
            assert!(runtime.take_refusal().is_some());
        }
    }

    #[test]
    fn four_family_snapshot_reads_pressure_and_fluid_flow_in_physical_units() {
        for pressure in [-100.0, 100.0] {
            let mut cavity = member("cavity", 1);
            cavity.parameters.insert("initial_pressure_pa".to_owned(), (pressure, PRESSURE));
            let mut duct = member("duct", 1);
            duct.coupled_to = Some("cavity".to_owned());
            let mut runtime = load(&spec(vec![
                member("string", 1), member("plate", 1), cavity, duct,
            ]));
            assert_eq!(runtime.snapshot_len(), 8);
            assert_eq!(runtime.probes().probe("cavity.pressure-perturbation").unwrap().dims, PRESSURE.0);
            assert_eq!(runtime.probes().probe("cavity.volume-displacement").unwrap().dims, VOLUME.0);
            assert_eq!(runtime.probes().probe("duct.volume-flow").unwrap().dims, VOLUME_FLOW.0);
            assert!((scalar(&runtime, "cavity.pressure-perturbation") - pressure).abs() < 1.0e-12);
            let (compliance, inertance, resistance, dt) = (1.2e-7, 18.0, 500.0, 1.0 / 48_000.0);
            let u_mid = (0.5 * dt * pressure)
                / (inertance + 0.5 * dt * resistance + 0.25 * dt * dt / compliance);
            runtime.step(dt).unwrap();
            assert!((scalar(&runtime, "duct.volume-flow") - 2.0 * u_mid).abs() < 2.0e-11);
            let expected_pressure = pressure - dt * u_mid / compliance;
            assert!((scalar(&runtime, "cavity.pressure-perturbation") - expected_pressure).abs() < 2.0e-6);
        }
    }

    #[test]
    fn acoustic_scalar_render_replays_from_the_shared_checkpoint() {
        let mut runtime = load(&spec(vec![member("string", 1)]));
        let index = runtime.probes().probe("string.velocity").unwrap().index;
        let checkpoint = runtime.checkpoint().unwrap();
        let mut first = [0.0; 32];
        assert_eq!(runtime.render_f32(index, 1.0 / 48_000.0, 1, &mut first), first.len());
        assert!(first.iter().any(|value| *value != 0.0));
        let time = runtime.time_s().to_bits();
        let ledger = runtime.ledger_json();
        runtime.restore(&checkpoint).unwrap();
        assert_eq!(runtime.time_s(), 0.0);
        let mut replay = [0.0; 32];
        assert_eq!(runtime.render_f32(index, 1.0 / 48_000.0, 1, &mut replay), replay.len());
        assert_eq!(first.map(f32::to_bits), replay.map(f32::to_bits));
        assert_eq!(runtime.time_s().to_bits(), time);
        assert_eq!(runtime.ledger_json(), ledger);
    }

    #[test]
    fn acoustic_load_refuses_ignored_fields_units_and_invalid_geometry() {
        let base = spec(vec![member("string", 1)]);
        let error = |input: &AcousticAssemblySpec| {
            AssemblyRuntime::from_acoustic_spec(input, &CardStore::new(), 7)
                .err().expect("must refuse").to_string()
        };
        let mut wrong_units = base.clone();
        wrong_units.members[0].parameters.insert("length_m".to_owned(), (0.65, PRESSURE));
        assert!(error(&wrong_units).contains("length_m"));
        let mut negative = base.clone();
        negative.members[0].parameters.insert("length_m".to_owned(), (-0.65, LENGTH));
        assert!(error(&negative).contains("positive"));
        let mut unknown = base.clone();
        unknown.members[0].parameters.insert("unapplied_force".to_owned(), (1.0, NONE));
        assert!(error(&unknown).contains("not consumed"));
        let mut wrong_rung = base.clone();
        wrong_rung.members[0].parameters.insert("stiffness_damping_s".to_owned(), (0.1, Dims([0, 0, 1, 0, 0, 0])));
        assert!(error(&wrong_rung).contains("not consumed"));
        let mut card = base.clone();
        card.members[0].material_card = Some(fs_blake3::ContentHash([0; 32]));
        assert!(error(&card).contains("material_card"));
        let mut family = base.clone();
        family.members[0].family = "reed".to_owned();
        assert!(error(&family).contains("unsupported family"));
        let mut duplicate = base.clone();
        duplicate.members.push(duplicate.members[0].clone());
        assert!(error(&duplicate).contains("duplicate"));
        let mut ignored_connection = spec(vec![member("plate", 1)]);
        ignored_connection.members[0].coupled_to = Some("other".to_owned());
        assert!(error(&ignored_connection).contains("coupled_to"));
    }
}
