//! Execute built-in acoustic registry descriptions on the shared runtime.
//!
//! Probes read accepted endpoint states. Mechanical coordinates are metres;
//! fluid coordinates are volume displacement and volume flow. They are not
//! calibrated microphone pressure. No integrator or checkpoint state lives here.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use fs_ports::component::{Carrier, PortRole};
use fs_qty::Dims;
use fs_system::elements::{ModalBankState, Motion};
use fs_system::lowering::{ProvenanceRecorder, SourceLoweringReceipt};
use fs_system::{AcousticAssemblySpec, AcousticMemberSpec, CardStore, LoweringRegistry, NodeId};

use crate::live_source::dims_match_power_port;
use crate::{
    AssemblyRuntime, CustomProbeFn, InputBinding, InputDescriptor, LiveSource,
    ProbeBinding, ProbeDescriptor, RuntimeRefusal, dims_to_unit,
};

/// One interactive command at an acoustic member's exposed power port.
///
/// Mechanical members accept force [N]; inertive/modal fluid members accept
/// pressure [Pa]; a lumped cavity accepts volume flow [m^3/s], positive into
/// the cavity. A fundamental mechanical member uses a generalized modal force.
/// A multimode member applies the command through its existing p0 participation
/// weights (the string's pluck point or the plate's strike point).
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticInputSpec {
    /// Unique channel name used by `set_input_by_name`.
    pub name: String,
    /// Name of the acoustic member receiving the command.
    pub member: String,
    /// SI dimensions of the commanded force, pressure or volume flow.
    pub dims: Dims,
    /// Finite command held until the first explicit input update.
    pub default_value: f64,
}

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
        Self::from_acoustic_spec_inputs(spec, cards, &[], seed)
    }

    /// Lower an acoustic description with interactive force/pressure/flow inputs.
    ///
    /// Commands are held through all substeps of `step`, and use the existing
    /// live-source energy account, pending-input latch and checkpoint replay.
    /// Several commands at the same port add through its power junction.
    /// Positive cavity flow injects volume. A lumped cavity already connected
    /// to a duct cannot also receive an ideal flow source on that same port;
    /// drive the duct's pressure port instead. The kernel refuses that topology.
    ///
    /// # Errors
    /// In addition to `from_acoustic_spec` refusals, rejects duplicate/empty
    /// channel names, nonfinite defaults, unknown members, incorrect dimensions,
    /// and incompatible power-port connections before returning a runtime.
    pub fn from_acoustic_spec_inputs(
        spec: &AcousticAssemblySpec,
        cards: &CardStore,
        inputs: &[AcousticInputSpec],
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
        let mut input_names = BTreeSet::new();
        for input in inputs {
            if input.name.trim().is_empty() || !input_names.insert(input.name.as_str())
                || !input.default_value.is_finite()
            {
                return Err(refusal(format!("invalid or duplicate acoustic input '{}'", input.name)));
            }
            if !names.contains(input.member.as_str()) {
                return Err(refusal(format!("input '{}': unknown member '{}'", input.name, input.member)));
            }
        }
        let mut input_bindings = Vec::with_capacity(inputs.len());
        let lowered = LoweringRegistry::with_kernel_defaults()
            .lower_acoustic_spec_with_sources(spec, cards, |graph, member_ports| {
                let mut receipts = Vec::with_capacity(inputs.len());
                for input in inputs {
                    let invalid = |detail: String| fs_system::LoweringError::Invalid {
                        item: format!("acoustic_input:{}", input.name),
                        detail,
                    };
                    let target = member_ports.get(&input.member).copied()
                        .ok_or_else(|| invalid(format!("member '{}' exposes no power port", input.member)))?;
                    let (Carrier::Power(kind), role @ (PortRole::EffortIn | PortRole::FlowIn)) =
                        graph.port_meta(target).ok_or_else(|| invalid("missing power-port metadata".to_owned()))?
                    else {
                        return Err(invalid("input requires a scalar power port".to_owned()));
                    };
                    if !dims_match_power_port(kind, role, input.dims) {
                        return Err(invalid("command dimensions do not match the member's power port".to_owned()));
                    }
                    let cell = Arc::new(AtomicU64::new(input.default_value.to_bits()));
                    let source_role = if role == PortRole::EffortIn {
                        PortRole::FlowIn
                    } else {
                        PortRole::EffortIn
                    };
                    let node_name = format!("runtime.acoustic.{}", input.name);
                    let node = graph.add_with_tangent_and_residual(
                        &node_name, None, LiveSource::new(kind, source_role, Arc::clone(&cell)), 0.0,
                    )?;
                    let source = graph.port(node, "p")?;
                    let orientation = if role == PortRole::EffortIn {
                        graph.attach_common_flow(target, source, 1.0);
                        1.0
                    } else {
                        // The source's outward-positive flow injects positive
                        // volume into storage; its work account decreases.
                        graph.attach_common_effort(target, source, -1.0);
                        -1.0
                    };
                    let mut recorder = ProvenanceRecorder::default();
                    recorder.record_declared_field(
                        "interactive_default", input.default_value, input.dims,
                        &input.name, "runtime.acoustic.input",
                    );
                    recorder.record_declared_field(
                        "junction_orientation", orientation, NONE, &input.name,
                        "positive effort / positive volume injection",
                    );
                    let (_, parameter_sources) = recorder.finish();
                    receipts.push(SourceLoweringReceipt {
                        source_name: input.name.clone(),
                        target_description: format!("{}.excitation", input.member),
                        created_nodes: vec![node_name],
                        parameter_sources,
                    });
                    input_bindings.push(InputBinding {
                        descriptor: InputDescriptor {
                            index: input_bindings.len(),
                            name: input.name.clone(),
                            target: input.member.clone(),
                            port: "excitation".to_owned(),
                            unit: dims_to_unit(input.dims).unwrap_or("SI").to_owned(),
                            dims: input.dims.0,
                            width: 1,
                            default_value: input.default_value,
                        },
                        cell,
                    });
                }
                Ok(receipts)
            })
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
        Self::from_system(spec.name.clone(), lowered.system, input_bindings, probes, seed)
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
    fn live_acoustic_forces_add_latch_and_replay_pending_commands() {
        let mut string = member("string", 1);
        string.parameters.insert("pluck_displacement_m".to_owned(), (0.0, LENGTH));
        let inputs = [
            AcousticInputSpec { name: "left".to_owned(), member: "string".to_owned(), dims: Dims([1, 1, -2, 0, 0, 0]), default_value: 0.1 },
            AcousticInputSpec { name: "right".to_owned(), member: "string".to_owned(), dims: Dims([1, 1, -2, 0, 0, 0]), default_value: 0.2 },
        ];
        let mut runtime = AssemblyRuntime::from_acoustic_spec_inputs(
            &spec(vec![string]), &CardStore::new(), &inputs, 7,
        ).unwrap();
        assert_eq!(runtime.inputs().len(), 2);
        assert_eq!(runtime.inputs()[0].unit, "N");
        assert_eq!(runtime.inputs()[1].index, 1);
        runtime.set_input_by_name("left", 0.3).unwrap();
        assert_eq!(scalar(&runtime, "string.velocity"), 0.0);
        let (mass, stiffness, damping, dt) = (0.5 * 0.0004 * 0.65, 0.5 * PI.powi(2) * 72.0 / 0.65, 0.012, 1.0 / 48_000.0);
        let v_mid = 0.5 / (2.0 * mass / dt + damping + 0.5 * dt * stiffness);
        runtime.step(dt).unwrap();
        assert!((scalar(&runtime, "string.displacement") - dt * v_mid).abs() < 2.0e-11);
        assert!((scalar(&runtime, "string.velocity") - 2.0 * v_mid).abs() < 2.0e-9);
        assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-10);
        assert!(runtime.ledger().sink_heat_j() > 0.0);
        assert!(runtime.set_input(0, f64::NAN).is_err());
        assert!(!runtime.is_halted());

        // Snapshot distinct pending and live values; replay must restore both.
        runtime.set_input(0, -0.4).unwrap();
        let checkpoint = runtime.checkpoint().unwrap();
        let probe = runtime.probes().probe("string.velocity").unwrap().index;
        let mut first = [0.0; 16];
        assert_eq!(runtime.render_f32(probe, dt, 1, &mut first), first.len());
        let ledger = runtime.ledger_json();
        let time = runtime.time_s().to_bits();
        runtime.set_input(0, 12.0).unwrap();
        runtime.restore(&checkpoint).unwrap();
        let mut replay = [0.0; 16];
        assert_eq!(runtime.render_f32(probe, dt, 1, &mut replay), replay.len());
        assert_eq!(first.map(f32::to_bits), replay.map(f32::to_bits));
        assert_eq!(runtime.ledger_json(), ledger);
        assert_eq!(runtime.time_s().to_bits(), time);
    }

    #[test]
    fn modal_acoustic_inputs_replace_free_boundary_and_project_force() {
        let dt = 1.0 / 48_000.0;
        for family in ["string", "plate", "duct", "cavity"] {
            let mut owner = member(family, 3);
            if family == "string" {
                owner.parameters.insert("pluck_displacement_m".to_owned(), (0.0, LENGTH));
                owner.parameters.insert("pluck_fraction".to_owned(), (0.3, NONE));
            }
            let mechanical = matches!(family, "string" | "plate");
            let value = if mechanical { 0.1 } else { 100.0 };
            let input = AcousticInputSpec {
                name: "drive".to_owned(), member: family.to_owned(),
                dims: if mechanical { Dims([1, 1, -2, 0, 0, 0]) } else { PRESSURE },
                default_value: value,
            };
            let mut runtime = AssemblyRuntime::from_acoustic_spec_inputs(
                &spec(vec![owner]), &CardStore::new(), &[input], 7,
            ).unwrap();
            runtime.step(dt).unwrap();
            let mut values = [0.0; 6];
            runtime.read_probes(&mut values).unwrap();
            assert!(values.iter().all(|v| v.is_finite()));
            assert!(values[3..].iter().any(|v| v.abs() > 1.0e-12), "{family}");
            assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-9, "{family}");
            if family == "string" {
                for n in 1..=3 {
                    let nf = n as f64;
                    let mass = 0.5 * 0.0004 * 0.65;
                    let stiffness = 0.5 * (nf * PI).powi(2) * 72.0 / 0.65;
                    let v_mid = value * (nf * PI * 0.3).sin()
                        / (2.0 * mass / dt + 0.012 + 0.5 * dt * stiffness);
                    assert!((values[n - 1] - dt * v_mid).abs() < 2.0e-11);
                    assert!((values[3 + n - 1] - 2.0 * v_mid).abs() < 2.0e-9);
                }
            }
        }
    }

    #[test]
    fn positive_live_cavity_flow_injects_volume_and_books_pressure_work() {
        let compliance = 1.2e-7;
        let mut cavity = member("cavity", 1);
        cavity.parameters.insert("initial_pressure_pa".to_owned(), (100.0, PRESSURE));
        let input = AcousticInputSpec {
            name: "flow".to_owned(), member: "cavity".to_owned(),
            dims: VOLUME_FLOW, default_value: 2.0e-5,
        };
        let mut runtime = AssemblyRuntime::from_acoustic_spec_inputs(
            &spec(vec![cavity]), &CardStore::new(), &[input], 7,
        ).unwrap();
        let dt = 1.0 / 48_000.0;
        let q0 = scalar(&runtime, "cavity.volume-displacement");
        runtime.step(dt).unwrap();
        let q1 = q0 + 2.0e-5 * dt;
        assert!((scalar(&runtime, "cavity.volume-displacement") - q1).abs() < 1.0e-15);
        assert!((scalar(&runtime, "cavity.pressure-perturbation") - q1 / compliance).abs() < 1.0e-8);
        assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-12);
        runtime.set_input_by_name("flow", -2.0e-5).unwrap();
        runtime.step(dt).unwrap();
        assert!((scalar(&runtime, "cavity.volume-displacement") - q0).abs() < 1.0e-15);
        assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-12);
    }

    #[test]
    fn live_pressure_drives_the_existing_helmholtz_pair() {
        for pressure in [-100.0, 100.0] {
            let cavity = member("cavity", 1);
            let mut duct = member("duct", 1);
            duct.coupled_to = Some("cavity".to_owned());
            let input = AcousticInputSpec {
                name: "pressure".to_owned(), member: "duct".to_owned(),
                dims: PRESSURE, default_value: pressure,
            };
            let mut runtime = AssemblyRuntime::from_acoustic_spec_inputs(
                &spec(vec![cavity, duct]), &CardStore::new(), &[input], 7,
            ).unwrap();
            let (compliance, inertance, resistance, dt) = (1.2e-7, 18.0, 500.0, 1.0 / 48_000.0);
            let u_mid = 0.5 * dt * pressure
                / (inertance + 0.5 * dt * resistance + 0.25 * dt * dt / compliance);
            runtime.step(dt).unwrap();
            assert!((scalar(&runtime, "duct.volume-flow") - 2.0 * u_mid).abs() < 2.0e-11);
            assert!((scalar(&runtime, "cavity.pressure-perturbation") + dt * u_mid / compliance).abs() < 2.0e-6);
            assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-9);
        }
    }

    #[test]
    fn live_acoustic_input_declarations_refuse_before_execution() {
        let assembly = spec(vec![member("string", 3)]);
        let valid = AcousticInputSpec {
            name: "drive".to_owned(), member: "string".to_owned(),
            dims: Dims([1, 1, -2, 0, 0, 0]), default_value: 0.0,
        };
        let refuses = |inputs: &[AcousticInputSpec]| {
            AssemblyRuntime::from_acoustic_spec_inputs(&assembly, &CardStore::new(), inputs, 7).is_err()
        };
        let mut wrong = valid.clone();
        wrong.dims = PRESSURE;
        assert!(refuses(&[wrong]));
        let mut unknown = valid.clone();
        unknown.member = "missing".to_owned();
        assert!(refuses(&[unknown]));
        let mut nonfinite = valid.clone();
        nonfinite.default_value = f64::INFINITY;
        assert!(refuses(&[nonfinite]));
        let mut unnamed = valid.clone();
        unnamed.name = " ".to_owned();
        assert!(refuses(&[unnamed]));
        assert!(refuses(&[valid.clone(), valid]));
        let mut duct = member("duct", 1);
        duct.coupled_to = Some("cavity".to_owned());
        let flow = AcousticInputSpec {
            name: "flow".to_owned(), member: "cavity".to_owned(),
            dims: VOLUME_FLOW, default_value: 0.0,
        };
        assert!(AssemblyRuntime::from_acoustic_spec_inputs(
            &spec(vec![member("cavity", 1), duct]), &CardStore::new(), &[flow], 7,
        ).is_err());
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
