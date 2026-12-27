//! Built-in kernel default lowering constructors: source lowering,
//! [`try_register_kernel_defaults`], [`register_kernel_defaults`], lumped
//! mechanical/thermal parts, and built-in thermal/viscous/contact/bond interfaces.

#![deny(unsafe_code)]

use super::acoustic::{
    lower_acoustic_cavity_family, lower_acoustic_duct_family, lower_acoustic_plate_family,
    lower_acoustic_string_family,
};
use super::card_line::SpecificHeat;
use super::gear::{
    gear_mass, lower_fixed_joint, lower_involute_gear_mesh, lower_prismatic_joint,
    lower_revolute_joint, revolute_axis, revolute_initial_motion, revolute_mass,
};
use super::*;

// ============================================================================
// Source Lowering
// ============================================================================

pub(super) fn lower_source(
    src: &SourceDecl,
    catalog: &EntityCatalog,
    graph: &mut LoweringGraph,
    boundary_backed: bool,
) -> Result<SourceLoweringReceipt, LoweringError> {
    let scope = format!("source:{}", src.name);
    let mut recorder = ProvenanceRecorder::default();
    let (entity, port_name) = match &src.target {
        SourceTarget::Port { entity, port } => (*entity, port.as_str()),
        SourceTarget::Parameter(path) => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "parameter-target source on {}.{} requires a parameter-modulating component; target a port instead",
                    path.entity.token(),
                    path.parameter.name
                ),
            });
        }
    };
    let target_port = graph
        .resolve_entity_port(catalog, entity, port_name)
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity,
            port: port_name.to_owned(),
        })?;
    let (carrier, role, width) =
        graph
            .port_meta
            .get(&target_port)
            .copied()
            .ok_or_else(|| LoweringError::Invalid {
                item: scope.clone(),
                detail: format!("target port '{port_name}' has no registered carrier metadata"),
            })?;
    let target_description = format!("{}.{}", entity.token(), port_name);

    // Record every numeric source parameter explicitly.
    let history_dims = record_time_history_provenance(&scope, &src.history, &mut recorder);
    if carrier == Carrier::Stream {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "scalar source cannot drive stream port '{port_name}': mass, enthalpy and carried quantities require a stream component with explicit coordinate units"
            ),
        });
    }
    if width != 1 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "scalar source cannot drive {width}-coefficient port '{port_name}'; declare a component with the required field or signal shape"
            ),
        });
    }
    let expected_dims = match (carrier, role) {
        (Carrier::Power(kind), PortRole::EffortIn) => kind.canonical_effort_dimensions(),
        (Carrier::Power(kind), PortRole::FlowIn) => kind.canonical_flow_dimensions(),
        (Carrier::Heat, PortRole::EffortIn) => TEMPERATURE_DIMS,
        (Carrier::Heat, PortRole::FlowIn) => POWER_DIMS,
        // Signal ports currently carry no physical-unit declaration. Only a
        // dimensionless source can enter without discarding authored units.
        (Carrier::Signal, PortRole::SignalIn) => Dims::NONE,
        (_, PortRole::SignalOut) => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("cannot drive output-only signal port '{port_name}' with a source"),
            });
        }
        _ => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("port '{port_name}' has no supported scalar source input"),
            });
        }
    };
    if history_dims != expected_dims {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "source history dimensions {:?} do not match port '{port_name}' input dimensions {:?}",
                history_dims.0, expected_dims.0
            ),
        });
    }

    match (carrier, role) {
        (Carrier::Power(kind), PortRole::EffortIn)
            if boundary_backed && matches!(src.history, TimeHistory::Constant(_)) =>
        {
            let node_name = format!("source.{}", src.name);
            let node = graph.add_with_tangent_and_residual(
                &node_name,
                None,
                crate::elements::ControlledSource::effort(kind),
                SourceAccount::default(),
            )?;
            let src_port = graph.port(node, "p")?;
            let cmd_port = graph.port(node, "command")?;
            let (boundary_fn, events) = time_history_to_boundary(&src.history);
            graph
                .builder_mut()
                .scheduled_boundary(cmd_port, boundary_fn, events)?;
            graph.attach_common_flow(target_port, src_port, 1.0);
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: vec![node_name],
                parameter_sources,
            })
        }
        (Carrier::Power(kind), PortRole::EffortIn) => {
            // Attach a Force (effort source) to the target's common_flow hub.
            let waveform = time_history_to_waveform(&scope, &src.history)?;
            let node_name = format!("source.{}", src.name);
            let node = graph.add_with_tangent_and_residual(
                &node_name,
                None,
                Force::in_domain(kind, waveform),
                SourceAccount::default(),
            )?;
            let src_port = graph.port(node, "p")?;
            graph.attach_common_flow(target_port, src_port, 1.0);
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: vec![node_name],
                parameter_sources,
            })
        }
        (Carrier::Heat, PortRole::FlowIn)
            if boundary_backed && matches!(src.history, TimeHistory::Constant(_)) =>
        {
            let node_name = format!("source.{}", src.name);
            let node = graph.add_with_tangent_and_residual(
                &node_name,
                None,
                Heater::commanded(),
                SourceAccount::default(),
            )?;
            let src_port = graph.port(node, "heat")?;
            let cmd_port = graph.port(node, "command")?;
            let (boundary_fn, events) = time_history_to_boundary(&src.history);
            graph
                .builder_mut()
                .scheduled_boundary(cmd_port, boundary_fn, events)?;
            attach_source_heat(graph, catalog, entity, target_port, src_port);
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: vec![node_name],
                parameter_sources,
            })
        }
        (Carrier::Heat, PortRole::FlowIn) => {
            // A prescribed heater joins the body's existing thermal connections.
            let waveform = time_history_to_waveform(&scope, &src.history)?;
            let heater = Heater::new(waveform).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
            let node_name = format!("source.{}", src.name);
            let node = graph.add_with_tangent_and_residual(
                &node_name,
                None,
                heater,
                SourceAccount::default(),
            )?;
            let src_port = graph.port(node, "heat")?;
            attach_source_heat(graph, catalog, entity, target_port, src_port);
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: vec![node_name],
                parameter_sources,
            })
        }
        (_, PortRole::EffortIn | PortRole::FlowIn | PortRole::SignalIn) => {
            // Prescribe direct scheduled boundary on the target port.
            let (boundary_fn, events) = time_history_to_boundary(&src.history);
            graph
                .builder_mut()
                .scheduled_boundary(target_port, boundary_fn, events)?;
            let (_, parameter_sources) = recorder.finish();
            Ok(SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description,
                created_nodes: Vec::new(),
                parameter_sources,
            })
        }
        (_, PortRole::SignalOut) => Err(LoweringError::Invalid {
            item: scope,
            detail: format!("cannot drive output-only signal port '{port_name}' with a source"),
        }),
    }
}

/// Owner cells share an additive heat route with contacts, dissipative losses
/// and controlled heaters. Lumped heat capacities retain their effort junction.
fn attach_source_heat(
    graph: &mut LoweringGraph,
    catalog: &EntityCatalog,
    entity: EntityId,
    target: PortRef,
    source: PortRef,
) {
    if graph.resolve_entity_port(catalog, entity, "heat") == Some(target) {
        graph.add_heat_route(
            source,
            vec![(target, 1.0)],
            None,
            RouteTemperature::SinkEquivalent,
        );
    } else {
        graph.attach_common_effort(target, source, 1.0);
    }
}

pub(crate) fn record_time_history_provenance(
    scope: &str,
    history: &TimeHistory,
    recorder: &mut ProvenanceRecorder,
) -> Dims {
    match history {
        TimeHistory::Constant(v) => {
            recorder.record_declared_field("value", v.value, v.dims, scope, "history.constant");
            v.dims
        }
        TimeHistory::Harmonic {
            amplitude,
            frequency,
            phase,
            offset,
        } => {
            recorder.record_declared_field(
                "amplitude",
                amplitude.value,
                amplitude.dims,
                scope,
                "history.harmonic.amplitude",
            );
            recorder.record_declared_field(
                "frequency",
                frequency.value,
                FREQUENCY_DIMS,
                scope,
                "history.harmonic.frequency",
            );
            recorder.record_declared_field(
                "phase",
                phase.value,
                Dims::NONE,
                scope,
                "history.harmonic.phase",
            );
            recorder.record_declared_field(
                "offset",
                offset.value,
                offset.dims,
                scope,
                "history.harmonic.offset",
            );
            amplitude.dims
        }
        TimeHistory::PiecewiseLinear { knots } => {
            let dims = knots.first().map_or(Dims::NONE, |(_, v)| v.dims);
            for (idx, (t, v)) in knots.iter().enumerate() {
                recorder.record_declared_field(
                    format!("knot[{idx}].t"),
                    t.value,
                    TIME_DIMS,
                    scope,
                    format!("history.piecewise_linear.knots[{idx}].t"),
                );
                recorder.record_declared_field(
                    format!("knot[{idx}].v"),
                    v.value,
                    v.dims,
                    scope,
                    format!("history.piecewise_linear.knots[{idx}].v"),
                );
            }
            dims
        }
        TimeHistory::Step {
            t_switch,
            before,
            after,
        } => {
            recorder.record_declared_field(
                "t_switch",
                t_switch.value,
                TIME_DIMS,
                scope,
                "history.step.t_switch",
            );
            recorder.record_declared_field(
                "before",
                before.value,
                before.dims,
                scope,
                "history.step.before",
            );
            recorder.record_declared_field(
                "after",
                after.value,
                after.dims,
                scope,
                "history.step.after",
            );
            before.dims
        }
    }
}

pub(crate) fn time_history_to_waveform(scope: &str, history: &TimeHistory) -> Result<Waveform, LoweringError> {
    let err = |source| LoweringError::Element {
        item: scope.to_owned(),
        source,
    };
    match history {
        TimeHistory::Constant(v) => Waveform::constant(v.value).map_err(err),
        TimeHistory::Harmonic {
            amplitude,
            frequency,
            phase,
            offset,
        } => {
            Waveform::sine(amplitude.value, frequency.value, phase.value, offset.value).map_err(err)
        }
        TimeHistory::PiecewiseLinear { knots } => {
            let table: Vec<(f64, f64)> = knots.iter().map(|(t, v)| (t.value, v.value)).collect();
            Waveform::table(table).map_err(err)
        }
        TimeHistory::Step {
            t_switch,
            before,
            after,
        } => {
            // The run starts at zero. A switch at zero has already happened;
            // otherwise the held waveform preserves the declared jump and lets
            // the source's ordinary event negotiation end a step at its time.
            if t_switch.value == 0.0 {
                Waveform::constant(after.value).map_err(err)
            } else {
                Waveform::held_table(vec![(0.0, before.value), (t_switch.value, after.value)])
                    .map_err(err)
            }
        }
    }
}

fn time_history_to_boundary(history: &TimeHistory) -> (crate::BoundaryFn, Vec<f64>) {
    let cloned = history.clone();
    let events = match &cloned {
        TimeHistory::Constant(_) | TimeHistory::Harmonic { .. } => Vec::new(),
        TimeHistory::PiecewiseLinear { knots } => knots.iter().map(|(t, _)| t.value).collect(),
        TimeHistory::Step { t_switch, .. } => vec![t_switch.value],
    };
    let func: crate::BoundaryFn = Box::new(move |t_s: f64, dt_s: f64, out: &mut [f64]| {
        let val = evaluate_time_history(&cloned, t_s + 0.5 * dt_s);
        out.fill(val);
    });
    (func, events)
}

pub(crate) fn evaluate_time_history(history: &TimeHistory, t_s: f64) -> f64 {
    match history {
        TimeHistory::Constant(v) => v.value,
        TimeHistory::Harmonic {
            amplitude,
            frequency,
            phase,
            offset,
        } => {
            offset.value + amplitude.value * (2.0 * PI * frequency.value * t_s + phase.value).sin()
        }
        TimeHistory::PiecewiseLinear { knots } => {
            if t_s <= knots[0].0.value {
                return knots[0].1.value;
            }
            let last = knots.len() - 1;
            if t_s >= knots[last].0.value {
                return knots[last].1.value;
            }
            for pair in knots.windows(2) {
                let (t0, v0) = (pair[0].0.value, pair[0].1.value);
                let (t1, v1) = (pair[1].0.value, pair[1].1.value);
                if t_s <= t1 {
                    let frac = (t_s - t0) / (t1 - t0);
                    return v0 + frac * (v1 - v0);
                }
            }
            knots[last].1.value
        }
        TimeHistory::Step {
            t_switch,
            before,
            after,
        } => {
            if t_s < t_switch.value {
                before.value
            } else {
                after.value
            }
        }
    }
}

// ============================================================================
// Built-In Kernel Defaults (Lumped Mechanics, Thermal, Contacts, Joints, Acoustic)
// ============================================================================

/// Populate `registry` with the composition kernel's default lumped constructors
/// and acoustic family adapters, failing if any underlying Component lacks a
/// validated row in `registry.oracle_table()`.
///
/// # Errors
/// Returns [`LoweringError::MissingOracleRow`] if any default kernel Component
/// is absent from the oracle table or marked non-validatable.
#[allow(clippy::too_many_lines)] // Declarative table of default kernel constructors.
pub fn try_register_kernel_defaults(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    const MASS: &str = "fs_system::elements::Mass";
    const HEAT_CAP: &str = "fs_system::elements::HeatCapacity";
    const COND: &str = "fs_system::elements::Conductance";
    const COND_MAT: &str = "fs_system::elements::conductance_matrix::ConductanceMatrix";
    const SPRING: &str = "fs_system::elements::Spring";
    const DAMPER: &str = "fs_system::elements::Damper";
    const ADMITTANCE: &str = "fs_system::elements::Admittance";
    const SLIDER: &str = "fs_system::elements::slider::Slider";
    const FORCE: &str = "fs_system::elements::Force";
    const HEATER: &str = "fs_system::elements::Heater";
    const FLOW_SRC: &str = "fs_system::elements::FlowSource";
    const STORAGE: &str = "fs_system::elements::Storage";
    const GAS_VOLUME: &str = "fs_system::elements::stream::GasVolume";
    const RESTRICTION: &str = "fs_system::elements::stream::Restriction";
    const MODAL_BANK: &str = "fs_system::elements::modal_bank::ModalBank";
    const CTRL: &str = "fs_system::elements::sampled_controller::SampledController";
    const LIMITER: &str = "fs_system::elements::signal_limiter::SignalLimiter";
    const LOOKUP: &str = "fs_system::elements::lookup_signal::LookupSignal";
    const CTRL_SRC: &str = "fs_system::elements::controlled_source::ControlledSource";
    #[cfg(feature = "mbd-slices")]
    const COMPLIANT_GEAR_MESH: &str = "fs_mbd::component::mechanisms::CompliantGearMesh";
    #[cfg(feature = "mbd-slices")]
    const TOOTH_GEAR_MESH: &str = "fs_mbd::component::mechanisms::ToothGearMesh";
    #[cfg(feature = "mbd-slices")]
    const BACKLASH_MESH: &str = "fs_mbd::component::mechanisms::BacklashMesh";
    #[cfg(feature = "mbd-slices")]
    const DRY_CLUTCH: &str = "fs_mbd::component::mechanisms::DryClutch";

    // Pre-check all kernel Components before mutating `registry` so a refusal
    // leaves the registry completely unchanged, and record direct builtins for
    // subsequent `verify_registered_oracles()` audits.
    for required in [
        MASS, HEAT_CAP, COND, COND_MAT, SPRING, DAMPER, ADMITTANCE, SLIDER, FORCE, HEATER,
        FLOW_SRC, STORAGE, GAS_VOLUME, RESTRICTION, MODAL_BANK, CTRL, LIMITER, LOOKUP, CTRL_SRC,
    ] {
        registry.oracle_table().require_validated(required)?;
    }
    #[cfg(feature = "mbd-slices")]
    for required in [COMPLIANT_GEAR_MESH, TOOTH_GEAR_MESH, BACKLASH_MESH, DRY_CLUTCH] {
        registry.oracle_table().require_validated(required)?;
    }
    registry.check_and_record_components(
        "builtins:kernel".to_owned(),
        &[FORCE, HEATER, FLOW_SRC, CTRL, LIMITER, LOOKUP, CTRL_SRC],
    )?;

    // 1. RigidBody + {Mechanics} + Lumped (translational mass or gear inertia).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::RigidBody,
            [PhysicsDomain::Mechanics],
            FidelityRungKind::Lumped,
        ),
        &[MASS],
        lower_lumped_rigid_body,
    )?;

    // 2. RigidBody + {Mechanics, Thermal} + Lumped (coupled mass + heat capacity).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::RigidBody,
            [PhysicsDomain::Mechanics, PhysicsDomain::Thermal],
            FidelityRungKind::Lumped,
        ),
        &[MASS, HEAT_CAP],
        lower_lumped_rigid_thermal_body,
    )?;

    // 3. Solid + {Thermal} + Lumped (lumped thermal body).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::Solid,
            [PhysicsDomain::Thermal],
            FidelityRungKind::Lumped,
        ),
        &[HEAT_CAP],
        lower_lumped_thermal_solid,
    )?;

    // 3b. Solid + {Thermal} + OneDField (1-cell 1-D steady conductance).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::Solid,
            [PhysicsDomain::Thermal],
            FidelityRungKind::OneDField,
        ),
        &[COND, COND_MAT],
        lower_one_d_thermal_conductance,
    )?;

    // 4. SpringBeam + {Mechanics} + Lumped (axial or spiral torsional spring).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::SpringBeam,
            [PhysicsDomain::Mechanics],
            FidelityRungKind::Lumped,
        ),
        &[SPRING],
        lower_lumped_spring_beam,
    )?;

    // 4b. DrivenBody + {Mechanics} + Lumped (stationary chassis or velocity-driven FlowSource).
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::DrivenBody,
            [PhysicsDomain::Mechanics],
            FidelityRungKind::Lumped,
        ),
        &[FLOW_SRC],
        lower_lumped_driven_frame,
    )?;

    // 5. Joints: Prismatic, Revolute, Fixed.
    registry.register_joint_verified(
        JointKind::Prismatic,
        &[SPRING, DAMPER, FORCE],
        lower_prismatic_joint,
    )?;
    registry.register_joint_verified(
        JointKind::Revolute,
        &[SPRING, DAMPER, FORCE],
        lower_revolute_joint,
    )?;
    registry.register_joint_verified(
        JointKind::Fixed,
        &[SPRING, DAMPER, FORCE],
        lower_fixed_joint,
    )?;

    // 6. Gear mesh: involute-gear-mesh.
    #[cfg(feature = "mbd-slices")]
    let gear_mesh_components: &[&str] =
        &[SPRING, COMPLIANT_GEAR_MESH, TOOTH_GEAR_MESH, BACKLASH_MESH];
    #[cfg(not(feature = "mbd-slices"))]
    let gear_mesh_components: &[&str] = &[SPRING];
    registry.register_gear_mesh_verified(
        "involute-gear-mesh",
        gear_mesh_components,
        lower_involute_gear_mesh,
    )?;

    // 7. Card-bound interfaces.
    let tc = InterfaceKindTag::ThermalContact;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(tc, "thermal-conductance"),
        &[COND, COND_MAT],
        |c, g| lower_thermal_interface(c, g, false),
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(tc, "thermal-contact-resistance"),
        &[COND, COND_MAT],
        |c, g| lower_thermal_interface(c, g, true),
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(tc, THERMAL_RADIATION_FAMILY),
        &[COND_MAT],
        radiation::lower,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, "viscous-damper"),
        &[DAMPER],
        lower_viscous_damper_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, SHEAR_FILM_FAMILY),
        &[DAMPER],
        lower_lumped_shear_film_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, "kelvin-voigt"),
        &[SPRING, DAMPER],
        lower_kelvin_voigt_interface,
    )?;
    #[cfg(feature = "mbd-slices")]
    let dry_clutch_components: &[&str] = &[DRY_CLUTCH];
    #[cfg(not(feature = "mbd-slices"))]
    let dry_clutch_components: &[&str] = &[];
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, "dry-clutch"),
        dry_clutch_components,
        lower_dry_clutch_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, "dry-friction"),
        &[SLIDER],
        lower_dry_friction_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::Glue, "elastic-glue"),
        &[SPRING],
        lower_elastic_glue_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::PowerPort, "power-bond"),
        &[],
        lower_power_bond_interface,
    )?;
    registry.register_part_verified(
        PartLoweringKey::new(
            DraftPartKind::Cavity,
            [PhysicsDomain::Fluid, PhysicsDomain::Chemistry],
            FidelityRungKind::Lumped,
        ),
        &[GAS_VOLUME],
        lower_stream_gas_volume,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::ThermalContact, "stream-restriction"),
        &[RESTRICTION],
        lower_stream_restriction_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::ElectricalContact, "electrical-admittance"),
        &[ADMITTANCE],
        lower_electrical_admittance_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::NormalLoad, NORMAL_LOAD_FAMILY),
        &[],
        lower_normal_load,
    )?;

    // 8. AcousticAssembly family entries (Do 5).
    registry.register_acoustic_family_verified(
        "string",
        &[MASS, SPRING, DAMPER, MODAL_BANK],
        lower_acoustic_string_family,
    )?;
    registry.register_acoustic_family_verified(
        "plate",
        &[MASS, SPRING, DAMPER, MODAL_BANK],
        lower_acoustic_plate_family,
    )?;
    registry.register_acoustic_family_verified(
        "duct",
        &[MASS, DAMPER, MODAL_BANK],
        lower_acoustic_duct_family,
    )?;
    registry.register_acoustic_family_verified(
        "cavity",
        &[STORAGE, MODAL_BANK],
        lower_acoustic_cavity_family,
    )?;
    Ok(())
}

/// Populate `registry` with the composition kernel's default lumped constructors
/// and acoustic family adapters.
///
/// # Panics
/// Panics if `registry.oracle_table()` is missing a validated row for any
/// default kernel Component. Use [`try_register_kernel_defaults`] to handle
/// oracle refusals fallibly.
pub fn register_kernel_defaults(registry: &mut LoweringRegistry) {
    try_register_kernel_defaults(registry)
        .expect("tracked component oracle table must cover all kernel default components");
}

fn lumped_initial_motion(
    part: &DraftPartDecl,
    scope: &str,
    rot: bool,
    rec: &mut ProvenanceRecorder,
) -> Result<Motion, LoweringError> {
    let Some(init) = &part.initial else {
        return Ok(Motion {
            position_m: 0.0,
            velocity_m_s: 0.0,
        });
    };
    let refuse = |field: &str, val: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!("lumped 1-DOF rigid body refuses non-zero {field} = {val}"),
    };
    let q = init.orientation;
    if !q[0].is_finite() || (q[0].abs() - 1.0).abs() > 1.0e-12 || q[1..].iter().any(|c| *c != 0.0) {
        return Err(refuse("initial.orientation", format!("{q:?}")));
    }
    let zero = |name: &str, vals: &[QtyAny], skip: Option<usize>| -> Result<(), LoweringError> {
        for (ax, qty) in vals.iter().enumerate() {
            if skip != Some(ax) && qty.value != 0.0 {
                return Err(refuse(
                    &format!("initial.{name}[{ax}]"),
                    qty.value.to_string(),
                ));
            }
        }
        Ok(())
    };
    if rot {
        zero("position", &init.position, None)?;
        zero("linear_velocity", &init.linear_velocity, None)?;
        zero("angular_velocity", &init.angular_velocity, Some(2))?;
        let wz = init.angular_velocity[2].value;
        rec.record_declared_field(
            "initial_angular_velocity_rad_s",
            wz,
            FREQUENCY_DIMS,
            scope,
            "initial.angular_velocity[2]",
        );
        return Ok(Motion {
            position_m: 0.0,
            velocity_m_s: wz,
        });
    }
    zero("position", &init.position, Some(0))?;
    zero("linear_velocity", &init.linear_velocity, Some(0))?;
    zero("angular_velocity", &init.angular_velocity, None)?;
    let (x, vx) = (init.position[0].value, init.linear_velocity[0].value);
    rec.record_declared_field(
        "initial_position_m",
        x,
        LENGTH_DIMS,
        scope,
        "initial.position[0]",
    );
    rec.record_declared_field(
        "initial_velocity_m_s",
        vx,
        VELOCITY_DIMS,
        scope,
        "initial.linear_velocity[0]",
    );
    Ok(Motion {
        position_m: x,
        velocity_m_s: vx,
    })
}


const EXPANSION_RELATIVE_293K_PROPS: [&str; 2] = [
    "linear-expansion-relative-to-293k",
    "linear_expansion_relative_to_293k",
];
const YOUNG_MODULUS_PROPS: [&str; 2] = ["young-modulus", "young_modulus"];
const EXPANSION_REFERENCE_TEMP_K: f64 = 293.0;

fn resolve_card_property<'a>(card: &MaterialCard, names: &'a [&'a str]) -> Option<&'a str> {
    names
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

fn expansion_temperature_axis(card: &MaterialCard, prop: &str) -> Option<&'static str> {
    let list = card.claims().claims_for(prop);
    if list
        .iter()
        .any(|(_, c)| c.validity.bound("temperature").is_some())
    {
        Some("temperature")
    } else if list.iter().any(|(_, c)| c.validity.bound("T").is_some()) {
        Some("T")
    } else {
        None
    }
}

fn expansion_ref_at_293k(exp_ref: &MaterialRef, temp_axis: &str) -> MaterialRef {
    let mut ref_mat = exp_ref.clone();
    let ref_qty = fs_qty::QtyAny::new(EXPANSION_REFERENCE_TEMP_K, TEMPERATURE_DIMS);
    if let Some((_, q)) = ref_mat
        .query_point
        .iter_mut()
        .find(|(k, _)| k.name == temp_axis)
    {
        *q = ref_qty;
    } else {
        ref_mat.query_point.push((
            fs_scenario::assembly::ParameterKey::new(temp_axis, TEMPERATURE_DIMS),
            ref_qty,
        ));
    }
    ref_mat
}

/// Resolves the isotropic thermal length scale `lambda = (1 + eps(T)) / (1 + eps(293 K))`
/// from an explicit expansion material reference (`materials[1]`, `layer = Some(1)`) or from
/// `materials[0]` when its card carries a `linear-expansion-relative-to-293k` claim.
fn resolve_linear_expansion_scale(
    ctx: &PartLoweringContext<'_>,
    recorder: &mut ProvenanceRecorder,
    scope: &str,
    gen_label: &str,
) -> Result<Option<f64>, LoweringError> {
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail,
    };
    let (exp_ref, explicit) = match ctx.part.materials.as_slice() {
        [] => return Ok(None),
        [primary] => (primary, false),
        [_, exp] if exp.layer == Some(1) => (exp, true),
        [_, exp] => {
            return Err(inv(format!(
                "secondary material reference must declare expansion layer 1, got {:?}",
                exp.layer
            )));
        }
        other => {
            return Err(inv(format!(
                "lumped part accepts at most two material references (primary and expansion), \
                 got {}",
                other.len()
            )));
        }
    };
    let card = ctx
        .cards
        .material(&exp_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: scope.to_owned(),
            card_kind: "material",
            card_hash: exp_ref.card,
        })?;
    let Some(prop) = resolve_card_property(card, &EXPANSION_RELATIVE_293K_PROPS) else {
        if explicit {
            return Err(inv("declared :expansion-material card carries no finite \
                 `linear-expansion-relative-to-293k` claim"
                .to_owned()));
        }
        return Ok(None);
    };
    let temp_axis = expansion_temperature_axis(card, prop).ok_or_else(|| {
        inv(format!(
            "`{prop}` claim must declare a `temperature` or `T` validity axis"
        ))
    })?;
    let (eps_t, _) = recorder.query_material_property(
        scope,
        ctx.cards,
        exp_ref,
        prop,
        "linear_expansion",
        ctx.query_env(),
    )?;
    let ref_mat = expansion_ref_at_293k(exp_ref, temp_axis);
    let mut ref_env = ctx.query_env();
    ref_env.ambient_temp_k = EXPANSION_REFERENCE_TEMP_K;
    let (eps_ref, _) = recorder.query_material_property(
        scope,
        ctx.cards,
        &ref_mat,
        prop,
        "linear_expansion_reference",
        ref_env,
    )?;
    if eps_t.dims != Dims::NONE || eps_ref.dims != Dims::NONE {
        return Err(inv(format!(
            "`{prop}` must be dimensionless, got {:?} and {:?}",
            eps_t.dims.0, eps_ref.dims.0
        )));
    }
    let (num, den) = (1.0 + eps_t.value, 1.0 + eps_ref.value);
    if !num.is_finite() || !den.is_finite() || num <= 0.0 || den <= 0.0 {
        return Err(inv(format!(
            "`{prop}` yields non-positive length ratio (1 + {}) / (1 + {})",
            eps_t.value, eps_ref.value
        )));
    }
    let lambda = num / den;
    recorder.record_geometry_derived(
        "thermal_expansion_scale",
        lambda,
        Dims::NONE,
        ctx.geometry_fingerprint,
        gen_label,
        "lambda = (1 + linear_expansion(T)) / (1 + linear_expansion(293 K))",
    );
    Ok(Some(lambda))
}


pub(crate) fn lumped_initial_temp(
    ctx: &PartLoweringContext<'_>,
    scope: &str,
    rec: &mut ProvenanceRecorder,
) -> f64 {
    let (t, src, field) = match ctx.part.initial.as_ref().and_then(|i| i.temperature) {
        Some(t) => (t.value, scope, "initial.temperature"),
        None => (
            ctx.ambient_temperature_k(),
            "environment",
            "ambient_temperature",
        ),
    };
    rec.record_declared_field("initial_temperature_k", t, TEMPERATURE_DIMS, src, field);
    t
}


fn lower_lumped_rigid_body(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    if ctx.part.gravcomp.is_some() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "part `:gravcomp` requires lowering through `owners.mbd.articulated-tree` (mechanics-only rigid body with closed-form inertia and initial state on a movable joint)"
                .to_owned(),
        });
    }
    let mut recorder = ProvenanceRecorder::default();
    let (rho, _) = ctx.query_material(&mut recorder, 0, "density", "density")?;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    let scale = resolve_linear_expansion_scale(ctx, &mut recorder, &scope, &gen_label)?;

    let mut turn_axis = None;
    let (component, node_name, port_name) = if let DraftGeometrySource::Gear(_) = &ctx.part.geometry
    {
        let comp = gear_mass(ctx, rho.value, scale, &scope, &gen_label, &mut recorder)?;
        (comp, ctx.part.name.clone(), "rotation")
    } else {
        let (vol, vol_formula) =
            geometry_volume_m3(&ctx.part.geometry).ok_or_else(|| LoweringError::Invalid {
                item: scope.clone(),
                detail: "lumped rigid body requires closed-form volume geometry".to_owned(),
            })?;
        let mass_kg = rho.value * vol;
        recorder.record_geometry_derived(
            "volume",
            vol,
            VOLUME_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            vol_formula,
        );
        let revolute = revolute_axis(ctx, &scope)?;
        let mass_formula = if revolute.is_some() {
            "mass = density * volume; it turns only, its parent does not carry it"
        } else {
            "mass = density * volume"
        };
        recorder.record_geometry_derived(
            "mass",
            mass_kg,
            MASS_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            mass_formula,
        );
        if let Some((n, joint)) = revolute {
            let comp = revolute_mass(
                ctx,
                [rho.value, vol],
                n,
                scale,
                &joint,
                &scope,
                &mut recorder,
            )?;
            turn_axis = Some(n);
            (comp, ctx.part.name.clone(), "rotation")
        } else {
            graph.record_mass(ctx, mass_kg);
            let comp = Mass::new(mass_kg).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
            (comp, ctx.part.name.clone(), "mechanics")
        }
    };

    let init = match (turn_axis, &ctx.part.initial) {
        (Some(n), Some(init)) => revolute_initial_motion(init, &scope, n, &mut recorder)?,
        _ => lumped_initial_motion(ctx.part, &scope, port_name == "rotation", &mut recorder)?,
    };
    let component = control::publish_if_sensed(ctx, component);
    let node =
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.part.entity), component, init)?;
    let p = graph.port(node, "p")?;
    graph.expose_port(ctx.part.entity, port_name, p);
    control::expose_signals(graph, ctx.part.entity, node);
    if port_name == "rotation" {
        graph.expose_port(ctx.part.entity, "mechanics", p);
    }

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_lumped_rigid_thermal_body(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    if ctx.part.gravcomp.is_some() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "part `:gravcomp` is unsupported on thermo-mechanical lumped rigid bodies"
                .to_owned(),
        });
    }
    let mut recorder = ProvenanceRecorder::default();
    let (rho, _) = ctx.query_material(&mut recorder, 0, "density", "density")?;
    let heat = SpecificHeat::of(ctx, &mut recorder, "specific_heat_capacity")?;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    let scale = resolve_linear_expansion_scale(ctx, &mut recorder, &scope, &gen_label)?;
    let (vol, vol_formula) =
        geometry_volume_m3(&ctx.part.geometry).ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "lumped thermo-mechanical rigid body requires closed-form volume geometry"
                .to_owned(),
        })?;
    let mass_kg = rho.value * vol;

    recorder.record_geometry_derived(
        "volume",
        vol,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        vol_formula,
    );
    recorder.record_geometry_derived(
        "mass",
        mass_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "mass = density * volume",
    );
    heat.record_capacity(
        ctx,
        &mut recorder,
        mass_kg,
        &gen_label,
        "heat_capacity = mass * specific_heat_capacity",
    );
    let mut turn_axis = None;
    let (mass, port_name) = if let DraftGeometrySource::Gear(_) = &ctx.part.geometry {
        let comp = gear_mass(ctx, rho.value, scale, &scope, &gen_label, &mut recorder)?;
        (comp, "rotation")
    } else if let Some((n, joint)) = revolute_axis(ctx, &scope)? {
        let comp = revolute_mass(
            ctx,
            [rho.value, vol],
            n,
            scale,
            &joint,
            &scope,
            &mut recorder,
        )?;
        turn_axis = Some(n);
        (comp, "rotation")
    } else {
        graph.record_mass(ctx, mass_kg);
        let comp = Mass::new(mass_kg).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        (comp, "mechanics")
    };
    let init = match (turn_axis, &ctx.part.initial) {
        (Some(n), Some(init)) => revolute_initial_motion(init, &scope, n, &mut recorder)?,
        _ => lumped_initial_motion(ctx.part, &scope, port_name == "rotation", &mut recorder)?,
    };
    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);

    let mech_name = format!("{}.mechanics", ctx.part.name);
    let therm_name = format!("{}.thermal", ctx.part.name);
    let mass = control::publish_if_sensed(ctx, mass);
    let cap = control::publish_heat_if_sensed(ctx, heat.store(&scope, mass_kg, t_init)?);

    let mech_node =
        graph.add_with_tangent_and_residual(&mech_name, Some(ctx.part.entity), mass, init)?;
    let therm_node =
        graph.add_with_tangent_and_residual(&therm_name, Some(ctx.part.entity), cap, t_init)?;

    let mech_port = graph.port(mech_node, "p")?;
    let therm_port = graph.port(therm_node, "heat")?;
    graph.expose_port(ctx.part.entity, port_name, mech_port);
    if port_name == "rotation" {
        graph.expose_port(ctx.part.entity, "mechanics", mech_port);
    }
    graph.expose_port(ctx.part.entity, "thermal", therm_port);
    control::expose_signals(graph, ctx.part.entity, mech_node);
    control::expose_signals(graph, ctx.part.entity, therm_node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![mech_name, therm_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_lumped_thermal_solid(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();
    let (rho, _) = ctx.query_material(&mut recorder, 0, "density", "density")?;
    let heat = SpecificHeat::of(ctx, &mut recorder, "specific_heat_capacity")?;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    let (vol, vol_formula) =
        geometry_volume_m3(&ctx.part.geometry).ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "lumped thermal solid requires closed-form volume geometry".to_owned(),
        })?;
    let mass_kg = rho.value * vol;

    recorder.record_geometry_derived(
        "volume",
        vol,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        vol_formula,
    );
    heat.record_capacity(
        ctx,
        &mut recorder,
        mass_kg,
        &gen_label,
        "heat_capacity = density * volume * specific_heat_capacity",
    );
    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);

    let cap = control::publish_heat_if_sensed(ctx, heat.store(&scope, mass_kg, t_init)?);
    let node =
        graph.add_with_tangent_and_residual(&ctx.part.name, Some(ctx.part.entity), cap, t_init)?;
    let port = graph.port(node, "heat")?;
    graph.expose_port(ctx.part.entity, "thermal", port);
    control::expose_signals(graph, ctx.part.entity, node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}

fn lower_one_d_thermal_conductance(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let inv = |detail| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    if *ctx.chosen_rung != (FidelityRung::OneDField { cells: 1 }) {
        return Err(inv(format!(
            "requires (one-d-field 1), got {:?}",
            ctx.chosen_rung
        )));
    }
    let DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) = &ctx.part.geometry
    else {
        let g = geometry_generator_label(&ctx.part.geometry);
        return Err(inv(format!("requires box geometry, got `{g}`")));
    };
    let material = ctx
        .part
        .materials
        .first()
        .ok_or_else(|| inv("material reference index 0 is missing".to_owned()))?;
    let card = ctx.cards.material(&material.card);
    let prop = card
        .filter(|c| !c.claims().claims_for("thermal-conductivity").is_empty())
        .map_or("thermal_conductivity", |_| "thermal-conductivity");
    let mut rec = ProvenanceRecorder::default();
    let (k, follows, claim) = slab::conductivity(ctx, &mut rec, prop)?;
    // This part reads only k. No other law can consume a condition absent
    // from the selected claim. Read the material input to exclude the
    // ambient P added during lookup. The codec supplies a lone T by default.
    let selected = card
        .and_then(|c| c.claims().claim(claim))
        .ok_or_else(|| inv("the selected conductivity claim is missing".to_owned()))?;
    for (key, _) in &material.query_point {
        if key.name == "T" && material.query_point.len() == 1 {
            continue;
        }
        if !selected.declares_axis(&key.name) {
            return Err(inv(format!(
                "the selected {prop} claim does not cover condition `{}`",
                key.name
            )));
        }
    }
    let (aol, gf, gl) = (
        (ly.value * lz.value) / lx.value,
        ctx.geometry_fingerprint,
        "Primitive.Box.draft.v1",
    );
    let g_w_k = k * aol;
    rec.record_geometry_derived("area_over_length", aol, LENGTH_DIMS, gf, gl, "(ly*lz)/lx");
    // Where the conductivity follows the faces, this is only its value at the declared state.
    let (parameter, formula) = if follows.is_some() {
        ("thermal_conductance.reference", "k(query-at)*A/L")
    } else {
        ("thermal_conductance", "k*A/L")
    };
    rec.record_geometry_derived(parameter, g_w_k, CONDUCTANCE_DIMS, gf, gl, formula);
    let element_error = |source| LoweringError::Element {
        item: scope.clone(),
        source,
    };
    let guess = follows.as_ref().map(slab::CardSlab::reference_kelvin);
    let (name, owner) = (&ctx.part.name, Some(ctx.part.entity));
    let node = match follows {
        None => {
            let held = Conductance::new(g_w_k).map_err(element_error)?;
            graph.add_with_tangent_and_residual(name, owner, held, ())?
        }
        Some(law) => {
            let live = law.element(g_w_k).map_err(element_error)?;
            graph.add_with_tangent_and_residual(name, owner, live, ())?
        }
    };
    let (pa, pb) = (graph.port(node, "a")?, graph.port(node, "b")?);
    // The first trial of a face nobody holds is a temperature the card covers.
    if let Some(kelvin) = guess {
        graph.set_initial_guess(pa, vec![kelvin]);
        graph.set_initial_guess(pb, vec![kelvin]);
    }
    graph.expose_port(ctx.part.entity, "a", pa);
    graph.expose_port(ctx.part.entity, "b", pb);
    graph.observers.insert(
        ctx.part.entity,
        Box::new(move |sys| sys.last_output(pa).first().copied().map(Observed::HeatRate)),
    );
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}

fn lower_lumped_spring_beam(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();
    let young_prop = ctx
        .part
        .materials
        .first()
        .and_then(|m| ctx.cards.material(&m.card))
        .and_then(|c| resolve_card_property(c, &YOUNG_MODULUS_PROPS))
        .unwrap_or("young_modulus");
    let (modulus, _) = ctx.query_material(&mut recorder, 0, young_prop, "young_modulus")?;
    if modulus.dims != PRESSURE_DIMS {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "`{young_prop}` requires Pa (kg/(m*s^2)), got {:?}",
                modulus.dims.0
            ),
        });
    }
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    let scale = resolve_linear_expansion_scale(ctx, &mut recorder, &scope, &gen_label)?;

    let spring = if let DraftGeometrySource::SpiralSpring(s) = &ctx.part.geometry {
        let factor = spiral_spring_stiffness_factor_m3(s);
        let (k_theta, formula) = match scale {
            Some(lambda) => (
                modulus.value * factor * lambda.powi(3),
                "k_theta = E * lambda^3 * blade_height * blade_thickness^3 / \
                 (12 * 2 * pi * r_mean * turns)",
            ),
            None => (
                modulus.value * factor,
                "k_theta = E * blade_height * blade_thickness^3 / (12 * 2 * pi * r_mean * turns)",
            ),
        };
        recorder.record_geometry_derived(
            "torsional_stiffness",
            k_theta,
            TORSIONAL_STIFFNESS_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            formula,
        );
        Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, k_theta, 0.0).map_err(
            |source| LoweringError::Element {
                item: scope.clone(),
                source,
            },
        )?
    } else {
        let (area_over_len, formula) = geometry_axial_area_over_length_m(&ctx.part.geometry)
            .ok_or_else(|| LoweringError::Invalid {
                item: scope.clone(),
                detail: "lumped spring_beam requires Box, Cylinder, Tube, or SpiralSpring geometry"
                    .to_owned(),
            })?;
        let (k, k_formula) = match scale {
            Some(lambda) => (
                modulus.value * area_over_len * lambda,
                format!("({formula}) * lambda"),
            ),
            None => (modulus.value * area_over_len, formula.to_owned()),
        };
        recorder.record_geometry_derived(
            "stiffness",
            k,
            STIFFNESS_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            k_formula,
        );
        Spring::new(k, 0.0).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?
    };

    let node =
        graph.add_with_tangent_and_residual(&ctx.part.name, Some(ctx.part.entity), spring, 0.0)?;
    let port_a = graph.port(node, "a")?;
    let port_b = graph.port(node, "b")?;
    graph.expose_port(ctx.part.entity, "a", port_a);
    graph.expose_port(ctx.part.entity, "b", port_b);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}

fn lower_lumped_driven_frame(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let (scope, mut rec) = (
        format!("part:{}", ctx.part.name),
        ProvenanceRecorder::default(),
    );
    let drives: Vec<_> = ctx.draft.input().sources.iter().enumerate().filter(|(_, s)| {
        matches!(&s.target, SourceTarget::Port { entity, port } if *entity == ctx.part.entity && port == "mechanics")
    }).collect();
    if drives.is_empty() {
        rec.record_declared_field(
            "prescribed_velocity_m_s",
            0.0,
            VELOCITY_DIMS,
            &scope,
            "driven_body.stationary_frame",
        );
        graph.mark_ground_entity(ctx.part.entity);
        let (property_receipts, parameter_sources) = rec.finish();
        return Ok(LoweredPartOutput {
            created_nodes: vec![],
            property_receipts,
            parameter_sources,
        });
    }
    if drives.len() > 1 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "driven body accepts at most one mechanics velocity source".into(),
        });
    }
    let (src_idx, src) = drives[0];
    let (src_scope, mut src_rec) = (
        format!("source:{}", src.name),
        ProvenanceRecorder::default(),
    );
    let dims = record_time_history_provenance(&src_scope, &src.history, &mut src_rec);
    if dims != VELOCITY_DIMS {
        return Err(LoweringError::Invalid {
            item: src_scope,
            detail: format!(
                "driven body velocity source needs dims [1,0,-1,0,0,0], got {:?}",
                dims.0
            ),
        });
    }
    let wf = time_history_to_waveform(&src_scope, &src.history)?;
    let v0 = evaluate_time_history(&src.history, 0.0);
    rec.record_declared_field(
        "initial_velocity_m_s",
        v0,
        VELOCITY_DIMS,
        &src_scope,
        "driven_body.velocity_t0",
    );
    let node = graph.add_with_tangent_and_residual(
        &ctx.part.name,
        Some(ctx.part.entity),
        FlowSource::new(wf).publishing(),
        SourceAccount::default(),
    )?;
    graph.expose_port(ctx.part.entity, "mechanics", graph.port(node, "p")?);
    graph.expose_port(ctx.part.entity, "span", graph.port(node, "span")?);
    let (_, src_params) = src_rec.finish();
    graph.consumed_sources.insert(
        src_idx,
        SourceLoweringReceipt {
            source_name: src.name.clone(),
            target_description: format!("{}.mechanics", ctx.part.entity.token()),
            created_nodes: vec![ctx.part.name.clone()],
            parameter_sources: src_params,
        },
    );
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}



/// A `thermal-conductance` card's G [W/K], or `A/R''` of a resistance card at
/// `:area`, recorded in `rec`: the kernel's card-only lumped contact.
pub(crate) fn query_thermal_conductance(
    scope: &str,
    rec: &mut ProvenanceRecorder,
    entry: &InterfaceCardEntry,
    state: &[(fs_scenario::assembly::ParameterKey, fs_qty::QtyAny)],
    resistance_law: bool,
    env: MatDbQueryEnv,
) -> Result<(f64, PropertyUsageReceipt), LoweringError> {
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d.to_owned(),
    };
    let (area, prop) = if resistance_law {
        let a = state
            .iter()
            .find(|(k, _)| k.name == "area")
            .filter(|(_, q)| q.dims == AREA_DIMS && q.value.is_finite() && q.value > 0.0)
            .ok_or_else(|| inv("thermal-contact-resistance requires positive :area [m^2]"))?;
        (Some(a.1.value), "area-specific-thermal-contact-resistance")
    } else {
        (None, "thermal_conductance")
    };
    let mut query_state = state.to_vec();
    let claims = entry.card.claims().claims_for(prop);
    if !query_state
        .iter()
        .any(|(k, _)| k.name == "temperature" || k.name == "T")
        && env.ambient_temp_k.is_finite()
        && claims
            .iter()
            .any(|(_, c)| c.validity.bound("temperature").is_some())
    {
        query_state.push((
            fs_scenario::assembly::ParameterKey::new("temperature", TEMPERATURE_DIMS),
            QtyAny::new(env.ambient_temp_k, TEMPERATURE_DIMS),
        ));
    }
    if !query_state
        .iter()
        .any(|(k, _)| k.name == "pressure" || k.name == "P")
        && env.ambient_pressure_pa.is_finite()
        && claims
            .iter()
            .any(|(_, c)| c.validity.bound("pressure").is_some())
    {
        query_state.push((
            fs_scenario::assembly::ParameterKey::new("pressure", PRESSURE_DIMS),
            QtyAny::new(env.ambient_pressure_pa, PRESSURE_DIMS),
        ));
    }
    let (s, receipt) = rec.query_interface_property(scope, entry, &query_state, prop, prop, env)?;
    let Some(a) = area else {
        if s.dims != CONDUCTANCE_DIMS {
            return Err(inv("thermal_conductance must have dimensions [W/K]"));
        }
        return Ok((s.value, receipt));
    };
    let g = a / s.value;
    if s.dims != CONTACT_RESISTANCE_DIMS || s.value <= 0.0 || !g.is_finite() {
        return Err(inv("contact resistance must be positive [m^2*K/W]"));
    }
    rec.record_declared_field("area", a, AREA_DIMS, scope, "state.area");
    rec.record_declared_field("thermal_conductance", g, CONDUCTANCE_DIMS, scope, "A/R''");
    Ok((g, receipt))
}

pub(super) fn wire_thermal_ends(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
    recorder: &mut ProvenanceRecorder,
    ports: [PortRef; 2],
    scope: &str,
) -> Result<(), LoweringError> {
    let (cat, root, t_amb) = (
        &ctx.draft.input().catalog,
        ctx.draft.input().root,
        ctx.ambient_temperature_k(),
    );
    let resolve = |feat| {
        if let Some(p) = graph.resolve_entity_port(cat, feat, "thermal") {
            Ok(Some((p, false)))
        } else if let Some(p) = graph.resolve_entity_port(cat, feat, "heat") {
            // Owner cells receive summed heat through routes. Keeping this
            // connection a route lets contacts share a cell with dissipation
            // already delivered by a bushing's declared HeatRoute.
            Ok(Some((p, true)))
        } else if graph.is_ground_feature(cat, feat, root) {
            Ok(None)
        } else {
            Err(LoweringError::MissingPort {
                item: scope.to_owned(),
                entity: feat,
                port: "thermal".to_owned(),
            })
        }
    };
    let (pa, pb) = (
        resolve(ctx.interface.feature_a)?,
        resolve(ctx.interface.feature_b)?,
    );
    if pa.is_none() && pb.is_none() {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "thermal interface cannot connect two ground features".to_owned(),
        });
    }
    for (target, port) in [(pa, ports[0]), (pb, ports[1])] {
        if let Some((t, routed)) = target {
            if routed {
                graph.add_heat_route(port, vec![(t, 1.0)], None, RouteTemperature::SinkEquivalent);
            } else {
                graph.attach_common_effort(t, port, 1.0);
            }
        } else {
            recorder.record_declared_field(
                "ambient_bath_temperature_k",
                t_amb,
                TEMPERATURE_DIMS,
                "environment",
                "ambient_temperature",
            );
            graph.add_heat_route(
                port,
                Vec::new(),
                Some(ambient_heat_sink(scope, t_amb)?),
                RouteTemperature::Fixed(t_amb),
            );
        }
    }
    Ok(())
}

fn lower_thermal_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
    resistance_law: bool,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "thermal-conductance requires an InterfaceSystemCard".to_owned(),
        });
    };
    let (state, third_body) = match &ctx.interface.kind {
        DraftInterfaceKind::ThermalContact {
            state, third_body, ..
        } => (state.as_slice(), third_body.as_ref()),
        _ => (&[][..], None),
    };
    let (mut recorder, env) = (ProvenanceRecorder::default(), ctx.query_env());
    let (mut g_eff, reference) =
        query_thermal_conductance(&scope, &mut recorder, entry, state, resistance_law, env)?;
    let live = thermal_contact::bind(ctx, entry, &reference, resistance_law, &mut recorder)?;
    let mut series_conductance = None;
    if let Some(tb) = third_body {
        // Optional third-body TIM contributes series thermal resistance when
        // thermal_conductivity is present on the third-body card.
        let (k_tim, _) = recorder.query_third_body_property(
            &scope,
            ctx.cards,
            tb,
            "thermal_conductivity",
            "third_body_thermal_conductivity",
            ctx.query_env(),
        )?;
        recorder.record_declared_field(
            "third_body_film_thickness",
            tb.film_thickness.value,
            LENGTH_DIMS,
            &scope,
            "third_body.film_thickness",
        );
        // A live film uses the explicitly declared contact_area, or the
        // contact's area when no separate film area is authored. Only the
        // legacy constant path retains its nominal 1 m^2 fallback.
        let area_decl = state
            .iter()
            .find(|(k, _)| k.name == "contact_area")
            .or_else(|| {
                if live.is_some() {
                    state.iter().find(|(k, _)| k.name == "area")
                } else {
                    None
                }
            });
        let invalid_area = || {
            LoweringError::Invalid {
            item: scope.clone(),
            detail: "live thermal contact requires an explicit positive contact_area or area [m^2] for the third-body film".into(),
        }
        };
        let area = if let Some((key, q)) = area_decl {
            if !(key.dims == AREA_DIMS
                && q.dims == AREA_DIMS
                && q.value.is_finite()
                && q.value > 0.0)
            {
                return Err(if live.is_some() {
                    invalid_area()
                } else {
                    LoweringError::Invalid {
                        item: scope.clone(),
                        detail: format!(
                            "third-body contact_area must be positive finite area [m^2]; got {} \
                             with dims {:?}",
                            q.value, q.dims.0
                        ),
                    }
                });
            }
            let field = if key.name == "contact_area" {
                "state.contact_area"
            } else {
                "state.area"
            };
            recorder.record_declared_field("contact_area", q.value, q.dims, &scope, field);
            q.value
        } else if live.is_some() {
            return Err(invalid_area());
        } else {
            1.0
        };
        if k_tim.dims != THERMAL_CONDUCTIVITY_DIMS
            || tb.film_thickness.dims != LENGTH_DIMS
            || !(area.is_finite()
                && area > 0.0
                && k_tim.value.is_finite()
                && k_tim.value > 0.0
                && tb.film_thickness.value.is_finite()
                && tb.film_thickness.value > 0.0)
        {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: if live.is_some() {
                    "live thermal contact requires positive dimensioned third-body conductivity, thickness and contact area".into()
                } else {
                    "thermal contact requires positive finite dimensioned third-body thermal_conductivity [W/(m*K)], film_thickness [m], and contact_area [m^2]".into()
                },
            });
        }
        let raw_g_tim = k_tim.value * area / tb.film_thickness.value;
        let g_tim = if raw_g_tim.is_finite() && raw_g_tim > 0.0 {
            raw_g_tim
        } else {
            (k_tim.value / tb.film_thickness.value) * area
        };
        if !(g_tim.is_finite() && g_tim > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "third-body thermal conductance k_tim * A / t is not positive and finite: {g_tim}"
                ),
            });
        }
        series_conductance = Some(g_tim);
        if live.is_some() {
            let (small, large) = (g_eff.min(g_tim), g_eff.max(g_tim));
            g_eff = small / (1.0 + small / large);
        } else {
            let prod = g_eff * g_tim;
            let sum = g_eff + g_tim;
            g_eff = if prod.is_finite() && sum.is_finite() && prod > 0.0 {
                prod / sum
            } else {
                let (small, large) = (g_eff.min(g_tim), g_eff.max(g_tim));
                small / (1.0 + small / large)
            };
        }
        recorder.record_declared_field(
            "effective_thermal_conductance",
            g_eff,
            CONDUCTANCE_DIMS,
            &scope,
            "series_combination(thermal_conductance, k_tim * A / t)",
        );
    }

    let node_name = format!("interface.{}", ctx.interface.name);
    let element_error = |source| LoweringError::Element {
        item: scope.clone(),
        source,
    };
    let node = if let Some(law) = live {
        let cond = law.element(series_conductance).map_err(element_error)?;
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), cond, ())?
    } else {
        let cond = Conductance::new(g_eff).map_err(element_error)?;
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), cond, ())?
    };
    let ports = [graph.port(node, "a")?, graph.port(node, "b")?];
    wire_thermal_ends(ctx, graph, &mut recorder, ports, &scope)?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_viscous_damper_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "viscous-damper requires an InterfaceSystemCard".to_owned(),
        });
    };
    let DraftInterfaceKind::MechanicalContact {
        third_body, state, ..
    } = &ctx.interface.kind
    else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "viscous-damper requires a mechanical-contact interface".to_owned(),
        });
    };
    if third_body.is_some() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "viscous-damper refuses a third-body lubricant film; declare a shear-film \
                     interface for a third-body fluid"
                .to_owned(),
        });
    }
    let state = state.as_slice();
    let mut recorder = ProvenanceRecorder::default();
    let (c_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "damping_coefficient",
        "damping_coefficient",
        ctx.query_env(),
    )?;
    if c_sample.dims != DAMPING_DIMS {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "damping_coefficient must be translational [N s/m]; the card states dims {:?}",
                c_sample.dims.0
            ),
        });
    }

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let damper = Damper::new(c_sample.value).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let node_name = format!("interface.{}", ctx.interface.name);
    let node =
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), damper, ())?;
    let a = graph.port(node, "a")?;
    let b = graph.port(node, "b")?;
    let heat = graph.port(node, "heat")?;

    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, a, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, b, &scope)?;
    route_dissipated_heat(
        graph,
        catalog,
        root,
        heat,
        ctx.interface.feature_a,
        Some(ctx.interface.feature_b),
        ctx.ambient_temperature_k(),
        &scope,
        &mut recorder,
    )?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

const DYNAMIC_VISCOSITY_PROPS: [&str; 2] = ["dynamic_viscosity", "dynamic-viscosity"];
const KINEMATIC_VISCOSITY_PROPS: [&str; 2] = ["kinematic_viscosity", "kinematic-viscosity"];
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const DYNAMIC_VISCOSITY_DIMS: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const KINEMATIC_VISCOSITY_DIMS: Dims = Dims([2, 0, -1, 0, 0, 0]);
const POLAR_MOMENT_DIMS: Dims = Dims([4, 0, 0, 0, 0, 0]);

fn resolve_fluid_dynamic_viscosity(
    ctx: &InterfaceLoweringContext<'_>,
    third_body: &ThirdBodyDecl,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<f64, LoweringError> {
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail,
    };
    let card = ctx
        .cards
        .material(&third_body.material_card)
        .ok_or(LoweringError::MissingCard {
            item: scope.to_owned(),
            card_kind: "material",
            card_hash: third_body.material_card,
        })?;
    if let Some(prop) = resolve_card_property(card, &DYNAMIC_VISCOSITY_PROPS) {
        let (mu, _) = recorder.query_third_body_property(
            scope,
            ctx.cards,
            third_body,
            prop,
            "dynamic_viscosity",
            ctx.query_env(),
        )?;
        if mu.dims != DYNAMIC_VISCOSITY_DIMS {
            return Err(inv(format!("`{prop}` requires Pa*s, got {:?}", mu.dims.0)));
        }
        if !mu.value.is_finite() || mu.value <= 0.0 {
            return Err(inv(format!("`{prop}` must be positive, got {}", mu.value)));
        }
        return Ok(mu.value);
    }
    let Some(nu_prop) = resolve_card_property(card, &KINEMATIC_VISCOSITY_PROPS) else {
        return Err(inv(
            "shear-film fluid card must declare `dynamic_viscosity` or both \
             `density` and `kinematic_viscosity`"
                .to_owned(),
        ));
    };
    if card.claims().claims_for("density").is_empty() {
        return Err(inv(format!(
            "shear-film fluid card carries `{nu_prop}` without `density` at the same query point"
        )));
    }
    let (rho, _) = recorder.query_third_body_property(
        scope,
        ctx.cards,
        third_body,
        "density",
        "fluid_density",
        ctx.query_env(),
    )?;
    let (nu, _) = recorder.query_third_body_property(
        scope,
        ctx.cards,
        third_body,
        nu_prop,
        "fluid_kinematic_viscosity",
        ctx.query_env(),
    )?;
    if rho.dims != DENSITY_DIMS || nu.dims != KINEMATIC_VISCOSITY_DIMS {
        return Err(inv(format!(
            "`density` and `{nu_prop}` require kg/m^3 and m^2/s, got {:?} and {:?}",
            rho.dims.0, nu.dims.0
        )));
    }
    let mu = rho.value * nu.value;
    if !mu.is_finite() || mu <= 0.0 {
        return Err(inv(format!(
            "derived dynamic viscosity density * {nu_prop} must be positive, got {mu}"
        )));
    }
    recorder.record_declared_field(
        "dynamic_viscosity",
        mu,
        DYNAMIC_VISCOSITY_DIMS,
        scope,
        "mu = density * kinematic_viscosity at the resolved fluid query point",
    );
    Ok(mu)
}

fn shear_film_damping_coeff(
    mu: f64,
    area: f64,
    gap: f64,
    rotational: bool,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> (PortKind, f64) {
    if rotational {
        let j = area * area / (2.0 * std::f64::consts::PI);
        let c_theta = mu * j / gap;
        recorder.record_declared_field(
            "polar_moment",
            j,
            POLAR_MOMENT_DIMS,
            scope,
            "disk: J = A^2 / (2 pi)",
        );
        recorder.record_declared_field(
            "torsional_damping",
            c_theta,
            TORSIONAL_DAMPING_DIMS,
            scope,
            "mu J / h",
        );
        (PortKind::RotationalTorqueAngularVelocity, c_theta)
    } else {
        let c_lin = mu * area / gap;
        recorder.record_declared_field("damping", c_lin, DAMPING_DIMS, scope, "mu A / h");
        (PortKind::MechanicalForceVelocity, c_lin)
    }
}

fn lower_lumped_shear_film_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: &str| LoweringError::Invalid {
        item: scope.clone(),
        detail: detail.to_owned(),
    };
    let DraftInterfaceKind::ShearFilm { third_body, state } = &ctx.interface.kind else {
        return Err(inv("shear-film constructor requires ShearFilm interface"));
    };
    let mut recorder = ProvenanceRecorder::default();
    let mu = resolve_fluid_dynamic_viscosity(ctx, third_body, &scope, &mut recorder)?;
    for (key, q) in &third_body.query_point {
        let held = (q.dims == TEMPERATURE_DIMS)
            .then_some("held: mu does not follow the film's temperature (one-way)");
        let why = held.unwrap_or(&key.name);
        recorder.record_declared_field(&key.name, q.value, q.dims, &scope, why);
    }
    let h = third_body.film_thickness;
    if h.dims != LENGTH_DIMS || !h.value.is_finite() || h.value <= 0.0 {
        return Err(inv("shear-film `film_thickness` must be a positive length"));
    }
    recorder.record_declared_field(
        "film_thickness",
        h.value,
        h.dims,
        &scope,
        "third_body.film_thickness",
    );
    let wetted = fs_scenario::assembly::ParameterKey::new("area", AREA_DIMS);
    let area = state
        .iter()
        .find(|(k, _)| *k == wetted)
        .map(|&(_, q)| q)
        .ok_or_else(|| inv("shear-film requires positive wetted `area`"))?;
    if !area.value.is_finite() || area.value <= 0.0 {
        return Err(inv("shear-film `area` must be positive"));
    }
    recorder.record_declared_field("area", area.value, area.dims, &scope, "state.area");

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let ground_a = graph.is_ground_feature(catalog, ctx.interface.feature_a, root);
    let ground_b = graph.is_ground_feature(catalog, ctx.interface.feature_b, root);
    if ground_a && ground_b {
        return Err(inv("shear-film requires at least one moving part"));
    }
    let rot_a = graph.resolve_entity_port(catalog, ctx.interface.feature_a, "rotation");
    let rot_b = graph.resolve_entity_port(catalog, ctx.interface.feature_b, "rotation");
    let rotational = rot_a.is_some() || rot_b.is_some();
    if rotational && ((!ground_a && rot_a.is_none()) || (!ground_b && rot_b.is_none())) {
        return Err(inv(
            "rotational shear-film cannot mix a turning body with a translating body",
        ));
    }
    let (domain, c) =
        shear_film_damping_coeff(mu, area.value, h.value, rotational, &scope, &mut recorder);
    let damper = Damper::in_domain(domain, c).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let node_name = format!("interface.{}", ctx.interface.name);
    let node =
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), damper, ())?;
    let pa = graph.port(node, "a")?;
    let pb = graph.port(node, "b")?;
    let heat = graph.port(node, "heat")?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, pa, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, pb, &scope)?;
    route_dissipated_heat(
        graph,
        catalog,
        root,
        heat,
        ctx.interface.feature_a,
        Some(ctx.interface.feature_b),
        ctx.ambient_temperature_k(),
        &scope,
        &mut recorder,
    )?;
    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_kelvin_voigt_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "kelvin-voigt requires an InterfaceSystemCard".to_owned(),
        });
    };
    let DraftInterfaceKind::MechanicalContact {
        third_body, state, ..
    } = &ctx.interface.kind
    else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "kelvin-voigt requires a mechanical-contact interface".to_owned(),
        });
    };
    if third_body.is_some() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "kelvin-voigt refuses a third-body lubricant film; declare a shear-film \
                     interface for a third-body fluid"
                .to_owned(),
        });
    }
    let state = state.as_slice();
    let mut recorder = ProvenanceRecorder::default();
    let (k_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "contact_stiffness",
        "contact_stiffness",
        ctx.query_env(),
    )?;
    if k_sample.dims != STIFFNESS_DIMS {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "contact_stiffness must be translational [N/m]; the card states dims {:?}",
                k_sample.dims.0
            ),
        });
    }
    let (c_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "damping_coefficient",
        "damping_coefficient",
        ctx.query_env(),
    )?;
    if c_sample.dims != DAMPING_DIMS {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "damping_coefficient must be translational [N s/m]; the card states dims {:?}",
                c_sample.dims.0
            ),
        });
    }

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let spring = Spring::new(k_sample.value, 0.0).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let damper = Damper::new(c_sample.value).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let s_name = format!("interface.{}.spring", ctx.interface.name);
    let d_name = format!("interface.{}.damper", ctx.interface.name);
    let s_node =
        graph.add_with_tangent_and_residual(&s_name, Some(ctx.interface.entity), spring, 0.0)?;
    let d_node =
        graph.add_with_tangent_and_residual(&d_name, Some(ctx.interface.entity), damper, ())?;

    let (sa, sb) = (graph.port(s_node, "a")?, graph.port(s_node, "b")?);
    let (da, db, d_heat) = (
        graph.port(d_node, "a")?,
        graph.port(d_node, "b")?,
        graph.port(d_node, "heat")?,
    );
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, sa, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, sb, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, da, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, db, &scope)?;
    route_dissipated_heat(
        graph,
        catalog,
        root,
        d_heat,
        ctx.interface.feature_a,
        Some(ctx.interface.feature_b),
        ctx.ambient_temperature_k(),
        &scope,
        &mut recorder,
    )?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![s_name, d_name],
        property_receipts,
        parameter_sources,
    })
}

pub(super) fn owning_part_decl(
    input: &fs_scenario::assembly::draft::DraftAssemblyInput,
    entity: EntityId,
) -> Option<&DraftPartDecl> {
    let mut cur = Some(entity);
    for _ in 0..=input.catalog.entities().len() {
        let id = cur?;
        if let Some(p) = input.parts.iter().find(|p| p.entity == id) {
            return Some(p);
        }
        cur = input.catalog.get(id).and_then(Entity::parent);
    }
    None
}

const EFFUSIVITY_MODEL_SOURCE: &str = "model: effusivity partition beta_a = e_a/(e_a+e_b) (Carslaw & Jaeger 1959 / Blok 1937 stationary semi-infinite contact; valid for t << L^2/alpha and Pe << 1; lumped bodies take as declared split)";

fn dry_friction_heat_mode(
    state: &[(ParameterKey, QtyAny)],
    scope: &str,
) -> Result<(Option<f64>, bool), LoweringError> {
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d.to_owned(),
    };
    let find = |n: &str| state.iter().find(|(k, _)| k.name == n).map(|(_, q)| *q);
    let beta = match find("heat_partition_a") {
        Some(q) if q.dims == Dims::NONE && (0.0..=1.0).contains(&q.value) => Some(q.value),
        Some(_) => return Err(inv("heat_partition_a must be dimensionless in [0, 1]")),
        None => None,
    };
    let use_eff = match find("heat_partition_effusivity") {
        Some(q) if q.dims == Dims::NONE && (q.value - 1.0).abs() == 0.0 => true,
        Some(_) => return Err(inv("heat_partition_effusivity must be dimensionless 1")),
        None => false,
    };
    if beta.is_some() && use_eff {
        return Err(inv(
            "cannot set both heat_partition_a and heat_partition_effusivity",
        ));
    }
    Ok((beta, use_eff))
}

fn route_effusivity_heat(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
    rec: &mut ProvenanceRecorder,
    heat: PortRef,
    (ta, tb): (Option<PortRef>, Option<PortRef>),
    scope: &str,
) -> Result<(), LoweringError> {
    let inv = |d: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d,
    };
    let (Some(pa), Some(pb)) = (ta, tb) else {
        return Err(inv(
            "heat_partition_effusivity requires thermal physics on both sides".into(),
        ));
    };
    let (inp, env) = (ctx.draft.input(), ctx.query_env());
    let mut eff = |feat: EntityId, side: &str| -> Result<f64, LoweringError> {
        let part = owning_part_decl(inp, feat).ok_or_else(|| inv(format!("{side} has no part")))?;
        let mr = part
            .materials
            .first()
            .ok_or_else(|| inv(format!("{side} has no material")))?;
        let kp = ctx
            .cards
            .material(&mr.card)
            .filter(|c| !c.claims().claims_for("thermal-conductivity").is_empty())
            .map_or("thermal_conductivity", |_| "thermal-conductivity");
        let props = [
            ("density", Dims([-3, 1, 0, 0, 0, 0])),
            ("specific_heat_capacity", Dims([2, 0, -2, -1, 0, 0])),
            (kp, THERMAL_CONDUCTIVITY_DIMS),
        ];
        let mut prod = 1.0_f64;
        for (p, dims) in props {
            let lbl = format!("{side}.{p}");
            let (s, _) = rec.query_material_property(scope, ctx.cards, mr, p, &lbl, env)?;
            if s.dims != dims || !(s.value.is_finite() && s.value > 0.0) {
                return Err(inv(format!("{lbl} invalid")));
            }
            prod *= s.value;
        }
        let e = prod.sqrt();
        if !(e.is_finite() && e > 0.0) {
            return Err(inv(format!("{side} effusivity invalid")));
        }
        Ok(e)
    };
    let ea = eff(ctx.interface.feature_a, "side_a")?;
    let eb = eff(ctx.interface.feature_b, "side_b")?;
    let beta = ea / (ea + eb);
    if !(beta.is_finite() && beta > 0.0 && beta < 1.0) {
        return Err(inv("effusivity partition must lie in (0, 1)".into()));
    }
    let m = EFFUSIVITY_MODEL_SOURCE;
    rec.record_declared_field("heat_partition_a", beta, Dims::NONE, scope, m);
    rec.record_declared_field("heat_partition_b", 1.0 - beta, Dims::NONE, scope, m);
    let rt = RouteTemperature::SinkEquivalent;
    graph.add_heat_route(heat, vec![(pa, beta), (pb, 1.0 - beta)], None, rt);
    Ok(())
}

fn route_friction_heat(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
    rec: &mut ProvenanceRecorder,
    heat: PortRef,
    (beta, use_eff): (Option<f64>, bool),
    scope: &str,
) -> Result<(), LoweringError> {
    let (cat, root, t_amb) = (
        &ctx.draft.input().catalog,
        ctx.draft.input().root,
        ctx.ambient_temperature_k(),
    );
    let therm = |e| {
        (!graph.is_ground_feature(cat, e, root))
            .then(|| graph.resolve_entity_port(cat, e, "thermal"))
            .flatten()
    };
    let (ta, tb) = (
        therm(ctx.interface.feature_a),
        therm(ctx.interface.feature_b),
    );
    if use_eff {
        return route_effusivity_heat(ctx, graph, rec, heat, (ta, tb), scope);
    }
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d.to_owned(),
    };
    let prec =
        |r: &mut ProvenanceRecorder, k, v, d| r.record_declared_field(k, v, Dims::NONE, scope, d);
    let mut amb = |r: &mut ProvenanceRecorder, sinks, temp| -> Result<(), LoweringError> {
        let (k, d) = ("ambient_sink_temperature_k", TEMPERATURE_DIMS);
        r.record_declared_field(k, t_amb, d, "environment", "ambient_temperature");
        graph.add_heat_route(heat, sinks, Some(ambient_heat_sink(scope, t_amb)?), temp);
        Ok(())
    };
    match (ta, tb, beta) {
        (Some(_), Some(_), None) => Err(inv(
            "dry-friction between two thermal bodies requires explicit heat_partition_a in [0, 1]",
        )),
        (None, None, Some(_)) => Err(inv(
            "heat_partition_a given, but neither side has thermal physics",
        )),
        (Some(pa), Some(pb), Some(b)) => {
            prec(rec, "heat_partition_a", b, "declared: side_a thermal");
            prec(rec, "heat_partition_b", 1.0 - b, "declared: side_b thermal");
            if b >= 1.0 {
                graph.attach_common_effort(pa, heat, 1.0);
            } else if b <= 0.0 {
                graph.attach_common_effort(pb, heat, 1.0);
            } else {
                graph.add_heat_route(
                    heat,
                    vec![(pa, b), (pb, 1.0 - b)],
                    None,
                    RouteTemperature::SinkEquivalent,
                );
            }
            Ok(())
        }
        (Some(p), None, None) | (None, Some(p), None) => {
            let k = if ta.is_some() {
                "heat_partition_a"
            } else {
                "heat_partition_b"
            };
            prec(
                rec,
                k,
                1.0,
                "default: the only thermal side takes all the heat",
            );
            graph.attach_common_effort(p, heat, 1.0);
            Ok(())
        }
        (Some(p), None, Some(b)) | (None, Some(p), Some(b)) => {
            let (share, k) = if ta.is_some() {
                (b, "heat_partition_a")
            } else {
                (1.0 - b, "heat_partition_b")
            };
            prec(rec, k, share, "declared: thermal side");
            prec(
                rec,
                "heat_partition_ambient",
                1.0 - share,
                "declared: ambient sink",
            );
            if share >= 1.0 {
                graph.attach_common_effort(p, heat, 1.0);
                Ok(())
            } else if share <= 0.0 {
                amb(rec, Vec::new(), RouteTemperature::Fixed(t_amb))
            } else {
                amb(rec, vec![(p, share)], RouteTemperature::SinkEquivalent)
            }
        }
        (None, None, None) => {
            prec(
                rec,
                "heat_partition_ambient",
                1.0,
                "default: no thermal side; all heat to ambient",
            );
            amb(rec, Vec::new(), RouteTemperature::Fixed(t_amb))
        }
    }
}

fn dry_friction_query_mu(
    ctx: &InterfaceLoweringContext<'_>,
    entry: &InterfaceCardEntry,
    state: &[(ParameterKey, QtyAny)],
    (normal_n, v_rel0, t_init, live_normal): (f64, f64, f64, bool),
    (scope, rec): (&str, &mut ProvenanceRecorder),
) -> Result<(f64, f64), LoweringError> {
    let inv = |d: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d,
    };
    let find = |n: &str| state.iter().find(|(k, _)| k.name == n).map(|(_, q)| *q);
    let v_query = match find("sliding_speed") {
        Some(q) if q.dims == VELOCITY_DIMS && q.value.is_finite() && q.value >= 0.0 => q.value,
        Some(_) => {
            return Err(inv(
                "sliding_speed must be a finite non-negative velocity [m/s]".into(),
            ));
        }
        None => v_rel0.abs(),
    };
    let mut q_state: Vec<_> = state
        .iter()
        .filter(|(k, _)| {
            !matches!(
                k.name.as_str(),
                "heat_partition_a"
                    | "heat_partition_effusivity"
                    | "initial_slip"
                    | "reference_normal_force"
            )
        })
        .cloned()
        .collect();
    if live_normal {
        let key = ParameterKey::new("normal_force", FORCE_DIMS);
        q_state.push((key, QtyAny::new(normal_n, FORCE_DIMS)));
    }
    let (s_prop, k_prop) = (
        "static-friction-coefficient",
        "kinetic-friction-coefficient",
    );
    let claims = entry.card.claims();
    let has_ax = |ax: &str| {
        claims
            .claims_for(s_prop)
            .iter()
            .chain(claims.claims_for(k_prop).iter())
            .any(|(_, c)| c.validity.bound(ax).is_some())
    };
    let p_amb = ctx.ambient_pressure_pa();
    for (ax, d, v, always) in [
        ("sliding_speed", VELOCITY_DIMS, v_query, true),
        ("temperature", TEMPERATURE_DIMS, t_init, false),
        ("ambient_pressure", PRESSURE_DIMS, p_amb, false),
    ] {
        if find(ax).is_none() && (always || has_ax(ax)) {
            q_state.push((ParameterKey::new(ax, d), QtyAny::new(v, d)));
        }
    }
    let held = "held: mu does not follow the interface's live state (one-way)";
    let (n_key, n_src) = if live_normal {
        (
            "reference_normal_force",
            "held: mu queried at reference_normal_force; live normal load comes from Hertz contact and can leave card normal_force validity",
        )
    } else {
        ("normal_force", "state.normal_force")
    };
    for (k, v, d, f) in [
        (n_key, normal_n, FORCE_DIMS, n_src),
        (
            "initial_relative_velocity_m_s",
            v_rel0,
            VELOCITY_DIMS,
            "initial_end_velocities",
        ),
        ("query_temperature_k", t_init, TEMPERATURE_DIMS, held),
        ("query_sliding_speed_m_s", v_query, VELOCITY_DIMS, held),
    ] {
        rec.record_declared_field(k, v, d, scope, f);
    }
    let mut env = ctx.query_env();
    env.ambient_temp_k = t_init;
    let qm = |r: &mut ProvenanceRecorder, p, lbl| {
        r.query_interface_property(scope, entry, &q_state, p, lbl, env)
    };
    let (mu_s, _) = qm(rec, s_prop, "static-friction-coefficient.held")?;
    let (mu_k, _) = qm(rec, k_prop, "kinetic-friction-coefficient.held")?;
    if mu_s.dims != Dims::NONE
        || mu_k.dims != Dims::NONE
        || !(mu_k.value > 0.0 && mu_s.value.is_finite() && mu_s.value >= mu_k.value)
    {
        return Err(inv(format!(
            "dry-friction requires 0 < {k_prop} ({}) <= {s_prop} ({})",
            mu_k.value, mu_s.value
        )));
    }
    Ok((mu_s.value, mu_k.value))
}

fn dry_friction_end_state(
    ctx: &InterfaceLoweringContext<'_>,
    state: &[(ParameterKey, QtyAny)],
    scope: &str,
) -> Result<(f64, f64, Slip), LoweringError> {
    let input = ctx.draft.input();
    let (fa, fb) = (ctx.interface.feature_a, ctx.interface.feature_b);
    let part_t = |feat| {
        owning_part_decl(input, feat)
            .filter(|p| p.physics.contains(&PhysicsDomain::Thermal))
            .map(|p| {
                p.initial
                    .as_ref()
                    .and_then(|i| i.temperature)
                    .map_or(ctx.ambient_temperature_k(), |t| t.value)
            })
    };
    let t_init = match (part_t(fa), part_t(fb)) {
        (Some(a), Some(b)) => f64::midpoint(a, b),
        (Some(t), None) | (None, Some(t)) => t,
        (None, None) => ctx.ambient_temperature_k(),
    };
    let part_v0 = |feat| {
        let Some(p) = owning_part_decl(input, feat) else {
            return 0.0;
        };
        if p.kind == DraftPartKind::DrivenBody {
            input.sources.iter()
                .find(|s| matches!(&s.target, SourceTarget::Port { entity, port } if *entity == p.entity && port == "mechanics"))
                .map_or(0.0, |s| evaluate_time_history(&s.history, 0.0))
        } else {
            p.initial
                .as_ref()
                .map_or(0.0, |i| i.linear_velocity[0].value)
        }
    };
    let (va0, vb0) = (part_v0(fa), part_v0(fb));
    let v_rel0 = va0 - vb0;
    if let Some((_, q)) = state.iter().find(|(k, _)| k.name == "initial_slip") {
        let inv = |d: String| LoweringError::Invalid {
            item: scope.to_owned(),
            detail: d,
        };
        if q.dims != VELOCITY_DIMS || !q.value.is_finite() {
            return Err(inv("initial_slip must be a finite velocity [m/s]".into()));
        }
        if (q.value - v_rel0).abs() > 1.0e-12 {
            return Err(inv(format!(
                "initial_slip ({}) contradicts initial end velocities ({va0} - {vb0})",
                q.value
            )));
        }
    }
    let slip = if v_rel0.abs() <= 1.0e-15 {
        Slip::stuck()
    } else {
        Slip::sliding(-v_rel0)
    };
    Ok((t_init, v_rel0, slip))
}

fn iface_for_feature(
    inp: &fs_scenario::assembly::draft::DraftAssemblyInput,
    feat: EntityId,
    pred: impl Fn(&DraftInterfaceDecl) -> bool,
) -> Option<EntityId> {
    let mut d = inp
        .interfaces
        .iter()
        .filter(|i| pred(i) && (i.feature_a == feat || i.feature_b == feat));
    match (d.next(), d.next()) {
        (Some(one), None) => return Some(one.entity),
        (Some(_), Some(_)) => return None,
        _ => {}
    }
    let part = owning_part_decl(inp, feat)?.entity;
    let on = |e| owning_part_decl(inp, e).map(|p| p.entity) == Some(part);
    let mut b = inp
        .interfaces
        .iter()
        .filter(|i| pred(i) && (on(i.feature_a) || on(i.feature_b)));
    match (b.next(), b.next()) {
        (Some(one), None) => Some(one.entity),
        _ => None,
    }
}

fn dry_friction_normal(
    ctx: &InterfaceLoweringContext<'_>,
    state: &[(ParameterKey, QtyAny)],
    scope: &str,
) -> Result<(f64, bool), LoweringError> {
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: d.to_owned(),
    };
    let find = |n: &str| state.iter().find(|(k, _)| k.name == n).map(|(_, q)| *q);
    let inp = ctx.draft.input();
    let is_mc =
        |i: &DraftInterfaceDecl| matches!(i.kind, DraftInterfaceKind::MechanicalContact { .. });
    let nl = inp
        .interfaces
        .iter()
        .filter(|i| {
            i.kind == DraftInterfaceKind::NormalLoad
                && iface_for_feature(inp, i.feature_a, is_mc) == Some(ctx.interface.entity)
        })
        .count();
    if nl > 1 {
        return Err(inv("dry-friction accepts at most one NormalLoad"));
    }
    let live = nl == 1;
    let qn = match (find("normal_force"), find("reference_normal_force"), live) {
        (Some(_), _, true) => return Err(inv("both normal_force and NormalLoad given")),
        (None, _, false) => return Err(inv("requires normal_force [N] or NormalLoad")),
        (Some(_), Some(_), false) => return Err(inv("reference_normal_force needs NormalLoad")),
        (None, None, true) => return Err(inv("NormalLoad requires reference_normal_force [N]")),
        (Some(q), None, false) | (None, Some(q), true) => q,
    };
    if !(qn.dims == FORCE_DIMS && qn.value.is_finite() && qn.value > 0.0) {
        return Err(inv(
            "normal_force / reference_normal_force must be positive [N]",
        ));
    }
    Ok((qn.value, live))
}

/// Finite-capacity smooth dry friction shaft clutch backed by
/// `fs_mbd::component::mechanisms::DryClutch` (under feature `mbd-slices`).
///
/// Queries required `clamp_torque` `[N m]` (`>= 0`) and `slip_scale` `[rad/s]`
/// (`> 0`), plus optional dimensionless nonzero `shaft_ratio` (defaulting to
/// `1.0` for coaxial coupling when absent from the card). Exposes the
/// `clamp_torque` signal input on the interface entity and falls back to the
/// card's queried capacity when no external signal drives it. All slip work is
/// routed via [`route_dissipated_heat`].
#[cfg_attr(not(feature = "mbd-slices"), allow(unused_variables))]
fn lower_dry_clutch_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(inv("dry-clutch requires an InterfaceSystemCard".to_owned()));
    };
    let DraftInterfaceKind::MechanicalContact {
        third_body, state, ..
    } = &ctx.interface.kind
    else {
        return Err(inv(
            "dry-clutch requires a mechanical-contact interface".to_owned(),
        ));
    };
    if third_body.is_some() {
        return Err(inv(
            "dry-clutch refuses a third-body lubricant film".to_owned(),
        ));
    }
    let state = state.as_slice();
    let mut recorder = ProvenanceRecorder::default();
    let (clamp_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "clamp_torque",
        "clamp_torque",
        ctx.query_env(),
    )?;
    if clamp_sample.dims != TORQUE_DIMS {
        return Err(inv(format!(
            "clamp_torque must be torque [N m]; the card states dims {:?}",
            clamp_sample.dims.0
        )));
    }
    if !(clamp_sample.value.is_finite() && clamp_sample.value >= 0.0) {
        return Err(inv(format!(
            "clamp_torque must be finite and non-negative [N m]; got {}",
            clamp_sample.value
        )));
    }
    let (slip_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "slip_scale",
        "slip_scale",
        ctx.query_env(),
    )?;
    if slip_sample.dims != FREQUENCY_DIMS {
        return Err(inv(format!(
            "slip_scale must be angular speed [rad/s]; the card states dims {:?}",
            slip_sample.dims.0
        )));
    }
    if !(slip_sample.value.is_finite() && slip_sample.value > 0.0) {
        return Err(inv(format!(
            "slip_scale must be finite and positive [rad/s]; got {}",
            slip_sample.value
        )));
    }
    let ratio = if entry.card.claims().claims_for("shaft_ratio").is_empty() {
        recorder.record_declared_field(
            "shaft_ratio",
            1.0,
            Dims::NONE,
            &scope,
            "coaxial 1:1 default when shaft_ratio is omitted",
        );
        1.0
    } else {
        let (ratio_sample, _) = recorder.query_interface_property(
            &scope,
            entry,
            state,
            "shaft_ratio",
            "shaft_ratio",
            ctx.query_env(),
        )?;
        if ratio_sample.dims != Dims::NONE {
            return Err(inv(format!(
                "shaft_ratio must be dimensionless; the card states dims {:?}",
                ratio_sample.dims.0
            )));
        }
        if !(ratio_sample.value.is_finite() && ratio_sample.value != 0.0) {
            return Err(inv(format!(
                "shaft_ratio must be finite and nonzero; got {}",
                ratio_sample.value
            )));
        }
        ratio_sample.value
    };

    let input = ctx.draft.input();
    let catalog = &input.catalog;
    let root = input.root;
    let fa = ctx.interface.feature_a;
    let fb = ctx.interface.feature_b;
    let ground_a = graph.is_ground_feature(catalog, fa, root);
    let ground_b = graph.is_ground_feature(catalog, fb, root);
    if ground_a && ground_b {
        return Err(inv("dry-clutch cannot connect ground to ground".to_owned()));
    }
    let resolve_rot = |feat, is_ground| -> Result<Option<PortRef>, LoweringError> {
        if is_ground {
            return Ok(None);
        }
        graph
            .resolve_entity_port(catalog, feat, "rotation")
            .map(Some)
            .ok_or_else(|| {
                inv("dry-clutch requires rotational endpoints (or ground)".to_owned())
            })
    };
    let rot_a = resolve_rot(fa, ground_a)?;
    let rot_b = resolve_rot(fb, ground_b)?;

    #[cfg(feature = "mbd-slices")]
    {
        use fs_mbd::component::mechanisms::DryClutch;

        let clutch = DryClutch::new(ratio, slip_sample.value)
            .map_err(|err| inv(err.to_string()))?;
        let node_name = format!("interface.{}", ctx.interface.name);
        let node = graph.add_with_tangent(&node_name, Some(ctx.interface.entity), clutch, ())?;
        let shaft_a = graph.port(node, "shaft_a")?;
        let shaft_b = graph.port(node, "shaft_b")?;
        let clamp_port = graph.port(node, "clamp_torque")?;
        let heat = graph.port(node, "heat")?;

        match rot_a {
            Some(target) => graph.attach_common_flow(target, shaft_a, 1.0),
            None => graph.bind_zero_boundary(shaft_a),
        }
        match rot_b {
            Some(target) => graph.attach_common_flow(target, shaft_b, 1.0),
            None => graph.bind_zero_boundary(shaft_b),
        }
        graph.expose_port(ctx.interface.entity, "clamp_torque", clamp_port);
        graph.bind_constant_boundary_if_unconnected(clamp_port, clamp_sample.value);

        let ambient = ctx.ambient_temperature_k();
        let part_t = |feat| {
            owning_part_decl(input, feat)
                .filter(|p| p.physics.contains(&PhysicsDomain::Thermal))
                .map(|p| {
                    p.initial
                        .as_ref()
                        .and_then(|i| i.temperature)
                        .map_or(ambient, |t| t.value)
                })
                .filter(|t| t.is_finite() && *t > 0.0)
        };
        let t_guess = match (part_t(fa), part_t(fb)) {
            (Some(ta), Some(tb)) => f64::midpoint(ta, tb),
            (Some(t), None) | (None, Some(t)) => t,
            (None, None) => ambient,
        };
        graph.set_initial_guess(heat, vec![t_guess]);
        route_dissipated_heat(
            graph,
            catalog,
            root,
            heat,
            fa,
            Some(fb),
            ambient,
            &scope,
            &mut recorder,
        )?;

        let (property_receipts, parameter_sources) = recorder.finish();
        Ok(LoweredInterfaceOutput {
            created_nodes: vec![node_name],
            property_receipts,
            parameter_sources,
        })
    }
    #[cfg(not(feature = "mbd-slices"))]
    {
        Err(inv(
            "dry-clutch requires feature `mbd-slices` (`fs_mbd::component::mechanisms::DryClutch`); \
             build with `mbd-slices` or `slices`"
                .to_owned(),
        ))
    }
}

/// Lower `interface:(electrical_contact, family="electrical-admittance")` onto
/// a dissipative scalar `Admittance` in `PortKind::ElectricalVoltageCurrent`.
///
/// Connects two distinct `"electrical"` `FlowIn` terminals (or one terminal and
/// ground held at `0 V`), queries strictly positive `conductance` `[S]`, refuses
/// `third_body` films and ground-to-ground pairs, attaches live endpoints via
/// `attach_common_effort` (overriding unconnected open-circuit fallbacks such as
/// `owners::piezo`), and routes Joule heating via `route_dissipated_heat`.
fn lower_electrical_admittance_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    const ELEC_CONDUCTANCE_DIMS: Dims = Dims([-2, -1, 3, 0, 2, 0]);
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(inv(
            "electrical-admittance requires an InterfaceSystemCard".to_owned(),
        ));
    };
    let DraftInterfaceKind::ElectricalContact {
        third_body, state, ..
    } = &ctx.interface.kind
    else {
        return Err(inv(
            "electrical-admittance requires an electrical-contact interface".to_owned(),
        ));
    };
    if third_body.is_some() {
        return Err(inv(
            "electrical-admittance refuses a third_body film; encode conductance on the interface card"
                .to_owned(),
        ));
    }

    let mut recorder = ProvenanceRecorder::default();
    let (g_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state.as_slice(),
        "conductance",
        "conductance",
        ctx.query_env(),
    )?;
    if g_sample.dims != ELEC_CONDUCTANCE_DIMS {
        return Err(inv(format!(
            "conductance must have electrical conductance [S] dims {:?}; card states {:?}",
            ELEC_CONDUCTANCE_DIMS.0, g_sample.dims.0
        )));
    }
    if !(g_sample.value.is_finite() && g_sample.value > 0.0) {
        return Err(inv(format!(
            "conductance must be finite and positive [S]; got {}",
            g_sample.value
        )));
    }

    let input = ctx.draft.input();
    let catalog = &input.catalog;
    let root = input.root;
    let fa = ctx.interface.feature_a;
    let fb = ctx.interface.feature_b;
    let ground_a = graph.is_ground_feature(catalog, fa, root);
    let ground_b = graph.is_ground_feature(catalog, fb, root);
    if ground_a && ground_b {
        return Err(inv(
            "electrical-admittance cannot connect ground to ground".to_owned(),
        ));
    }
    let resolve_elec = |feat, is_ground, label: &str| -> Result<Option<PortRef>, LoweringError> {
        if is_ground {
            return Ok(None);
        }
        let port = graph
            .resolve_entity_port(catalog, feat, "electrical")
            .ok_or_else(|| {
                inv(format!(
                    "electrical-admittance {label} requires an 'electrical' port (or ground)"
                ))
            })?;
        let expected = (
            Carrier::Power(PortKind::ElectricalVoltageCurrent),
            PortRole::FlowIn,
            1,
        );
        if graph.port_meta.get(&port).copied() != Some(expected) {
            return Err(inv(format!(
                "electrical-admittance {label} requires a scalar ElectricalVoltageCurrent FlowIn port"
            )));
        }
        Ok(Some(port))
    };
    let elec_a = resolve_elec(fa, ground_a, "feature_a")?;
    let elec_b = resolve_elec(fb, ground_b, "feature_b")?;
    if elec_a.is_some() && elec_a == elec_b {
        return Err(inv(
            "electrical-admittance cannot connect an electrical terminal to itself".to_owned(),
        ));
    }

    let adm = crate::elements::Admittance::in_domain(
        PortKind::ElectricalVoltageCurrent,
        g_sample.value,
    )
    .map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let node_name = format!("interface.{}", ctx.interface.name);
    let node = graph.add_with_tangent(&node_name, Some(ctx.interface.entity), adm, ())?;
    let port_a = graph.port(node, "a")?;
    let port_b = graph.port(node, "b")?;
    let heat = graph.port(node, "heat")?;

    match elec_a {
        Some(target) => graph.attach_common_effort(target, port_a, 1.0),
        None => graph.bind_zero_boundary(port_a),
    }
    match elec_b {
        Some(target) => graph.attach_common_effort(target, port_b, 1.0),
        None => graph.bind_zero_boundary(port_b),
    }

    let ambient = ctx.ambient_temperature_k();
    let part_t = |feat| {
        owning_part_decl(input, feat)
            .filter(|p| p.physics.contains(&PhysicsDomain::Thermal))
            .map(|p| {
                p.initial
                    .as_ref()
                    .and_then(|i| i.temperature)
                    .map_or(ambient, |t| t.value)
            })
            .filter(|t| t.is_finite() && *t > 0.0)
    };
    let t_guess = match (part_t(fa), part_t(fb)) {
        (Some(ta), Some(tb)) => f64::midpoint(ta, tb),
        (Some(t), None) | (None, Some(t)) => t,
        (None, None) => ambient,
    };
    graph.set_initial_guess(heat, vec![t_guess]);
    route_dissipated_heat(
        graph,
        catalog,
        root,
        heat,
        fa,
        Some(fb),
        ambient,
        &scope,
        &mut recorder,
    )?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_dry_friction_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |d: &str| LoweringError::Invalid {
        item: scope.clone(),
        detail: d.to_owned(),
    };
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(inv("dry-friction requires an InterfaceSystemCard"));
    };
    let DraftInterfaceKind::MechanicalContact {
        third_body, state, ..
    } = &ctx.interface.kind
    else {
        return Err(inv("dry-friction requires a mechanical-contact interface"));
    };
    if third_body.is_some() {
        return Err(inv("dry-friction refuses a third-body lubricant film"));
    }
    let (normal_n, live_normal) = dry_friction_normal(ctx, state, &scope)?;
    let (beta, use_eff) = dry_friction_heat_mode(state, &scope)?;
    let (t_init, v_rel0, slip) = dry_friction_end_state(ctx, state, &scope)?;
    let mut rec = ProvenanceRecorder::default();
    let (mu_s, mu_k) = dry_friction_query_mu(
        ctx,
        entry,
        state,
        (normal_n, v_rel0, t_init, live_normal),
        (&scope, &mut rec),
    )?;
    let mut slider = if live_normal {
        Slider::loaded_by_signal(mu_s, mu_k)
    } else {
        Slider::new(normal_n, mu_s, mu_k)
    }
    .map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let input = ctx.draft.input();
    let (cat, root, fa, fb) = (
        &input.catalog,
        input.root,
        ctx.interface.feature_a,
        ctx.interface.feature_b,
    );
    let ends = [
        (
            fa,
            "a",
            SliderEnd::A,
            "span_a",
            graph.resolve_entity_port(cat, fa, "span"),
        ),
        (
            fb,
            "b",
            SliderEnd::B,
            "span_b",
            graph.resolve_entity_port(cat, fb, "span"),
        ),
    ];
    for (_, _, end, _, sp) in ends {
        if sp.is_some() {
            slider = slider.told(end);
        }
    }
    let node_name = format!("interface.{}", ctx.interface.name);
    let node = graph.add_on_line(&node_name, Some(ctx.interface.entity), slider, slip)?;
    if live_normal {
        graph.expose_port(
            ctx.interface.entity,
            "normal_n",
            graph.port(node, "normal_n")?,
        );
    }
    for (feat, mport, _, sport, sp) in ends {
        attach_mech_endpoint(graph, cat, feat, root, graph.port(node, mport)?, &scope)?;
        if let Some(src) = sp {
            graph.connect_signal(src, graph.port(node, sport)?)?;
        }
    }
    let heat = graph.port(node, "heat")?;
    route_friction_heat(ctx, graph, &mut rec, heat, (beta, use_eff), &scope)?;
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_normal_load(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inp = ctx.draft.input();
    let dst = iface_for_feature(inp, ctx.interface.feature_a, |i| {
        matches!(i.kind, DraftInterfaceKind::MechanicalContact { .. })
    });
    let src = iface_for_feature(inp, ctx.interface.feature_b, |i| {
        matches!(i.kind, DraftInterfaceKind::HertzContact { .. })
    });
    let (Some(dst), Some(src)) = (dst, src) else {
        let detail = "NormalLoad needs one dry-friction (a) and one HertzContact (b)".into();
        return Err(LoweringError::Invalid {
            item: scope,
            detail,
        });
    };
    graph.connect_entity_signal((src, "reaction_n"), (dst, "normal_n"), &scope);
    let mut rec = ProvenanceRecorder::default();
    let src_tag = "signal: hertz reaction_n -> dry-friction normal_n";
    rec.record_declared_field("normal_load_signal", 1.0, Dims::NONE, &scope, src_tag);
    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: Vec::new(),
        property_receipts,
        parameter_sources,
    })
}

fn lower_elastic_glue_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "elastic-glue requires an InterfaceSystemCard".to_owned(),
        });
    };
    let mut recorder = ProvenanceRecorder::default();
    let (k_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        &[],
        "bond_stiffness",
        "bond_stiffness",
        ctx.query_env(),
    )?;
    if k_sample.dims != STIFFNESS_DIMS {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "bond_stiffness must be translational [N/m]; the card states dims {:?}",
                k_sample.dims.0
            ),
        });
    }

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let spring = Spring::new(k_sample.value, 0.0).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let node_name = format!("interface.{}", ctx.interface.name);
    let node =
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), spring, 0.0)?;
    let a = graph.port(node, "a")?;
    let b = graph.port(node, "b")?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, a, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, b, &scope)?;

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

/// Lower `part:(cavity, {fluid, chemistry}, lumped)` onto the ideal-gas
/// multicomponent stream control volume `fs_system::elements::stream::GasVolume`.
///
/// Requires uniform `Cylinder`, `Box`, or `Sphere` geometry and one material
/// card providing `specific_gas_constant` `[J/(kg·K)]` (`> 0`),
/// `heat_capacity_ratio` (dimensionless, `> 1`), and optional integer
/// `carried_count` (`0..=64`, default `0`). Reads optional `initial_pressure`
/// `[Pa]` (defaulting to ambient) and required `carried_fraction_{k}` in
/// `[0, 1]` (`0 <= k < carried_count`, sum `<= 1`) from the material entry's
/// `query_point`, stripping them before canonical MatDb evaluation. Exposes
/// `"stream"` and `"thermal"` with zero-flux unconnected fallbacks and installs
/// a `temperature_k` observer.
fn lower_stream_gas_volume(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    const SPECIFIC_GAS_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);
    const MAX_CARRIED: usize = 64;
    let scope = format!("part:{}", ctx.part.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };

    let (volume_m3, vol_formula) = match &ctx.part.geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
            let (r, h) = (radius.value, height.value);
            if !(r.is_finite() && r > 0.0 && h.is_finite() && h > 0.0) {
                return Err(inv(
                    "stream gas volume cylinder radius and height must be positive finite"
                        .to_owned(),
                ));
            }
            (core::f64::consts::PI * r * r * h, "pi * radius^2 * height")
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            let (x, y, z) = (lx.value, ly.value, lz.value);
            if !(x.is_finite() && x > 0.0 && y.is_finite() && y > 0.0 && z.is_finite() && z > 0.0)
            {
                return Err(inv(
                    "stream gas volume box dimensions must be positive finite".to_owned(),
                ));
            }
            (x * y * z, "lx * ly * lz")
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius }) => {
            let r = radius.value;
            if !(r.is_finite() && r > 0.0) {
                return Err(inv(
                    "stream gas volume sphere radius must be positive finite".to_owned(),
                ));
            }
            (
                (4.0 / 3.0) * core::f64::consts::PI * r * r * r,
                "4/3 * pi * radius^3",
            )
        }
        _ => {
            return Err(inv(
                "lumped stream gas volume requires Cylinder, Box, or Sphere geometry".to_owned(),
            ));
        }
    };
    if !(volume_m3.is_finite() && volume_m3 > 0.0) {
        return Err(inv(
            "stream gas volume must be positive finite".to_owned(),
        ));
    }

    let [mat_ref] = ctx.part.materials.as_slice() else {
        return Err(inv(
            "lumped stream gas volume requires exactly one material card".to_owned(),
        ));
    };
    let card = ctx
        .cards
        .material(&mat_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: scope.clone(),
            card_kind: "material",
            card_hash: mat_ref.card,
        })?;

    let mut initial_pressure: Option<f64> = None;
    let mut raw_fractions: BTreeMap<usize, f64> = BTreeMap::new();
    let mut filtered_ref = mat_ref.clone();
    filtered_ref.query_point.clear();
    for (key, qty) in &mat_ref.query_point {
        if key.name == "initial_pressure" {
            if initial_pressure.is_some() {
                return Err(inv(
                    "duplicate query_point entry 'initial_pressure'".to_owned(),
                ));
            }
            if qty.dims != PRESSURE_DIMS {
                return Err(inv(format!(
                    "initial_pressure must have pressure dims {:?}, got {:?}",
                    PRESSURE_DIMS.0, qty.dims.0
                )));
            }
            if !(qty.value.is_finite() && qty.value > 0.0) {
                return Err(inv(
                    "initial_pressure must be positive finite [Pa]".to_owned(),
                ));
            }
            initial_pressure = Some(qty.value);
        } else if let Some(suffix) = key.name.strip_prefix("carried_fraction_") {
            let idx = suffix.parse::<usize>().map_err(|_| {
                inv(format!(
                    "invalid carried fraction key '{}': expected integer suffix",
                    key.name
                ))
            })?;
            if qty.dims != Dims::NONE {
                return Err(inv(format!(
                    "{} must be dimensionless, got dims {:?}",
                    key.name, qty.dims.0
                )));
            }
            if !(qty.value.is_finite() && (0.0..=1.0).contains(&qty.value)) {
                return Err(inv(format!(
                    "{} must lie in [0, 1], got {}",
                    key.name, qty.value
                )));
            }
            if raw_fractions.insert(idx, qty.value).is_some() {
                return Err(inv(format!("duplicate query_point entry '{}'", key.name)));
            }
        } else {
            filtered_ref.query_point.push((key.clone(), *qty));
        }
    }

    let mut recorder = ProvenanceRecorder::default();
    let env = ctx.query_env();
    let (r_sample, _) = recorder.query_material_property(
        &scope,
        ctx.cards,
        &filtered_ref,
        "specific_gas_constant",
        "specific_gas_constant",
        env,
    )?;
    if r_sample.dims != SPECIFIC_GAS_DIMS {
        return Err(inv(format!(
            "specific_gas_constant must have dims {:?}, got {:?}",
            SPECIFIC_GAS_DIMS.0, r_sample.dims.0
        )));
    }
    let (gamma_sample, _) = recorder.query_material_property(
        &scope,
        ctx.cards,
        &filtered_ref,
        "heat_capacity_ratio",
        "heat_capacity_ratio",
        env,
    )?;
    if gamma_sample.dims != Dims::NONE {
        return Err(inv(format!(
            "heat_capacity_ratio must be dimensionless, got dims {:?}",
            gamma_sample.dims.0
        )));
    }

    let carried = if card.claims().claims_for("carried_count").is_empty() {
        0usize
    } else {
        let (c_sample, _) = recorder.query_material_property(
            &scope,
            ctx.cards,
            &filtered_ref,
            "carried_count",
            "carried_count",
            env,
        )?;
        if c_sample.dims != Dims::NONE {
            return Err(inv(format!(
                "carried_count must be dimensionless, got dims {:?}",
                c_sample.dims.0
            )));
        }
        let v = c_sample.value;
        if !(v.is_finite() && v.fract() == 0.0 && v >= 0.0 && v <= MAX_CARRIED as f64) {
            return Err(inv(format!(
                "carried_count must be an integer in [0, {MAX_CARRIED}], got {v}"
            )));
        }
        v as usize
    };

    if let Some(&extra) = raw_fractions.keys().find(|&&idx| idx >= carried) {
        return Err(inv(format!(
            "query_point declares 'carried_fraction_{extra}' for index >= carried_count ({carried})"
        )));
    }
    let mut carried_fractions = Vec::with_capacity(carried);
    let mut frac_sum = 0.0_f64;
    for k in 0..carried {
        let f = *raw_fractions.get(&k).ok_or_else(|| {
            inv(format!(
                "missing required query_point entry 'carried_fraction_{k}' for carried_count = {carried}"
            ))
        })?;
        recorder.record_declared_field(
            format!("carried_fraction_{k}"),
            f,
            Dims::NONE,
            &scope,
            "material.query_point.carried_fraction",
        );
        frac_sum += f;
        carried_fractions.push(f);
    }
    if frac_sum > 1.0 {
        return Err(inv(format!(
            "sum of carried_fraction entries ({frac_sum}) exceeds 1.0"
        )));
    }

    let p0 = match initial_pressure {
        Some(p) => {
            recorder.record_declared_field(
                "initial_pressure",
                p,
                PRESSURE_DIMS,
                &scope,
                "material.query_point.initial_pressure",
            );
            p
        }
        None => {
            recorder.record_declared_field(
                "initial_pressure",
                env.ambient_pressure_pa,
                PRESSURE_DIMS,
                &scope,
                "environment.ambient_pressure",
            );
            env.ambient_pressure_pa
        }
    };
    let t0 = lumped_initial_temp(ctx, &scope, &mut recorder);

    let gv = crate::elements::GasVolume::new(r_sample.value, gamma_sample.value, carried)
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
    let contents = gv
        .contents(p0, t0, volume_m3, &carried_fractions)
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
    let mass_kg = contents.mass_kg;

    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "volume",
        volume_m3,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        vol_formula,
    );

    let gv_obs = gv.clone();
    let node = graph.add_with_tangent(&ctx.part.name, Some(ctx.part.entity), gv, contents)?;
    let stream_port = graph.port(node, "stream")?;
    let heat_port = graph.port(node, "heat")?;

    graph.expose_port(ctx.part.entity, "stream", stream_port);
    graph.expose_port(ctx.part.entity, "thermal", heat_port);
    graph.bind_zero_boundary_if_unconnected(stream_port);
    graph.bind_zero_boundary_if_unconnected(heat_port);
    graph.record_mass(ctx, mass_kg);
    graph.observers.insert(
        ctx.part.entity,
        Box::new(move |sys| {
            let st = sys.state::<crate::elements::GasContents>(node)?;
            let t = gv_obs.temperature_k(st);
            t.is_finite().then_some(Observed::Cell(t))
        }),
    );

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}

/// Lower `interface:(thermal_contact, family="stream-restriction")` onto a
/// modulated linear convective stream orifice
/// `fs_system::elements::stream::Restriction`.
///
/// Connects two distinct matching `(Carrier::Stream, PortRole::FlowIn)`
/// `"stream"` ports (`width >= 2`, deriving `carried = width - 2`), queries
/// strictly positive `conductance` `[kg/(s·Pa) = m·s]`, refuses `third_body`
/// films, attaches both ends via `attach_common_effort`, exposes the scalar
/// dimensionless `"opening"` signal port (`[0, 1]`), and defaults an
/// unconnected opening to `1.0` (fully open).
fn lower_stream_restriction_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    const STREAM_CONDUCTANCE_DIMS: Dims = Dims([1, 0, 1, 0, 0, 0]);
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(inv(
            "stream-restriction requires an InterfaceSystemCard".to_owned(),
        ));
    };
    let DraftInterfaceKind::ThermalContact {
        third_body, state, ..
    } = &ctx.interface.kind
    else {
        return Err(inv(
            "stream-restriction requires a thermal-contact interface".to_owned(),
        ));
    };
    if third_body.is_some() {
        return Err(inv(
            "stream-restriction refuses a third_body film; encode conductance on the interface card"
                .to_owned(),
        ));
    }

    let mut recorder = ProvenanceRecorder::default();
    let (g_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state.as_slice(),
        "conductance",
        "conductance",
        ctx.query_env(),
    )?;
    if g_sample.dims != STREAM_CONDUCTANCE_DIMS {
        return Err(inv(format!(
            "conductance must have stream conductance [kg/(s*Pa)] dims {:?}; card states {:?}",
            STREAM_CONDUCTANCE_DIMS.0, g_sample.dims.0
        )));
    }
    if !(g_sample.value.is_finite() && g_sample.value > 0.0) {
        return Err(inv(format!(
            "conductance must be finite and positive [kg/(s*Pa)]; got {}",
            g_sample.value
        )));
    }

    let catalog = &ctx.draft.input().catalog;
    let resolve_stream = |feat, label: &str| -> Result<(PortRef, usize), LoweringError> {
        let port = graph
            .resolve_entity_port(catalog, feat, "stream")
            .ok_or_else(|| inv(format!("stream-restriction {label} lacks a 'stream' port")))?;
        let Some(&(Carrier::Stream, PortRole::FlowIn, width)) = graph.port_meta.get(&port) else {
            return Err(inv(format!(
                "stream-restriction {label} requires a Stream FlowIn port"
            )));
        };
        if width < 2 {
            return Err(inv(format!(
                "stream-restriction {label} stream port width {width} must be at least 2"
            )));
        }
        Ok((port, width))
    };
    let (stream_a, width_a) = resolve_stream(ctx.interface.feature_a, "feature_a")?;
    let (stream_b, width_b) = resolve_stream(ctx.interface.feature_b, "feature_b")?;
    if stream_a == stream_b {
        return Err(inv(
            "stream-restriction cannot connect a stream port to itself".to_owned(),
        ));
    }
    if width_a != width_b {
        return Err(inv(format!(
            "stream-restriction endpoint stream widths disagree ({width_a} vs {width_b})"
        )));
    }
    let carried = width_a - 2;

    let restriction = crate::elements::Restriction::new(g_sample.value, carried)
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?
        .modulated();
    let node_name = format!("interface.{}", ctx.interface.name);
    let node = graph.add_with_tangent(&node_name, Some(ctx.interface.entity), restriction, ())?;
    let port_a = graph.port(node, "a")?;
    let port_b = graph.port(node, "b")?;
    let opening = graph.port(node, "opening")?;

    graph.attach_common_effort(stream_a, port_a, 1.0);
    graph.attach_common_effort(stream_b, port_b, 1.0);
    graph.expose_port(ctx.interface.entity, "opening", opening);
    graph.bind_constant_boundary_if_unconnected(opening, 1.0);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

fn lower_power_bond_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let ResolvedInterfaceCard::PowerPort(schema) = ctx.card else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "power-bond requires a PowerPortSchemaCard".to_owned(),
        });
    };
    let mut recorder = ProvenanceRecorder::default();
    recorder.record_declared_field(
        "bond_ratio",
        1.0,
        Dims::NONE,
        format!("power_port_schema:{}", schema.schema_name),
        "unit_power_bond",
    );

    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let port_a = first_power_port(graph, catalog, ctx.interface.feature_a).ok_or_else(|| {
        LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_a,
            port: "mechanics|a".to_owned(),
        }
    })?;
    if graph.is_ground_feature(catalog, ctx.interface.feature_b, root) {
        graph.bind_zero_boundary(port_a);
    } else {
        let port_b =
            first_power_port(graph, catalog, ctx.interface.feature_b).ok_or_else(|| {
                LoweringError::MissingPort {
                    item: scope.clone(),
                    entity: ctx.interface.feature_b,
                    port: "mechanics|b".to_owned(),
                }
            })?;
        match (graph.port_meta(port_a), graph.port_meta(port_b)) {
            (Some((_, PortRole::EffortIn)), Some((_, PortRole::FlowIn))) => {
                graph.attach_common_flow(port_a, port_b, 1.0);
            }
            (Some((_, PortRole::FlowIn)), Some((_, PortRole::EffortIn))) => {
                graph.attach_common_flow(port_b, port_a, 1.0);
            }
            _ => {
                graph.builder_mut().bond(port_a, port_b)?;
            }
        }
    }

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: Vec::new(),
        property_receipts,
        parameter_sources,
    })
}

fn first_power_port(
    graph: &LoweringGraph,
    catalog: &EntityCatalog,
    entity: EntityId,
) -> Option<PortRef> {
    graph
        .resolve_entity_port(catalog, entity, "mechanics")
        .or_else(|| graph.resolve_entity_port(catalog, entity, "rotation"))
        .or_else(|| graph.resolve_entity_port(catalog, entity, "a"))
        .or_else(|| graph.resolve_entity_port(catalog, entity, "b"))
}

pub(crate) fn attach_mech_endpoint(
    graph: &mut LoweringGraph,
    catalog: &EntityCatalog,
    entity: EntityId,
    root: EntityId,
    member_port: PortRef,
    scope: &str,
) -> Result<(), LoweringError> {
    if graph.is_ground_feature(catalog, entity, root) {
        graph.bind_zero_boundary(member_port);
        return Ok(());
    }
    let target = graph
        .resolve_entity_port(catalog, entity, "mechanics")
        .or_else(|| graph.resolve_entity_port(catalog, entity, "rotation"))
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.to_owned(),
            entity,
            port: "mechanics".to_owned(),
        })?;
    graph.attach_common_flow(target, member_port, 1.0);
    Ok(())
}

pub(super) fn ambient_heat_sink(scope: &str, kelvin: f64) -> Result<HeatSink, LoweringError> {
    heat_sink("ambient", kelvin).map_err(|err| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!("invalid ambient heat sink temperature {kelvin} K: {err:?}"),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn route_dissipated_heat(
    graph: &mut LoweringGraph,
    catalog: &EntityCatalog,
    root: EntityId,
    heat_source: PortRef,
    entity_a: EntityId,
    entity_b: Option<EntityId>,
    ambient_temp_k: f64,
    scope: &str,
    recorder: &mut ProvenanceRecorder,
) -> Result<(), LoweringError> {
    let therm_a = if graph.is_ground_feature(catalog, entity_a, root) {
        None
    } else {
        graph.resolve_entity_port(catalog, entity_a, "thermal")
    };
    let therm_b = entity_b
        .filter(|&e| !graph.is_ground_feature(catalog, e, root))
        .and_then(|e| graph.resolve_entity_port(catalog, e, "thermal"));
    match (therm_a, therm_b) {
        (Some(ta), None) => {
            // Single thermal body: attach via common_effort so it composes
            // cleanly with any Conductances/Heaters on the same body.
            graph.attach_common_effort(ta, heat_source, 1.0);
        }
        (None, Some(tb)) => {
            graph.attach_common_effort(tb, heat_source, 1.0);
        }
        (Some(ta), Some(tb)) => {
            // Two thermal bodies: split 50/50 via explicit heat_route.
            recorder.record_declared_field(
                "heat_partition_a",
                0.5,
                Dims::NONE,
                "lowering.heat_route",
                "symmetric_two_body_split",
            );
            graph.add_heat_route(
                heat_source,
                vec![(ta, 0.5), (tb, 0.5)],
                None,
                RouteTemperature::SinkEquivalent,
            );
        }
        (None, None) => {
            // No thermal body on either side: route explicitly to named ambient
            // HeatSink so entropy and energy close without silent drops.
            recorder.record_declared_field(
                "ambient_sink_temperature_k",
                ambient_temp_k,
                TEMPERATURE_DIMS,
                "environment",
                "ambient_temperature",
            );
            graph.add_heat_route(
                heat_source,
                Vec::new(),
                Some(ambient_heat_sink(scope, ambient_temp_k)?),
                RouteTemperature::Fixed(ambient_temp_k),
            );
        }
    }
    Ok(())
}

