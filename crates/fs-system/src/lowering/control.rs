//! Controllers from the description: PID and lookup laws, lowered onto the
//! kernel's held [`SampledController`]. It reads a signal an owner
//! publishes and commands an ideal effort source, flow source, or heater on the
//! actuator's port.

use fs_ports::PortKind;
use fs_ports::component::{Carrier, PortRole};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{ControllerDecl, ControllerLaw};
use fs_scenario::entity::{Entity, EntityCatalog, EntityId};

use super::{
    FREQUENCY_DIMS, LoweringError, LoweringGraph, POWER_DIMS, PartLoweringContext,
    ProvenanceRecorder, SourceLoweringReceipt, TEMPERATURE_DIMS, TIME_DIMS,
};
use crate::elements::{
    ControlledSource, ControllerState, HeatCapacity, Heater, LookupSignal, Mass, SampledController,
    SignalLimiter, SourceAccount,
};
use crate::{NodeId, PortRef, RouteTemperature};

/// The signals a lumped rigid body publishes when a controller reads it:
/// position and velocity, or angle and angular velocity for a rotation.
const BODY_SIGNALS: [&str; 2] = ["position", "velocity"];

/// The signal a lumped thermal body publishes when a controller reads it.
const THERMAL_SIGNAL: &str = "temperature";

/// Whether a declared controller reads one of `signals` on the part.
pub(super) fn sensed(ctx: &PartLoweringContext<'_>, signals: &[&str]) -> bool {
    let input = ctx.draft.input();
    let mut sensors = input.controllers.iter().flat_map(|c| &c.sensor_ports);
    sensors.any(|(entity, port)| {
        signals.contains(&port.as_str())
            && ancestors(&input.catalog, *entity).any(|id| id == ctx.part.entity)
    })
}

fn ancestors(catalog: &EntityCatalog, entity: EntityId) -> impl Iterator<Item = EntityId> + '_ {
    std::iter::successors(Some(entity), |id| catalog.get(*id).and_then(Entity::parent))
        .take(catalog.entities().len() + 1)
}

/// The part's mass, publishing its signals when a declared controller reads
/// them, and unchanged otherwise.
pub(super) fn publish_if_sensed(ctx: &PartLoweringContext<'_>, mass: Mass) -> Mass {
    if sensed(ctx, &BODY_SIGNALS) {
        mass.publishing()
    } else {
        mass
    }
}

/// The part's heat capacity, publishing its temperature when a declared
/// controller reads it, and unchanged otherwise.
pub(super) fn publish_heat_if_sensed(
    ctx: &PartLoweringContext<'_>,
    cap: HeatCapacity,
) -> HeatCapacity {
    if sensed(ctx, &[THERMAL_SIGNAL]) {
        cap.publishing()
    } else {
        cap
    }
}

/// Expose on `entity` the signals `node` publishes, if it publishes any.
pub(super) fn expose_signals(graph: &mut LoweringGraph, entity: EntityId, node: NodeId) {
    for name in BODY_SIGNALS.into_iter().chain([THERMAL_SIGNAL]) {
        if let Ok(port) = graph.port(node, name) {
            graph.expose_port(entity, name, port);
        }
    }
}

/// `num / den * s^time`, exponent by exponent.
fn ratio(num: Dims, den: Dims, time: i8) -> Dims {
    Dims(core::array::from_fn(|i| {
        num.0[i] - den.0[i] + time * TIME_DIMS.0[i]
    }))
}

fn refuse(scope: &str, detail: String) -> LoweringError {
    LoweringError::Invalid {
        item: scope.to_owned(),
        detail,
    }
}

fn missing(scope: &str, entity: EntityId, port: &str) -> LoweringError {
    LoweringError::MissingPort {
        item: scope.to_owned(),
        entity,
        port: port.to_owned(),
    }
}

/// The PID law's `(kp, ki, kd, setpoint)`; any other law refuses by name.
fn pid(ctrl: &ControllerDecl, scope: &str) -> Result<[QtyAny; 4], LoweringError> {
    let other = match &ctrl.law {
        ControllerLaw::Pid {
            kp,
            ki,
            kd,
            setpoint,
        } => return Ok([*kp, *ki, *kd, *setpoint]),
        ControllerLaw::LookupTable { .. } => "lookup-table",
        ControllerLaw::CardBacked { .. } => "card-backed",
    };
    Err(refuse(
        scope,
        format!("a {other} law does not lower yet; declare a PID law"),
    ))
}

/// The scalar signal a controller reads and its SI dimensions. Owner-declared
/// observations supplement the original lumped-body signals.
fn sensor_signal(
    ctrl: &ControllerDecl,
    scope: &str,
    catalog: &EntityCatalog,
    graph: &LoweringGraph,
) -> Result<(PortRef, Dims), LoweringError> {
    let [(sensed, sensor)] = ctrl.sensor_ports.as_slice() else {
        let n = ctrl.sensor_ports.len();
        return Err(refuse(
            scope,
            format!("a controller reads one sensor, not {n}"),
        ));
    };
    for entity in ancestors(catalog, *sensed) {
        if let Some(observation) = graph.sensors.get(&(entity, sensor.clone())) {
            return Ok(*observation);
        }
    }
    if !BODY_SIGNALS.contains(&sensor.as_str()) && sensor != THERMAL_SIGNAL {
        return Err(refuse(
            scope,
            format!(
                "sensor '{sensor}' has no registered observation on {}",
                sensed.token()
            ),
        ));
    }
    let port = graph
        .resolve_entity_port(catalog, *sensed, sensor)
        .ok_or_else(|| missing(scope, *sensed, sensor))?;
    let body = PortRef {
        node: port.node,
        port: 0,
    };
    let dims = match graph.port_meta.get(&body) {
        Some(&(Carrier::Power(kind), ..)) if sensor == "position" => {
            ratio(kind.canonical_flow_dimensions(), Dims::NONE, 1)
        }
        Some(&(Carrier::Power(kind), ..)) => kind.canonical_flow_dimensions(),
        Some(&(Carrier::Heat, ..)) => TEMPERATURE_DIMS,
        _ => {
            let why = format!("sensor '{sensor}' is not on a lumped body");
            return Err(refuse(scope, why));
        }
    };
    Ok((port, dims))
}

/// What a controller drives: an ideal effort or flow source in a power domain, or a
/// heater on a thermal node.
#[derive(Clone, Copy)]
enum Drive {
    Effort(PortKind),
    Flow(PortKind),
    Heat { routed: bool },
}

impl Drive {
    fn command_dims(self) -> Dims {
        match self {
            Self::Effort(kind) => kind.canonical_effort_dimensions(),
            Self::Flow(kind) => kind.canonical_flow_dimensions(),
            Self::Heat { .. } => POWER_DIMS,
        }
    }
}

/// The actuator's port, one a commanded source can drive, and the drive.
fn actuator(
    ctrl: &ControllerDecl,
    scope: &str,
    catalog: &EntityCatalog,
    graph: &LoweringGraph,
) -> Result<(PortRef, Drive), LoweringError> {
    let (entity, port) = (ctrl.actuator_port.0, ctrl.actuator_port.1.as_str());
    let target = graph
        .resolve_entity_port(catalog, entity, port)
        .ok_or_else(|| missing(scope, entity, port))?;
    match graph.port_meta.get(&target) {
        Some(&(Carrier::Power(kind), PortRole::EffortIn, 1)) => Ok((target, Drive::Effort(kind))),
        Some(&(Carrier::Power(kind), PortRole::FlowIn, 1)) => Ok((target, Drive::Flow(kind))),
        Some(&(Carrier::Heat, PortRole::FlowIn, _)) => Ok((
            target,
            Drive::Heat {
                routed: graph.resolve_entity_port(catalog, entity, "heat") == Some(target),
            },
        )),
        _ => Err(refuse(
            scope,
            format!(
                "actuator '{port}' takes no commanded effort, flow or heat; name a lumped body's \
                 power or thermal port"
            ),
        )),
    }
}

/// Lower one declared controller: a PID or lookup law on one published sensor signal,
/// sampled at its declared rate and held between samples, commanding an
/// ideal effort or flow source on the actuator's power port, or a heater behind a
/// limiter at 0 on its thermal port. Its receipt row joins the sources as
/// `controller:<name>`.
///
/// At sample `k` of period `t`, with `e[-1] = 0` and `S[-1] = 0`:
/// `e[k] = setpoint - y[k]`, `S[k] = S[k-1] + e[k]` and
/// `u[k] = kp e[k] + ki t S[k] + kd (e[k] - e[k-1]) / t`.
pub(super) fn lower_controller(
    ctrl: &ControllerDecl,
    catalog: &EntityCatalog,
    graph: &mut LoweringGraph,
) -> Result<SourceLoweringReceipt, LoweringError> {
    if let ControllerLaw::LookupTable { breakpoints } = &ctrl.law {
        return lower_lookup(ctrl, breakpoints, catalog, graph);
    }
    let scope = format!("controller:{}", ctrl.name);
    let [kp, ki, kd, setpoint] = pid(ctrl, &scope)?;
    let (sensor_port, sensor) = sensor_signal(ctrl, &scope, catalog, graph)?;
    let (target, drive) = actuator(ctrl, &scope, catalog, graph)?;
    let command = drive.command_dims();

    let mut recorder = ProvenanceRecorder::default();
    for (label, q, want) in [
        ("kp", kp, ratio(command, sensor, 0)),
        ("ki", ki, ratio(command, sensor, -1)),
        ("kd", kd, ratio(command, sensor, 1)),
        ("setpoint", setpoint, sensor),
    ] {
        if q.dims != want {
            let (got, need) = (q.dims.0, want.0);
            let why =
                format!("{label} has dimensions {got:?}; this sensor and actuator need {need:?}");
            return Err(refuse(&scope, why));
        }
        recorder.record_declared_field(label, q.value, q.dims, &scope, format!("law.pid.{label}"));
    }
    let rate = ctrl.sample_rate.value;
    recorder.record_declared_field("sample_rate", rate, FREQUENCY_DIMS, &scope, "sample_rate");

    // State x = (b, S[k-1], e[k-1]) with a bias b = 1, so the setpoint enters
    // through A and C: e[k] = er b + eu y[k].
    let (r, t) = (setpoint.value, 1.0 / rate);
    let (er, eu) = (r, -1.0);
    let (gi, gd) = (ki.value * t, kd.value / t);
    let gain = kp.value + gi + gd;
    let element = |source| LoweringError::Element {
        item: scope.clone(),
        source,
    };
    let law = SampledController::new(
        t,
        3,
        1,
        1,
        vec![1.0, 0.0, 0.0, er, 1.0, 0.0, er, 0.0, 0.0],
        vec![0.0, eu, eu],
        vec![gain * er, gi, -gd],
        vec![gain * eu],
    )
    .map_err(element)?;
    let memory = ControllerState::new(&law, vec![1.0, 0.0, 0.0]).map_err(element)?;

    let law_name = format!("controller.{}", ctrl.name);
    let law = graph.add_with_tangent(&law_name, None, law, memory)?;
    let (input, output) = (graph.port(law, "input0")?, graph.port(law, "output")?);
    graph.connect_signal(sensor_port, input)?;
    let created_nodes = wire(graph, &scope, law_name, output, target, drive)?;

    let (_, parameter_sources) = recorder.finish();
    let (sensed, signal) = &ctrl.sensor_ports[0];
    let (entity, port) = &ctrl.actuator_port;
    Ok(SourceLoweringReceipt {
        source_name: scope,
        target_description: format!("{}.{port} from {}.{signal}", entity.token(), sensed.token()),
        created_nodes,
        parameter_sources,
    })
}

/// Sample the sensor before looking up the command: a physical substep must
/// neither update the held command nor check the unsampled sensor's domain.
fn lower_lookup(
    ctrl: &ControllerDecl,
    breakpoints: &[(QtyAny, QtyAny)],
    catalog: &EntityCatalog,
    graph: &mut LoweringGraph,
) -> Result<SourceLoweringReceipt, LoweringError> {
    let scope = format!("controller:{}", ctrl.name);
    let (sensor_port, sensor_dims) = sensor_signal(ctrl, &scope, catalog, graph)?;
    let (target, drive) = actuator(ctrl, &scope, catalog, graph)?;
    let output_dims = drive.command_dims();
    let mut recorder = ProvenanceRecorder::default();
    for (index, &(input, output)) in breakpoints.iter().enumerate() {
        for (side, quantity, wanted) in [
            ("input", input, sensor_dims),
            ("output", output, output_dims),
        ] {
            if quantity.dims != wanted {
                return Err(refuse(
                    &scope,
                    format!(
                        "breakpoint {index} {side} has dimensions {:?}; this sensor and actuator need {:?}",
                        quantity.dims.0, wanted.0,
                    ),
                ));
            }
            recorder.record_declared_field(
                format!("breakpoint_{index}_{side}"),
                quantity.value,
                quantity.dims,
                &scope,
                format!("law.lookup_table.breakpoints[{index}].{side}"),
            );
        }
    }
    let rate = ctrl.sample_rate.value;
    recorder.record_declared_field("sample_rate", rate, FREQUENCY_DIMS, &scope, "sample_rate");
    let element = |source| LoweringError::Element {
        item: scope.clone(),
        source,
    };
    let lookup = LookupSignal::new(
        breakpoints
            .iter()
            .map(|(x, y)| (x.value, y.value))
            .collect(),
    )
    .map_err(element)?;
    let sampler = SampledController::new(1.0 / rate, 0, 1, 1, vec![], vec![], vec![], vec![1.0])
        .map_err(element)?;
    let state = ControllerState::new(&sampler, vec![]).map_err(element)?;
    let law_name = format!("controller.{}", ctrl.name);
    let sampler = graph.add_with_tangent(&law_name, None, sampler, state)?;
    graph.connect_signal(sensor_port, graph.port(sampler, "input0")?)?;
    let lookup_name = format!("{law_name}.lookup");
    let lookup = graph.add_with_tangent(&lookup_name, None, lookup, ())?;
    graph.connect_signal(graph.port(sampler, "output")?, graph.port(lookup, "input")?)?;
    // Signal wires otherwise start at zero, which need not lie in an
    // authored table (a temperature schedule commonly begins above 0 K).
    // This is only the nonlinear solve's first guess, never a sensor value.
    graph.set_initial_guess(graph.port(lookup, "input")?, vec![breakpoints[0].0.value]);
    let output = graph.port(lookup, "output")?;
    let mut created_nodes = wire(graph, &scope, law_name, output, target, drive)?;
    created_nodes.insert(1, lookup_name);
    let (_, parameter_sources) = recorder.finish();
    let (sensed, signal) = &ctrl.sensor_ports[0];
    let (entity, port) = &ctrl.actuator_port;
    Ok(SourceLoweringReceipt {
        source_name: scope,
        target_description: format!("{}.{port} from {}.{signal}", entity.token(), sensed.token()),
        created_nodes,
        parameter_sources,
    })
}

/// Join the law's `output` to its drive on `target`; returns the new nodes'
/// names, the law's first. A heater does not cool, so its command passes a
/// limiter at `[0, f64::MAX]` first.
fn wire(
    graph: &mut LoweringGraph,
    scope: &str,
    law_name: String,
    output: PortRef,
    target: PortRef,
    drive: Drive,
) -> Result<Vec<String>, LoweringError> {
    let drive_name = format!("{law_name}.drive");
    let account = SourceAccount::default();
    let mut created = vec![law_name];
    match drive {
        Drive::Effort(kind) | Drive::Flow(kind) => {
            let flow = matches!(drive, Drive::Flow(_));
            let source = if flow {
                ControlledSource::flow(kind)
            } else {
                ControlledSource::effort(kind)
            };
            let node = graph.add_with_tangent_and_residual(&drive_name, None, source, account)?;
            graph.connect_signal(output, graph.port(node, "command")?)?;
            let port = graph.port(node, "p")?;
            if flow {
                // The authored command is flow INTO the target. The dual junction
                // delivers -ratio * source flow and the source accounts for its work.
                graph.attach_common_effort(target, port, -1.0);
            } else {
                graph.attach_common_flow(target, port, 1.0);
            }
        }
        Drive::Heat { routed } => {
            let limit_name = format!("{}.limit", created[0]);
            let limiter = SignalLimiter::new(vec![0.0], vec![f64::MAX]).map_err(|source| {
                LoweringError::Element {
                    item: scope.to_owned(),
                    source,
                }
            })?;
            let limit = graph.add_with_tangent(&limit_name, None, limiter, ())?;
            graph.connect_signal(output, graph.port(limit, "input")?)?;
            let heater = Heater::commanded();
            let node = graph.add_with_tangent_and_residual(&drive_name, None, heater, account)?;
            graph.connect_signal(graph.port(limit, "output")?, graph.port(node, "command")?)?;
            let heat = graph.port(node, "heat")?;
            if routed {
                // Owner cells sum incoming heat routes from contacts and
                // dissipation. A commanded heater joins that same sum.
                graph.add_heat_route(
                    heat,
                    vec![(target, 1.0)],
                    None,
                    RouteTemperature::SinkEquivalent,
                );
            } else {
                graph.attach_common_effort(target, heat, 1.0);
            }
            created.push(limit_name);
        }
    }
    created.push(drive_name);
    Ok(created)
}
