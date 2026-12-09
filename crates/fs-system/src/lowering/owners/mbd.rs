//! The rigid bodies joined by `viscous-bushing` interfaces or shear films,
//! lowered to one `fs_mbd` `ViscousNetwork`; or joined by `relaxation-bushing`
//! interfaces, lowered to one `RelaxationNetwork`. A network's bushings are all
//! relaxation bushings or none.
//!
//! A body's mass and principal inertia come from its primitive geometry and
//! the density on its card, about its centroid, which is its body origin;
//! its pose and motion are its declared initial state. A bushing's damping
//! is the diagonal SI form on its card (`damping_x`, `damping_y`,
//! `damping_z` in N s/m; `damping_rx`, `damping_ry`, `damping_rz` in
//! N m s/rad), acting at both bodies' origins. A card-less shear film's
//! normal is the bushing's z axis: `mu A / h` on x and y, `mu J / h` on rz
//! with `J = A^2 / (2 pi)` (a full disk), and 0 on z, rx and ry, since
//! squeeze is not linear. `mu` is its third body's at the declared query
//! temperature and stays there (one-way coupling). The network checks impulse,
//! work and speed to the bodies' shared absolute tolerance, relaxes at most
//! their `max_work_units` pairs, and takes one source substep per step. Its
//! body forces are zero unless sources on `force_x`, `force_y`, `force_z`
//! prescribe world-frame forces [N]. Sources on `torque_x`, `torque_y`,
//! `torque_z` prescribe body-frame torques [N m]. Each native step holds
//! the interval mean of the declared histories; step changes and table knots
//! end a step, and sources on the same axis add in declaration order. A
//! bushing's heat goes where its loss routes send it, all of it to
//! `unallocated` when it has none.
//!
//! A relaxation bushing has a viscous bushing's damping and, for each branch
//! `k = 0, 1, ...` while its card has `relaxation_time_<k>` (s), a diagonal
//! stiffness `stiffness_<k>_x` .. `stiffness_<k>_rz` (N/m, N m/rad), whose
//! factor `L` is its square root, and, when the card states one, the
//! equilibrium spring `k = eq`: `stiffness_eq_x` .. `stiffness_eq_rz`, with
//! no time (fs-mbd's lossless `Equilibrium` branch). A branch's memory has
//! no default: the interface's state declares its elastic displacement
//! `displacement_<k>_x` .. `displacement_<k>_rz` (m, rad), held as
//! `a = L x`. An axis states every branch's stiffness or none, and some axis
//! states them; a relaxation card's `damping_<axis>` is stated or not on its
//! own. What the card does not state is 0 for this bushing, receipted so,
//! and an unstated axis declares no displacement. A relaxation network
//! prepares at most `max_work_units` dense multiply-adds per step.
//!
//! A relaxation bushing's card may state fs-material's temperature shift
//! `a_T`: `shift_reference_temperature`, `shift_lowest_temperature`,
//! `shift_highest_temperature` (K) and `activation_energy` (J/mol) or `wlf_c1`
//! and `wlf_c2` (1, K). It scales the Kelvin viscosity and branch times at the
//! start-of-step temperature of the cell its one `TemperatureSource` names. A
//! network's relaxation bushings are all shifted or none.
//!
//! Either bushing's `damping_<axis>` may instead be a `Curve` over `T`,
//! `LinearInside`: at a step, fs-matdb evaluates the claim the lowering
//! selected at that cell's temperature, from the lowering's query point, and
//! a temperature outside its knots refuses the step. A network's bushings
//! all follow temperature or none, one way: a shift or damping curves.
//!
//! A relaxation bushing may hold a force and couple on its second body, in
//! its first body's axes: one source history on each component it holds,
//! through the bushing's ports `drive_x`, `drive_y`, `drive_z` (N) and
//! `couple_x`, `couple_y`, `couple_z` (N m), any other component 0.
//! The first body takes the opposite wrench. The native step holds each
//! history's interval mean, ending at every step change and table knot.

use core::f64::consts::PI;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use fs_blake3::DomainHasher;
use fs_matdb::{
    ClaimId, ClaimSet, InterpolationPolicy, PropertyUsageReceipt, PropertyValue, QueryPoint,
};
use fs_material::visco::temperature::{TemperatureShift, TemperatureShiftModel};
use fs_mbd::articulated::ArticulatedWorkspace;
use fs_mbd::component::articulated::{
    ArticulatedJointSpec, ArticulatedLinkSpec, ArticulatedTreeComponent, ArticulatedTreeState,
    build_tree_from_link_specs, config_from_gravity_xyz, link_world_velocities_into,
};
use fs_mbd::component::network::{DampingLaw, ViscousNetwork};
use fs_mbd::component::relaxation::{DriveFrame, RelaxationNetwork, RelaxationState, ShiftLaw};
use fs_mbd::spatial_loads::internal_impulse::InternalWrenchImpulseControls;
use fs_mbd::spatial_loads::internal_impulse::viscous::network::driven::DrivenViscousNetworkLimits;
use fs_mbd::spatial_loads::internal_impulse::viscous::network::relaxation::{
    RelaxationNetworkLimits, RelaxationNetworkLink, SpatialRelaxationBranch,
};
use fs_mbd::spatial_loads::internal_impulse::viscous::network::{
    ViscousNetworkLimits, ViscousNetworkLink,
};
use fs_mbd::spatial_loads::internal_impulse::viscous::{
    BushingCoordinateScales, PassiveBushingMatrix, ViscousConnectorControls,
};
use fs_mbd::spatial_loads::internal_motion::viscous::network::{
    ViscousNetworkMotionControls, relaxation::RelaxationNetworkMotionControls,
};
use fs_mbd::{Gravity, MassProperties, RigidBodyState, Vec3};
use fs_ports::PortKind;
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::ParameterKey;
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftGeometrySource, DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl,
    DraftPartKind, JointKind, PhysicsDomain, PrimitiveShape, SourceTarget, ThirdBodyDecl,
};
use fs_scenario::entity::EntityId;

use super::{
    RELAXATION_BUSHING_FAMILY, Scoped, State, VISCOUS_BUSHING_FAMILY, family_entry, is_bushing,
    owning_part, route_bushing, route_state, slot, unallocated,
};
use crate::elements::Waveform;
use crate::lowering::{
    AREA_DIMS, CardStore, ConstantSourceBinding, DAMPING_DIMS, FORCE_DIMS, GroupLoweringContext,
    GroupSelection, INERTIA_DIMS, InterfaceCardEntry, LENGTH_DIMS, LoweredGroupOutput,
    LoweredJointOutput, LoweringError, LoweringGraph, MASS_DIMS, Observed, STIFFNESS_DIMS,
    SourceLoweringReceipt, TEMPERATURE_DIMS, TIME_DIMS, TORQUE_DIMS, TORSIONAL_DAMPING_DIMS,
    TORSIONAL_STIFFNESS_DIMS, VOLUME_DIMS, geometry_volume_m3, record_time_history_provenance,
    time_history_to_waveform,
};
use crate::{NodeId, RouteTemperature, System};

/// Group name of the bushing network.
pub const GROUP: &str = "owners.mbd.viscous-network";
/// Group name of the articulated rigid-body tree owner.
pub const ARTICULATED_TREE_GROUP: &str = "owners.mbd.articulated-tree";
const NETWORK: &str = "viscous-network";
const RELAXATION: &str = "relaxation-network";
const ARTICULATED_TREE: &str = "articulated-tree";
/// Default elastic unilateral stop compliance `[rad/(N m)]` or `[m/N]` applied
/// when a joint in an articulated tree declares travel `:limits (lo hi)`.
const DEFAULT_LIMIT_COMPLIANCE: f64 = 1.0e-4;
/// A connector's branches, their memory amplitudes [sqrt(J)] and its card's
/// temperature shift, if it states one.
type Bank = (
    Vec<SpatialRelaxationBranch>,
    Vec<[f64; 6]>,
    Option<TemperatureShift>,
);
/// Each connector's bank.
type Memory = Vec<Bank>;
/// A connector's force and couple programs in its first body's axes, or `None`
/// when it holds nothing. An absent axis receives zero effort.
type Held = Option<[Option<Waveform>; 6]>;
/// Each body's world-frame forces and body-frame torques; sources on one
/// axis add in declaration order. An empty axis has zero effort.
type BodyLoad = [Vec<LoadProgram>; 6];

/// Authored waveform or a value the runtime latches before the whole step.
enum LoadProgram {
    Authored(Waveform),
    Bound(ConstantSourceBinding),
}

impl LoadProgram {
    fn mean(&self, t_s: f64, dt_s: f64) -> f64 {
        match self {
            Self::Authored(wave) => wave.mean(t_s, dt_s),
            Self::Bound(value) => value(),
        }
    }

    fn event_times_s(&self) -> Vec<f64> {
        match self {
            Self::Authored(wave) => wave.event_times_s().collect(),
            Self::Bound(_) => Vec::new(),
        }
    }
}
/// The network's damping law, when its bushings follow temperature.
type Law = Option<Rc<dyn DampingLaw>>;
/// A temperature shift's band: its reference, lowest and highest [K].
const SHIFT_BAND: [&str; 3] = [
    "shift_reference_temperature",
    "shift_lowest_temperature",
    "shift_highest_temperature",
];
/// A shift's model keys: Arrhenius, then WLF.
const SHIFT_MODEL: [&str; 3] = ["activation_energy", "wlf_c1", "wlf_c2"];
const MOLAR_ENERGY: Dims = Dims([2, 1, -2, 0, 0, -1]);
const DENSITY: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const VISCOSITY: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const POLAR_MOMENT: Dims = Dims([4, 0, 0, 0, 0, 0]);
/// A bushing card's diagonal coefficients, in the matrix's order.
const DAMPING: [(&str, Dims); 6] = [
    ("damping_x", DAMPING_DIMS),
    ("damping_y", DAMPING_DIMS),
    ("damping_z", DAMPING_DIMS),
    ("damping_rx", TORSIONAL_DAMPING_DIMS),
    ("damping_ry", TORSIONAL_DAMPING_DIMS),
    ("damping_rz", TORSIONAL_DAMPING_DIMS),
];
/// A branch's coordinates: key suffix, stiffness and displacement dimensions.
const BRANCH: [(&str, Dims, Dims); 6] = [
    ("x", STIFFNESS_DIMS, LENGTH_DIMS),
    ("y", STIFFNESS_DIMS, LENGTH_DIMS),
    ("z", STIFFNESS_DIMS, LENGTH_DIMS),
    ("rx", TORSIONAL_STIFFNESS_DIMS, Dims::NONE),
    ("ry", TORSIONAL_STIFFNESS_DIMS, Dims::NONE),
    ("rz", TORSIONAL_STIFFNESS_DIMS, Dims::NONE),
];
/// A held wrench's source ports, in the actuator's order: the force (N) on
/// x, y and z, then the couple (N m).
const HELD: [&str; 6] = [
    "drive_x", "drive_y", "drive_z", "couple_x", "couple_y", "couple_z",
];
/// External effort ports on a body already owned by this network.
const BODY_LOAD: [&str; 6] = [
    "force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z",
];
/// Working memory one network step may hold: a resource cap, not physics.
const LIVE_BYTES: usize = 64 << 20;

/// The bushings, and every part one joins, as one selection.
pub(crate) fn select(
    draft: &DraftAssembly,
    cards: &CardStore,
) -> Result<Vec<GroupSelection>, LoweringError> {
    let input = draft.input();
    let mut selection = GroupSelection::default();
    let bushings = input.interfaces.iter().enumerate();
    let bushings = bushings.filter(|(_, iface)| is_bushing(input, cards, iface));
    selection.interfaces = bushings.map(|(index, _)| index).collect();
    for &index in &selection.interfaces {
        let iface = &input.interfaces[index];
        let ends = [iface.feature_a, iface.feature_b].map(|end| owning_part(input, end));
        let [Some(a), Some(b)] = ends else {
            let it = Scoped::new("interface", &iface.name);
            return Err(it.invalid("a viscous bushing joins two parts"));
        };
        selection.parts.extend([a, b]);
    }
    let prescribed = |target: &SourceTarget| match target {
        SourceTarget::Port { entity, port } => {
            let bushing = |&index: &usize| input.interfaces[index].entity == *entity;
            (HELD.contains(&port.as_str()) && selection.interfaces.iter().any(bushing))
                || (BODY_LOAD.contains(&port.as_str())
                    && slot(input, &selection.parts, *entity).is_some())
        }
        SourceTarget::Parameter(_) => false,
    };
    let sources = input.sources.iter().enumerate();
    let sources = sources.filter(|(_, source)| prescribed(&source.target));
    selection.sources = sources.map(|(index, _)| index).collect();
    selection.parts.sort_unstable();
    selection.parts.dedup();
    let found = !selection.parts.is_empty();
    Ok(found.then_some(selection).into_iter().collect())
}

/// One network of the selected bodies and bushings: a `RelaxationNetwork` when
/// the bushings have memory, a `ViscousNetwork` otherwise.
pub(crate) fn lower(
    ctx: &GroupLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredGroupOutput, LoweringError> {
    let input = ctx.draft.input();
    let parts = &ctx.selection.parts;
    let first = &input.parts[parts[0]];
    let budget = &first.fidelity.error_budget;
    let tolerance = budget.absolute_tol.value;
    let work = budget
        .max_work_units
        .and_then(|work| usize::try_from(work).ok());
    let Some(work) = work.filter(|_| tolerance > 0.0 && tolerance.is_finite()) else {
        let it = Scoped::new("part", &first.name);
        return Err(it.invalid("a network needs a positive absolute_tol and max_work_units"));
    };
    let memory = with_memory(ctx)?;
    let label = if memory { RELAXATION } else { NETWORK };
    let mut out = LoweredGroupOutput::default();
    let (mut properties, mut states) = (Vec::new(), Vec::new());
    for &index in parts {
        let part = &input.parts[index];
        let mut it = Scoped::new("part", &part.name);
        if part.kind != DraftPartKind::RigidBody || part.fidelity.error_budget != *budget {
            return Err(it.invalid("a network's bodies are rigid bodies with one error budget"));
        }
        it.declare("fidelity.error_budget.absolute_tol", budget.absolute_tol);
        let work_units = QtyAny::dimensionless(work as f64);
        it.declare("fidelity.error_budget.max_work_units", work_units);
        for (axis, g) in input.environment.base.gravity.iter().enumerate() {
            it.declare_on("environment", &format!("base.gravity[{axis}]"), *g);
        }
        let mass = mass_properties(ctx, &mut it, part)?;
        states.push(initial_state(&mut it, part, mass)?);
        properties.push(mass);
        out.parts.push(it.part(label));
    }
    let (mut links, mut bank, mut following) = (Vec::new(), Vec::new(), Vec::new());
    for &index in &ctx.selection.interfaces {
        let iface = &input.interfaces[index];
        let mut it = Scoped::new("interface", &iface.name);
        let (mut coefficients, mut curves) = ([[0.0; 6]; 6], Vec::new());
        if let DraftInterfaceKind::ShearFilm { third_body, state } = &iface.kind {
            film(ctx, &mut it, (third_body, state), &mut coefficients)?;
        } else {
            let family = [VISCOUS_BUSHING_FAMILY, RELAXATION_BUSHING_FAMILY][usize::from(memory)];
            if matches!(
                &iface.kind,
                DraftInterfaceKind::MechanicalContact {
                    third_body: Some(_),
                    ..
                }
            ) {
                return Err(it.invalid(format!(
                    "{family} refuses a third-body lubricant film; declare a shear-film interface for a third-body fluid"
                )));
            }
            let card = family_entry(ctx.cards, iface, family);
            let card = card.ok_or_else(|| it.invalid(format!("not a {family} interface")))?;
            for (axis, (name, dims)) in DAMPING.into_iter().enumerate() {
                // A relaxation card's unstated axis has no dashpot.
                if memory && unstated(&mut it, card.0, name, dims) {
                    continue;
                }
                let (value, receipt) = it.interface_receipt(ctx, card, name, dims)?;
                coefficients[axis][axis] = value;
                curves.extend(curve(&it, card.0, (axis, name), &receipt)?);
            }
            if memory {
                bank.push(branches(ctx, &mut it, card)?);
            }
        }
        following.push(curves);
        // The card's coefficients are SI, so the coordinates are SI units.
        let scales = BushingCoordinateScales {
            translation_m: 1.0,
            rotation_rad: 1.0,
        };
        let damping = PassiveBushingMatrix::try_new(coefficients, scales);
        let damping = damping.map_err(|err| it.invalid(format!("not passive: {err:?}")))?;
        let ends = [iface.feature_a, iface.feature_b].map(|end| slot(input, parts, end));
        let [Some(a), Some(b)] = ends else {
            return Err(it.invalid("a viscous bushing joins two parts"));
        };
        let arms_body_m = [Vec3::ZERO; 2];
        links.push(ViscousNetworkLink {
            bodies: [a, b],
            arms_body_m,
            damping,
        });
        out.interfaces.push(it.interface_output(Some(label)));
    }
    let [x, y, z] = input.environment.base.gravity.map(|g| g.value);
    let gravity = Gravity::new(Vec3::new(x, y, z));
    let gravity =
        gravity.map_err(|err| Scoped::new("environment", "gravity").invalid(format!("{err:?}")))?;
    let controls = controls(tolerance, properties.len(), links.len(), work);
    let entities: Vec<EntityId> = parts.iter().map(|&p| input.parts[p].entity).collect();
    let (held, loads) = sources(ctx, graph, memory, &mut out)?;
    let torqued: Vec<usize> = loads
        .iter()
        .enumerate()
        .filter(|(_, load)| load[3..].iter().any(|axis| !axis.is_empty()))
        .map(|(body, _)| body)
        .collect();
    let (bodies, bank) = (
        (properties, states),
        (links, memory.then_some(bank), held.as_slice()),
    );
    let law = damping(following, label)?;
    let node = add_network(
        graph,
        (&entities, &torqued),
        bodies,
        bank,
        (gravity, controls, law),
    )?;
    for &entity in &entities[1..] {
        graph.entity_nodes.entry(entity).or_default().push(node);
    }
    body_ports(graph, node, loads)?;
    bushing_ports(ctx, graph, (node, &held))?;
    Ok(out)
}

/// The connectors' held wrenches and bodies' external effort programs,
/// with receipts in exactly the selected sources' declaration order.
fn sources(
    ctx: &GroupLoweringContext<'_>,
    graph: &mut LoweringGraph,
    memory: bool,
    out: &mut LoweredGroupOutput,
) -> Result<(Vec<Held>, Vec<BodyLoad>), LoweringError> {
    let input = ctx.draft.input();
    let interfaces = &ctx.selection.interfaces;
    let mut held: Vec<Held> = vec![None; interfaces.len()];
    let mut loads: Vec<BodyLoad> = (0..ctx.selection.parts.len())
        .map(|_| core::array::from_fn(|_| Vec::new()))
        .collect();
    for &index in &ctx.selection.sources {
        let source = &input.sources[index];
        let mut it = Scoped::new("source", &source.name);
        let SourceTarget::Port { entity, port } = &source.target else {
            return Err(it.invalid("a held force targets a bushing's port"));
        };
        let kind = [
            PortKind::MechanicalForceVelocity,
            PortKind::RotationalTorqueAngularVelocity,
        ];
        let dims = record_time_history_provenance(&it.item, &source.history, &mut it.r);
        if let Some(axis) = BODY_LOAD.iter().position(|name| name == port) {
            let body = slot(input, &ctx.selection.parts, *entity);
            let body = body.ok_or_else(|| it.invalid("an external load targets a network body"))?;
            if dims != kind[axis / 3].canonical_effort_dimensions() {
                let frame = ["a world-frame force [N]", "a body-frame torque [N m]"][axis / 3];
                return Err(it.invalid(format!("`{port}` prescribes {frame}")));
            }
            let waveform = time_history_to_waveform(&it.item, &source.history)?;
            let program = graph
                .take_constant_source_binding(&source.name)
                .map_or_else(|| LoadProgram::Authored(waveform), LoadProgram::Bound);
            loads[body][axis].push(program);
        } else {
            let bushing = |&i: &usize| input.interfaces[i].entity == *entity;
            let link = interfaces.iter().position(bushing);
            let (Some(link), Some(axis)) = (link, HELD.iter().position(|name| name == port)) else {
                return Err(it.invalid("a held force targets a bushing's port"));
            };
            if !memory {
                return Err(it.invalid("a held force needs a `relaxation-bushing` card"));
            }
            if dims != kind[axis / 3].canonical_effort_dimensions() {
                let (what, unit) = [("a force", "N"), ("a couple", "N m")][axis / 3];
                return Err(it.invalid(format!("`{port}` holds {what} [{unit}]")));
            }
            let waveform = time_history_to_waveform(&it.item, &source.history)?;
            let wrench = held[link].get_or_insert_with(|| core::array::from_fn(|_| None));
            if wrench[axis].replace(waveform).is_some() {
                return Err(it.invalid(format!("a bushing holds one source on `{port}`")));
            }
        }
        out.sources.push(SourceLoweringReceipt {
            source_name: source.name.clone(),
            target_description: format!("{}.{port}", entity.token()),
            created_nodes: vec![if memory { RELAXATION } else { NETWORK }.to_owned()],
            parameter_sources: it.r.finish().1,
        });
    }
    Ok((held, loads))
}

/// Bind authored scalar effort programs to the owner's vector ports. The
/// owner holds their interval means, so all impulse reaches the body; its
/// native conjugate rate accounts for the work of that held effort.
fn body_ports(
    graph: &mut LoweringGraph,
    node: NodeId,
    loads: Vec<BodyLoad>,
) -> Result<(), LoweringError> {
    for (body, [fx, fy, fz, tx, ty, tz]) in loads.into_iter().enumerate() {
        for (name, axes) in [("force", [fx, fy, fz]), ("torque", [tx, ty, tz])] {
            let driven = axes.iter().any(|programs| !programs.is_empty());
            if name == "torque" && !driven {
                continue;
            }
            let port = graph.port(node, &format!("{name}{body}"))?;
            if !driven {
                graph.bind_zero_boundary(port);
                continue;
            }
            let mut events: Vec<f64> = axes
                .iter()
                .flatten()
                .flat_map(LoadProgram::event_times_s)
                .collect();
            events.sort_by(f64::total_cmp);
            events.dedup();
            let effort = move |t_s: f64, dt_s: f64, out: &mut [f64]| {
                for (value, programs) in out.iter_mut().zip(&axes) {
                    *value = programs.iter().map(|wave| wave.mean(t_s, dt_s)).sum();
                }
            };
            graph
                .builder_mut()
                .scheduled_boundary(port, Box::new(effort), events)?;
        }
    }
    Ok(())
}

/// Each bushing's ports on its entity: `heat`, whose heat goes to
/// `unallocated` when no loss route takes it, and, in a network that follows
/// temperature, `temperature`, which exactly one temperature source drives. A connector
/// that holds a wrench holds it on its `drive<e>` and `couple<e>`.
fn bushing_ports(
    ctx: &GroupLoweringContext<'_>,
    graph: &mut LoweringGraph,
    (node, held): (NodeId, &[Held]),
) -> Result<(), LoweringError> {
    let input = ctx.draft.input();
    let ambient_k = input.environment.base.ambient_temperature.value;
    for (link, &index) in ctx.selection.interfaces.iter().enumerate() {
        let bushing = input.interfaces[index].entity;
        let heat = graph.port(node, &format!("heat{link}"))?;
        graph.expose_port(bushing, "heat", heat);
        if let Some(wrench) = &held[link] {
            for (name, axes) in [("drive", [0, 1, 2]), ("couple", [3, 4, 5])] {
                let port = graph.port(node, &format!("{name}{link}"))?;
                let programs = axes.map(|axis| wrench[axis].clone());
                let mut events: Vec<f64> = programs
                    .iter()
                    .flatten()
                    .flat_map(Waveform::event_times_s)
                    .collect();
                events.sort_by(f64::total_cmp);
                events.dedup();
                let hold = move |t_s: f64, dt_s: f64, out: &mut [f64]| {
                    for (value, program) in out.iter_mut().zip(&programs) {
                        *value = program.as_ref().map_or(0.0, |wave| wave.mean(t_s, dt_s));
                    }
                };
                graph
                    .builder_mut()
                    .scheduled_boundary(port, Box::new(hold), events)?;
            }
        }
        let from = |route: &&DraftInterfaceDecl| {
            route_bushing(input, ctx.cards, route).is_some_and(|b| b.entity == bushing)
        };
        let (sources, routes): (Vec<_>, Vec<_>) = input
            .interfaces
            .iter()
            .filter(from)
            .partition(|iface| iface.kind == DraftInterfaceKind::TemperatureSource);
        if !routes.iter().any(|route| route_state(route).is_some()) {
            let sink = Some(unallocated(ambient_k)?);
            graph.add_heat_route(heat, Vec::new(), sink, RouteTemperature::SinkEquivalent);
        }
        let Ok(signal) = graph.port(node, &format!("temperature{link}")) else {
            continue;
        };
        if sources.len() != 1 {
            let it = Scoped::new("interface", &input.interfaces[index].name);
            let one = "a bushing that follows temperature reads exactly one `TemperatureSource`";
            return Err(it.invalid(one));
        }
        graph.expose_port(bushing, "temperature", signal);
    }
    Ok(())
}

/// The network as one node, named for its first body, with each body's
/// reader: a `RelaxationNetwork` when the links have memory, else a
/// `ViscousNetwork`. A relaxation network's live bytes are the viscous one's,
/// and its preparation terms what the viscous one has as pair relaxations.
/// With `law`, its damping follows temperature.
fn add_network(
    graph: &mut LoweringGraph,
    (entities, torqued): (&[EntityId], &[usize]),
    (properties, states): (Vec<MassProperties>, Vec<RigidBodyState>),
    (links, memory, held): (Vec<ViscousNetworkLink>, Option<Memory>, &[Held]),
    (gravity, controls, law): (Gravity, ViscousNetworkMotionControls, Law),
) -> Result<NodeId, LoweringError> {
    let masses = properties.clone();
    let Some(memory) = memory else {
        let network = match law {
            Some(law) => {
                ViscousNetwork::temperature_dependent(properties, links, gravity, controls, law)
            }
            None => ViscousNetwork::new(properties, links, gravity, controls),
        };
        let mut network =
            network.map_err(|err| Scoped::new("network", NETWORK).invalid(format!("{err:?}")))?;
        for &body in torqued {
            network = network
                .torqued(body)
                .map_err(|err| Scoped::new("network", NETWORK).invalid(format!("{err:?}")))?;
        }
        let node = graph.add(NETWORK, Some(entities[0]), network, states)?;
        observe_bodies(
            graph,
            (node, entities),
            masses,
            Vec::<RigidBodyState>::as_slice,
        );
        return Ok(node);
    };
    let ViscousNetworkLimits {
        maximum_bodies,
        maximum_connectors,
        maximum_pair_relaxations,
        maximum_live_bytes,
    } = controls.limits;
    let source = DrivenViscousNetworkLimits {
        maximum_bodies,
        maximum_connectors,
        maximum_live_bytes,
        maximum_preparation_terms: maximum_pair_relaxations as u64,
    };
    let maximum_branches = memory.iter().map(|(branches, ..)| branches.len()).sum();
    let limits = RelaxationNetworkLimits {
        source,
        maximum_branches,
    };
    let controls = RelaxationNetworkMotionControls {
        source: controls.source,
        limits,
    };
    let mut shifts = Vec::new();
    let links = links.into_iter().zip(memory);
    let (links, memory) = links
        .map(|(viscous, (branches, memory, shift))| {
            shifts.push(shift);
            (RelaxationNetworkLink { viscous, branches }, memory)
        })
        .unzip();
    let fail =
        |err: &dyn core::fmt::Debug| Scoped::new("network", RELAXATION).invalid(format!("{err:?}"));
    let network = RelaxationNetwork::new(properties, links, gravity, controls);
    let mut network = network.map_err(|err| fail(&err))?;
    for connector in (0..held.len()).filter(|&link| held[link].is_some()) {
        let driven = network.driven(connector, DriveFrame::MaterialFirst);
        network = driven.map_err(|err| fail(&err))?;
    }
    if let Some(law) = law {
        if shifts.iter().any(Option::is_some) {
            let one = "a network follows temperature one way: a shift or damping curves";
            return Err(Scoped::new("network", RELAXATION).invalid(one));
        }
        network = network
            .temperature_dependent(law)
            .map_err(|err| fail(&err))?;
    }
    if shifts.iter().any(Option::is_some) {
        let all: Option<Vec<TemperatureShift>> = shifts.into_iter().collect();
        let mixed = "a network's relaxation bushings are all shifted or none";
        let all = all.ok_or_else(|| Scoped::new("network", RELAXATION).invalid(mixed))?;
        let law = Rc::new(CardShift(all));
        network = network.shifted(law).map_err(|err| fail(&err))?;
    }
    for &body in torqued {
        network = network.torqued(body).map_err(|err| fail(&err))?;
    }
    let state = RelaxationState {
        bodies: states,
        memory,
    };
    let node = graph.add(RELAXATION, Some(entities[0]), network, state)?;
    observe_bodies(
        graph,
        (node, entities),
        masses,
        |state: &RelaxationState| &state.bodies,
    );
    Ok(node)
}

/// Whether the bushings have memory: all on `relaxation-bushing` cards, or
/// none. A network that mixes them is refused, naming both sets.
fn with_memory(ctx: &GroupLoweringContext<'_>) -> Result<bool, LoweringError> {
    let input = ctx.draft.input();
    let bushings = ctx.selection.interfaces.iter();
    let bushings = bushings.map(|&index| &input.interfaces[index]);
    let has = |iface: &&DraftInterfaceDecl| {
        family_entry(ctx.cards, iface, RELAXATION_BUSHING_FAMILY).is_some()
    };
    let (memory, none): (Vec<_>, Vec<_>) = bushings.partition(has);
    let shifted = |iface: &&&DraftInterfaceDecl| {
        let card = family_entry(ctx.cards, iface, VISCOUS_BUSHING_FAMILY);
        let keys = SHIFT_BAND.into_iter().chain(SHIFT_MODEL);
        card.is_some_and(|(entry, _)| {
            keys.clone()
                .any(|key| !entry.card.claims_for(key).is_empty())
        })
    };
    if let Some(iface) = none.iter().find(shifted) {
        let it = Scoped::new("interface", &iface.name);
        return Err(it.invalid("a temperature shift needs a `relaxation-bushing` card"));
    }
    if memory.is_empty() || none.is_empty() {
        return Ok(!memory.is_empty());
    }
    let names = |set: Vec<&DraftInterfaceDecl>| {
        set.iter()
            .map(|i| format!("`{}`", i.name))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let (memory, none) = (names(memory), names(none));
    let [with, without] = [RELAXATION_BUSHING_FAMILY, VISCOUS_BUSHING_FAMILY];
    let mixed = format!("{memory} on `{with}`, {none} on `{without}` or a shear film");
    let it = Scoped::new("network", RELAXATION);
    Err(it.invalid(format!(
        "a network's bushings are all on `{with}` or none: {mixed}"
    )))
}

/// A relaxation bushing's branches, their memory and its shift, from its card
/// and its interface's state (see the module's notes): the Maxwell branches
/// `0, 1, ...`, then the equilibrium spring. On an unstated axis a branch's
/// stiffness and displacement are 0, and a declared displacement is refused.
fn branches(
    ctx: &GroupLoweringContext<'_>,
    it: &mut Scoped,
    (card, state): (&InterfaceCardEntry, State<'_>),
) -> Result<Bank, LoweringError> {
    let claims = |name: &str| !card.card.claims_for(name).is_empty();
    if claims("relaxation_time_eq") {
        return Err(it.invalid("`relaxation_time_eq`: the equilibrium spring does not relax"));
    }
    let mut labels = Vec::new();
    while claims(&format!("relaxation_time_{}", labels.len())) {
        labels.push(labels.len().to_string());
    }
    let maxwell = labels.len();
    let eq = BRANCH.map(|(axis, ..)| claims(&format!("stiffness_eq_{axis}")));
    labels.extend(eq.contains(&true).then(|| "eq".to_owned()));
    let stated = stated_axes(it, card, &labels)?;
    let (mut branches, mut memory) = (Vec::new(), Vec::new());
    for (n, k) in labels.iter().enumerate() {
        let (time, mut tau) = (format!("relaxation_time_{k}"), None);
        if n < maxwell {
            fixed(it, card, &time)?;
            tau = Some(it.interface(ctx, (card, state), &time, TIME_DIMS)?);
        }
        let (mut rows, mut x) = ([[0.0; 6]; 6], [0.0; 6]);
        for (axis, (suffix, stiffness, length)) in BRANCH.into_iter().enumerate() {
            let name = format!("stiffness_{k}_{suffix}");
            let key = format!("displacement_{k}_{suffix}");
            let declared = state.iter().find(|(p, _)| p.name == key);
            if !stated[axis] {
                unstated(it, card, &name, stiffness);
                let why = format!("`{key}` is on an axis the card does not state");
                if declared.is_some() {
                    return Err(it.invalid(why));
                }
                continue;
            }
            fixed(it, card, &name)?;
            rows[axis][axis] = it.interface(ctx, (card, state), &name, stiffness)?.sqrt();
            let declared = declared.filter(|(_, q)| q.dims == length);
            let no_default =
                || it.invalid(format!("a branch's memory has no default: declare `{key}`"));
            let &(_, q) = declared.ok_or_else(no_default)?;
            it.declare(&format!("state.{key}"), q);
            x[axis] = q.value;
        }
        let branch = match tau {
            Some(tau) => SpatialRelaxationBranch::from_gram_rows(rows, tau),
            None => SpatialRelaxationBranch::from_equilibrium_gram_rows(rows),
        };
        let branch = branch.map_err(|err| it.invalid(format!("branch {k}: {err:?}")))?;
        let a = branch.elastic_memory(x);
        memory.push(a.map_err(|err| it.invalid(format!("branch {k} memory: {err:?}")))?);
        branches.push(branch);
    }
    Ok((branches, memory, shift(ctx, it, (card, state))?))
}

/// The axes a relaxation card states: each states the stiffness of every
/// branch in `labels` or of none (refused naming the first missing), and some
/// axis states them.
fn stated_axes(
    it: &Scoped,
    card: &InterfaceCardEntry,
    labels: &[String],
) -> Result<[bool; 6], LoweringError> {
    let mut stated = [false; 6];
    for (axis, (suffix, ..)) in BRANCH.into_iter().enumerate() {
        let keys = labels.iter().map(|k| format!("stiffness_{k}_{suffix}"));
        let (with, without): (Vec<_>, Vec<_>) =
            keys.partition(|key| !card.card.claims_for(key).is_empty());
        if let (false, Some(key)) = (with.is_empty(), without.first()) {
            let why = format!("an axis states every branch's stiffness or none: declare `{key}`");
            return Err(it.invalid(why));
        }
        stated[axis] = !with.is_empty();
    }
    if !stated.contains(&true) {
        return Err(it.invalid("a relaxation bushing states a branch's stiffness on some axis"));
    }
    Ok(stated)
}

/// Whether a relaxation card leaves `name` unstated, 0 for this bushing,
/// receipted so.
fn unstated(it: &mut Scoped, card: &InterfaceCardEntry, name: &str, dims: Dims) -> bool {
    let none = card.card.claims_for(name).is_empty();
    if none {
        let why = "not stated by the card: 0 for this bushing";
        it.r.record_declared_field(name, 0.0, dims, &it.item, why);
    }
    none
}

/// Refuses branch key `name` as a curve: a branch follows temperature by a
/// shift, not by its own curve.
fn fixed(it: &Scoped, card: &InterfaceCardEntry, name: &str) -> Result<(), LoweringError> {
    let curve = |(_, claim): &(ClaimId, &fs_matdb::PropertyClaim)| {
        matches!(claim.value, PropertyValue::Curve { .. })
    };
    if card.card.claims_for(name).iter().any(curve) {
        let why = format!("`{name}` is a curve: a branch follows temperature by a shift");
        return Err(it.invalid(why));
    }
    Ok(())
}

/// A card's temperature shift (see the module's notes): none without its
/// keys; some of them without the rest, or both models, are refused.
fn shift(
    ctx: &GroupLoweringContext<'_>,
    it: &mut Scoped,
    card: (&InterfaceCardEntry, State<'_>),
) -> Result<Option<TemperatureShift>, LoweringError> {
    let has = |key: &str| !card.0.card.claims_for(key).is_empty();
    let [arrhenius, c1, c2] = SHIFT_MODEL.map(has);
    if !arrhenius && !c1 && !c2 && !SHIFT_BAND.into_iter().any(has) {
        return Ok(None);
    }
    if arrhenius == (c1 || c2) {
        let models = "`activation_energy`, or `wlf_c1` and `wlf_c2`";
        return Err(it.invalid(format!("a temperature shift has one model: {models}")));
    }
    let model = if arrhenius {
        let activation_energy_j_mol = it.interface(ctx, card, SHIFT_MODEL[0], MOLAR_ENERGY)?;
        TemperatureShiftModel::Arrhenius {
            activation_energy_j_mol,
        }
    } else {
        let c1 = it.interface(ctx, card, SHIFT_MODEL[1], Dims::NONE)?;
        let c2_k = it.interface(ctx, card, SHIFT_MODEL[2], TEMPERATURE_DIMS)?;
        TemperatureShiftModel::WilliamsLandelFerry { c1, c2_k }
    };
    let mut band = [0.0; 3];
    for (value, key) in band.iter_mut().zip(SHIFT_BAND) {
        *value = it.interface(ctx, card, key, TEMPERATURE_DIMS)?;
    }
    let shift = TemperatureShift::new(model, band[0], [band[1], band[2]]);
    shift
        .map(Some)
        .map_err(|err| it.invalid(format!("temperature shift: {err}")))
}

/// The cards' temperature shifts, one per connector, as the network's shift
/// law, each evaluated by fs-material. Its identity binds every complete
/// calibration: model, parameters, reference and band.
#[derive(Debug)]
struct CardShift(Vec<TemperatureShift>);

impl ShiftLaw for CardShift {
    fn factor(&self, connector: usize, temperature_k: f64) -> Result<f64, String> {
        let state = self.0[connector].evaluate(temperature_k);
        state
            .map(|state| state.factor())
            .map_err(|err| err.to_string())
    }

    fn checkpoint_identity(&self) -> Option<[u8; 32]> {
        let mut identity = DomainHasher::new("org.frankensim.fs-system.owners.shift.v1");
        for shift in &self.0 {
            // A tag, then the model's parameters, then the band.
            let model = match shift.model() {
                TemperatureShiftModel::Arrhenius {
                    activation_energy_j_mol: e,
                } => [0.0, e, 0.0],
                TemperatureShiftModel::WilliamsLandelFerry { c1, c2_k } => [1.0, c1, c2_k],
            };
            let [lowest, highest] = shift.validity_k();
            let band = [shift.reference_temperature_k(), lowest, highest];
            for value in model.into_iter().chain(band) {
                identity.update(&value.to_bits().to_le_bytes());
            }
        }
        Some(*identity.finalize().as_bytes())
    }
}

/// A bushing's damping axis that follows temperature: the claim the lowering
/// selected, with the point it was queried at.
#[derive(Debug)]
struct CurveAxis {
    axis: usize,
    name: &'static str,
    claims: ClaimSet,
    claim: ClaimId,
    point: QueryPoint,
}

/// Damping axis `name` as a curve its bushing follows, when the claim its
/// `receipt` selected is a curve: over `T` and `LinearInside`, or refused.
fn curve(
    it: &Scoped,
    entry: &InterfaceCardEntry,
    (axis, name): (usize, &'static str),
    receipt: &PropertyUsageReceipt,
) -> Result<Option<CurveAxis>, LoweringError> {
    let claims = entry.card.claims_for(name);
    let selected = claims.iter().find(|(id, _)| *id == receipt.selected);
    let Some((_, claim)) = selected else {
        return Ok(None);
    };
    let PropertyValue::Curve { abscissa, .. } = &claim.value else {
        return Ok(None);
    };
    if abscissa != "T" || claim.interpolation != InterpolationPolicy::LinearInside {
        let why = format!("`{name}` follows temperature as a curve over `T`, `LinearInside`");
        return Err(it.invalid(why));
    }
    let mut point = QueryPoint::new();
    for (key, value) in &receipt.query_point {
        point = match receipt.axis_quantities.get(key) {
            Some(&quantity) => point.with_quantity(key, quantity, *value),
            None => point.with(key, *value),
        }
        .map_err(|err| it.invalid(format!("`{name}`: {err}")))?;
    }
    let (claims, claim) = (entry.card.claims().clone(), receipt.selected);
    Ok(Some(CurveAxis {
        axis,
        name,
        claims,
        claim,
        point,
    }))
}

/// The bushings' damping curves as the network's law: every bushing has one
/// or none does.
fn damping(following: Vec<Vec<CurveAxis>>, label: &str) -> Result<Law, LoweringError> {
    if following.iter().all(Vec::is_empty) {
        return Ok(None);
    }
    if following.iter().any(Vec::is_empty) {
        let mixed = "a network's bushings all follow temperature or none";
        return Err(Scoped::new("network", label).invalid(mixed));
    }
    Ok(Some(Rc::new(CardDamping(following))))
}

/// Each connector's damping curves as the network's damping law, each
/// evaluated by fs-matdb at a step's temperature; its other axes keep the
/// reference form's entries. Its identity binds each pinned claim, its axis
/// and the rest of its query point.
#[derive(Debug)]
struct CardDamping(Vec<Vec<CurveAxis>>);

impl DampingLaw for CardDamping {
    fn at_temperature(
        &self,
        connector: usize,
        reference: &PassiveBushingMatrix,
        temperature_k: f64,
    ) -> Result<PassiveBushingMatrix, String> {
        let mut coefficients = *reference.native_coefficients();
        for curve in &self.0[connector] {
            let point = curve.point.clone().with("T", temperature_k);
            let answer =
                point.and_then(|at| curve.claims.query_pinned(curve.name, &at, curve.claim));
            let answer = answer.map_err(|err| format!("`{}`: {err:?}", curve.name))?;
            coefficients[curve.axis][curve.axis] = answer.evidence.value.value;
        }
        let form = PassiveBushingMatrix::try_new(coefficients, reference.coordinate_scales());
        form.map_err(|err| format!("not passive: {err:?}"))
    }

    fn checkpoint_identity(&self) -> Option<[u8; 32]> {
        let mut identity = DomainHasher::new("org.frankensim.fs-system.owners.damping.v1");
        for (connector, curves) in self.0.iter().enumerate() {
            for curve in curves {
                for index in [connector, curve.axis, curve.point.axes().len()] {
                    identity.update(&(index as u64).to_le_bytes());
                }
                identity.update(curve.claim.0.as_bytes());
                for (axis, value) in curve.point.axes().iter().filter(|(axis, _)| *axis != "T") {
                    identity.update(&(axis.len() as u64).to_le_bytes());
                    identity.update(axis.as_bytes());
                    identity.update(&value.to_bits().to_le_bytes());
                }
            }
        }
        Some(*identity.finalize().as_bytes())
    }
}

/// Registers each body's reader for probes: its velocity and angular velocity
/// in the assembly frame, from its slot in the network's state `S`.
fn observe_bodies<S: 'static>(
    graph: &mut LoweringGraph,
    (node, entities): (NodeId, &[EntityId]),
    masses: Vec<MassProperties>,
    bodies: fn(&S) -> &[RigidBodyState],
) {
    for (body, (&entity, mass)) in entities.iter().zip(masses).enumerate() {
        let read = move |system: &System| {
            let state = *bodies(system.state::<S>(node)?).get(body)?;
            let velocity = state.center_of_mass_velocity_world(mass).ok()?;
            let omega = mass.angular_velocity_body_checked(state.angular_momentum_body());
            let omega = state.pose().orientation().rotate_body_to_world(omega.ok()?);
            Some(Observed::Body {
                velocity_m_s: [velocity.x, velocity.y, velocity.z],
                angular_velocity_rad_s: [omega.x, omega.y, omega.z],
            })
        };
        graph.observers.insert(entity, Box::new(read));
    }
}

/// The network's controls: every tolerance at the bodies' shared absolute
/// tolerance, one source substep, and limits sized to this network.
fn controls(
    tolerance: f64,
    bodies: usize,
    connectors: usize,
    work: usize,
) -> ViscousNetworkMotionControls {
    ViscousNetworkMotionControls {
        source: ViscousConnectorControls {
            impulse: InternalWrenchImpulseControls {
                angular_origin_world_m: Vec3::ZERO,
                linear_tolerance_ns: tolerance,
                angular_tolerance_nms: tolerance,
                work_tolerance_j: tolerance,
            },
            linear_speed_tolerance_m_s: tolerance,
            angular_speed_tolerance_rad_s: tolerance,
        },
        source_substeps: 1,
        limits: ViscousNetworkLimits {
            maximum_bodies: bodies,
            maximum_connectors: connectors,
            maximum_pair_relaxations: work,
            maximum_live_bytes: LIVE_BYTES,
        },
    }
}

/// A shear film's diagonal damping, each value receipted with its formula or reason.
fn film(
    ctx: &GroupLoweringContext<'_>,
    it: &mut Scoped,
    (fluid, state): (&ThirdBodyDecl, State<'_>),
    coefficients: &mut [[f64; 6]; 6],
) -> Result<(), LoweringError> {
    let mu = it.third_body(ctx, fluid, "dynamic_viscosity", VISCOSITY)?;
    // Only a temperature is held; the other keys are plain declared values.
    for (key, q) in &fluid.query_point {
        let held = (q.dims == TEMPERATURE_DIMS)
            .then_some("held: mu does not follow the film's temperature (one-way)");
        let why = held.unwrap_or(&key.name);
        it.r.record_declared_field(&key.name, q.value, q.dims, &it.item, why);
    }
    it.declare("third_body.film_thickness", fluid.film_thickness);
    let wetted = ParameterKey::new("area", AREA_DIMS);
    let area = state.iter().find(|(k, _)| *k == wetted).map(|&(_, q)| q);
    let area = area.ok_or_else(|| it.invalid("a film needs `area`"))?;
    if area.value <= 0.0 {
        return Err(it.invalid("a film's `area` must be positive"));
    }
    it.declare("state.area", area);
    let (a, h) = (area.value, fluid.film_thickness.value);
    let (j, disk) = (a * a / (2.0 * PI), "disk: J = A^2 / (2 pi)");
    it.r.record_declared_field("polar_moment", j, POLAR_MOMENT, &it.item, disk);
    let shear = (mu * a / h, "mu A / h");
    let twist = (mu * j / h, "mu J / h");
    let none = (0.0, "absent: squeeze is not linear");
    let axes = [shear, shear, none, none, none, twist];
    for (axis, ((name, dims), (c, why))) in DAMPING.into_iter().zip(axes).enumerate() {
        it.r.record_declared_field(name, c, dims, &it.item, why);
        coefficients[axis][axis] = c;
    }
    Ok(())
}

/// Mass and principal inertia about the centroid from the part's primitive
/// geometry and the density on its card.
fn mass_properties(
    ctx: &GroupLoweringContext<'_>,
    it: &mut Scoped,
    part: &DraftPartDecl,
) -> Result<MassProperties, LoweringError> {
    let shape = geometry_volume_m3(&part.geometry).zip(principal_inertia_per_mass(&part.geometry));
    let Some(((volume, volume_formula), (per_mass, formula))) = shape else {
        return Err(it.invalid("a network body is a box, cylinder, sphere or tube"));
    };
    let material = part
        .materials
        .first()
        .ok_or_else(|| it.invalid("a body needs a material card"))?;
    let mass = it.material(ctx, material, "density", DENSITY)? * volume;
    it.derive(part, "volume", volume, VOLUME_DIMS, volume_formula);
    it.derive(part, "mass", mass, MASS_DIMS, "mass = density * volume");
    let inertia = per_mass.map(|i| mass * i);
    for (name, value) in ["inertia_x", "inertia_y", "inertia_z"]
        .into_iter()
        .zip(inertia)
    {
        it.derive(part, name, value, INERTIA_DIMS, formula);
    }
    let principal = Vec3::new(inertia[0], inertia[1], inertia[2]);
    let mass = MassProperties::new(mass, Vec3::ZERO, principal);
    mass.map_err(|err| it.invalid(format!("mass properties: {err:?}")))
}

/// Principal moments of inertia per unit mass about the centroid, along the
/// primitive's own axes (a cylinder's or tube's axis is z), and their formula.
#[must_use]
pub fn principal_inertia_per_mass(
    geometry: &DraftGeometrySource,
) -> Option<([f64; 3], &'static str)> {
    let DraftGeometrySource::Primitive(shape) = geometry else {
        return None;
    };
    Some(match shape {
        PrimitiveShape::Box { lx, ly, lz } => {
            let [x, y, z] = [lx.value, ly.value, lz.value].map(|side| side * side / 12.0);
            (
                [y + z, x + z, x + y],
                "box: I_x = m (ly^2 + lz^2) / 12, and so on",
            )
        }
        PrimitiveShape::Cylinder { radius, height } => {
            let (r2, h2) = (radius.value * radius.value, height.value * height.value);
            let side = (3.0 * r2 + h2) / 12.0;
            (
                [side, side, r2 / 2.0],
                "cylinder: I_x = m (3 r^2 + h^2) / 12, I_z = m r^2 / 2",
            )
        }
        PrimitiveShape::Sphere { radius } => (
            [0.4 * radius.value * radius.value; 3],
            "sphere: I = 2 m r^2 / 5",
        ),
        PrimitiveShape::Tube {
            inner_radius,
            outer_radius,
            length,
        } => {
            let sum = inner_radius.value.powi(2) + outer_radius.value.powi(2);
            let side = (3.0 * sum + length.value.powi(2)) / 12.0;
            (
                [side, side, sum / 2.0],
                "tube: I_x = m (3 (a^2 + b^2) + l^2) / 12, I_z = m (a^2 + b^2) / 2",
            )
        }
        PrimitiveShape::Planform { .. } | PrimitiveShape::Rotor { .. } => return None,
    })
}

/// The declared initial state as the network's state: the pose, linear
/// momentum `m v`, and body-frame angular momentum `I omega`, with `v` and
/// `omega` declared in the assembly frame.
fn initial_state(
    it: &mut Scoped,
    part: &DraftPartDecl,
    mass: MassProperties,
) -> Result<RigidBodyState, LoweringError> {
    let initial = part.initial.as_ref();
    let initial = initial.ok_or_else(|| it.invalid("a network body declares its initial state"))?;
    let mut vector = |field: &str, values: &[QtyAny; 3]| {
        for (axis, value) in values.iter().enumerate() {
            it.declare(&format!("initial.{field}[{axis}]"), *value);
        }
        let [x, y, z] = values.map(|value| value.value);
        Vec3::new(x, y, z)
    };
    let velocity = vector("linear_velocity", &initial.linear_velocity);
    let omega = vector("angular_velocity", &initial.angular_velocity);
    let pose = it.pose(initial)?;
    let omega_body = pose.orientation().rotate_world_to_body(omega);
    let state = mass
        .angular_momentum_body_checked(omega_body)
        .and_then(|angular| RigidBodyState::new(pose, velocity.scale(mass.mass()), angular));
    state.map_err(|err| it.invalid(format!("initial state: {err:?}")))
}

/// Port names accepted by [`lower_articulated_tree`] on a link entity for
/// driving its scalar joint effort port.
const JOINT_EFFORT_PORTS: [&str; 3] = ["effort", "torque", "force"];

/// Co-rotating body-frame source axes, at/about the articulated link origin.
/// A child link's origin is its joint anchor, not generally its mass centroid.
const BODY_WRENCH_SOURCE_PORTS: [&str; 6] = [
    "body_force_x",
    "body_force_y",
    "body_force_z",
    "body_torque_x",
    "body_torque_y",
    "body_torque_z",
];

/// Select explicit free-root trees (including one free body) and the existing
/// connected multi-link rotational articulated rigid-body trees in `draft`.
///
fn normalized_world_axis(axis: [f64; 3]) -> Option<[f64; 3]> {
    let n2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
    if !n2.is_finite() || n2 == 0.0 {
        return None;
    }
    let inv = n2.sqrt().recip();
    Some([axis[0] * inv, axis[1] * inv, axis[2] * inv])
}

fn axes_collinear(a: [f64; 3], b: [f64; 3]) -> bool {
    let cx = a[1] * b[2] - a[2] * b[1];
    let cy = a[2] * b[0] - a[0] * b[2];
    let cz = a[0] * b[1] - a[1] * b[0];
    (cx * cx + cy * cy + cz * cz).sqrt() <= 1.0e-9
}

fn supports_root_scalar_interface(
    input: &fs_scenario::assembly::draft::DraftAssemblyInput,
    cards: &CardStore,
    iface: &DraftInterfaceDecl,
    part_idx: usize,
    other_part: Option<usize>,
    root_scalar_axes: &BTreeMap<usize, (JointKind, [f64; 3])>,
) -> bool {
    let Some(&(kind, axis)) = root_scalar_axes.get(&part_idx) else {
        return false;
    };
    if is_bushing(input, cards, iface) {
        return false;
    }
    let carrier_ok = match &iface.kind {
        DraftInterfaceKind::MechanicalContact {
            law_card, state, ..
        } => {
            let family = cards.interface(law_card).map(|entry| entry.family.as_str());
            let is_journal = family == Some("shear-film")
                && state.iter().any(|(k, _)| k.name == "inner_radius");
            if is_journal {
                false
            } else {
                match kind {
                    JointKind::Prismatic => matches!(
                        family,
                        Some("viscous-damper" | "kelvin-voigt" | "dry-friction" | "shear-film")
                    ),
                    JointKind::Revolute => family == Some("shear-film"),
                    _ => false,
                }
            }
        }
        DraftInterfaceKind::Glue { law_card } => {
            kind == JointKind::Prismatic
                && cards
                    .interface(law_card)
                    .is_some_and(|entry| entry.family == "elastic-glue")
        }
        _ => false,
    };
    if !carrier_ok {
        return false;
    }
    match other_part {
        None => true,
        Some(other) if other == part_idx => false,
        Some(other) if input.parts[other].kind == DraftPartKind::DrivenBody => true,
        Some(other) => root_scalar_axes
            .get(&other)
            .is_some_and(|&(other_kind, other_axis)| {
                other_kind == kind && axes_collinear(axis, other_axis)
            }),
    }
}

/// Legacy single-body assemblies without an explicit free/ball joint or
/// articulated dynamics attributes (`:gravcomp`, `:armature`, `:frictionloss`),
/// pure prismatic chains (`two_mass_chain`), gear meshes
/// (`pocket_watch_escapement`), mounted `SpringBeam` joints, and bodies with
/// bushing or non-root-link interfaces (`elevator`, `block_on_belt`,
/// `rubber_mount_creep_288k`) stay with their existing owners unchanged.
/// Ground-attached `Revolute` and `Prismatic` root links whose joint flow is
/// directly the ground-referenced velocity along/about `joint.axis` may couple
/// to carrier-compatible scalar builtin interfaces (`shear-film` for revolute;
/// `viscous-damper`, `kelvin-voigt`, `dry-friction`, `shear-film`, and
/// `elastic-glue` for prismatic).
pub(crate) fn select_articulated_tree(
    draft: &DraftAssembly,
    cards: &CardStore,
) -> Result<Vec<GroupSelection>, LoweringError> {
    let input = draft.input();
    if input.parts.is_empty() || input.joints.is_empty() {
        return Ok(Vec::new());
    }

    let mut entity_to_part: BTreeMap<EntityId, usize> = BTreeMap::new();
    for (idx, part) in input.parts.iter().enumerate() {
        entity_to_part.insert(part.entity, idx);
    }

    let mut incoming_count: BTreeMap<usize, usize> = BTreeMap::new();
    for joint in &input.joints {
        if let Some(&c) = entity_to_part.get(&joint.child) {
            *incoming_count.entry(c).or_default() += 1;
        }
    }
    let mut root_scalar_axes: BTreeMap<usize, (JointKind, [f64; 3])> = BTreeMap::new();
    for joint in &input.joints {
        if joint.parent == input.root
            && joint.frame.0 == 0
            && matches!(joint.kind, JointKind::Revolute | JointKind::Prismatic)
            && let Some(&c) = entity_to_part.get(&joint.child)
            && incoming_count.get(&c) == Some(&1)
            && let Some(axis) = normalized_world_axis(joint.axis)
        {
            root_scalar_axes.insert(c, (joint.kind, axis));
        }
    }

    // Block parts attached to gear meshes, bushings, or interfaces whose
    // coordinate frame does not directly match a root-attached scalar joint DOF.
    let mut blocked: BTreeSet<usize> = BTreeSet::new();
    let mut interface_parts: BTreeSet<usize> = BTreeSet::new();
    for iface in &input.interfaces {
        let pa = owning_part(input, iface.feature_a);
        let pb = owning_part(input, iface.feature_b);
        for (end, peer) in [(pa, pb), (pb, pa)] {
            if let Some(p) = end {
                if supports_root_scalar_interface(input, cards, iface, p, peer, &root_scalar_axes) {
                    interface_parts.insert(p);
                } else {
                    blocked.insert(p);
                }
            }
        }
    }
    for mesh in &input.gear_meshes {
        if let Some(p) = owning_part(input, mesh.driver) {
            blocked.insert(p);
        }
        if let Some(p) = owning_part(input, mesh.driven) {
            blocked.insert(p);
        }
    }

    let eligible_part = |idx: usize| -> bool {
        let part = &input.parts[idx];
        part.kind == DraftPartKind::RigidBody
            && part.physics.len() == 1
            && part.physics.contains(&PhysicsDomain::Mechanics)
            && part.initial.is_some()
            && !part.materials.is_empty()
            && geometry_volume_m3(&part.geometry).is_some()
            && principal_inertia_per_mass(&part.geometry).is_some()
            && !blocked.contains(&idx)
    };

    // Build undirected adjacency across joints touching any part.
    let mut adj: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for joint in &input.joints {
        let child = entity_to_part.get(&joint.child).copied();
        let parent = entity_to_part.get(&joint.parent).copied();
        if let Some(c) = child {
            adj.entry(c).or_default();
            if let Some(p) = parent {
                adj.entry(p).or_default().insert(c);
                adj.entry(c).or_default().insert(p);
            }
        }
    }

    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut selections = Vec::new();
    for start in 0..input.parts.len() {
        if visited.contains(&start) || !adj.contains_key(&start) {
            continue;
        }
        let mut stack = vec![start];
        let mut comp: BTreeSet<usize> = BTreeSet::new();
        while let Some(u) = stack.pop() {
            if !visited.insert(u) {
                continue;
            }
            comp.insert(u);
            if let Some(neighbors) = adj.get(&u) {
                for &v in neighbors {
                    if !visited.contains(&v) {
                        stack.push(v);
                    }
                }
            }
        }
        if !comp.iter().all(|&idx| eligible_part(idx)) {
            continue;
        }

        // Gather every joint touching any part in `comp` and verify rooted tree topology.
        let mut child_joint: BTreeMap<usize, usize> = BTreeMap::new();
        let mut valid_tree = true;
        let mut rotational_count = 0usize;
        let mut ball_count = 0usize;
        let mut free_root_count = 0usize;
        let mut movable_count = 0usize;
        let mut has_articulated_dynamics = comp
            .iter()
            .any(|&idx| input.parts[idx].gravcomp.is_some());
        for (jidx, joint) in input.joints.iter().enumerate() {
            let c_in = entity_to_part
                .get(&joint.child)
                .copied()
                .filter(|idx| comp.contains(idx));
            let p_part = entity_to_part.get(&joint.parent).copied();
            let p_in = p_part.filter(|idx| comp.contains(idx));
            if c_in.is_none() && p_in.is_none() {
                continue;
            }
            let Some(child_idx) = c_in else {
                valid_tree = false;
                break;
            };
            if joint.parent != input.root && p_in.is_none() {
                valid_tree = false;
                break;
            }
            if joint.spring.is_some() || child_joint.insert(child_idx, jidx).is_some() {
                valid_tree = false;
                break;
            }
            if joint.armature.is_some() || joint.frictionloss.is_some() {
                has_articulated_dynamics = true;
            }
            if joint.kind != JointKind::Fixed {
                movable_count += 1;
            }
            if matches!(joint.kind, JointKind::Revolute | JointKind::Helical) {
                rotational_count += 1;
            }
            if joint.kind == JointKind::Ball {
                ball_count += 1;
            }
            if joint.kind == JointKind::Free {
                if joint.parent != input.root {
                    valid_tree = false;
                    break;
                }
                free_root_count += 1;
            }
        }
        let free_tree = free_root_count == 1;
        let ball_tree = free_root_count == 0 && ball_count >= 1;
        let anchored_tree = free_root_count == 0 && comp.len() >= 2 && rotational_count >= 2;
        let dynamics_tree = free_root_count == 0 && movable_count >= 1 && has_articulated_dynamics;
        if !valid_tree
            || child_joint.len() != comp.len()
            || !(free_tree || ball_tree || anchored_tree || dynamics_tree)
        {
            continue;
        }

        // Verify reachability from `input.root` (rejects directed cycles).
        if topological_tree_order(input, &comp, &entity_to_part, &child_joint).is_none() {
            continue;
        }

        let parts: Vec<usize> = comp.into_iter().collect();
        let sources: Vec<usize> = input
            .sources
            .iter()
            .enumerate()
            .filter(|(_, src)| match &src.target {
                SourceTarget::Port { entity, port } => {
                    let Some(s) = slot(input, &parts, *entity) else {
                        return false;
                    };
                    let part_idx = parts[s];
                    (JOINT_EFFORT_PORTS.contains(&port.as_str())
                        && !interface_parts.contains(&part_idx))
                        || BODY_WRENCH_SOURCE_PORTS.contains(&port.as_str())
                }
                SourceTarget::Parameter(_) => false,
            })
            .map(|(idx, _)| idx)
            .collect();
        selections.push(GroupSelection {
            parts,
            interfaces: Vec::new(),
            sources,
        });
    }
    Ok(selections)
}

fn topological_tree_order(
    input: &fs_scenario::assembly::draft::DraftAssemblyInput,
    comp: &BTreeSet<usize>,
    entity_to_part: &BTreeMap<EntityId, usize>,
    child_joint: &BTreeMap<usize, usize>,
) -> Option<Vec<(usize, Option<usize>, usize)>> {
    let mut children_of: BTreeMap<Option<usize>, Vec<(usize, usize)>> = BTreeMap::new();
    for &part_idx in comp {
        let jidx = *child_joint.get(&part_idx)?;
        let joint = &input.joints[jidx];
        let parent_part = if joint.parent == input.root {
            None
        } else {
            let p = *entity_to_part.get(&joint.parent)?;
            if !comp.contains(&p) {
                return None;
            }
            Some(p)
        };
        children_of
            .entry(parent_part)
            .or_default()
            .push((part_idx, jidx));
    }
    let mut order: Vec<(usize, Option<usize>, usize)> = Vec::with_capacity(comp.len());
    let mut part_to_link: BTreeMap<usize, usize> = BTreeMap::new();
    let mut queue: std::collections::VecDeque<(usize, Option<usize>, usize)> =
        std::collections::VecDeque::new();
    for &(root_part, jidx) in children_of.get(&None)? {
        queue.push_back((root_part, None, jidx));
    }
    while let Some((part_idx, parent_link, jidx)) = queue.pop_front() {
        let link_idx = order.len();
        if part_to_link.insert(part_idx, link_idx).is_some() {
            return None;
        }
        order.push((part_idx, parent_link, jidx));
        if let Some(kids) = children_of.get(&Some(part_idx)) {
            for &(kid_part, kid_jidx) in kids {
                queue.push_back((kid_part, Some(link_idx), kid_jidx));
            }
        }
    }
    (order.len() == comp.len()).then_some(order)
}

/// Lower one selected articulated multi-body tree into a single
/// [`ArticulatedTreeComponent`] node registered with [`PortTangent`].
#[allow(clippy::too_many_lines)]
pub(crate) fn lower_articulated_tree(
    ctx: &GroupLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredGroupOutput, LoweringError> {
    let input = ctx.draft.input();
    let parts = &ctx.selection.parts;
    if parts.is_empty() {
        return Err(Scoped::new("group", ARTICULATED_TREE_GROUP).invalid("empty selection"));
    }

    let mut entity_to_part: BTreeMap<EntityId, usize> = BTreeMap::new();
    for (idx, part) in input.parts.iter().enumerate() {
        entity_to_part.insert(part.entity, idx);
    }
    let comp: BTreeSet<usize> = parts.iter().copied().collect();
    let mut child_joint: BTreeMap<usize, usize> = BTreeMap::new();
    for (jidx, joint) in input.joints.iter().enumerate() {
        if let Some(&child_idx) = entity_to_part.get(&joint.child)
            && comp.contains(&child_idx)
        {
            if child_joint.insert(child_idx, jidx).is_some() {
                return Err(Scoped::new("joint", &joint.name)
                    .invalid("part already has an incoming articulated joint"));
            }
        }
    }
    let topo =
        topological_tree_order(input, &comp, &entity_to_part, &child_joint).ok_or_else(|| {
            Scoped::new("group", ARTICULATED_TREE_GROUP).invalid("selection is not a rooted tree")
        })?;

    let root_part_name = &input.parts[topo[0].0].name;
    let node_name = format!("{ARTICULATED_TREE}.{root_part_name}");

    let mut interface_parts: BTreeSet<usize> = BTreeSet::new();
    for iface in &input.interfaces {
        for feat in [iface.feature_a, iface.feature_b] {
            if let Some(p) = owning_part(input, feat)
                && comp.contains(&p)
            {
                interface_parts.insert(p);
            }
        }
    }

    let mut part_outputs: BTreeMap<usize, crate::lowering::LoweredPartOutput> = BTreeMap::new();
    let mut link_specs = Vec::with_capacity(topo.len());
    let mut link_entities = Vec::with_capacity(topo.len());
    let mut link_joint_kinds = Vec::with_capacity(topo.len());
    let mut link_is_root = Vec::with_capacity(topo.len());
    let mut link_has_interface = Vec::with_capacity(topo.len());
    let mut entity_to_link: BTreeMap<EntityId, usize> = BTreeMap::new();

    for (link_idx, &(part_idx, parent_link, jidx)) in topo.iter().enumerate() {
        let part = &input.parts[part_idx];
        let joint = &input.joints[jidx];
        let mut p_scope = Scoped::new("part", &part.name);
        for (axis, g) in input.environment.base.gravity.iter().enumerate() {
            p_scope.declare_on("environment", &format!("base.gravity[{axis}]"), *g);
        }
        let body_gravcomp = if let Some(gc) = part.gravcomp {
            if !gc.is_finite() {
                return Err(p_scope.invalid("part gravcomp must be finite"));
            }
            p_scope.declare("gravcomp", QtyAny::dimensionless(gc));
            gc
        } else {
            0.0
        };
        let props = mass_properties(ctx, &mut p_scope, part)?;
        let initial = part
            .initial
            .as_ref()
            .ok_or_else(|| p_scope.invalid("an articulated link declares its initial state"))?;
        let initial_pose = p_scope.pose(initial)?;
        for (axis, value) in initial.linear_velocity.iter().enumerate() {
            p_scope.declare(&format!("initial.linear_velocity[{axis}]"), *value);
        }
        for (axis, value) in initial.angular_velocity.iter().enumerate() {
            p_scope.declare(&format!("initial.angular_velocity[{axis}]"), *value);
        }
        let ip = props.principal_inertia_body();

        let mut j_scope = Scoped::new("joint", &joint.name);
        if joint.frame.0 != 0 {
            return Err(j_scope.invalid(
                "articulated joint axes must be expressed in the world frame; the draft does not retain scenario frame transforms",
            ));
        }
        for (axis, value) in joint.axis.into_iter().enumerate() {
            j_scope.declare(&format!("axis[{axis}]"), QtyAny::dimensionless(value));
        }
        // Draft axes are in the declared world frame; the native joint's
        // motion subspace is in the initial child link frame.
        let axis_body = initial_pose.orientation().rotate_world_to_body(Vec3::new(
            joint.axis[0],
            joint.axis[1],
            joint.axis[2],
        ));
        let native_axis = [axis_body.x, axis_body.y, axis_body.z];
        let (joint_spec, coord_dims, damp_dims, stiff_dims, arm_dims, fric_dims) = match joint.kind
        {
            JointKind::Free => {
                if parent_link.is_some()
                    || joint.axis != [0.0; 3]
                    || joint.pitch.is_some()
                    || joint.limits.is_some()
                    || joint.damping.is_some()
                    || joint.stiffness.is_some()
                    || joint.spring.is_some()
                    || joint.rest.is_some()
                    || joint.armature.is_some()
                    || joint.frictionloss.is_some()
                {
                    return Err(j_scope.invalid(
                        "free joint must attach to the assembly root without an axis or scalar joint law",
                    ));
                }
                (
                    ArticulatedJointSpec::Free,
                    Dims::NONE,
                    Dims::NONE,
                    Dims::NONE,
                    Dims::NONE,
                    Dims::NONE,
                )
            }
            JointKind::Ball => {
                if joint.axis != [0.0; 3]
                    || joint.pitch.is_some()
                    || joint.spring.is_some()
                    || joint.rest.is_some()
                {
                    return Err(j_scope.invalid(
                        "ball joint cannot declare an axis, pitch, spring, or scalar rest angle",
                    ));
                }
                (
                    ArticulatedJointSpec::Ball,
                    Dims::NONE,
                    TORSIONAL_DAMPING_DIMS,
                    TORSIONAL_STIFFNESS_DIMS,
                    INERTIA_DIMS,
                    TORQUE_DIMS,
                )
            }
            JointKind::Fixed => {
                if joint.armature.is_some() || joint.frictionloss.is_some() {
                    return Err(
                        j_scope.invalid("fixed joint cannot declare armature or frictionloss")
                    );
                }
                (
                    ArticulatedJointSpec::Fixed,
                    Dims::NONE,
                    TORSIONAL_DAMPING_DIMS,
                    TORSIONAL_STIFFNESS_DIMS,
                    Dims::NONE,
                    Dims::NONE,
                )
            }
            JointKind::Revolute => (
                ArticulatedJointSpec::Revolute { axis: native_axis },
                Dims::NONE,
                TORSIONAL_DAMPING_DIMS,
                TORSIONAL_STIFFNESS_DIMS,
                INERTIA_DIMS,
                TORQUE_DIMS,
            ),
            JointKind::Prismatic => (
                ArticulatedJointSpec::Prismatic { axis: native_axis },
                LENGTH_DIMS,
                DAMPING_DIMS,
                STIFFNESS_DIMS,
                MASS_DIMS,
                FORCE_DIMS,
            ),
            JointKind::Helical => {
                let pitch_qty = joint
                    .pitch
                    .ok_or_else(|| j_scope.invalid("helical joint requires `:pitch`"))?;
                if pitch_qty.dims != LENGTH_DIMS {
                    return Err(j_scope.invalid("helical joint pitch must have length dimensions"));
                }
                j_scope.declare("pitch", pitch_qty);
                (
                    ArticulatedJointSpec::Helical {
                        axis: native_axis,
                        pitch: pitch_qty.value,
                    },
                    Dims::NONE,
                    TORSIONAL_DAMPING_DIMS,
                    TORSIONAL_STIFFNESS_DIMS,
                    INERTIA_DIMS,
                    TORQUE_DIMS,
                )
            }
        };

        let damping = if let Some(q) = joint.damping {
            if q.dims != damp_dims {
                return Err(j_scope.invalid("joint damping has mismatched SI dimensions"));
            }
            j_scope.declare("damping", q);
            q.value
        } else {
            0.0
        };
        let stiffness = if let Some(q) = joint.stiffness {
            if q.dims != stiff_dims {
                return Err(j_scope.invalid("joint stiffness has mismatched SI dimensions"));
            }
            j_scope.declare("stiffness", q);
            q.value
        } else {
            0.0
        };
        let spring_ref = if let Some(q) = joint.rest {
            if q.dims != coord_dims {
                return Err(j_scope.invalid("joint rest coordinate has mismatched SI dimensions"));
            }
            j_scope.declare("rest", q);
            q.value
        } else {
            0.0
        };
        let armature = if let Some(q) = joint.armature {
            if !q.value.is_finite() || q.value < 0.0 || q.dims != arm_dims {
                return Err(j_scope.invalid(
                    "joint armature must be finite, nonnegative, and match joint SI dimensions",
                ));
            }
            j_scope.declare("armature", q);
            q.value
        } else {
            0.0
        };
        let frictionloss = if let Some(q) = joint.frictionloss {
            if !q.value.is_finite() || q.value < 0.0 || q.dims != fric_dims {
                return Err(j_scope.invalid(
                    "joint frictionloss must be finite, nonnegative, and match joint SI dimensions",
                ));
            }
            j_scope.declare("frictionloss", q);
            q.value
        } else {
            0.0
        };
        let (position_limits, limit_compliance) = if let Some(lim) = &joint.limits {
            if joint.kind == JointKind::Fixed {
                return Err(j_scope.invalid("fixed joint cannot declare travel limits"));
            }
            if lim.lower.dims != coord_dims || lim.upper.dims != coord_dims {
                return Err(j_scope.invalid("joint limits have mismatched SI dimensions"));
            }
            if !lim.lower.value.is_finite()
                || !lim.upper.value.is_finite()
                || lim.lower.value > lim.upper.value
            {
                return Err(j_scope.invalid("joint limits must satisfy finite lower <= upper"));
            }
            if joint.kind == JointKind::Ball
                && (lim.lower.value != 0.0
                    || lim.upper.value <= 0.0
                    || lim.upper.value > std::f64::consts::PI)
            {
                return Err(j_scope.invalid(
                    "ball cone limit expects (0, max_angle_rad) with 0 < max_angle_rad <= pi",
                ));
            }
            j_scope.declare("limits.lower", lim.lower);
            j_scope.declare("limits.upper", lim.upper);
            (
                Some((lim.lower.value, lim.upper.value)),
                Some(DEFAULT_LIMIT_COMPLIANCE),
            )
        } else {
            (None, None)
        };

        let (_, joint_params) = j_scope.r.finish();
        graph.consume_joint(
            jidx,
            &joint.name,
            ARTICULATED_TREE_GROUP,
            LoweredJointOutput {
                created_nodes: vec![node_name.clone()],
                parameter_sources: joint_params,
            },
        )?;

        part_outputs.insert(part_idx, p_scope.part(&node_name));
        link_specs.push(ArticulatedLinkSpec {
            name: part.name.clone(),
            parent: parent_link,
            joint: joint_spec,
            mass_kg: props.mass(),
            principal_inertia_com: [ip.x, ip.y, ip.z],
            initial_position_world: initial.position.map(|q| q.value),
            initial_orientation_wxyz: initial.orientation,
            initial_linear_velocity_world: initial.linear_velocity.map(|q| q.value),
            initial_angular_velocity_world: initial.angular_velocity.map(|q| q.value),
            position_limits,
            limit_compliance,
            damping,
            stiffness,
            spring_ref,
            armature,
            frictionloss,
            body_gravcomp,
        });
        link_entities.push(part.entity);
        link_joint_kinds.push(joint.kind);
        link_is_root.push(parent_link.is_none());
        link_has_interface.push(interface_parts.contains(&part_idx));
        entity_to_link.insert(part.entity, link_idx);
    }

    let (model, qpos, qvel) = build_tree_from_link_specs(&link_specs).map_err(|err| {
        Scoped::new("group", ARTICULATED_TREE_GROUP).invalid(format!("model build: {err}"))
    })?;
    let gravity_xyz = input.environment.base.gravity.map(|g| g.value);
    let body_wrenches = link_joint_kinds
        .iter()
        .any(|k| matches!(k, JointKind::Free | JointKind::Ball))
        || ctx.selection.sources.iter().any(|&sidx| {
            matches!(&input.sources[sidx].target, SourceTarget::Port { port, .. }
                if BODY_WRENCH_SOURCE_PORTS.contains(&port.as_str()))
        });
    let config = config_from_gravity_xyz(gravity_xyz).with_body_wrench_ports(body_wrenches);
    let base = config.base;
    let component = ArticulatedTreeComponent::new(Arc::clone(&model), config).map_err(|err| {
        Scoped::new("group", ARTICULATED_TREE_GROUP).invalid(format!("component build: {err}"))
    })?;
    let state = component.state_from(qpos, qvel).map_err(|err| {
        Scoped::new("group", ARTICULATED_TREE_GROUP).invalid(format!("initial state: {err}"))
    })?;

    let node = graph.add_with_tangent(&node_name, Some(link_entities[0]), component, state)?;
    for &entity in &link_entities[1..] {
        graph.entity_nodes.entry(entity).or_default().push(node);
    }

    // Collect effort sources targeting any link in this tree.
    let mut joint_programs: Vec<Vec<LoadProgram>> = (0..topo.len()).map(|_| Vec::new()).collect();
    let mut body_programs: Vec<[Vec<LoadProgram>; 6]> = (0..topo.len())
        .map(|_| std::array::from_fn(|_| Vec::new()))
        .collect();
    let mut out = LoweredGroupOutput::default();
    for &pidx in parts {
        if let Some(po) = part_outputs.remove(&pidx) {
            out.parts.push(po);
        }
    }
    for &sidx in &ctx.selection.sources {
        let source = &input.sources[sidx];
        let mut s_scope = Scoped::new("source", &source.name);
        let SourceTarget::Port { entity, port } = &source.target else {
            return Err(s_scope.invalid("articulated source must target a link port"));
        };
        let Some(&link_idx) = entity_to_link.get(entity) else {
            return Err(s_scope.invalid("source targets entity outside articulated tree"));
        };
        let body_axis = BODY_WRENCH_SOURCE_PORTS
            .iter()
            .position(|name| *name == port.as_str());
        let expected_kind = if let Some(axis) = body_axis {
            if axis < 3 {
                PortKind::MechanicalForceVelocity
            } else {
                PortKind::RotationalTorqueAngularVelocity
            }
        } else {
            match link_joint_kinds[link_idx] {
                JointKind::Free => {
                    return Err(s_scope.invalid(
                        "free joint loads use body_force_x/y/z or body_torque_x/y/z at the link origin",
                    ));
                }
                JointKind::Ball => {
                    return Err(s_scope.invalid(
                        "ball joint loads use body_force_x/y/z or body_torque_x/y/z at the link origin",
                    ));
                }
                JointKind::Fixed => {
                    return Err(s_scope.invalid("cannot apply effort source to a fixed joint"));
                }
                JointKind::Revolute | JointKind::Helical => {
                    if port == "force" {
                        return Err(
                            s_scope.invalid("rotational joint accepts `effort` or `torque`")
                        );
                    }
                    PortKind::RotationalTorqueAngularVelocity
                }
                JointKind::Prismatic => {
                    if port == "torque" {
                        return Err(s_scope.invalid("prismatic joint accepts `effort` or `force`"));
                    }
                    PortKind::MechanicalForceVelocity
                }
            }
        };
        let dims = record_time_history_provenance(&s_scope.item, &source.history, &mut s_scope.r);
        if dims != expected_kind.canonical_effort_dimensions() {
            return Err(s_scope.invalid("articulated effort source has mismatched SI dimensions"));
        }
        let waveform = time_history_to_waveform(&s_scope.item, &source.history)?;
        let program = graph
            .take_constant_source_binding(&source.name)
            .map_or_else(|| LoadProgram::Authored(waveform), LoadProgram::Bound);
        if let Some(axis) = body_axis {
            body_programs[link_idx][axis].push(program);
        } else {
            joint_programs[link_idx].push(program);
        }
        out.sources.push(SourceLoweringReceipt {
            source_name: source.name.clone(),
            target_description: format!("{}.{port}", entity.token()),
            created_nodes: vec![node_name.clone()],
            parameter_sources: s_scope.r.finish().1,
        });
    }

    // Bind joint effort ports and expose each link's effort port.
    for (link_idx, programs) in joint_programs.into_iter().enumerate() {
        if link_joint_kinds[link_idx] == JointKind::Free {
            // Free joint translation effort is in parent/world axes, whereas
            // its angular effort is in body axes. External loads use the
            // consistently body-frame wrench ports below, without duplication.
            graph.bind_zero_boundary(graph.port(node, &format!("joint_{link_idx}_force"))?);
            graph.bind_zero_boundary(graph.port(node, &format!("joint_{link_idx}_torque"))?);
            continue;
        }
        if link_joint_kinds[link_idx] == JointKind::Ball {
            let port = graph.port(node, &format!("joint_{link_idx}"))?;
            graph.expose_port(link_entities[link_idx], "effort", port);
            graph.bind_zero_boundary_if_unconnected(port);
            continue;
        }
        if link_joint_kinds[link_idx] == JointKind::Fixed {
            continue;
        }
        let port = graph.port(node, &format!("joint_{link_idx}"))?;
        graph.expose_port(link_entities[link_idx], "effort", port);
        if link_is_root[link_idx] {
            match link_joint_kinds[link_idx] {
                JointKind::Revolute => {
                    graph.expose_port(link_entities[link_idx], "rotation", port);
                    if link_has_interface[link_idx] {
                        graph.expose_port(link_entities[link_idx], "torque", port);
                    }
                }
                JointKind::Prismatic => {
                    graph.expose_port(link_entities[link_idx], "mechanics", port);
                    if link_has_interface[link_idx] {
                        graph.expose_port(link_entities[link_idx], "force", port);
                    }
                }
                _ => {}
            }
        }
        if programs.is_empty() {
            graph.bind_zero_boundary_if_unconnected(port);
        } else {
            let mut events: Vec<f64> = programs
                .iter()
                .flat_map(LoadProgram::event_times_s)
                .collect();
            events.sort_by(f64::total_cmp);
            events.dedup();
            let hold = move |t_s: f64, dt_s: f64, buf: &mut [f64]| {
                buf[0] = programs.iter().map(|p| p.mean(t_s, dt_s)).sum();
            };
            graph
                .builder_mut()
                .scheduled_boundary(port, Box::new(hold), events)?;
        }
    }

    if body_wrenches {
        for (link_idx, [fx, fy, fz, tx, ty, tz]) in body_programs.into_iter().enumerate() {
            for (name, programs) in [("body_force", [fx, fy, fz]), ("body_torque", [tx, ty, tz])] {
                let port = graph.port(node, &format!("{name}_{link_idx}"))?;
                graph.expose_port(link_entities[link_idx], name, port);
                if programs.iter().all(Vec::is_empty) {
                    graph.bind_zero_boundary_if_unconnected(port);
                } else {
                    let mut events: Vec<f64> = programs
                        .iter()
                        .flatten()
                        .flat_map(LoadProgram::event_times_s)
                        .collect();
                    events.sort_by(f64::total_cmp);
                    events.dedup();
                    let hold = move |t_s: f64, dt_s: f64, buf: &mut [f64]| {
                        for (axis, terms) in programs.iter().enumerate() {
                            buf[axis] = terms.iter().map(|p| p.mean(t_s, dt_s)).sum();
                        }
                    };
                    graph
                        .builder_mut()
                        .scheduled_boundary(port, Box::new(hold), events)?;
                }
            }
        }
    }

    // Route passive joint dissipation heat to the ambient sink and expose ports.
    let ambient_k = input.environment.base.ambient_temperature.value;
    let heat_port = graph.port(node, "heat")?;
    graph.expose_port(link_entities[0], "heat", heat_port);
    let sink = Some(unallocated(ambient_k)?);
    graph.add_heat_route(
        heat_port,
        Vec::new(),
        sink,
        RouteTemperature::SinkEquivalent,
    );
    if let Ok(qpos_port) = graph.port(node, "qpos") {
        graph.expose_port(link_entities[0], "qpos", qpos_port);
    }
    if let Ok(qvel_port) = graph.port(node, "qvel") {
        graph.expose_port(link_entities[0], "qvel", qvel_port);
    }

    // Register zero-alloc `Observed::Body` probes for every link in the tree,
    // sharing one pre-allocated FK workspace across the tree's observers.
    let shared_obs_ws = Arc::new(Mutex::new(ArticulatedWorkspace::new(&model)));
    for (link_idx, &entity) in link_entities.iter().enumerate() {
        let obs_model = Arc::clone(&model);
        let obs_ws = Arc::clone(&shared_obs_ws);
        let read = move |system: &System| {
            let st = system.state::<ArticulatedTreeState>(node)?;
            let mut ws = obs_ws.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let (velocity_m_s, angular_velocity_rad_s) =
                link_world_velocities_into(&obs_model, base, st, link_idx, &mut ws)?;
            Some(Observed::Body {
                velocity_m_s,
                angular_velocity_rad_s,
            })
        };
        graph.observers.insert(entity, Box::new(read));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_inertia_is_the_closed_form() {
        // A solid box of sides a, b, c: I_x = m (b^2 + c^2) / 12, and so on.
        let side = |value| QtyAny::new(value, Dims([1, 0, 0, 0, 0, 0]));
        let shape = PrimitiveShape::Box {
            lx: side(0.3),
            ly: side(0.5),
            lz: side(0.7),
        };
        let geometry = DraftGeometrySource::Primitive(shape);
        let (per_mass, _) = principal_inertia_per_mass(&geometry).unwrap();
        let expected = [0.74 / 12.0, 0.58 / 12.0, 0.34 / 12.0];
        for (got, want) in per_mass.into_iter().zip(expected) {
            assert!((got - want).abs() <= 1e-15, "{got} vs {want}");
        }
    }
}
