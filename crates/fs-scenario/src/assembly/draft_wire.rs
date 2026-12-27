//! Canonical bounded binary codec for the promoted `"draft-assembly"` typed
//! section inside `scenario.assembly` v2 (bead `frankensim-rc-1109-root-3gc12.11.6`).
//!
//! Uses the exact same length-framed UTF-8, little-endian integer, shortest
//! round-trip finite float/quantity, and six-base SI exponent conventions as
//! `wire.rs`, with strict fixed-point canonical round-trip validation.

#![deny(unsafe_code)]

use std::collections::BTreeSet;

use crate::assembly::draft::{
    ControllerDecl, ControllerLaw, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
    DraftInitialState, DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl, DraftPartKind,
    FidelityErrorBudget, FidelityPolicy, FidelityRung, Frame2dGenerator, Frame2dKinematics,
    Frame2dLoadDecl, Frame2dMemberDecl, Frame2dModeDecl, Frame2dNodalMassDecl, Frame2dSupportDecl,
    GasComponent, GearGenerator, GearMeshDecl,
    JointDecl, JointKind, JointLimits, MicrophonePattern, PhysicsDomain, PrimitiveShape,
    ProbeDecl, ProbeKind, SourceDecl, SourceTarget, SpiralSpringGenerator, StepPolicy,
    TensionedDiskGenerator, ThirdBodyDecl, TimeHistory, TimePlan, TimeScheme, TimingEdge,
};
use crate::assembly::wire::{
    Reader, Writer, decode_geometry_source, decode_material_ref, encode_geometry_source,
    encode_material_ref, u32_value,
};
use crate::assembly::{AssemblyBudget, AssemblyError, ParameterPath, ReferenceState};
use crate::entity::{read_assembly_catalog, write_assembly_catalog};
use crate::{Environment, FrameId};

pub(super) fn encode_draft(
    input: &DraftAssemblyInput,
    b: AssemblyBudget,
) -> Result<Vec<u8>, AssemblyError> {
    let mut w = Writer::new(b);
    w.text(&input.name);
    w.entity(input.root);
    write_assembly_catalog(&input.catalog, &mut w, b);
    w.tag(
        match input
            .reference_state
            .ok_or(AssemblyError::MissingReferenceState)?
        {
            ReferenceState::Unloaded => 0,
            ReferenceState::Strung => 1,
            ReferenceState::Assembled => 2,
            ReferenceState::Played => 3,
        },
    );
    write_environment(&mut w, &input.environment);
    write_time_plan(&mut w, &input.time_plan);

    w.count(input.parts.len(), b.max_parts, "draft parts");
    for p in &input.parts {
        write_part(&mut w, p);
    }
    w.count(input.joints.len(), b.max_interfaces, "joints");
    for j in &input.joints {
        write_joint(&mut w, j);
    }
    w.count(input.gear_meshes.len(), b.max_interfaces, "gear meshes");
    for g in &input.gear_meshes {
        write_gear_mesh(&mut w, g);
    }
    w.count(input.interfaces.len(), b.max_interfaces, "draft interfaces");
    for i in &input.interfaces {
        write_interface(&mut w, i);
    }
    w.count(input.sources.len(), b.max_nested_items, "sources");
    for s in &input.sources {
        write_source(&mut w, s);
    }
    w.count(input.controllers.len(), b.max_nested_items, "controllers");
    for c in &input.controllers {
        write_controller(&mut w, c);
    }
    w.count(input.probes.len(), b.max_nested_items, "probes");
    for p in &input.probes {
        write_probe(&mut w, p);
    }
    w.finish()
}

pub(super) fn decode_draft(
    bytes: &[u8],
    b: AssemblyBudget,
) -> Result<DraftAssemblyInput, AssemblyError> {
    let mut r = Reader::new(bytes, b)?;
    let name = r.text()?;
    let root = r.entity()?;
    let catalog = read_assembly_catalog(&mut r)?;
    let reference_state = Some(match r.tag()? {
        0 => ReferenceState::Unloaded,
        1 => ReferenceState::Strung,
        2 => ReferenceState::Assembled,
        3 => ReferenceState::Played,
        _ => return Err(r.fail("draft reference state")),
    });
    let environment = read_environment(&mut r)?;
    let time_plan = read_time_plan(&mut r)?;

    let n_parts = r.count(b.max_parts, "draft parts")?;
    let mut parts = Vec::with_capacity(n_parts);
    for _ in 0..n_parts {
        parts.push(read_part(&mut r)?);
    }
    let n_joints = r.count(b.max_interfaces, "joints")?;
    let mut joints = Vec::with_capacity(n_joints);
    for _ in 0..n_joints {
        joints.push(read_joint(&mut r)?);
    }
    let n_gears = r.count(b.max_interfaces, "gear meshes")?;
    let mut gear_meshes = Vec::with_capacity(n_gears);
    for _ in 0..n_gears {
        gear_meshes.push(read_gear_mesh(&mut r)?);
    }
    let n_ifaces = r.count(b.max_interfaces, "draft interfaces")?;
    let mut interfaces = Vec::with_capacity(n_ifaces);
    for _ in 0..n_ifaces {
        interfaces.push(read_interface(&mut r)?);
    }
    let n_sources = r.count(b.max_nested_items, "sources")?;
    let mut sources = Vec::with_capacity(n_sources);
    for _ in 0..n_sources {
        sources.push(read_source(&mut r)?);
    }
    let n_ctrls = r.count(b.max_nested_items, "controllers")?;
    let mut controllers = Vec::with_capacity(n_ctrls);
    for _ in 0..n_ctrls {
        controllers.push(read_controller(&mut r)?);
    }
    let n_probes = r.count(b.max_nested_items, "probes")?;
    let mut probes = Vec::with_capacity(n_probes);
    for _ in 0..n_probes {
        probes.push(read_probe(&mut r)?);
    }
    if !r.is_eof() {
        return Err(AssemblyError::TrailingBytes);
    }
    Ok(DraftAssemblyInput {
        name,
        root,
        catalog,
        reference_state,
        environment,
        time_plan,
        parts,
        joints,
        gear_meshes,
        interfaces,
        sources,
        controllers,
        probes,
    })
}

pub(super) fn has_draft_aero(input: &DraftAssemblyInput) -> bool {
    input.environment.wind.is_some()
}

pub(super) fn encode_draft_aero(
    input: &DraftAssemblyInput,
    b: AssemblyBudget,
) -> Result<Vec<u8>, AssemblyError> {
    let mut w = Writer::new(b);
    let Some(wind) = input.environment.wind else {
        w.tag(0);
        return w.finish();
    };
    w.tag(1);
    for component in wind {
        w.qty(component);
    }
    w.finish()
}

pub(super) fn apply_draft_aero(
    bytes: &[u8],
    draft: &mut DraftAssemblyInput,
    b: AssemblyBudget,
) -> Result<(), AssemblyError> {
    let mut r = Reader::new(bytes, b)?;
    if !r.boolean()? {
        return Err(r.fail("empty draft-aero extension section"));
    }
    let wind = [r.qty()?, r.qty()?, r.qty()?];
    if !r.is_eof() {
        return Err(AssemblyError::TrailingBytes);
    }
    draft.environment.wind = Some(wind);
    Ok(())
}

pub(super) fn has_draft_mechanics(input: &DraftAssemblyInput) -> bool {
    input.parts.iter().any(|part| part.gravcomp.is_some())
        || input
            .joints
            .iter()
            .any(|joint| joint.armature.is_some() || joint.frictionloss.is_some())
}

pub(super) fn encode_draft_mechanics(
    input: &DraftAssemblyInput,
    b: AssemblyBudget,
) -> Result<Vec<u8>, AssemblyError> {
    let mut w = Writer::new(b);
    let part_rows: Vec<(usize, f64)> = input
        .parts
        .iter()
        .enumerate()
        .filter_map(|(idx, part)| part.gravcomp.map(|gc| (idx, gc)))
        .collect();
    let joint_rows: Vec<(usize, Option<fs_qty::QtyAny>, Option<fs_qty::QtyAny>)> = input
        .joints
        .iter()
        .enumerate()
        .filter(|(_, j)| j.armature.is_some() || j.frictionloss.is_some())
        .map(|(idx, j)| (idx, j.armature, j.frictionloss))
        .collect();
    w.count(part_rows.len(), b.max_parts, "draft mechanics part entries");
    for (idx, gravcomp) in part_rows {
        w.integer(idx as u64);
        w.float(gravcomp);
    }
    w.count(
        joint_rows.len(),
        b.max_interfaces,
        "draft mechanics joint entries",
    );
    for (idx, armature, frictionloss) in joint_rows {
        w.integer(idx as u64);
        w.tag(u8::from(armature.is_some()));
        if let Some(a) = armature {
            w.qty(a);
        }
        w.tag(u8::from(frictionloss.is_some()));
        if let Some(f) = frictionloss {
            w.qty(f);
        }
    }
    w.finish()
}

pub(super) fn apply_draft_mechanics(
    bytes: &[u8],
    draft: &mut DraftAssemblyInput,
    b: AssemblyBudget,
) -> Result<(), AssemblyError> {
    let mut r = Reader::new(bytes, b)?;
    let n_parts = r.count(b.max_parts, "draft mechanics part entries")?;
    let mut prev_part: Option<usize> = None;
    for _ in 0..n_parts {
        let idx =
            usize::try_from(r.integer()?).map_err(|_| r.fail("draft mechanics part index"))?;
        if idx >= draft.parts.len() {
            return Err(r.fail("draft mechanics part index out of bounds"));
        }
        if let Some(prev) = prev_part
            && idx <= prev
        {
            return Err(r.fail("draft mechanics part entries must be strictly sorted and unique"));
        }
        prev_part = Some(idx);
        let gravcomp = r.float()?;
        if !gravcomp.is_finite() {
            return Err(r.fail("draft mechanics gravcomp must be finite"));
        }
        draft.parts[idx].gravcomp = Some(gravcomp);
    }
    let n_joints = r.count(b.max_interfaces, "draft mechanics joint entries")?;
    if n_parts == 0 && n_joints == 0 {
        return Err(r.fail("empty draft-mechanics extension section"));
    }
    let mut prev_joint: Option<usize> = None;
    for _ in 0..n_joints {
        let idx =
            usize::try_from(r.integer()?).map_err(|_| r.fail("draft mechanics joint index"))?;
        if idx >= draft.joints.len() {
            return Err(r.fail("draft mechanics joint index out of bounds"));
        }
        if let Some(prev) = prev_joint
            && idx <= prev
        {
            return Err(r.fail("draft mechanics joint entries must be strictly sorted and unique"));
        }
        prev_joint = Some(idx);
        let has_armature = r.boolean()?;
        let armature = if has_armature { Some(r.qty()?) } else { None };
        let has_frictionloss = r.boolean()?;
        let frictionloss = if has_frictionloss {
            Some(r.qty()?)
        } else {
            None
        };
        if !has_armature && !has_frictionloss {
            return Err(r.fail("draft mechanics joint entry must carry armature or frictionloss"));
        }
        draft.joints[idx].armature = armature;
        draft.joints[idx].frictionloss = frictionloss;
    }
    if !r.is_eof() {
        return Err(AssemblyError::TrailingBytes);
    }
    Ok(())
}

pub(super) fn has_draft_nuclear(input: &DraftAssemblyInput) -> bool {
    input.parts.iter().any(|part| {
        part.nuclear_data.is_some()
            || part
                .initial
                .as_ref()
                .is_some_and(|init| init.fission_power.is_some())
    })
}

pub(super) fn encode_draft_nuclear(
    input: &DraftAssemblyInput,
    b: AssemblyBudget,
) -> Result<Vec<u8>, AssemblyError> {
    let mut w = Writer::new(b);
    let rows: Vec<(usize, &DraftPartDecl)> = input
        .parts
        .iter()
        .enumerate()
        .filter(|(_, part)| {
            part.nuclear_data.is_some()
                || part
                    .initial
                    .as_ref()
                    .is_some_and(|init| init.fission_power.is_some())
        })
        .collect();
    w.count(rows.len(), b.max_parts, "draft nuclear entries");
    for (idx, part) in rows {
        w.integer(idx as u64);
        w.tag(u8::from(part.nuclear_data.is_some()));
        if let Some(nuclear_data) = &part.nuclear_data {
            encode_material_ref(&mut w, nuclear_data);
        }
        let fission_power = part.initial.as_ref().and_then(|init| init.fission_power);
        w.tag(u8::from(fission_power.is_some()));
        if let Some(power) = fission_power {
            w.qty(power);
        }
    }
    w.finish()
}

pub(super) fn apply_draft_nuclear(
    bytes: &[u8],
    draft: &mut DraftAssemblyInput,
    b: AssemblyBudget,
) -> Result<(), AssemblyError> {
    let mut r = Reader::new(bytes, b)?;
    let n_rows = r.count(b.max_parts, "draft nuclear entries")?;
    if n_rows == 0 {
        return Err(r.fail("empty draft-nuclear extension section"));
    }
    let mut prev_idx: Option<usize> = None;
    for _ in 0..n_rows {
        let idx = usize::try_from(r.integer()?).map_err(|_| r.fail("draft nuclear part index"))?;
        if idx >= draft.parts.len() {
            return Err(r.fail("draft nuclear part index out of bounds"));
        }
        if let Some(prev) = prev_idx
            && idx <= prev
        {
            return Err(r.fail("draft nuclear entries must be strictly sorted and unique"));
        }
        prev_idx = Some(idx);
        let has_card = r.boolean()?;
        let nuclear_data = if has_card {
            Some(decode_material_ref(&mut r)?)
        } else {
            None
        };
        let has_power = r.boolean()?;
        let fission_power = if has_power { Some(r.qty()?) } else { None };
        if !has_card && !has_power {
            return Err(r.fail("draft nuclear entry must carry nuclear_data or fission_power"));
        }
        let part = &mut draft.parts[idx];
        part.nuclear_data = nuclear_data;
        if let Some(power) = fission_power {
            let Some(init) = part.initial.as_mut() else {
                return Err(r.fail("draft nuclear fission_power requires part initial state"));
            };
            init.fission_power = Some(power);
        }
    }
    if !r.is_eof() {
        return Err(AssemblyError::TrailingBytes);
    }
    Ok(())
}

fn write_environment(w: &mut Writer, env: &DraftEnvironment) {
    for g in env.base.gravity {
        w.qty(g);
    }
    w.qty(env.base.ambient_temperature);
    w.qty(env.base.ambient_pressure);
    w.tag(u8::from(env.base.relative_humidity.is_some()));
    if let Some(rh) = env.base.relative_humidity {
        w.qty(rh);
    }
    w.maybe_text(env.base.fluid_medium.as_deref());
    for b in env.magnetic_field {
        w.qty(b);
    }
    w.float(env.relative_humidity);
    w.count(
        env.gas_composition.len(),
        w.budget.max_nested_items,
        "gas composition",
    );
    for c in &env.gas_composition {
        w.text(&c.species);
        w.float(c.mole_fraction);
    }
}

fn read_environment(r: &mut Reader<'_>) -> Result<DraftEnvironment, AssemblyError> {
    let gravity = [r.qty()?, r.qty()?, r.qty()?];
    let ambient_temperature = r.qty()?;
    let ambient_pressure = r.qty()?;
    let base_rh = if r.boolean()? { Some(r.qty()?) } else { None };
    let fluid_medium = r.maybe_text()?;
    let magnetic_field = [r.qty()?, r.qty()?, r.qty()?];
    let relative_humidity = r.float()?;
    let n_gas = r.count(r.budget.max_nested_items, "gas composition")?;
    let mut gas_composition = Vec::with_capacity(n_gas);
    for _ in 0..n_gas {
        gas_composition.push(GasComponent {
            species: r.text()?,
            mole_fraction: r.float()?,
        });
    }
    Ok(DraftEnvironment {
        base: Environment {
            gravity,
            ambient_temperature,
            ambient_pressure,
            relative_humidity: base_rh,
            fluid_medium,
        },
        magnetic_field,
        relative_humidity,
        gas_composition,
        wind: None,
    })
}

fn write_time_plan(w: &mut Writer, tp: &TimePlan) {
    w.qty(tp.horizon);
    match &tp.step_policy {
        StepPolicy::Fixed { dt } => {
            w.tag(0);
            w.qty(*dt);
        }
        StepPolicy::Adaptive {
            dt_initial,
            dt_min,
            dt_max,
            relative_tol,
            order,
        } => {
            w.tag(1);
            w.qty(*dt_initial);
            w.qty(*dt_min);
            w.qty(*dt_max);
            w.float(*relative_tol);
            w.tag(*order);
        }
    }
    w.qty(tp.default_sample_rate);
    w.tag(match tp.scheme {
        TimeScheme::Explicit => 0,
        TimeScheme::BackwardEuler => 1,
        TimeScheme::Sdirk2 => 2,
    });
}

fn read_time_plan(r: &mut Reader<'_>) -> Result<TimePlan, AssemblyError> {
    let horizon = r.qty()?;
    let step_policy = match r.tag()? {
        0 => StepPolicy::Fixed { dt: r.qty()? },
        1 => StepPolicy::Adaptive {
            dt_initial: r.qty()?,
            dt_min: r.qty()?,
            dt_max: r.qty()?,
            relative_tol: r.float()?,
            order: r.tag()?,
        },
        _ => return Err(r.fail("step policy tag")),
    };
    let default_sample_rate = r.qty()?;
    let scheme = match r.tag()? {
        0 => TimeScheme::Explicit,
        1 => TimeScheme::BackwardEuler,
        2 => TimeScheme::Sdirk2,
        _ => return Err(r.fail("time scheme tag")),
    };
    Ok(TimePlan {
        horizon,
        step_policy,
        default_sample_rate,
        scheme,
    })
}

fn write_part(w: &mut Writer, p: &DraftPartDecl) {
    w.text(&p.name);
    w.entity(p.entity);
    w.tag(match p.kind {
        DraftPartKind::String => 0,
        DraftPartKind::Shell => 1,
        DraftPartKind::Solid => 2,
        DraftPartKind::Duct => 3,
        DraftPartKind::Cavity => 4,
        DraftPartKind::ValvePattern => 5,
        DraftPartKind::DrivenBody => 6,
        DraftPartKind::RigidBody => 7,
        DraftPartKind::FlexibleBody => 8,
        DraftPartKind::SpringBeam => 9,
        DraftPartKind::Frame2d => 10,
    });
    match &p.geometry {
        DraftGeometrySource::Standard(gs) => {
            w.tag(0);
            encode_geometry_source(w, gs);
        }
        DraftGeometrySource::Gear(g) => {
            w.tag(1);
            w.integer(u64::from(g.teeth));
            w.qty(g.module);
            w.qty(g.face_width);
            w.qty(g.pressure_angle);
            w.float(g.profile_shift);
            w.qty(g.bore_radius);
            w.tag(u8::from(g.tip_relief.is_some()));
            if let Some(tr) = g.tip_relief {
                w.qty(tr);
            }
            w.tag(u8::from(g.tip_relief_start.is_some()));
            if let Some(trs) = g.tip_relief_start {
                w.float(trs);
            }
            w.tag(u8::from(g.profile_crowning.is_some()));
            if let Some(pc) = g.profile_crowning {
                w.qty(pc);
            }
        }
        DraftGeometrySource::SpiralSpring(s) => {
            w.tag(2);
            w.qty(s.inner_radius);
            w.qty(s.outer_radius);
            w.float(s.turns);
            w.qty(s.blade_thickness);
            w.qty(s.blade_height);
        }
        DraftGeometrySource::TensionedDisk(d) => {
            w.tag(3);
            w.qty(d.radius);
            w.qty(d.thickness);
            w.qty(d.tension);
            w.integer(u64::from(d.radial_intervals));
            w.integer(u64::from(d.azimuths));
        }
        DraftGeometrySource::Primitive(prim) => {
            w.tag(4);
            match prim {
                PrimitiveShape::Box { lx, ly, lz } => {
                    w.tag(0);
                    w.qty(*lx);
                    w.qty(*ly);
                    w.qty(*lz);
                }
                PrimitiveShape::Cylinder { radius, height } => {
                    w.tag(1);
                    w.qty(*radius);
                    w.qty(*height);
                }
                PrimitiveShape::Sphere { radius } => {
                    w.tag(2);
                    w.qty(*radius);
                }
                PrimitiveShape::Tube {
                    inner_radius,
                    outer_radius,
                    length,
                } => {
                    w.tag(3);
                    w.qty(*inner_radius);
                    w.qty(*outer_radius);
                    w.qty(*length);
                }
                PrimitiveShape::Planform {
                    span,
                    root_chord,
                    tip_chord,
                    sweep,
                    dihedral,
                    twist,
                    camber,
                    section,
                } => {
                    w.tag(4);
                    w.qty(*span);
                    w.qty(*root_chord);
                    w.qty(*tip_chord);
                    w.qty(*sweep);
                    w.qty(*dihedral);
                    w.qty(*twist);
                    w.qty(*camber);
                    encode_material_ref(w, section);
                }
                PrimitiveShape::Rotor {
                    radius,
                    hub_radius,
                    blades,
                    chord,
                    twist,
                    section,
                } => {
                    w.tag(5);
                    w.qty(*radius);
                    w.qty(*hub_radius);
                    w.integer(u64::from(*blades));
                    w.count(chord.len(), w.budget.max_nested_items, "rotor chord stations");
                    for (r, c) in chord {
                        w.qty(*r);
                        w.qty(*c);
                    }
                    w.count(twist.len(), w.budget.max_nested_items, "rotor twist stations");
                    for (r, theta) in twist {
                        w.qty(*r);
                        w.qty(*theta);
                    }
                    encode_material_ref(w, section);
                }
            }
        }
        DraftGeometrySource::Frame2d(f) => {
            w.tag(5);
            w.count(f.nodes.len(), w.budget.max_nested_items, "frame2d nodes");
            for &[x, y] in &f.nodes {
                w.qty(x);
                w.qty(y);
            }
            w.count(f.members.len(), w.budget.max_nested_items, "frame2d members");
            for m in &f.members {
                w.integer(u64::from(m.node_i));
                w.integer(u64::from(m.node_j));
                w.qty(m.area);
                w.qty(m.inertia);
                w.qty(m.outer_fiber);
            }
            w.count(f.supports.len(), w.budget.max_nested_items, "frame2d supports");
            for s in &f.supports {
                w.integer(u64::from(s.node));
                let mask = u8::from(s.fixed[0])
                    | (u8::from(s.fixed[1]) << 1)
                    | (u8::from(s.fixed[2]) << 2);
                w.tag(mask);
            }
            w.count(f.loads.len(), w.budget.max_nested_items, "frame2d loads");
            for l in &f.loads {
                w.integer(u64::from(l.node));
                w.qty(l.fx);
                w.qty(l.fy);
                w.qty(l.mz);
            }
            w.count(f.nodal_masses.len(), w.budget.max_nested_items, "frame2d nodal masses");
            for nm in &f.nodal_masses {
                w.integer(u64::from(nm.node));
                w.qty(nm.mass);
            }
            w.tag(u8::from(f.allowable_stress.is_some()));
            if let Some(lim) = f.allowable_stress {
                w.qty(lim);
            }
            w.tag(match f.kinematics {
                Frame2dKinematics::Linear => 0,
                Frame2dKinematics::Corotational => 1,
            });
            match f.mode {
                Frame2dModeDecl::Static { load_steps } => {
                    w.tag(0);
                    w.integer(u64::from(load_steps));
                }
                Frame2dModeDecl::Dynamic {
                    rayleigh_a0,
                    rayleigh_a1,
                    ground_dir,
                } => {
                    w.tag(1);
                    w.qty(rayleigh_a0);
                    w.qty(rayleigh_a1);
                    w.float(ground_dir[0]);
                    w.float(ground_dir[1]);
                }
            }
        }
    }
    w.count(p.materials.len(), w.budget.max_nested_items, "materials");
    for m in &p.materials {
        encode_material_ref(w, m);
    }
    w.count(p.physics.len(), w.budget.max_nested_items, "physics domains");
    for dom in &p.physics {
        w.tag(match dom {
            PhysicsDomain::Mechanics => 0,
            PhysicsDomain::Acoustics => 1,
            PhysicsDomain::Thermal => 2,
            PhysicsDomain::Fluid => 3,
            PhysicsDomain::Electromagnetics => 4,
            PhysicsDomain::Tribology => 5,
            PhysicsDomain::Chemistry => 6,
            PhysicsDomain::Nuclear => 7,
            PhysicsDomain::Aerodynamics => 8,
        });
    }
    write_fidelity(w, &p.fidelity);
    w.count(
        p.uncertainty.len(),
        w.budget.max_nested_items,
        "uncertainty bounds",
    );
    for b in &p.uncertainty {
        w.bound(b);
    }
    w.tag(u8::from(p.initial.is_some()));
    if let Some(init) = &p.initial {
        for q in init.position {
            w.qty(q);
        }
        for q in init.orientation {
            w.float(q);
        }
        for q in init.linear_velocity {
            w.qty(q);
        }
        for q in init.angular_velocity {
            w.qty(q);
        }
        w.tag(u8::from(init.temperature.is_some()));
        if let Some(t) = init.temperature {
            w.qty(t);
        }
    }
}

fn read_part(r: &mut Reader<'_>) -> Result<DraftPartDecl, AssemblyError> {
    let name = r.text()?;
    let entity = r.entity()?;
    let kind = match r.tag()? {
        0 => DraftPartKind::String,
        1 => DraftPartKind::Shell,
        2 => DraftPartKind::Solid,
        3 => DraftPartKind::Duct,
        4 => DraftPartKind::Cavity,
        5 => DraftPartKind::ValvePattern,
        6 => DraftPartKind::DrivenBody,
        7 => DraftPartKind::RigidBody,
        8 => DraftPartKind::FlexibleBody,
        9 => DraftPartKind::SpringBeam,
        10 => DraftPartKind::Frame2d,
        _ => return Err(r.fail("draft part kind")),
    };
    let geometry = match r.tag()? {
        0 => DraftGeometrySource::Standard(decode_geometry_source(r)?),
        1 => DraftGeometrySource::Gear(GearGenerator {
            teeth: u32_value(r)?,
            module: r.qty()?,
            face_width: r.qty()?,
            pressure_angle: r.qty()?,
            profile_shift: r.float()?,
            bore_radius: r.qty()?,
            tip_relief: if r.boolean()? { Some(r.qty()?) } else { None },
            tip_relief_start: if r.boolean()? { Some(r.float()?) } else { None },
            profile_crowning: if r.boolean()? { Some(r.qty()?) } else { None },
        }),
        2 => DraftGeometrySource::SpiralSpring(SpiralSpringGenerator {
            inner_radius: r.qty()?,
            outer_radius: r.qty()?,
            turns: r.float()?,
            blade_thickness: r.qty()?,
            blade_height: r.qty()?,
        }),
        3 => DraftGeometrySource::TensionedDisk(TensionedDiskGenerator {
            radius: r.qty()?,
            thickness: r.qty()?,
            tension: r.qty()?,
            radial_intervals: u32_value(r)?,
            azimuths: u32_value(r)?,
        }),
        4 => DraftGeometrySource::Primitive(match r.tag()? {
            0 => PrimitiveShape::Box {
                lx: r.qty()?,
                ly: r.qty()?,
                lz: r.qty()?,
            },
            1 => PrimitiveShape::Cylinder {
                radius: r.qty()?,
                height: r.qty()?,
            },
            2 => PrimitiveShape::Sphere { radius: r.qty()? },
            3 => PrimitiveShape::Tube {
                inner_radius: r.qty()?,
                outer_radius: r.qty()?,
                length: r.qty()?,
            },
            4 => PrimitiveShape::Planform {
                span: r.qty()?,
                root_chord: r.qty()?,
                tip_chord: r.qty()?,
                sweep: r.qty()?,
                dihedral: r.qty()?,
                twist: r.qty()?,
                camber: r.qty()?,
                section: decode_material_ref(r)?,
            },
            5 => {
                let radius = r.qty()?;
                let hub_radius = r.qty()?;
                let blades = u32_value(r)?;
                let n_chord = r.count(r.budget.max_nested_items, "rotor chord stations")?;
                let mut chord = Vec::with_capacity(n_chord);
                for _ in 0..n_chord {
                    chord.push((r.qty()?, r.qty()?));
                }
                let n_twist = r.count(r.budget.max_nested_items, "rotor twist stations")?;
                let mut twist = Vec::with_capacity(n_twist);
                for _ in 0..n_twist {
                    twist.push((r.qty()?, r.qty()?));
                }
                let section = decode_material_ref(r)?;
                PrimitiveShape::Rotor {
                    radius,
                    hub_radius,
                    blades,
                    chord,
                    twist,
                    section,
                }
            }
            _ => return Err(r.fail("primitive shape tag")),
        }),
        5 => {
            let n_nodes = r.count(r.budget.max_nested_items, "frame2d nodes")?;
            let mut nodes = Vec::with_capacity(n_nodes);
            for _ in 0..n_nodes {
                nodes.push([r.qty()?, r.qty()?]);
            }
            let n_members = r.count(r.budget.max_nested_items, "frame2d members")?;
            let mut members = Vec::with_capacity(n_members);
            for _ in 0..n_members {
                members.push(Frame2dMemberDecl {
                    node_i: u32_value(r)?,
                    node_j: u32_value(r)?,
                    area: r.qty()?,
                    inertia: r.qty()?,
                    outer_fiber: r.qty()?,
                });
            }
            let n_supports = r.count(r.budget.max_nested_items, "frame2d supports")?;
            let mut supports = Vec::with_capacity(n_supports);
            for _ in 0..n_supports {
                let node = u32_value(r)?;
                let mask = r.tag()?;
                if mask > 7 {
                    return Err(r.fail("frame2d support mask"));
                }
                supports.push(Frame2dSupportDecl {
                    node,
                    fixed: [(mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0],
                });
            }
            let n_loads = r.count(r.budget.max_nested_items, "frame2d loads")?;
            let mut loads = Vec::with_capacity(n_loads);
            for _ in 0..n_loads {
                loads.push(Frame2dLoadDecl {
                    node: u32_value(r)?,
                    fx: r.qty()?,
                    fy: r.qty()?,
                    mz: r.qty()?,
                });
            }
            let n_masses = r.count(r.budget.max_nested_items, "frame2d nodal masses")?;
            let mut nodal_masses = Vec::with_capacity(n_masses);
            for _ in 0..n_masses {
                nodal_masses.push(Frame2dNodalMassDecl {
                    node: u32_value(r)?,
                    mass: r.qty()?,
                });
            }
            let allowable_stress = if r.boolean()? { Some(r.qty()?) } else { None };
            let kinematics = match r.tag()? {
                0 => Frame2dKinematics::Linear,
                1 => Frame2dKinematics::Corotational,
                _ => return Err(r.fail("frame2d kinematics tag")),
            };
            let mode = match r.tag()? {
                0 => Frame2dModeDecl::Static {
                    load_steps: u32_value(r)?,
                },
                1 => Frame2dModeDecl::Dynamic {
                    rayleigh_a0: r.qty()?,
                    rayleigh_a1: r.qty()?,
                    ground_dir: [r.float()?, r.float()?],
                },
                _ => return Err(r.fail("frame2d mode tag")),
            };
            DraftGeometrySource::Frame2d(Frame2dGenerator {
                nodes,
                members,
                supports,
                loads,
                nodal_masses,
                allowable_stress,
                kinematics,
                mode,
            })
        }
        _ => return Err(r.fail("draft geometry source tag")),
    };
    let n_mat = r.count(r.budget.max_nested_items, "materials")?;
    let mut materials = Vec::with_capacity(n_mat);
    for _ in 0..n_mat {
        materials.push(decode_material_ref(r)?);
    }
    let n_phys = r.count(r.budget.max_nested_items, "physics domains")?;
    let mut physics = BTreeSet::new();
    for _ in 0..n_phys {
        let dom = match r.tag()? {
            0 => PhysicsDomain::Mechanics,
            1 => PhysicsDomain::Acoustics,
            2 => PhysicsDomain::Thermal,
            3 => PhysicsDomain::Fluid,
            4 => PhysicsDomain::Electromagnetics,
            5 => PhysicsDomain::Tribology,
            6 => PhysicsDomain::Chemistry,
            7 => PhysicsDomain::Nuclear,
            8 => PhysicsDomain::Aerodynamics,
            _ => return Err(r.fail("physics domain tag")),
        };
        if !physics.insert(dom) {
            return Err(r.fail("duplicate physics domain"));
        }
    }
    let fidelity = read_fidelity(r)?;
    let n_unc = r.count(r.budget.max_nested_items, "uncertainty bounds")?;
    let mut uncertainty = Vec::with_capacity(n_unc);
    for _ in 0..n_unc {
        uncertainty.push(r.bound()?);
    }
    let initial = if r.boolean()? {
        let position = [r.qty()?, r.qty()?, r.qty()?];
        let orientation = [r.float()?, r.float()?, r.float()?, r.float()?];
        let linear_velocity = [r.qty()?, r.qty()?, r.qty()?];
        let angular_velocity = [r.qty()?, r.qty()?, r.qty()?];
        let temperature = if r.boolean()? { Some(r.qty()?) } else { None };
        Some(DraftInitialState {
            position,
            orientation,
            linear_velocity,
            angular_velocity,
            temperature,
            fission_power: None,
        })
    } else {
        None
    };
    Ok(DraftPartDecl {
        name,
        entity,
        kind,
        geometry,
        materials,
        physics,
        fidelity,
        uncertainty,
        initial,
        nuclear_data: None,
        gravcomp: None,
    })
}

fn write_fidelity(w: &mut Writer, f: &FidelityPolicy) {
    w.count(f.rungs.len(), w.budget.max_nested_items, "fidelity rungs");
    for rung in &f.rungs {
        match rung {
            FidelityRung::Lumped => w.tag(0),
            FidelityRung::Modal { mode_count } => {
                w.tag(1);
                w.integer(u64::from(*mode_count));
            }
            FidelityRung::ReducedOrder { basis_dim } => {
                w.tag(2);
                w.integer(u64::from(*basis_dim));
            }
            FidelityRung::OneDField { cells } => {
                w.tag(3);
                w.integer(u64::from(*cells));
            }
            FidelityRung::FiniteElement { order, h_target } => {
                w.tag(4);
                w.tag(*order);
                w.qty(*h_target);
            }
            FidelityRung::LatticeBoltzmann { dx } => {
                w.tag(5);
                w.qty(*dx);
            }
            FidelityRung::BoundaryElement { panels } => {
                w.tag(6);
                w.integer(u64::from(*panels));
            }
        }
    }
    w.float(f.error_budget.relative_tol);
    w.qty(f.error_budget.absolute_tol);
    w.tag(u8::from(f.error_budget.max_work_units.is_some()));
    if let Some(cap) = f.error_budget.max_work_units {
        w.integer(cap);
    }
}

fn read_fidelity(r: &mut Reader<'_>) -> Result<FidelityPolicy, AssemblyError> {
    let n_rungs = r.count(r.budget.max_nested_items, "fidelity rungs")?;
    let mut rungs = Vec::with_capacity(n_rungs);
    for _ in 0..n_rungs {
        let rung = match r.tag()? {
            0 => FidelityRung::Lumped,
            1 => FidelityRung::Modal {
                mode_count: u32_value(r)?,
            },
            2 => FidelityRung::ReducedOrder {
                basis_dim: u32_value(r)?,
            },
            3 => FidelityRung::OneDField {
                cells: u32_value(r)?,
            },
            4 => FidelityRung::FiniteElement {
                order: r.tag()?,
                h_target: r.qty()?,
            },
            5 => FidelityRung::LatticeBoltzmann { dx: r.qty()? },
            6 => FidelityRung::BoundaryElement {
                panels: u32_value(r)?,
            },
            _ => return Err(r.fail("fidelity rung tag")),
        };
        rungs.push(rung);
    }
    let relative_tol = r.float()?;
    let absolute_tol = r.qty()?;
    let max_work_units = if r.boolean()? {
        Some(r.integer()?)
    } else {
        None
    };
    Ok(FidelityPolicy {
        rungs,
        error_budget: FidelityErrorBudget {
            relative_tol,
            absolute_tol,
            max_work_units,
        },
    })
}

fn write_joint(w: &mut Writer, j: &JointDecl) {
    w.text(&j.name);
    w.entity(j.parent);
    w.entity(j.child);
    w.integer(u64::from(j.frame.0));
    w.tag(match j.kind {
        JointKind::Fixed => 0,
        JointKind::Revolute => 1,
        JointKind::Prismatic => 2,
        JointKind::Helical => 3,
        JointKind::Free => 4,
        JointKind::Ball => 5,
    });
    for a in j.axis {
        w.float(a);
    }
    w.tag(u8::from(j.pitch.is_some()));
    if let Some(p) = j.pitch {
        w.qty(p);
    }
    w.tag(u8::from(j.limits.is_some()));
    if let Some(lim) = &j.limits {
        w.qty(lim.lower);
        w.qty(lim.upper);
    }
    w.tag(u8::from(j.damping.is_some()));
    if let Some(d) = j.damping {
        w.qty(d);
    }
    w.tag(u8::from(j.stiffness.is_some()));
    if let Some(s) = j.stiffness {
        w.qty(s);
    }
    w.maybe_entity(j.spring);
    w.tag(u8::from(j.rest.is_some()));
    if let Some(rest) = j.rest {
        w.qty(rest);
    }
}

fn read_joint(r: &mut Reader<'_>) -> Result<JointDecl, AssemblyError> {
    let name = r.text()?;
    let parent = r.entity()?;
    let child = r.entity()?;
    let frame = FrameId(u32_value(r)?);
    let kind = match r.tag()? {
        0 => JointKind::Fixed,
        1 => JointKind::Revolute,
        2 => JointKind::Prismatic,
        3 => JointKind::Helical,
        4 => JointKind::Free,
        5 => JointKind::Ball,
        _ => return Err(r.fail("joint kind tag")),
    };
    let axis = [r.float()?, r.float()?, r.float()?];
    let pitch = if r.boolean()? { Some(r.qty()?) } else { None };
    let limits = if r.boolean()? {
        Some(JointLimits {
            lower: r.qty()?,
            upper: r.qty()?,
        })
    } else {
        None
    };
    let damping = if r.boolean()? { Some(r.qty()?) } else { None };
    let stiffness = if r.boolean()? { Some(r.qty()?) } else { None };
    let spring = r.maybe_entity()?;
    let rest = if r.boolean()? { Some(r.qty()?) } else { None };
    Ok(JointDecl {
        name,
        parent,
        child,
        frame,
        kind,
        axis,
        pitch,
        limits,
        damping,
        stiffness,
        spring,
        rest,
        armature: None,
        frictionloss: None,
    })
}

fn write_gear_mesh(w: &mut Writer, g: &GearMeshDecl) {
    w.text(&g.name);
    w.entity(g.driver);
    w.entity(g.driven);
    w.integer(u64::from(g.teeth_driver));
    w.integer(u64::from(g.teeth_driven));
    w.qty(g.pressure_angle);
    w.qty(g.center_distance);
    w.tag(u8::from(g.backlash.is_some()));
    if let Some(bl) = g.backlash {
        w.qty(bl);
    }
    w.tag(u8::from(g.mesh_card.is_some()));
    if let Some(mc) = g.mesh_card {
        w.hash(mc);
    }
}

fn read_gear_mesh(r: &mut Reader<'_>) -> Result<GearMeshDecl, AssemblyError> {
    Ok(GearMeshDecl {
        name: r.text()?,
        driver: r.entity()?,
        driven: r.entity()?,
        teeth_driver: u32_value(r)?,
        teeth_driven: u32_value(r)?,
        pressure_angle: r.qty()?,
        center_distance: r.qty()?,
        backlash: if r.boolean()? { Some(r.qty()?) } else { None },
        mesh_card: if r.boolean()? { Some(r.hash()?) } else { None },
    })
}

fn write_third_body(w: &mut Writer, tb: &ThirdBodyDecl) {
    w.hash(tb.material_card);
    w.qty(tb.film_thickness);
    w.parameters(&tb.query_point);
}

fn read_third_body(r: &mut Reader<'_>) -> Result<ThirdBodyDecl, AssemblyError> {
    Ok(ThirdBodyDecl {
        material_card: r.hash()?,
        film_thickness: r.qty()?,
        query_point: r.parameters()?,
    })
}

fn write_opt_third_body(w: &mut Writer, tb: &Option<ThirdBodyDecl>) {
    w.tag(u8::from(tb.is_some()));
    if let Some(t) = tb {
        write_third_body(w, t);
    }
}

fn read_opt_third_body(r: &mut Reader<'_>) -> Result<Option<ThirdBodyDecl>, AssemblyError> {
    if r.boolean()? {
        Ok(Some(read_third_body(r)?))
    } else {
        Ok(None)
    }
}

fn write_interface(w: &mut Writer, i: &DraftInterfaceDecl) {
    w.text(&i.name);
    w.entity(i.entity);
    w.entity(i.feature_a);
    w.entity(i.feature_b);
    match &i.kind {
        DraftInterfaceKind::PowerPort { schema } => {
            w.tag(0);
            w.hash(*schema);
        }
        DraftInterfaceKind::MechanicalContact {
            law_card,
            third_body,
            state,
        } => {
            w.tag(1);
            w.hash(*law_card);
            write_opt_third_body(w, third_body);
            w.parameters(state);
        }
        DraftInterfaceKind::Glue { law_card } => {
            w.tag(2);
            w.hash(*law_card);
        }
        DraftInterfaceKind::ThermalContact {
            law_card,
            third_body,
            state,
        } => {
            w.tag(3);
            w.hash(*law_card);
            write_opt_third_body(w, third_body);
            w.parameters(state);
        }
        DraftInterfaceKind::ElectricalContact {
            law_card,
            third_body,
            state,
        } => {
            w.tag(4);
            w.hash(*law_card);
            write_opt_third_body(w, third_body);
            w.parameters(state);
        }
        DraftInterfaceKind::HeatRoute { state } => {
            w.tag(5);
            w.parameters(state);
        }
        DraftInterfaceKind::ShearFilm { third_body, state } => {
            w.tag(6);
            write_third_body(w, third_body);
            w.parameters(state);
        }
        DraftInterfaceKind::TemperatureSource => w.tag(7),
        DraftInterfaceKind::PistonFace { state } => {
            w.tag(8);
            w.parameters(state);
        }
        DraftInterfaceKind::HertzContact { state } => {
            w.tag(9);
            w.parameters(state);
        }
        DraftInterfaceKind::Rope { rope, state } => {
            w.tag(10);
            encode_material_ref(w, rope);
            w.parameters(state);
        }
        DraftInterfaceKind::Latch => w.tag(11),
        DraftInterfaceKind::NormalLoad => w.tag(12),
    }
}

fn read_interface(r: &mut Reader<'_>) -> Result<DraftInterfaceDecl, AssemblyError> {
    let name = r.text()?;
    let entity = r.entity()?;
    let feature_a = r.entity()?;
    let feature_b = r.entity()?;
    let kind = match r.tag()? {
        0 => DraftInterfaceKind::PowerPort { schema: r.hash()? },
        1 => DraftInterfaceKind::MechanicalContact {
            law_card: r.hash()?,
            third_body: read_opt_third_body(r)?,
            state: r.parameters()?,
        },
        2 => DraftInterfaceKind::Glue {
            law_card: r.hash()?,
        },
        3 => DraftInterfaceKind::ThermalContact {
            law_card: r.hash()?,
            third_body: read_opt_third_body(r)?,
            state: r.parameters()?,
        },
        4 => DraftInterfaceKind::ElectricalContact {
            law_card: r.hash()?,
            third_body: read_opt_third_body(r)?,
            state: r.parameters()?,
        },
        5 => DraftInterfaceKind::HeatRoute {
            state: r.parameters()?,
        },
        6 => DraftInterfaceKind::ShearFilm {
            third_body: read_third_body(r)?,
            state: r.parameters()?,
        },
        7 => DraftInterfaceKind::TemperatureSource,
        8 => DraftInterfaceKind::PistonFace {
            state: r.parameters()?,
        },
        9 => DraftInterfaceKind::HertzContact {
            state: r.parameters()?,
        },
        10 => DraftInterfaceKind::Rope {
            rope: decode_material_ref(r)?,
            state: r.parameters()?,
        },
        11 => DraftInterfaceKind::Latch,
        12 => DraftInterfaceKind::NormalLoad,
        _ => return Err(r.fail("draft interface kind tag")),
    };
    Ok(DraftInterfaceDecl {
        name,
        entity,
        feature_a,
        feature_b,
        kind,
    })
}

fn write_source(w: &mut Writer, s: &SourceDecl) {
    w.text(&s.name);
    match &s.target {
        SourceTarget::Port { entity, port } => {
            w.tag(0);
            w.entity(*entity);
            w.text(port);
        }
        SourceTarget::Parameter(path) => {
            w.tag(1);
            w.entity(path.entity);
            w.key(&path.parameter);
        }
    }
    match &s.history {
        TimeHistory::Constant(q) => {
            w.tag(0);
            w.qty(*q);
        }
        TimeHistory::Harmonic {
            amplitude,
            frequency,
            phase,
            offset,
        } => {
            w.tag(1);
            w.qty(*amplitude);
            w.qty(*frequency);
            w.qty(*phase);
            w.qty(*offset);
        }
        TimeHistory::PiecewiseLinear { knots } => {
            w.tag(2);
            w.count(knots.len(), w.budget.max_nested_items, "time history knots");
            for (t, v) in knots {
                w.qty(*t);
                w.qty(*v);
            }
        }
        TimeHistory::Step {
            t_switch,
            before,
            after,
        } => {
            w.tag(3);
            w.qty(*t_switch);
            w.qty(*before);
            w.qty(*after);
        }
    }
}

fn read_source(r: &mut Reader<'_>) -> Result<SourceDecl, AssemblyError> {
    let name = r.text()?;
    let target = match r.tag()? {
        0 => SourceTarget::Port {
            entity: r.entity()?,
            port: r.text()?,
        },
        1 => SourceTarget::Parameter(ParameterPath {
            entity: r.entity()?,
            parameter: r.key()?,
        }),
        _ => return Err(r.fail("source target tag")),
    };
    let history = match r.tag()? {
        0 => TimeHistory::Constant(r.qty()?),
        1 => TimeHistory::Harmonic {
            amplitude: r.qty()?,
            frequency: r.qty()?,
            phase: r.qty()?,
            offset: r.qty()?,
        },
        2 => {
            let n = r.count(r.budget.max_nested_items, "time history knots")?;
            let mut knots = Vec::with_capacity(n);
            for _ in 0..n {
                knots.push((r.qty()?, r.qty()?));
            }
            TimeHistory::PiecewiseLinear { knots }
        }
        3 => TimeHistory::Step {
            t_switch: r.qty()?,
            before: r.qty()?,
            after: r.qty()?,
        },
        _ => return Err(r.fail("time history tag")),
    };
    Ok(SourceDecl {
        name,
        target,
        history,
    })
}

fn write_controller(w: &mut Writer, c: &ControllerDecl) {
    w.text(&c.name);
    w.count(
        c.sensor_ports.len(),
        w.budget.max_nested_items,
        "controller sensors",
    );
    for (ent, port) in &c.sensor_ports {
        w.entity(*ent);
        w.text(port);
    }
    w.entity(c.actuator_port.0);
    w.text(&c.actuator_port.1);
    w.qty(c.sample_rate);
    match &c.law {
        ControllerLaw::Pid {
            kp,
            ki,
            kd,
            setpoint,
        } => {
            w.tag(0);
            w.qty(*kp);
            w.qty(*ki);
            w.qty(*kd);
            w.qty(*setpoint);
        }
        ControllerLaw::LookupTable { breakpoints } => {
            w.tag(1);
            w.count(
                breakpoints.len(),
                w.budget.max_nested_items,
                "controller breakpoints",
            );
            for (x, y) in breakpoints {
                w.qty(*x);
                w.qty(*y);
            }
        }
        ControllerLaw::CardBacked { law_card, params } => {
            w.tag(2);
            w.hash(*law_card);
            w.parameters(params);
        }
    }
}

fn read_controller(r: &mut Reader<'_>) -> Result<ControllerDecl, AssemblyError> {
    let name = r.text()?;
    let n_sens = r.count(r.budget.max_nested_items, "controller sensors")?;
    let mut sensor_ports = Vec::with_capacity(n_sens);
    for _ in 0..n_sens {
        sensor_ports.push((r.entity()?, r.text()?));
    }
    let actuator_port = (r.entity()?, r.text()?);
    let sample_rate = r.qty()?;
    let law = match r.tag()? {
        0 => ControllerLaw::Pid {
            kp: r.qty()?,
            ki: r.qty()?,
            kd: r.qty()?,
            setpoint: r.qty()?,
        },
        1 => {
            let n = r.count(r.budget.max_nested_items, "controller breakpoints")?;
            let mut breakpoints = Vec::with_capacity(n);
            for _ in 0..n {
                breakpoints.push((r.qty()?, r.qty()?));
            }
            ControllerLaw::LookupTable { breakpoints }
        }
        2 => ControllerLaw::CardBacked {
            law_card: r.hash()?,
            params: r.parameters()?,
        },
        _ => return Err(r.fail("controller law tag")),
    };
    Ok(ControllerDecl {
        name,
        sensor_ports,
        actuator_port,
        sample_rate,
        law,
    })
}

fn write_probe(w: &mut Writer, p: &ProbeDecl) {
    w.text(&p.name);
    w.integer(u64::from(p.frame.0));
    w.qty(p.sample_rate);
    match &p.kind {
        ProbeKind::Microphone {
            target,
            position,
            aim_direction,
            pattern,
        } => {
            w.tag(0);
            w.entity(*target);
            for q in *position {
                w.qty(q);
            }
            for a in *aim_direction {
                w.float(a);
            }
            w.tag(match pattern {
                MicrophonePattern::Omnidirectional => 0,
                MicrophonePattern::Cardioid => 1,
                MicrophonePattern::FigureEight => 2,
                MicrophonePattern::Supercardioid => 3,
            });
        }
        ProbeKind::Thermocouple {
            location,
            position,
            time_constant,
        } => {
            w.tag(1);
            w.entity(*location);
            for q in *position {
                w.qty(q);
            }
            w.tag(u8::from(time_constant.is_some()));
            if let Some(tau) = time_constant {
                w.qty(*tau);
            }
        }
        ProbeKind::Timing {
            target,
            threshold,
            edge,
        } => {
            w.tag(2);
            w.entity(*target);
            w.qty(*threshold);
            w.tag(match edge {
                TimingEdge::Rising => 0,
                TimingEdge::Falling => 1,
                TimingEdge::Both => 2,
            });
        }
        ProbeKind::StrainGauge {
            target,
            position,
            gauge_direction,
        } => {
            w.tag(3);
            w.entity(*target);
            for q in *position {
                w.qty(q);
            }
            for d in *gauge_direction {
                w.float(d);
            }
        }
        ProbeKind::FieldQuantity {
            target,
            position,
            quantity,
        } => {
            w.tag(4);
            w.entity(*target);
            for q in *position {
                w.qty(q);
            }
            w.key(quantity);
        }
    }
}

fn read_probe(r: &mut Reader<'_>) -> Result<ProbeDecl, AssemblyError> {
    let name = r.text()?;
    let frame = FrameId(u32_value(r)?);
    let sample_rate = r.qty()?;
    let kind = match r.tag()? {
        0 => {
            let target = r.entity()?;
            let position = [r.qty()?, r.qty()?, r.qty()?];
            let aim_direction = [r.float()?, r.float()?, r.float()?];
            let pattern = match r.tag()? {
                0 => MicrophonePattern::Omnidirectional,
                1 => MicrophonePattern::Cardioid,
                2 => MicrophonePattern::FigureEight,
                3 => MicrophonePattern::Supercardioid,
                _ => return Err(r.fail("microphone pattern tag")),
            };
            ProbeKind::Microphone {
                target,
                position,
                aim_direction,
                pattern,
            }
        }
        1 => {
            let location = r.entity()?;
            let position = [r.qty()?, r.qty()?, r.qty()?];
            let time_constant = if r.boolean()? { Some(r.qty()?) } else { None };
            ProbeKind::Thermocouple {
                location,
                position,
                time_constant,
            }
        }
        2 => {
            let target = r.entity()?;
            let threshold = r.qty()?;
            let edge = match r.tag()? {
                0 => TimingEdge::Rising,
                1 => TimingEdge::Falling,
                2 => TimingEdge::Both,
                _ => return Err(r.fail("timing edge tag")),
            };
            ProbeKind::Timing {
                target,
                threshold,
                edge,
            }
        }
        3 => ProbeKind::StrainGauge {
            target: r.entity()?,
            position: [r.qty()?, r.qty()?, r.qty()?],
            gauge_direction: [r.float()?, r.float()?, r.float()?],
        },
        4 => ProbeKind::FieldQuantity {
            target: r.entity()?,
            position: [r.qty()?, r.qty()?, r.qty()?],
            quantity: r.key()?,
        },
        _ => return Err(r.fail("probe kind tag")),
    };
    Ok(ProbeDecl {
        name,
        frame,
        sample_rate,
        kind,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::DEFAULT_ASSEMBLY_BUDGET;
    use crate::{EntityCatalog, EntityDeclaration};
    use fs_qty::{Dims, QtyAny};

    #[test]
    fn joint_wire_tags_are_stable_and_free_appends_tag_four() {
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("test-fixture:joint-tags"))
            .unwrap();
        let child = catalog
            .declare(EntityDeclaration::part(root, "body"))
            .unwrap();
        for (kind, tag) in [
            (JointKind::Fixed, 0),
            (JointKind::Revolute, 1),
            (JointKind::Prismatic, 2),
            (JointKind::Helical, 3),
            (JointKind::Free, 4),
            (JointKind::Ball, 5),
        ] {
            let joint = JointDecl {
                name: "mount".to_owned(),
                parent: root,
                child,
                frame: FrameId(0),
                kind,
                axis: if matches!(kind, JointKind::Free | JointKind::Ball) {
                    [0.0; 3]
                } else {
                    [0.0, 0.0, 1.0]
                },
                pitch: (kind == JointKind::Helical)
                    .then_some(QtyAny::new(0.1, Dims([1, 0, 0, 0, 0, 0]))),
                limits: None,
                damping: None,
                stiffness: None,
                spring: None,
                rest: None,
                armature: None,
                frictionloss: None,
            };
            let mut writer = Writer::new(DEFAULT_ASSEMBLY_BUDGET);
            write_joint(&mut writer, &joint);
            let bytes = writer.finish().unwrap();
            let mut reader = Reader::new(&bytes, DEFAULT_ASSEMBLY_BUDGET).unwrap();
            assert_eq!(reader.text().unwrap(), joint.name);
            assert_eq!(reader.entity().unwrap(), root);
            assert_eq!(reader.entity().unwrap(), child);
            assert_eq!(reader.integer().unwrap(), 0);
            assert_eq!(reader.tag().unwrap(), tag);
            let mut reader = Reader::new(&bytes, DEFAULT_ASSEMBLY_BUDGET).unwrap();
            assert_eq!(read_joint(&mut reader).unwrap(), joint);
            assert!(reader.is_eof());
        }
    }
}
