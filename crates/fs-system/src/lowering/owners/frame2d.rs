//! Planar structural frame/truss owner lowering (`PartLoweringKey(Frame2d, {Mechanics}, FiniteElement)`),
//! lowering a `Frame2dGenerator` part onto [`fs_solid::frame2d::component::Frame2dComponent`]
//! (`frankensim-rc-1109-root-3gc12.29.67`, shared with `.29.14`).
//!
//! Material properties (`density`, `young_modulus`) are queried from the part's declared
//! material card through `fs-matdb` — never hardcoded. Member geometry (`area`, `inertia`,
//! `outer_fiber`), nodal coordinates, supports, lumped masses, and loads come directly
//! from `DraftGeometrySource::Frame2d`.

#![deny(unsafe_code)]

use fs_matdb::MaterialCard;
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, Frame2dKinematics, Frame2dModeDecl, PhysicsDomain,
};
use fs_solid::frame2d::component::{
    Frame2dComponent, Frame2dComponentMode, Frame2dComponentSpec, Frame2dComponentState,
    Frame2dMemberSpec, Frame2dSupportSpec,
};
use fs_solid::{Geometry, Rayleigh};

use super::Scoped;
use crate::lowering::{
    FORCE_DIMS, FidelityRungKind, LENGTH_DIMS, LoweredPartOutput, LoweringError, LoweringGraph,
    LoweringRegistry, PRESSURE_DIMS, PartLoweringContext, PartLoweringKey,
};

const AREA_DIMS: Dims = Dims([2, 0, 0, 0, 0, 0]);
const MASS_DIMS: Dims = Dims([0, 1, 0, 0, 0, 0]);

/// Canonical Component path verified against `data/validation/component_oracles.json`.
pub const FRAME2D_COMPONENT: &str = "fs_solid::frame2d::component::Frame2dComponent";

/// Register `PartLoweringKey(Frame2d, {Mechanics}, FiniteElement)`.
///
/// # Errors
/// Returns [`LoweringError::MissingOracleRow`] if `FRAME2D_COMPONENT` lacks a
/// validated row in `registry.oracle_table()`.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Frame2d,
        [PhysicsDomain::Mechanics],
        FidelityRungKind::FiniteElement,
    );
    registry.register_part_verified(key, &[FRAME2D_COMPONENT], lower_frame2d)
}

fn pick_property_name<'a>(card: &MaterialCard, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

#[allow(clippy::too_many_lines)]
fn lower_frame2d(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let mut it = Scoped::new("part", &ctx.part.name);
    let DraftGeometrySource::Frame2d(frame_gen) = &ctx.part.geometry else {
        return Err(it.invalid(
            "frame-2d part requires (frame-2d ...) geometry",
        ));
    };

    let mat_ref = ctx
        .part
        .materials
        .first()
        .ok_or_else(|| it.invalid("frame-2d part requires a material card"))?;
    let card = ctx
        .cards
        .material(&mat_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: it.item.clone(),
            card_kind: "material",
            card_hash: mat_ref.card,
        })?;

    let rho_prop =
        pick_property_name(card, &["density", "mass_density", "mass-density"]).unwrap_or("density");
    let e_prop =
        pick_property_name(card, &["young_modulus", "young-modulus"]).unwrap_or("young_modulus");

    let (rho, _) = ctx.query_material(&mut it.r, 0, rho_prop, "density")?;
    let (e_mod, _) = ctx.query_material(&mut it.r, 0, e_prop, "young_modulus")?;
    if !(rho.value.is_finite() && rho.value > 0.0 && e_mod.value.is_finite() && e_mod.value > 0.0) {
        return Err(it.invalid(
            "material card density and young_modulus must be finite and positive",
        ));
    }

    let nodes: Vec<[f64; 2]> = frame_gen.nodes.iter().map(|&[x, y]| [x.value, y.value]).collect();
    let n_nodes = nodes.len();

    let allowable_stress_pa = frame_gen.allowable_stress.map(|q| q.value);
    if let Some(lim) = allowable_stress_pa {
        it.r.record_declared_field(
            "frame2d.allowable_stress",
            lim,
            PRESSURE_DIMS,
            &it.item,
            "geometry.frame2d.allowable_stress",
        );
    }

    let mut members = Vec::with_capacity(frame_gen.members.len());
    for (idx, m) in frame_gen.members.iter().enumerate() {
        let ni = m.node_i as usize;
        let nj = m.node_j as usize;
        members.push(Frame2dMemberSpec {
            node_i: ni,
            node_j: nj,
            area_m2: m.area.value,
            inertia_m4: m.inertia.value,
            outer_fiber_m: m.outer_fiber.value,
            young_modulus_pa: e_mod.value,
            density_kg_m3: rho.value,
            allowable_stress_pa,
            lobatto_points: 3,
        });
        it.r.record_declared_field(
            format!("member[{idx}].area"),
            m.area.value,
            AREA_DIMS,
            &it.item,
            "geometry.frame2d.members",
        );
    }

    let supports: Vec<Frame2dSupportSpec> = frame_gen
        .supports
        .iter()
        .map(|s| Frame2dSupportSpec {
            node: s.node as usize,
            fixed: s.fixed,
        })
        .collect();

    let mut nodal_masses_kg = vec![0.0; n_nodes];
    for nm in &frame_gen.nodal_masses {
        let idx = nm.node as usize;
        if idx >= n_nodes {
            return Err(it.invalid(format!("nodal mass node {idx} out of range")));
        }
        nodal_masses_kg[idx] += nm.mass.value;
    }

    let mut nodal_loads = vec![[0.0; 3]; n_nodes];
    for l in &frame_gen.loads {
        let idx = l.node as usize;
        if idx >= n_nodes {
            return Err(it.invalid(format!("nodal load node {idx} out of range")));
        }
        nodal_loads[idx][0] += l.fx.value;
        nodal_loads[idx][1] += l.fy.value;
        nodal_loads[idx][2] += l.mz.value;
    }

    let geometry = match frame_gen.kinematics {
        Frame2dKinematics::Linear => Geometry::Linear,
        Frame2dKinematics::Corotational => Geometry::Corotational,
    };
    let mode = match frame_gen.mode {
        Frame2dModeDecl::Static { load_steps } => Frame2dComponentMode::Static {
            load_steps: load_steps as usize,
        },
        Frame2dModeDecl::Dynamic {
            rayleigh_a0,
            rayleigh_a1,
            ground_dir,
        } => Frame2dComponentMode::Dynamic {
            rayleigh: Rayleigh {
                a0: rayleigh_a0.value,
                a1: rayleigh_a1.value,
            },
            ground_dir,
        },
    };

    let comp = Frame2dComponent::new(Frame2dComponentSpec {
        geometry,
        nodes,
        members,
        supports,
        nodal_masses_kg,
        nodal_loads,
        mode,
    })
    .map_err(|e| it.invalid(format!("Frame2dComponent refused specification: {e}")))?;

    let total_mass_kg = comp.total_mass_kg();
    let ref_load_n = comp.reference_load_magnitude_n();
    it.r.record_declared_field(
        "frame2d.node_count",
        n_nodes as f64,
        Dims::NONE,
        &it.item,
        "geometry.frame2d.nodes",
    );
    it.r.record_declared_field(
        "frame2d.member_count",
        frame_gen.members.len() as f64,
        Dims::NONE,
        &it.item,
        "geometry.frame2d.members",
    );
    it.r.record_declared_field(
        "frame2d.total_mass",
        total_mass_kg,
        MASS_DIMS,
        &it.item,
        "sum(rho * A * L) + nodal_masses",
    );
    it.r.record_declared_field(
        "frame2d.reference_load",
        ref_load_n,
        FORCE_DIMS,
        &it.item,
        "L2 norm of declared nodal loads",
    );
    let _ = LENGTH_DIMS;

    let init = comp.rest_state();
    let frame_node = graph.add(&ctx.part.name, Some(ctx.part.entity), comp, init)?;
    let load_port = graph.port(frame_node, "load")?;
    let base_port = graph.port(frame_node, "base")?;
    let energy_port = graph.port(frame_node, "strain_energy")?;

    graph.expose_port(ctx.part.entity, "load", load_port);
    graph.expose_port(ctx.part.entity, "base", base_port);
    graph.expose_port(ctx.part.entity, "mechanics", load_port);
    for sig in [
        "max_axial_stress",
        "max_combined_stress",
        "max_stress_ratio",
        "max_displacement",
        "max_drift",
        "strain_energy",
    ] {
        if let Ok(p) = graph.port(frame_node, sig) {
            graph.expose_port(ctx.part.entity, sig, p);
        }
    }

    if ref_load_n > 0.0 {
        graph.bind_constant_boundary_if_unconnected(load_port, ref_load_n);
    } else {
        graph.bind_zero_boundary_if_unconnected(load_port);
    }
    graph.bind_zero_boundary_if_unconnected(base_port);

    graph.record_mass(ctx, total_mass_kg);
    graph.observers.insert(
        ctx.part.entity,
        Box::new(move |sys| {
            let st = sys.state::<Frame2dComponentState>(frame_node)?;
            let strain_energy_j = sys
                .last_output(energy_port)
                .first()
                .copied()
                .unwrap_or(0.0);
            Some(crate::lowering::Observed::Frame2d {
                max_axial_stress_pa: st.max_axial_stress_pa,
                max_combined_stress_pa: st.max_combined_stress_pa,
                max_stress_ratio: st.max_stress_ratio,
                max_displacement_m: st.max_displacement_m,
                max_drift_ratio: st.max_drift_ratio,
                strain_energy_j,
            })
        }),
    );

    Ok(it.part(&ctx.part.name))
}
