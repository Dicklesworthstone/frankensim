//! 2-D FEEC motional eddy-current brake lowering onto
//! `fs_em::conduction::eddy_brake_component::EddyCurrentBrake` coupled to
//! lumped inertia (`Mass`) and lumped thermal storage (`HeatCapacity`).
//!
//! Lowers `(Solid, {Mechanics, Thermal, Electromagnetics}, Lumped)` parts from
//! a `Box { lx, ly, lz }` conducting plate (`plate_length_x = lx`,
//! `plate_width_y = ly`, `thickness = lz`) and one conductor material card
//! providing `density`, `specific_heat_capacity`, and live
//! `electrical_resistivity(T)` or `electrical_conductivity(T)`.
//!
//! The external magnet pole is declared via constant sources targeting the part:
//! - `:port "magnetic-flux-density"` (required, Tesla `Dims([0, 1, -2, 0, -1, 0])`)
//! - `:port "pole-length-x"` (optional, meters; defaults to `0.5 * lx`)
//! - `:port "pole-width-y"` (optional, meters; defaults to `0.5 * ly`)
//!
//! At lowering time, `EddyCurrentBrake` solves `fs_em::conduction::PlanarConduction::solve_with_motion`
//! on a structured 2-D triangle mesh (`16 x 12`) to extract the exact FEEC
//! geometric braking factor `G_em` and return-path efficiency `alpha_feec` with
//! zero fitted constants, then refreshes `sigma(T)` live at the plate's thermal
//! port temperature at every step (refusing outside the card's validity domain).

#![deny(unsafe_code)]

use std::sync::Arc;

use fs_em::conduction::eddy_brake_component::{EddyBrakeConfig, EddyCurrentBrake, EddyMotionKind};
use fs_matdb::{MaterialCard, SelectionPolicy};
use fs_material::conductor::ElectricalPropertyBasis;
use fs_material::state_point::MaterialPropertySelection;
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, PhysicsDomain, PrimitiveShape, SourceTarget, TimeHistory,
};

use super::super::control;
use crate::elements::{HeatCapacity, Mass, Motion};
use crate::lowering::{
    FidelityRungKind, HEAT_CAPACITY_DIMS, LENGTH_DIMS, LoweredPartOutput, LoweringError,
    LoweringGraph, LoweringRegistry, MASS_DIMS, PartLoweringContext, PartLoweringKey,
    ProvenanceRecorder, SourceLoweringReceipt, TEMPERATURE_DIMS, VOLUME_DIMS, build_query_point,
    geometry_generator_label, lumped_initial_temp,
};

const EDDY_BRAKE_COMPONENT: &str = "fs_em::conduction::eddy_brake_component::EddyCurrentBrake";
const MASS_COMPONENT: &str = "fs_system::elements::Mass";
const HEAT_CAPACITY_COMPONENT: &str = "fs_system::elements::HeatCapacity";
const MAGNETIC_FLUX_DENSITY_DIMS: Dims = Dims([0, 1, -2, 0, -1, 0]);
const DEFAULT_MESH_NX: usize = 16;
const DEFAULT_MESH_NY: usize = 12;

/// Register the lumped 2-D FEEC eddy-current brake part constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Solid,
        [
            PhysicsDomain::Mechanics,
            PhysicsDomain::Thermal,
            PhysicsDomain::Electromagnetics,
        ],
        FidelityRungKind::Lumped,
    );
    registry.register_part_verified(
        key,
        &[EDDY_BRAKE_COMPONENT, MASS_COMPONENT, HEAT_CAPACITY_COMPONENT],
        lower_eddy_current_brake_plate,
    )
}

fn pick_property_name<'a>(card: &MaterialCard, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

fn consume_constant_port_param(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
    port_name: &str,
    expected_dims: Dims,
    scope: &str,
    created_node: &str,
) -> Result<Option<f64>, LoweringError> {
    let mut found: Option<(usize, String, f64)> = None;
    for (idx, src) in ctx.draft.input().sources.iter().enumerate() {
        if let SourceTarget::Port { entity, port } = &src.target
            && *entity == ctx.part.entity
            && port == port_name
        {
            if found.is_some() {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: format!("duplicate `{port_name}` source on eddy-current brake part"),
                });
            }
            let TimeHistory::Constant(q) = &src.history else {
                return Err(LoweringError::Invalid {
                    item: format!("source:{}", src.name),
                    detail: format!("eddy-current brake `{port_name}` requires a constant history"),
                });
            };
            if q.dims != expected_dims || !q.value.is_finite() {
                return Err(LoweringError::Invalid {
                    item: format!("source:{}", src.name),
                    detail: format!(
                        "eddy-current brake `{port_name}` requires finite dims {:?}, got {} {:?}",
                        expected_dims.0, q.value, q.dims.0
                    ),
                });
            }
            found = Some((idx, src.name.clone(), q.value));
        }
    }
    if let Some((idx, src_name, value)) = found {
        let mut src_rec = ProvenanceRecorder::default();
        src_rec.record_declared_field(
            port_name,
            value,
            expected_dims,
            &format!("source:{src_name}"),
            "source.constant",
        );
        let (_, parameter_sources) = src_rec.finish();
        graph.consume_source(
            idx,
            SourceLoweringReceipt {
                source_name: src_name,
                target_description: format!("{}.{port_name}", ctx.part.entity.token()),
                created_nodes: vec![created_node.to_owned()],
                parameter_sources,
            },
        );
        Ok(Some(value))
    } else {
        Ok(None)
    }
}

fn lower_eddy_current_brake_plate(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();

    let DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) = &ctx.part.geometry
    else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "lumped eddy-current brake requires Box { lx, ly, lz } plate geometry"
                .to_owned(),
        });
    };
    let (plate_lx, plate_ly, thickness) = (lx.value, ly.value, lz.value);
    if !(plate_lx.is_finite()
        && plate_lx > 0.0
        && plate_ly.is_finite()
        && plate_ly > 0.0
        && thickness.is_finite()
        && thickness > 0.0)
    {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "eddy-current brake box dimensions must be positive finite".to_owned(),
        });
    }

    let [mat_ref] = ctx.part.materials.as_slice() else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "eddy-current brake plate requires exactly one material card".to_owned(),
        });
    };
    let card = ctx
        .cards
        .material(&mat_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: scope.clone(),
            card_kind: "material",
            card_hash: mat_ref.card,
        })?;

    let cp_prop = pick_property_name(card, &["specific_heat_capacity", "specific-heat-capacity"])
        .unwrap_or("specific_heat_capacity");
    let (rho, _) = ctx.query_material(&mut recorder, 0, "density", "density")?;
    let (cp, _) = ctx.query_material(&mut recorder, 0, cp_prop, "specific_heat_capacity")?;

    let (elec_prop, basis) = if let Some(name) =
        pick_property_name(card, &["electrical_resistivity", "electrical-resistivity"])
    {
        (name, ElectricalPropertyBasis::Resistivity)
    } else if let Some(name) =
        pick_property_name(card, &["electrical_conductivity", "electrical-conductivity"])
    {
        (name, ElectricalPropertyBasis::Conductivity)
    } else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "eddy-current brake material card lacks electrical_resistivity or electrical_conductivity"
                .to_owned(),
        });
    };
    let (_, elec_receipt) = ctx.query_material(&mut recorder, 0, elec_prop, elec_prop)?;

    let env = ctx.query_env();
    let query_point = build_query_point(
        &scope,
        &mat_ref.query_point,
        env.ambient_temp_k,
        env.ambient_pressure_pa,
        (card.claims(), elec_prop),
    )?;
    let selected_claim = card.claims().claim(elec_receipt.selected);
    let temperature_axis = if selected_claim
        .is_some_and(|c| c.validity.bound("temperature").is_some())
        || query_point.axes().contains_key("temperature")
    {
        Some("temperature".to_owned())
    } else if selected_claim.is_some_and(|c| c.validity.bound("T").is_some())
        || query_point.axes().contains_key("T")
    {
        Some("T".to_owned())
    } else {
        None
    };

    if let (Some(axis), Some(claim)) = (temperature_axis.as_deref(), selected_claim)
        && let Some((t_min, t_max)) = claim.validity.bound(axis)
    {
        recorder.record_declared_field(
            "validity.temperature.lower",
            t_min,
            TEMPERATURE_DIMS,
            &scope,
            "material.claim.validity.lower",
        );
        recorder.record_declared_field(
            "validity.temperature.upper",
            t_max,
            TEMPERATURE_DIMS,
            &scope,
            "material.claim.validity.upper",
        );
    }

    let brake_name = format!("{}.eddy_brake", ctx.part.name);
    let flux_density_t = consume_constant_port_param(
        ctx,
        graph,
        "magnetic-flux-density",
        MAGNETIC_FLUX_DENSITY_DIMS,
        &scope,
        &brake_name,
    )?
    .ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail: "eddy-current brake requires a constant `magnetic-flux-density` [T] source on the part"
            .to_owned(),
    })?;
    let pole_lx = consume_constant_port_param(
        ctx,
        graph,
        "pole-length-x",
        LENGTH_DIMS,
        &scope,
        &brake_name,
    )?
    .unwrap_or(0.5 * plate_lx);
    let pole_ly = consume_constant_port_param(
        ctx,
        graph,
        "pole-width-y",
        LENGTH_DIMS,
        &scope,
        &brake_name,
    )?
    .unwrap_or(0.5 * plate_ly);

    recorder.record_declared_field(
        "magnetic_flux_density",
        flux_density_t,
        MAGNETIC_FLUX_DENSITY_DIMS,
        &scope,
        "source:magnetic-flux-density",
    );
    recorder.record_declared_field(
        "pole_length_x",
        pole_lx,
        LENGTH_DIMS,
        &scope,
        "source:pole-length-x (default 0.5 * lx)",
    );
    recorder.record_declared_field(
        "pole_width_y",
        pole_ly,
        LENGTH_DIMS,
        &scope,
        "source:pole-width-y (default 0.5 * ly)",
    );

    let material_selection = match env.policy {
        SelectionPolicy::SingleClaimOnly => MaterialPropertySelection::SingleClaimOnly,
        SelectionPolicy::PreferObservationBacked => {
            MaterialPropertySelection::PreferObservationBacked
        }
    };
    let cfg = EddyBrakeConfig {
        plate_length_x_m: plate_lx,
        plate_width_y_m: plate_ly,
        thickness_m: thickness,
        pole_length_x_m: pole_lx,
        pole_width_y_m: pole_ly,
        flux_density_t,
        nx: DEFAULT_MESH_NX,
        ny: DEFAULT_MESH_NY,
        motion: EddyMotionKind::Translational,
    };
    let brake = EddyCurrentBrake::from_card(
        &brake_name,
        cfg,
        Arc::new(card.clone()),
        &query_point,
        temperature_axis,
        elec_prop,
        basis,
        material_selection,
    )
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("EddyCurrentBrake refused: {err}"),
    })?;

    let vol_m3 = plate_lx * plate_ly * thickness;
    let mass_kg = rho.value * vol_m3;
    let capacity_j_k = mass_kg * cp.value;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "volume",
        vol_m3,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "lx * ly * lz",
    );
    recorder.record_geometry_derived(
        "mass",
        mass_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "density * volume",
    );
    recorder.record_geometry_derived(
        "heat_capacity",
        capacity_j_k,
        HEAT_CAPACITY_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "mass * specific_heat_capacity",
    );
    recorder.record_declared_field(
        "feec_return_path_factor",
        brake.return_path_factor(),
        Dims::NONE,
        &scope,
        "2-D FEEC PlanarConduction::solve_with_motion G_em / (B^2 * A_pole * h)",
    );

    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);
    // Validate initial temperature against live card bounds before creating nodes.
    let (sigma0, _) = brake
        .conductivity_and_slope(t_init)
        .map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("initial temperature {t_init} K refused by conductor card: {err}"),
        })?;
    let port_factor = brake.port_factor();

    let (x0, v0) = match &ctx.part.initial {
        Some(init) => (init.position[0].value, init.linear_velocity[0].value),
        None => (0.0, 0.0),
    };
    recorder.record_declared_field(
        "initial.position_x",
        x0,
        LENGTH_DIMS,
        &scope,
        "part.initial.position[0]",
    );
    recorder.record_declared_field(
        "initial.velocity_x",
        v0,
        Dims([1, 0, -1, 0, 0, 0]),
        &scope,
        "part.initial.linear_velocity[0]",
    );

    let mass_name = format!("{}.mass", ctx.part.name);
    let therm_name = format!("{}.thermal", ctx.part.name);
    let mass = Mass::new(mass_kg).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let cap = HeatCapacity::new(capacity_j_k).map_err(|source| LoweringError::Element {
        item: scope,
        source,
    })?;
    let cap = control::publish_heat_if_sensed(ctx, cap);

    let mass_node = graph.add_with_tangent_and_residual(
        &mass_name,
        Some(ctx.part.entity),
        mass,
        Motion {
            position_m: x0,
            velocity_m_s: v0,
        },
    )?;
    let therm_node =
        graph.add_with_tangent_and_residual(&therm_name, Some(ctx.part.entity), cap, t_init)?;
    let brake_node =
        graph.add_with_tangent_and_residual(&brake_name, None, brake, ())?;

    let mass_p = graph.port(mass_node, "p")?;
    let therm_p = graph.port(therm_node, "heat")?;
    let brake_a = graph.port(brake_node, "a")?;
    let brake_b = graph.port(brake_node, "b")?;
    let brake_heat = graph.port(brake_node, "heat")?;

    let f_brake0 = -port_factor * sigma0 * v0;
    let p_joule0 = port_factor * sigma0 * v0 * v0;

    graph.attach_common_flow(mass_p, brake_a, 1.0);
    graph
        .builder_mut()
        .boundary(brake_b, Box::new(|_, _, values| values[0] = 0.0))?;
    graph.attach_common_effort(therm_p, brake_heat, 1.0);
    graph.set_initial_guess(mass_p, vec![f_brake0]);
    graph.set_initial_guess(brake_a, vec![-v0]);
    graph.set_initial_guess(therm_p, vec![p_joule0]);
    graph.set_initial_guess(brake_heat, vec![t_init]);

    graph.expose_port(ctx.part.entity, "mechanics", mass_p);
    graph.expose_port(ctx.part.entity, "thermal", therm_p);
    graph.record_mass(ctx, mass_kg);
    control::expose_signals(graph, ctx.part.entity, therm_node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![mass_name, therm_name, brake_name],
        property_receipts,
        parameter_sources,
    })
}
