//! Electro-thermal Ohmic wire lowering onto `fs_material::conductor::component::OhmicResistor`
//! coupled to a lumped thermal body (`fs_system::elements::HeatCapacity`).
//!
//! Lowers `(Solid, {Thermal, Electromagnetics}, Lumped)` parts from a
//! `Cylinder { radius, height }` or `Box { x, y, z }` and one material card
//! providing `density`, `specific_heat_capacity` (or `specific-heat-capacity`),
//! and `electrical_resistivity` (or `electrical-resistivity` /
//! `electrical_conductivity` / `electrical-conductivity`) over an explicit
//! temperature validity interval.
//!
//! At every step, `OhmicResistor` re-evaluates `R(T) = rho(T) * L / A` at the
//! wire's live temperature with its analytic `PortTangent`; temperatures
//! outside the card's admitted interval produce a typed owner refusal rather
//! than extrapolation. Electrical drive is selected declaratively from the
//! draft's sources on the part: `:port "current"` (dimensions `A`) selects
//! `Terminals::Current`, while `:port "voltage"` (dimensions `V`, or default)
//! selects `Terminals::Voltage`. The wire's thermal port `"thermal"` stays
//! open on the common-effort thermal hub so external contacts, ambient
//! cooling, and thermocouple probes attach through ordinary connections.

#![deny(unsafe_code)]

use core::f64::consts::PI;

use fs_matdb::{MaterialCard, PropertyKey, SelectionPolicy};
use fs_material::conductor::component::{OhmicResistor, Terminals};
use fs_material::conductor::graph::MaterialOhmicNode;
use fs_material::conductor::{ElectricalPropertyBasis, resolve_conductor_state_with_property};
use fs_material::state_point::MaterialPropertySelection;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, PhysicsDomain, PrimitiveShape, SourceTarget,
};

use super::super::control;
use crate::elements::HeatCapacity;
use crate::lowering::{
    AREA_DIMS, FidelityRungKind, HEAT_CAPACITY_DIMS, LENGTH_DIMS, LoweredPartOutput, LoweringError,
    LoweringGraph, LoweringRegistry, MASS_DIMS, PartLoweringContext, PartLoweringKey,
    ProvenanceRecorder, TEMPERATURE_DIMS, VOLUME_DIMS, build_query_point, geometry_generator_label,
    lumped_initial_temp,
};

const OHMIC_COMPONENT: &str = "fs_material::conductor::component::OhmicResistor";
const HEAT_CAPACITY_COMPONENT: &str = "fs_system::elements::HeatCapacity";

/// Register the lumped electro-thermal Ohmic wire part constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Solid,
        [PhysicsDomain::Thermal, PhysicsDomain::Electromagnetics],
        FidelityRungKind::Lumped,
    );
    registry.register_part_verified(
        key,
        &[OHMIC_COMPONENT, HEAT_CAPACITY_COMPONENT],
        lower_lumped_ohmic_wire,
    )
}

fn wire_geometry(
    geometry: &DraftGeometrySource,
    scope: &str,
) -> Result<(f64, f64, f64, &'static str, &'static str), LoweringError> {
    match geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
            let (r, l) = (radius.value, height.value);
            if !(r.is_finite() && r > 0.0 && l.is_finite() && l > 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: "ohmic wire cylinder radius and height must be positive finite"
                        .to_owned(),
                });
            }
            let area = PI * r * r;
            Ok((l, area, area * l, "pi * radius^2", "pi * radius^2 * height"))
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            let (l, w, h) = (lx.value, ly.value, lz.value);
            if !(l.is_finite() && l > 0.0 && w.is_finite() && w > 0.0 && h.is_finite() && h > 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: "ohmic wire box dimensions must be positive finite".to_owned(),
                });
            }
            let area = w * h;
            Ok((l, area, l * area, "ly * lz", "lx * ly * lz"))
        }
        _ => Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "lumped ohmic wire requires Cylinder { radius, height } or Box { x, y, z } geometry"
                .to_owned(),
        }),
    }
}

fn pick_property_name<'a>(card: &MaterialCard, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

fn select_terminals(ctx: &PartLoweringContext<'_>, scope: &str) -> Result<Terminals, LoweringError> {
    let mut has_voltage = false;
    let mut has_current = false;
    for src in &ctx.draft.input().sources {
        if let SourceTarget::Port { entity, port } = &src.target
            && *entity == ctx.part.entity
        {
            match port.as_str() {
                "voltage" => has_voltage = true,
                "current" => has_current = true,
                _ => {}
            }
        }
    }
    if has_voltage && has_current {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "ohmic wire cannot be driven by both 'voltage' and 'current' sources simultaneously"
                .to_owned(),
        });
    }
    Ok(if has_current {
        Terminals::Current
    } else {
        Terminals::Voltage
    })
}

fn lower_lumped_ohmic_wire(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();

    let (length_m, area_m2, vol_m3, area_formula, vol_formula) =
        wire_geometry(&ctx.part.geometry, &scope)?;
    let [mat_ref] = ctx.part.materials.as_slice() else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "lumped ohmic wire requires exactly one material card".to_owned(),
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
            detail: "ohmic wire material card lacks electrical_resistivity or electrical_conductivity"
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

    // Determine exact temperature axis name and validity span from the pinned claim.
    let selected_id = elec_receipt.selected;
    let selected_claim = card
        .claims()
        .claim(selected_id)
        .ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!(
                "selected claim '{selected_id:?}' for '{elec_prop}' not found on material card",
            ),
        })?;
    let temperature_axis = if selected_claim.validity.bound("temperature").is_some()
        || query_point.axes().contains_key("temperature")
    {
        "temperature"
    } else if selected_claim.validity.bound("T").is_some() || query_point.axes().contains_key("T") {
        "T"
    } else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "ohmic wire claim '{selected_id:?}' for '{elec_prop}' declares no temperature axis",
            ),
        });
    };
    let Some((t_min_k, t_max_k)) = selected_claim.validity.bound(temperature_axis) else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "ohmic wire claim '{selected_id:?}' for '{elec_prop}' requires an explicit '{temperature_axis}' validity interval",
            ),
        });
    };
    if !(t_min_k.is_finite() && t_max_k.is_finite() && t_min_k > 0.0 && t_max_k > t_min_k) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "ohmic wire '{temperature_axis}' validity interval [{t_min_k}, {t_max_k}] K must be positive and non-degenerate"
            ),
        });
    }
    recorder.record_declared_field(
        "validity.temperature.lower",
        t_min_k,
        TEMPERATURE_DIMS,
        &scope,
        "material.claim.validity.lower",
    );
    recorder.record_declared_field(
        "validity.temperature.upper",
        t_max_k,
        TEMPERATURE_DIMS,
        &scope,
        "material.claim.validity.upper",
    );

    let material_selection = match env.policy {
        SelectionPolicy::SingleClaimOnly => MaterialPropertySelection::SingleClaimOnly,
        SelectionPolicy::PreferObservationBacked => {
            MaterialPropertySelection::PreferObservationBacked
        }
    };
    let prop_key = PropertyKey::new(elec_prop, basis.dimensions());
    let resolved = resolve_conductor_state_with_property(
        card,
        &query_point,
        material_selection,
        basis,
        &prop_key,
    )
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("ohmic conductor state refused: {err}"),
    })?;
    let ohmic_node = MaterialOhmicNode::try_new(
        card,
        resolved,
        temperature_axis,
        [t_min_k, t_max_k],
        length_m,
        area_m2,
    )
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("MaterialOhmicNode refused: {err}"),
    })?;

    let terminals = select_terminals(ctx, &scope)?;
    let resistor = OhmicResistor::new(ohmic_node, terminals).map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("OhmicResistor refused: {err}"),
    })?;

    let mass_kg = rho.value * vol_m3;
    let capacity_j_k = mass_kg * cp.value;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "length",
        length_m,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "axial conductor length",
    );
    recorder.record_geometry_derived(
        "cross_section_area",
        area_m2,
        AREA_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        area_formula,
    );
    recorder.record_geometry_derived(
        "volume",
        vol_m3,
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
    recorder.record_geometry_derived(
        "heat_capacity",
        capacity_j_k,
        HEAT_CAPACITY_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "heat_capacity = mass * specific_heat_capacity",
    );

    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);
    if !(t_init >= t_min_k && t_init <= t_max_k) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "initial temperature {t_init} K lies outside material resistivity validity interval [{t_min_k}, {t_max_k}] K"
            ),
        });
    }

    let therm_name = format!("{}.thermal", ctx.part.name);
    let ohmic_name = format!("{}.ohmic", ctx.part.name);
    let cap = HeatCapacity::new(capacity_j_k).map_err(|source| LoweringError::Element {
        item: scope,
        source,
    })?;
    let cap = control::publish_heat_if_sensed(ctx, cap);

    let therm_node =
        graph.add_with_tangent_and_residual(&therm_name, Some(ctx.part.entity), cap, t_init)?;
    let ohmic_node_id = graph.add_with_tangent(&ohmic_name, None, resistor, ())?;

    let therm_port = graph.port(therm_node, "heat")?;
    let resistor_heat = graph.port(ohmic_node_id, "heat")?;
    let resistor_a = graph.port(ohmic_node_id, "a")?;
    let resistor_b = graph.port(ohmic_node_id, "b")?;

    graph.attach_common_effort(therm_port, resistor_heat, 1.0);
    graph.set_initial_guess(resistor_heat, vec![t_init]);
    graph
        .builder_mut()
        .boundary(resistor_b, Box::new(|_, _, values| values[0] = 0.0))?;

    graph.expose_port(ctx.part.entity, "thermal", therm_port);
    let drive_port_name = match terminals {
        Terminals::Voltage => "voltage",
        Terminals::Current => "current",
    };
    graph.expose_port(ctx.part.entity, drive_port_name, resistor_a);
    control::expose_signals(graph, ctx.part.entity, therm_node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![therm_name, ohmic_name],
        property_receipts,
        parameter_sources,
    })
}
