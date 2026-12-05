//! Concentric finite-gap and Sommerfeld eccentric hydrodynamic journal bearing
//! lowering onto `fs_tribo::journal::component::JournalBearing`.
//!
//! Dispatched whenever a [`DraftInterfaceKind::ShearFilm`] carries journal
//! cylinder dimensions (`inner_radius` / `inner-radius`, `length`, radial
//! clearance `gap`, and optional `eccentricity_ratio` / `eccentricity-ratio`
//! in `[0, 1)`) instead of a flat shear area.
//!
//! Resolves `dynamic_viscosity` directly or `density * kinematic_viscosity`
//! from the lubricant [`MaterialCard`] and refreshes `mu(T)` live at the film's
//! thermal port temperature via `ComponentParameterBlock`, refusing loudly if
//! temperature leaves the pinned claim's validity domain.

#![deny(unsafe_code)]

use std::sync::Arc;

use fs_matdb::{MaterialCard, SelectionPolicy};
use fs_material::state_point::MaterialPropertySelection;
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    DraftAssemblyInput, DraftInterfaceDecl, DraftInterfaceKind,
};
use fs_tribo::journal::JournalGeometry;
use fs_tribo::journal::component::{JournalBearing, JournalViscositySource};

use super::{owning_part, unallocated};
use crate::RouteTemperature;
use crate::lowering::{
    HEAT_ROUTE_FAMILY, InterfaceKindTag, InterfaceLoweringContext, InterfaceLoweringKey,
    JOURNAL_BEARING_FAMILY, LENGTH_DIMS, LoweredInterfaceOutput, LoweringError, LoweringGraph,
    LoweringRegistry, ProvenanceRecorder, VOLUME_DIMS, attach_mech_endpoint, build_query_point,
    is_journal_bearing_shear_film, route_dissipated_heat,
};

const JOURNAL_BEARING_COMPONENT: &str = "fs_tribo::journal::component::JournalBearing";
const DYNAMIC_VISCOSITY_PROPS: [&str; 2] = ["dynamic_viscosity", "dynamic-viscosity"];
const KINEMATIC_VISCOSITY_PROPS: [&str; 2] = ["kinematic_viscosity", "kinematic-viscosity"];

/// Register the `fs-tribo` journal bearing interface constructor and its
/// matching `heat-route` acknowledgement constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, JOURNAL_BEARING_FAMILY),
        &[JOURNAL_BEARING_COMPONENT],
        lower_journal_bearing_interface,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::HeatRoute, HEAT_ROUTE_FAMILY),
        &[],
        lower_journal_heat_route_interface,
    )
}

/// Whether `iface` is a journal-bearing `ShearFilm`.
fn is_journal_iface(iface: &DraftInterfaceDecl) -> bool {
    matches!(
        &iface.kind,
        DraftInterfaceKind::ShearFilm { state, .. } if is_journal_bearing_shear_film(state)
    )
}

/// Whether a `HeatRoute` interface's `feature_a` lies on a part joined by
/// exactly one journal-bearing interface (so `owners::journal` owns its heat
/// routing instead of `owners::LOSS_ROUTES`).
pub(crate) fn is_journal_heat_route(
    input: &DraftAssemblyInput,
    route: &DraftInterfaceDecl,
) -> bool {
    if !matches!(route.kind, DraftInterfaceKind::HeatRoute { .. }) {
        return false;
    }
    let Some(part) = owning_part(input, route.feature_a) else {
        return false;
    };
    let on_part = |end| owning_part(input, end) == Some(part);
    let count = input
        .interfaces
        .iter()
        .filter(|b| is_journal_iface(b) && (on_part(b.feature_a) || on_part(b.feature_b)))
        .count();
    count == 1
}

fn route_fraction(
    route: &DraftInterfaceDecl,
    scope: &str,
) -> Result<QtyAny, LoweringError> {
    let DraftInterfaceKind::HeatRoute { state } = &route.kind else {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "expected HeatRoute interface".to_owned(),
        });
    };
    let fraction = state
        .iter()
        .find(|(k, _)| k.name == "fraction")
        .map(|(_, q)| *q);
    match fraction {
        Some(q) if q.dims == Dims::NONE && q.value.is_finite() && (0.0..=1.0).contains(&q.value) => {
            Ok(q)
        }
        _ => Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "a heat-route declares a dimensionless `fraction` in [0, 1]".to_owned(),
        }),
    }
}

fn lower_journal_heat_route_interface(
    ctx: &InterfaceLoweringContext<'_>,
    _graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    if !is_journal_heat_route(ctx.draft.input(), ctx.interface) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "heat-route feature_a must lie on a part joined by one journal bearing or bushing"
                .to_owned(),
        });
    }
    let fraction = route_fraction(ctx.interface, &scope)?;
    let mut recorder = ProvenanceRecorder::default();
    recorder.record_declared_field(
        "state.fraction",
        fraction.value,
        fraction.dims,
        &scope,
        "state.fraction",
    );
    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: Vec::new(),
        property_receipts,
        parameter_sources,
    })
}

fn find_state_param(
    state: &[(fs_scenario::assembly::ParameterKey, QtyAny)],
    names: &[&str],
) -> Option<QtyAny> {
    state
        .iter()
        .find(|(k, _)| names.contains(&k.name.as_str()))
        .map(|&(_, q)| q)
}

fn pick_property_name<'a>(card: &MaterialCard, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

fn lower_journal_bearing_interface(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    let DraftInterfaceKind::ShearFilm { third_body, state } = &ctx.interface.kind else {
        return Err(inv(
            "journal-bearing constructor requires a ShearFilm interface".to_owned(),
        ));
    };

    let mut recorder = ProvenanceRecorder::default();

    // Radial clearance c = r_o - r_i from `:gap`.
    let gap = third_body.film_thickness;
    if gap.dims != LENGTH_DIMS || !gap.value.is_finite() || gap.value <= 0.0 {
        return Err(inv(
            "journal-bearing `:gap` radial clearance must be a positive length".to_owned(),
        ));
    }
    recorder.record_declared_field(
        "radial_clearance",
        gap.value,
        gap.dims,
        &scope,
        "third_body.film_thickness",
    );

    let r_i = find_state_param(state, &["inner_radius", "inner-radius"]).ok_or_else(|| {
        inv("journal-bearing requires positive `inner_radius` in :query-at".to_owned())
    })?;
    if r_i.dims != LENGTH_DIMS || !r_i.value.is_finite() || r_i.value <= 0.0 {
        return Err(inv(
            "journal-bearing `inner_radius` must be a positive length".to_owned(),
        ));
    }
    recorder.record_declared_field("inner_radius", r_i.value, r_i.dims, &scope, "state.inner_radius");

    let length = find_state_param(state, &["length", "bearing_length", "bearing-length"])
        .ok_or_else(|| inv("journal-bearing requires positive `length` in :query-at".to_owned()))?;
    if length.dims != LENGTH_DIMS || !length.value.is_finite() || length.value <= 0.0 {
        return Err(inv(
            "journal-bearing `length` must be a positive length".to_owned(),
        ));
    }
    recorder.record_declared_field("length", length.value, length.dims, &scope, "state.length");

    let eccentricity_ratio =
        match find_state_param(state, &["eccentricity_ratio", "eccentricity-ratio"]) {
            Some(q) => {
                if q.dims != Dims::NONE || !q.value.is_finite() || !(0.0..1.0).contains(&q.value) {
                    return Err(inv(format!(
                        "journal-bearing `eccentricity_ratio` must be dimensionless in [0, 1), got {} {:?}",
                        q.value, q.dims.0
                    )));
                }
                q.value
            }
            None => 0.0,
        };
    recorder.record_declared_field(
        "eccentricity_ratio",
        eccentricity_ratio,
        Dims::NONE,
        &scope,
        "state.eccentricity_ratio (default 0.0)",
    );

    let r_o = r_i.value + gap.value;
    recorder.record_declared_field(
        "outer_radius",
        r_o,
        LENGTH_DIMS,
        &scope,
        "inner_radius + radial_clearance",
    );
    let geometry = JournalGeometry {
        inner_radius_m: r_i.value,
        outer_radius_m: r_o,
        length_m: length.value,
    };

    // Mechanical endpoints must be rotational (at least one moving body).
    let catalog = &ctx.draft.input().catalog;
    let root = ctx.draft.input().root;
    let ground_a = graph.is_ground_feature(catalog, ctx.interface.feature_a, root);
    let ground_b = graph.is_ground_feature(catalog, ctx.interface.feature_b, root);
    if ground_a && ground_b {
        return Err(inv(
            "journal-bearing requires at least one moving rotational body".to_owned(),
        ));
    }
    let rot_a = graph.resolve_entity_port(catalog, ctx.interface.feature_a, "rotation");
    let rot_b = graph.resolve_entity_port(catalog, ctx.interface.feature_b, "rotation");
    if (!ground_a && rot_a.is_none()) || (!ground_b && rot_b.is_none()) {
        return Err(inv(
            "journal-bearing requires rotational mechanical endpoints (e.g. revolute-jointed shaft)"
                .to_owned(),
        ));
    }

    // Resolve lubricant material card and viscosity source (`mu(T)` or `rho(T) * nu(T)`).
    let card = ctx
        .cards
        .material(&third_body.material_card)
        .ok_or(LoweringError::MissingCard {
            item: scope.clone(),
            card_kind: "material",
            card_hash: third_body.material_card,
        })?;
    let env = ctx.query_env();
    let (source, primary_prop, primary_receipt) =
        if let Some(prop) = pick_property_name(card, &DYNAMIC_VISCOSITY_PROPS) {
            let (_, receipt) = recorder.query_third_body_property(
                &scope,
                ctx.cards,
                third_body,
                prop,
                "dynamic_viscosity",
                env,
            )?;
            (
                JournalViscositySource::DynamicViscosity {
                    property: prop.to_owned(),
                },
                prop,
                receipt,
            )
        } else if let Some(nu_prop) = pick_property_name(card, &KINEMATIC_VISCOSITY_PROPS) {
            if card.claims().claims_for("density").is_empty() {
                return Err(inv(format!(
                    "journal-bearing lubricant card carries `{nu_prop}` without `density`"
                )));
            }
            let (_, _) = recorder.query_third_body_property(
                &scope,
                ctx.cards,
                third_body,
                "density",
                "fluid_density",
                env,
            )?;
            let (_, receipt) = recorder.query_third_body_property(
                &scope,
                ctx.cards,
                third_body,
                nu_prop,
                "fluid_kinematic_viscosity",
                env,
            )?;
            (
                JournalViscositySource::DensityTimesKinematic {
                    density_property: "density".to_owned(),
                    kinematic_property: nu_prop.to_owned(),
                },
                nu_prop,
                receipt,
            )
        } else {
            return Err(inv(
                "journal-bearing lubricant card must declare `dynamic_viscosity` or both \
                 `density` and `kinematic_viscosity`"
                    .to_owned(),
            ));
        };

    for (key, q) in &third_body.query_point {
        recorder.record_declared_field(&key.name, q.value, q.dims, &scope, "third_body.query_point");
    }

    let query_point = build_query_point(
        &scope,
        &third_body.query_point,
        env.ambient_temp_k,
        env.ambient_pressure_pa,
        (card.claims(), primary_prop),
    )?;
    let selected_claim = card.claims().claim(primary_receipt.selected);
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

    let material_selection = match env.policy {
        SelectionPolicy::SingleClaimOnly => MaterialPropertySelection::SingleClaimOnly,
        SelectionPolicy::PreferObservationBacked => {
            MaterialPropertySelection::PreferObservationBacked
        }
    };

    let bearing = JournalBearing::from_card(
        format!("interface.{}", ctx.interface.name),
        geometry,
        eccentricity_ratio,
        Arc::new(card.clone()),
        &query_point,
        temperature_axis,
        source,
        material_selection,
    )
    .map_err(|err| inv(format!("JournalBearing refused: {err}")))?;

    recorder.record_declared_field(
        "sommerfeld_multiplier",
        bearing.sommerfeld_multiplier(),
        Dims::NONE,
        &scope,
        "2*(1 + 2*eps^2) / ((2 + eps^2) * sqrt(1 - eps^2))",
    );
    recorder.record_declared_field(
        "torque_factor_m3",
        bearing.torque_factor_m3(),
        VOLUME_DIMS,
        &scope,
        "4*pi*L*r_i^2*r_o^2/(r_o^2 - r_i^2) * sommerfeld_multiplier",
    );

    let node_name = format!("interface.{}", ctx.interface.name);
    let node =
        graph.add_with_tangent_and_residual(&node_name, Some(ctx.interface.entity), bearing, ())?;
    let pa = graph.port(node, "a")?;
    let pb = graph.port(node, "b")?;
    let heat = graph.port(node, "heat")?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_a, root, pa, &scope)?;
    attach_mech_endpoint(graph, catalog, ctx.interface.feature_b, root, pb, &scope)?;

    // Check for explicit `heat-route` interfaces attached to either side of this
    // journal bearing; otherwise fall back to `route_dissipated_heat`.
    let input = ctx.draft.input();
    let part_a = owning_part(input, ctx.interface.feature_a);
    let part_b = owning_part(input, ctx.interface.feature_b);
    let matching_routes: Vec<&DraftInterfaceDecl> = input
        .interfaces
        .iter()
        .filter(|iface| {
            is_journal_heat_route(input, iface)
                && owning_part(input, iface.feature_a)
                    .is_some_and(|p| Some(p) == part_a || Some(p) == part_b)
        })
        .collect();
    if matching_routes.is_empty() {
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
    } else {
        let mut sinks = Vec::with_capacity(matching_routes.len());
        let mut total_fraction = 0.0_f64;
        for route in &matching_routes {
            let route_scope = format!("interface:{}", route.name);
            let frac = route_fraction(route, &route_scope)?;
            let receiver = graph
                .resolve_entity_port(catalog, route.feature_b, "heat")
                .or_else(|| graph.resolve_entity_port(catalog, route.feature_b, "thermal"))
                .ok_or_else(|| {
                    inv(format!(
                        "heat-route `{}` feature_b must expose a `heat` or `thermal` port",
                        route.name
                    ))
                })?;
            total_fraction += frac.value;
            sinks.push((receiver, frac.value));
        }
        if total_fraction > 1.0 + 1.0e-12 {
            return Err(inv(format!(
                "journal-bearing heat-route fractions sum to {total_fraction} > 1.0"
            )));
        }
        let remainder = if (1.0 - total_fraction).abs() <= 1.0e-12 {
            None
        } else {
            Some(unallocated(ctx.ambient_temperature_k())?)
        };
        graph.add_heat_route(heat, sinks, remainder, RouteTemperature::SinkEquivalent);
        let t_guess = query_point
            .axes()
            .get("temperature")
            .or_else(|| query_point.axes().get("T"))
            .copied()
            .unwrap_or_else(|| ctx.ambient_temperature_k());
        graph.set_initial_guess(heat, vec![t_guess]);
    }

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}
