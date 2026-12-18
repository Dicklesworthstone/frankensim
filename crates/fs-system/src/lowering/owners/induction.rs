//! 2-D planar eddy-current induction cooktop lowering onto
//! `fs_em::induction_component::InductionCoilComponent` coupled to cookware and
//! load thermal storage (`fs_system::elements::HeatCapacity`).
//!
//! Lowers `(Solid, {Thermal, Electromagnetics}, OneDField { cells })` parts
//! (`cells in 1..=32`) from `Cylinder { radius, height }` load geometry and one
//! material card providing `density` and `specific_heat_capacity` (or
//! `specific-heat-capacity`). `cells` sets the radial mesh resolution
//! (`eddy_mesh_rings`) of the internal 2-D planar `PlanarEddy` FEM solver while
//! aggregating pan heat onto a scalar `"thermal"` hub (`radial_rings = 1`) so
//! standard `thermal-conductance` and `gray-radiation` interfaces attach
//! directly to the cookware thermal body.
//!
//! Declarative sources targeting the part configure the induction coil and
//! cookware base with full SI-unit validation and provenance:
//! - `:port "power-command"` (required, `[W]`, constant or step history)
//! - `:port "supply-voltage"` (optional, `[V]`, default `240 V`)
//! - `:port "frequency-hz"` (optional, `[Hz]`, default `25_000 Hz`)
//! - `:port "pan-gap"` (optional, `[m]`, default `0.004 m`)
//! - `:port "pan-preset"` (optional, dimensionless: `1` = tri-ply stainless,
//!   `2` = cast iron, `3` = pure aluminum; when omitted, builds a single-layer
//!   cookware base from the part's material card conductivity/resistivity plus
//!   optional `"pan-thickness"`, `"relative-permeability"`, `"curie-temperature"`)
//! - `:port "pan-diameter"` (optional, `[m]`, default `2 * radius`)
//! - `:port "vessel-heat-capacity"` (optional, `[J/K]`, added to fluid load
//!   `density * volume * c_p`)
//! - Optional hardware overrides: `"rated-power"` `[W]`, `"coil-outer-diameter"`
//!   `[m]`, `"coil-inner-diameter"` `[m]`, `"coil-turns"` `[1]`,
//!   `"coil-ac-resistance"` `[ohm]`, `"inverter-efficiency"` `[1]`,
//!   `"coil-heat-capacity"` `[J/K]`, `"coil-ambient-conductance"` `[W/K]`.
//!
//! First-law energy conservation (`dt * P_elec == dE_coil + dE_load + Q_amb + Q_loss`)
//! and Second-law non-negative entropy generation are enforced natively by
//! `InductionCoilComponent`, `HeatCapacity`, and `System::ledger()`.

#![deny(unsafe_code)]

use core::f64::consts::PI;

use fs_em::induction_component::{
    CookwareBaseSpec, CookwareLayerSpec, InductionCoilComponent, InductionCoilConfig,
    InductionCoilState,
};
use fs_matdb::MaterialCard;
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, FidelityRung, PhysicsDomain, PrimitiveShape, SourceTarget,
    TimeHistory,
};

use super::super::control;
use crate::elements::HeatCapacity;
use crate::lowering::{
    CONDUCTANCE_DIMS, FidelityRungKind, HEAT_CAPACITY_DIMS, LENGTH_DIMS, LoweredPartOutput,
    LoweringError, LoweringGraph, LoweringRegistry, MASS_DIMS, POWER_DIMS, PartLoweringContext,
    PartLoweringKey, ProvenanceRecorder, SourceLoweringReceipt, TEMPERATURE_DIMS, VOLUME_DIMS,
    geometry_generator_label, lumped_initial_temp,
};
use crate::{RouteTemperature, heat_sink};

const INDUCTION_COMPONENT: &str = "fs_em::induction_component::InductionCoilComponent";
const HEAT_CAPACITY_COMPONENT: &str = "fs_system::elements::HeatCapacity";

const VOLTAGE_DIMS: Dims = Dims([2, 1, -3, 0, -1, 0]);
const FREQUENCY_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
const RESISTANCE_DIMS: Dims = Dims([2, 1, -3, 0, -2, 0]);
const RESISTIVITY_DIMS: Dims = Dims([3, 1, -3, 0, -2, 0]);
const CONDUCTIVITY_DIMS: Dims = Dims([-3, -1, 3, 0, 2, 0]);

const DEFAULT_SUPPLY_VOLTAGE_V: f64 = 240.0;
const DEFAULT_FREQUENCY_HZ: f64 = 25_000.0;
const DEFAULT_PAN_GAP_M: f64 = 0.004;
const DEFAULT_PAN_THICKNESS_M: f64 = 0.003;
const DEFAULT_CURIE_TEMP_K: f64 = 1_000.0;

/// Register the 2-D planar induction coil + cookware thermal storage constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Solid,
        [PhysicsDomain::Thermal, PhysicsDomain::Electromagnetics],
        FidelityRungKind::OneDField,
    );
    registry.register_part_verified(
        key,
        &[INDUCTION_COMPONENT, HEAT_CAPACITY_COMPONENT],
        lower_induction_cooktop,
    )
}

fn pick_property_name<'a>(card: &MaterialCard, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

enum SignalSchedule {
    Constant(f64),
    Step {
        t_switch_s: f64,
        before: f64,
        after: f64,
    },
}

fn consume_signal_port(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
    port_name: &str,
    expected_dims: Dims,
    scope: &str,
    created_node: &str,
) -> Result<Option<SignalSchedule>, LoweringError> {
    let mut found: Option<(usize, String, SignalSchedule)> = None;
    for (idx, src) in ctx.draft.input().sources.iter().enumerate() {
        if let SourceTarget::Port { entity, port } = &src.target
            && *entity == ctx.part.entity
            && port == port_name
        {
            if found.is_some() {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: format!("duplicate `{port_name}` source on induction part"),
                });
            }
            let sched = match &src.history {
                TimeHistory::Constant(q) => {
                    if q.dims != expected_dims || !q.value.is_finite() {
                        return Err(LoweringError::Invalid {
                            item: format!("source:{}", src.name),
                            detail: format!(
                                "induction `{port_name}` requires finite dims {:?}, got {} {:?}",
                                expected_dims.0, q.value, q.dims.0
                            ),
                        });
                    }
                    SignalSchedule::Constant(q.value)
                }
                TimeHistory::Step {
                    t_switch,
                    before,
                    after,
                } => {
                    if before.dims != expected_dims
                        || after.dims != expected_dims
                        || !t_switch.value.is_finite()
                        || !before.value.is_finite()
                        || !after.value.is_finite()
                    {
                        return Err(LoweringError::Invalid {
                            item: format!("source:{}", src.name),
                            detail: format!(
                                "induction `{port_name}` step requires finite dims {:?}",
                                expected_dims.0
                            ),
                        });
                    }
                    SignalSchedule::Step {
                        t_switch_s: t_switch.value,
                        before: before.value,
                        after: after.value,
                    }
                }
                _ => {
                    return Err(LoweringError::Invalid {
                        item: format!("source:{}", src.name),
                        detail: format!(
                            "induction `{port_name}` requires constant or step history"
                        ),
                    });
                }
            };
            found = Some((idx, src.name.clone(), sched));
        }
    }
    if let Some((idx, src_name, sched)) = found {
        let mut src_rec = ProvenanceRecorder::default();
        match sched {
            SignalSchedule::Constant(v) => {
                src_rec.record_declared_field(
                    port_name,
                    v,
                    expected_dims,
                    &format!("source:{src_name}"),
                    "source.constant",
                );
            }
            SignalSchedule::Step {
                t_switch_s,
                before,
                after,
            } => {
                src_rec.record_declared_field(
                    &format!("{port_name}.before"),
                    before,
                    expected_dims,
                    &format!("source:{src_name}"),
                    "source.step.before",
                );
                src_rec.record_declared_field(
                    &format!("{port_name}.after"),
                    after,
                    expected_dims,
                    &format!("source:{src_name}"),
                    "source.step.after",
                );
                src_rec.record_declared_field(
                    &format!("{port_name}.t_switch"),
                    t_switch_s,
                    Dims([0, 0, 1, 0, 0, 0]),
                    &format!("source:{src_name}"),
                    "source.step.t_switch",
                );
            }
        }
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
        Ok(Some(sched))
    } else {
        Ok(None)
    }
}

fn consume_constant_port_param(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
    port_name: &str,
    expected_dims: Dims,
    scope: &str,
    created_node: &str,
) -> Result<Option<f64>, LoweringError> {
    match consume_signal_port(ctx, graph, port_name, expected_dims, scope, created_node)? {
        Some(SignalSchedule::Constant(v)) => Ok(Some(v)),
        Some(SignalSchedule::Step { .. }) => Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("induction `{port_name}` requires a constant history"),
        }),
        None => Ok(None),
    }
}

fn bind_schedule(
    graph: &mut LoweringGraph,
    port: crate::PortRef,
    schedule: SignalSchedule,
) -> Result<(), LoweringError> {
    match schedule {
        SignalSchedule::Constant(v) => {
            graph
                .builder_mut()
                .boundary(port, Box::new(move |_, _, out| out[0] = v))?;
        }
        SignalSchedule::Step {
            t_switch_s,
            before,
            after,
        } => {
            graph.builder_mut().scheduled_boundary(
                port,
                Box::new(move |t_s, _, out| {
                    out[0] = if t_s < t_switch_s { before } else { after };
                }),
                vec![t_switch_s],
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn lower_induction_cooktop(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();

    let mesh_rings = match ctx.chosen_rung {
        FidelityRung::OneDField { cells } if (1..=32).contains(cells) => *cells as usize,
        _ => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "induction cooktop requires OneDField { cells } in 1..=32 radial bands"
                    .to_owned(),
            });
        }
    };

    let DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) =
        &ctx.part.geometry
    else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "induction cooktop requires Cylinder { radius, height } cookware/load geometry"
                .to_owned(),
        });
    };
    let (r_m, h_m) = (radius.value, height.value);
    if !(r_m.is_finite() && r_m > 0.0 && h_m.is_finite() && h_m > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "induction cooktop cylinder radius and height must be positive finite"
                .to_owned(),
        });
    }
    let vessel_d_m = 2.0 * r_m;
    let vol_m3 = PI * r_m * r_m * h_m;

    let [mat_ref] = ctx.part.materials.as_slice() else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "induction cooktop requires exactly one load material card".to_owned(),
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

    let therm_name = format!("{}.thermal", ctx.part.name);
    let coil_name = format!("{}.induction_coil", ctx.part.name);

    let pan_d_m =
        consume_constant_port_param(ctx, graph, "pan-diameter", LENGTH_DIMS, &scope, &coil_name)?
            .unwrap_or(vessel_d_m);

    let pan_preset =
        consume_constant_port_param(ctx, graph, "pan-preset", Dims::NONE, &scope, &coil_name)?;

    let cookware = if let Some(code) = pan_preset {
        let rounded = code.round();
        if (code - rounded).abs() > 1.0e-9 {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "pan-preset must be integer 1 (tri-ply), 2 (cast-iron), or 3 (pure-aluminum); got {code}"
                ),
            });
        }
        match rounded as i64 {
            1 => CookwareBaseSpec::tri_ply_stainless(pan_d_m),
            2 => CookwareBaseSpec::cast_iron(pan_d_m),
            3 => CookwareBaseSpec::pure_aluminum(pan_d_m),
            other => {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!("unsupported pan-preset {other}; expected 1, 2, or 3"),
                });
            }
        }
    } else {
        let sigma_ref_s_m = if let Some(s) = consume_constant_port_param(
            ctx,
            graph,
            "pan-conductivity",
            CONDUCTIVITY_DIMS,
            &scope,
            &coil_name,
        )? {
            s
        } else if let Some(prop) = pick_property_name(
            card,
            &["electrical_conductivity", "electrical-conductivity"],
        ) {
            let (q, _) = ctx.query_material(&mut recorder, 0, prop, "electrical_conductivity")?;
            if q.dims != CONDUCTIVITY_DIMS || !(q.value > 0.0 && q.value.is_finite()) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "electrical_conductivity must be positive finite S/m".to_owned(),
                });
            }
            q.value
        } else if let Some(prop) =
            pick_property_name(card, &["electrical_resistivity", "electrical-resistivity"])
        {
            let (q, _) = ctx.query_material(&mut recorder, 0, prop, "electrical_resistivity")?;
            if q.dims != RESISTIVITY_DIMS || !(q.value > 0.0 && q.value.is_finite()) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "electrical_resistivity must be positive finite ohm*m".to_owned(),
                });
            }
            1.0 / q.value
        } else {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "induction part requires either `:port \"pan-preset\"` (1..=3), `:port \"pan-conductivity\"`, or electrical conductivity/resistivity on its material card".to_owned(),
            });
        };
        let thickness_m = consume_constant_port_param(
            ctx,
            graph,
            "pan-thickness",
            LENGTH_DIMS,
            &scope,
            &coil_name,
        )?
        .unwrap_or(DEFAULT_PAN_THICKNESS_M);
        let mu_r = consume_constant_port_param(
            ctx,
            graph,
            "relative-permeability",
            Dims::NONE,
            &scope,
            &coil_name,
        )?
        .unwrap_or(1.0);
        let curie_k = consume_constant_port_param(
            ctx,
            graph,
            "curie-temperature",
            TEMPERATURE_DIMS,
            &scope,
            &coil_name,
        )?
        .unwrap_or(DEFAULT_CURIE_TEMP_K);
        CookwareBaseSpec {
            diameter_m: pan_d_m,
            layers: vec![CookwareLayerSpec {
                thickness_m,
                sigma_ref_s_m,
                resistivity_temp_coeff_per_k: 0.001_5,
                t_ref_k: 293.15,
                mu_r_zero_field: mu_r,
                h_sat_a_m: if mu_r > 1.0 { 15_000.0 } else { 1.0e6 },
                curie_temp_k: curie_k,
            }],
        }
    };

    let mut config = InductionCoilConfig::commercial_3500w(cookware, 1);
    if let Some(v) =
        consume_constant_port_param(ctx, graph, "rated-power", POWER_DIMS, &scope, &coil_name)?
    {
        config.rated_power_w = v;
    }
    if let Some(v) = consume_constant_port_param(
        ctx,
        graph,
        "coil-outer-diameter",
        LENGTH_DIMS,
        &scope,
        &coil_name,
    )? {
        config.coil_outer_diameter_m = v;
    }
    if let Some(v) = consume_constant_port_param(
        ctx,
        graph,
        "coil-inner-diameter",
        LENGTH_DIMS,
        &scope,
        &coil_name,
    )? {
        config.coil_inner_diameter_m = v;
    }
    if let Some(v) =
        consume_constant_port_param(ctx, graph, "coil-turns", Dims::NONE, &scope, &coil_name)?
    {
        let rounded = v.round();
        if !(v.is_finite() && rounded >= 1.0 && rounded <= f64::from(u32::MAX)) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("coil-turns must be a positive integer, got {v}"),
            });
        }
        config.coil_turns = rounded as u32;
    }
    if let Some(v) = consume_constant_port_param(
        ctx,
        graph,
        "coil-ac-resistance",
        RESISTANCE_DIMS,
        &scope,
        &coil_name,
    )? {
        config.coil_ac_resistance_ref_ohm = v;
    }
    if let Some(v) = consume_constant_port_param(
        ctx,
        graph,
        "inverter-efficiency",
        Dims::NONE,
        &scope,
        &coil_name,
    )? {
        config.inverter_efficiency = v;
    }
    if let Some(v) = consume_constant_port_param(
        ctx,
        graph,
        "coil-heat-capacity",
        HEAT_CAPACITY_DIMS,
        &scope,
        &coil_name,
    )? {
        config.coil_heat_capacity_j_per_k = v;
    }
    if let Some(v) = consume_constant_port_param(
        ctx,
        graph,
        "coil-ambient-conductance",
        CONDUCTANCE_DIMS,
        &scope,
        &coil_name,
    )? {
        config.coil_ambient_conductance_w_per_k = v;
    }

    let power_cmd =
        consume_signal_port(ctx, graph, "power-command", POWER_DIMS, &scope, &coil_name)?
            .ok_or_else(|| LoweringError::Invalid {
                item: scope.clone(),
                detail: "induction cooktop requires a `power-command` [W] source on the part"
                    .to_owned(),
            })?;
    let declared_supply_v = consume_constant_port_param(
        ctx,
        graph,
        "supply-voltage",
        VOLTAGE_DIMS,
        &scope,
        &coil_name,
    )?;
    let supply_v = declared_supply_v.unwrap_or(DEFAULT_SUPPLY_VOLTAGE_V);
    let freq_sched = consume_signal_port(
        ctx,
        graph,
        "frequency-hz",
        FREQUENCY_DIMS,
        &scope,
        &coil_name,
    )?
    .unwrap_or(SignalSchedule::Constant(DEFAULT_FREQUENCY_HZ));
    let gap_sched = consume_signal_port(ctx, graph, "pan-gap", LENGTH_DIMS, &scope, &coil_name)?
        .unwrap_or(SignalSchedule::Constant(DEFAULT_PAN_GAP_M));
    let vessel_cap_j_k = consume_constant_port_param(
        ctx,
        graph,
        "vessel-heat-capacity",
        HEAT_CAPACITY_DIMS,
        &scope,
        &therm_name,
    )?
    .unwrap_or(0.0);
    if !(vessel_cap_j_k.is_finite() && vessel_cap_j_k >= 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "vessel-heat-capacity must be finite and non-negative".to_owned(),
        });
    }

    let coil = InductionCoilComponent::with_mesh_rings(config, mesh_rings).map_err(|err| {
        LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("InductionCoilComponent refused: {err}"),
        }
    })?;

    let load_mass_kg = rho.value * vol_m3;
    let total_cap_j_k = load_mass_kg * cp.value + vessel_cap_j_k;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "vessel_diameter",
        vessel_d_m,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "2 * radius",
    );
    recorder.record_geometry_derived(
        "volume",
        vol_m3,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "pi * radius^2 * height",
    );
    recorder.record_geometry_derived(
        "load_mass",
        load_mass_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "density * volume",
    );
    recorder.record_geometry_derived(
        "heat_capacity",
        total_cap_j_k,
        HEAT_CAPACITY_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "load_mass * specific_heat_capacity + vessel_heat_capacity",
    );
    recorder.record_declared_field(
        "eddy_mesh_rings",
        mesh_rings as f64,
        Dims::NONE,
        &scope,
        "fidelity.one_d_field.cells",
    );
    if let Some(v) = declared_supply_v {
        recorder.record_declared_field(
            "supply_voltage",
            v,
            VOLTAGE_DIMS,
            &scope,
            "source.supply-voltage",
        );
    }

    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);
    let t_amb = ctx.draft.input().environment.base.ambient_temperature.value;
    recorder.record_declared_field(
        "ambient_temperature",
        t_amb,
        TEMPERATURE_DIMS,
        "environment",
        "environment.base.ambient_temperature",
    );

    let cap = HeatCapacity::new(total_cap_j_k).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let cap = control::publish_heat_if_sensed(ctx, cap);

    let therm_node =
        graph.add_with_tangent_and_residual(&therm_name, Some(ctx.part.entity), cap, t_init)?;
    let coil_node =
        graph.add_with_tangent(&coil_name, None, coil, InductionCoilState::new(t_amb))?;

    let therm_port = graph.port(therm_node, "heat")?;
    let elec_port = graph.port(coil_node, "electrical")?;
    let cmd_port = graph.port(coil_node, "power_command")?;
    let freq_port = graph.port(coil_node, "frequency_hz")?;
    let gap_port = graph.port(coil_node, "pan_gap_m")?;
    let pan_heat_port = graph.port(coil_node, "pan_heat")?;
    let amb_port = graph.port(coil_node, "ambient_loss")?;
    let status_port = graph.port(coil_node, "status")?;

    graph.attach_common_effort(therm_port, pan_heat_port, 1.0);
    graph.set_initial_guess(pan_heat_port, vec![t_init]);

    graph
        .builder_mut()
        .boundary(elec_port, Box::new(move |_, _, out| out[0] = supply_v))?;
    bind_schedule(graph, cmd_port, power_cmd)?;
    bind_schedule(graph, freq_port, freq_sched)?;
    bind_schedule(graph, gap_port, gap_sched)?;

    let sink_name = format!("{}_coil_ambient", ctx.part.name.replace('-', "_"));
    let sink = heat_sink(&sink_name, t_amb).map_err(|err| LoweringError::Invalid {
        item: scope,
        detail: format!("ambient sink '{sink_name}' refused: {err:?}"),
    })?;
    graph.add_heat_route(
        amb_port,
        Vec::new(),
        Some(sink),
        RouteTemperature::Fixed(t_amb),
    );

    graph.expose_port(ctx.part.entity, "thermal", therm_port);
    graph.expose_sensor(ctx.part.entity, "status", status_port, Dims::NONE)?;
    control::expose_signals(graph, ctx.part.entity, therm_node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![therm_name, coil_name],
        property_receipts,
        parameter_sources,
    })
}
