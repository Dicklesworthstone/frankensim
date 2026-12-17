//! 3-D laminar voxel conjugate heat-transfer (CHT) lowering onto
//! `fs_lbm::conjugate::component::VoxelChtDomain`
//! (bead `frankensim-rc-1109-root-3gc12.11.19`).
//!
//! Lowers `(Solid, {Thermal, Fluid}, LatticeBoltzmann { dx })` box parts
//! representing a laminar half-pitch flat-strip fin channel (`x in [0, lx]`
//! streamwise, `y in [0, y_fl]` air channel + `y in [y_fl, ly]` solid fin,
//! `z in [0, lz]` fin height with isothermal base on `z_min`).
//!
//! The solid card supplies density and specific heat capacity. It supplies
//! thermal conductivity only when the assembly omits `"solid-conductivity"`.
//! Fluid properties come from required constant port sources
//! (`"fluid-density"`, `"fluid-specific-heat"`,
//! `"fluid-conductivity"`, `"fluid-kinematic-viscosity"`).
//!
//! Enforces the L4 validated laminar flat-strip fin envelope
//! (`Re = V * D_h / nu <= 2000`) loudly via
//! `VoxelChtDomain::from_laminar_flow`; supercritical Reynolds numbers or
//! nonfinite card properties refuse without building a system.

#![deny(unsafe_code)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, Cx, ExecMode, StreamKey};
use fs_lbm::conjugate::component::{MAX_LAMINAR_FLAT_FIN_RE, VoxelChtDomain, VoxelChtState};
use fs_lbm::conjugate::{
    ConvectionScheme, EnergyConfig, FluidProperties, FvBoundary, MomentumReconstruction,
    SimpleConfig, SolidMaterial, ThermalFace, ThermalSetup, Voxel, VoxelDomain,
};
use fs_lbm::d3q19::Face3;
use fs_matdb::MaterialCard;
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, FidelityRung, PhysicsDomain, PrimitiveShape, ProbeKind,
    SourceTarget, TimeHistory,
};

use crate::lowering::{
    FidelityRungKind, LENGTH_DIMS, LoweredPartOutput, LoweringError, LoweringGraph,
    LoweringRegistry, Observed, PartLoweringContext, PartLoweringKey, ProvenanceRecorder,
    SourceLoweringReceipt, TEMPERATURE_DIMS, VOLUME_DIMS, geometry_generator_label,
    lumped_initial_temp,
};

const CHT_COMPONENT: &str = "fs_lbm::conjugate::component::VoxelChtDomain";
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);
const CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);
const KIN_VISC_DIMS: Dims = Dims([2, 0, -1, 0, 0, 0]);
const VELOCITY_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);
const MAX_CELLS: usize = 32_768;

/// Register the 3-D voxel CHT part constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Solid,
        [PhysicsDomain::Thermal, PhysicsDomain::Fluid],
        FidelityRungKind::LatticeBoltzmann,
    );
    registry.register_part_verified(key, &[CHT_COMPONENT], lower_voxel_cht)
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
    target_node: &str,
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
                    detail: format!(
                        "duplicate `{port_name}` source on CHT part `{}`",
                        ctx.part.name
                    ),
                });
            }
            let val = match &src.history {
                TimeHistory::Constant(qty) => {
                    if qty.dims != expected_dims {
                        return Err(LoweringError::Invalid {
                            item: scope.to_owned(),
                            detail: format!(
                                "source `{}` on port `{port_name}` has dimensions {:?}, expected {:?}",
                                src.name, qty.dims, expected_dims
                            ),
                        });
                    }
                    qty.value
                }
                _ => {
                    return Err(LoweringError::Invalid {
                        item: scope.to_owned(),
                        detail: format!(
                            "source `{}` on `{port_name}` must be constant for CHT lowering",
                            src.name
                        ),
                    });
                }
            };
            found = Some((idx, src.name.clone(), val));
        }
    }
    if let Some((idx, src_name, val)) = found {
        let mut src_rec = ProvenanceRecorder::default();
        src_rec.record_declared_field(
            port_name,
            val,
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
                created_nodes: vec![target_node.to_owned()],
                parameter_sources,
            },
        );
        Ok(Some(val))
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_lines)]
fn lower_voxel_cht(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let dx_target = match ctx.chosen_rung {
        FidelityRung::LatticeBoltzmann { dx } if dx.value.is_finite() && dx.value > 0.0 => dx.value,
        other => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("VoxelChtDomain requires LatticeBoltzmann {{ dx > 0 }}, got {other:?}"),
            });
        }
    };

    let DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) = &ctx.part.geometry
    else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "VoxelChtDomain requires Box { lx, ly, lz } primitive geometry".to_owned(),
        });
    };
    let (l_x, y_tot, h_f) = (lx.value, ly.value, lz.value);
    if !(l_x.is_finite()
        && l_x > 0.0
        && y_tot.is_finite()
        && y_tot > 0.0
        && h_f.is_finite()
        && h_f > 0.0)
    {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "VoxelChtDomain box dimensions must be positive finite".to_owned(),
        });
    }

    let mut recorder = ProvenanceRecorder::default();
    let mat_ref = ctx
        .part
        .materials
        .first()
        .ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "VoxelChtDomain requires a solid material card".to_owned(),
        })?;
    let card = ctx
        .cards
        .material(&mat_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: scope.clone(),
            card_kind: "material",
            card_hash: mat_ref.card,
        })?;

    let rho_prop =
        pick_property_name(card, &["density", "mass_density", "mass-density"]).unwrap_or("density");
    let cp_prop = pick_property_name(
        card,
        &["specific_heat_capacity", "specific-heat-capacity"],
    )
    .unwrap_or("specific_heat_capacity");
    let (rho_s, _) = ctx.query_material(&mut recorder, 0, rho_prop, "solid.density")?;
    let (cp_s, _) =
        ctx.query_material(&mut recorder, 0, cp_prop, "solid.specific_heat_capacity")?;

    let node_name = format!("{}.cht", ctx.part.name);
    let y_fl = consume_constant_port_param(
        ctx,
        graph,
        "channel-half-width",
        LENGTH_DIMS,
        &scope,
        &node_name,
    )?
    .ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail: "VoxelChtDomain requires constant `channel-half-width` [m] source".to_owned(),
    })?;
    if !(y_fl.is_finite() && y_fl > 0.0 && y_fl < y_tot) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("channel-half-width {y_fl} m must lie strictly inside (0, ly={y_tot})"),
        });
    }
    let y_solid = y_tot - y_fl;

    let v_inlet = consume_constant_port_param(
        ctx,
        graph,
        "inlet-velocity",
        VELOCITY_DIMS,
        &scope,
        &node_name,
    )?
    .ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail: "VoxelChtDomain requires constant `inlet-velocity` [m/s] source".to_owned(),
    })?;
    if !(v_inlet.is_finite() && v_inlet > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("inlet-velocity must be positive finite, got {v_inlet}"),
        });
    }

    let k_s_override = consume_constant_port_param(
        ctx,
        graph,
        "solid-conductivity",
        CONDUCTIVITY_DIMS,
        &scope,
        &node_name,
    )?;
    let k_solid = match k_s_override {
        Some(k) => k,
        None => {
            let prop = pick_property_name(card, &["thermal_conductivity", "thermal-conductivity"])
                .unwrap_or("thermal_conductivity");
            let (k, _) =
                ctx.query_material(&mut recorder, 0, prop, "solid.thermal_conductivity")?;
            k.value
        }
    };

    let rho_f = consume_constant_port_param(
        ctx,
        graph,
        "fluid-density",
        DENSITY_DIMS,
        &scope,
        &node_name,
    )?
    .ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail: "VoxelChtDomain requires constant `fluid-density` [kg/m^3] source".to_owned(),
    })?;
    let cp_f = consume_constant_port_param(
        ctx,
        graph,
        "fluid-specific-heat",
        SPECIFIC_HEAT_DIMS,
        &scope,
        &node_name,
    )?
    .ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail: "VoxelChtDomain requires constant `fluid-specific-heat` [J/(kg*K)] source"
            .to_owned(),
    })?;
    let k_f = consume_constant_port_param(
        ctx,
        graph,
        "fluid-conductivity",
        CONDUCTIVITY_DIMS,
        &scope,
        &node_name,
    )?
    .ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail: "VoxelChtDomain requires constant `fluid-conductivity` [W/(m*K)] source".to_owned(),
    })?;
    let nu_f = consume_constant_port_param(
        ctx,
        graph,
        "fluid-kinematic-viscosity",
        KIN_VISC_DIMS,
        &scope,
        &node_name,
    )?
    .ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail: "VoxelChtDomain requires constant `fluid-kinematic-viscosity` [m^2/s] source"
            .to_owned(),
    })?;

    let base_temp = consume_constant_port_param(
        ctx,
        graph,
        "base-temp",
        TEMPERATURE_DIMS,
        &scope,
        &node_name,
    )?;
    let mut observed_base = None;
    for probe in &ctx.draft.input().probes {
        if let ProbeKind::FieldQuantity {
            target, quantity, ..
        } = &probe.kind
            && *target == ctx.part.entity
            && quantity.name == "heat_rate"
        {
            if quantity.dims != crate::lowering::POWER_DIMS {
                return Err(LoweringError::Invalid {
                    item: probe.name.clone(),
                    detail: "heat_rate requires watt dimensions (2 1 -3 0 0 0)".to_owned(),
                });
            }
            if base_temp.is_none() {
                return Err(LoweringError::Invalid {
                    item: probe.name.clone(),
                    detail: "voxel heat_rate needs a prescribed base-temp for the initial flux"
                        .to_owned(),
                });
            }
            observed_base = base_temp;
        }
    }
    let inlet_temp = consume_constant_port_param(
        ctx,
        graph,
        "inlet-temp",
        TEMPERATURE_DIMS,
        &scope,
        &node_name,
    )?;
    let nx_opt = consume_constant_port_param(ctx, graph, "nx", Dims::NONE, &scope, &node_name)?;
    let ny_fl_opt =
        consume_constant_port_param(ctx, graph, "ny-fluid", Dims::NONE, &scope, &node_name)?;
    let ny_sol_opt =
        consume_constant_port_param(ctx, graph, "ny-solid", Dims::NONE, &scope, &node_name)?;
    let nz_opt = consume_constant_port_param(ctx, graph, "nz", Dims::NONE, &scope, &node_name)?;

    for (label, val) in [
        ("solid.density", rho_s.value),
        ("solid.specific_heat_capacity", cp_s.value),
        ("solid.conductivity", k_solid),
        ("fluid.density", rho_f),
        ("fluid.specific_heat", cp_f),
        ("fluid.conductivity", k_f),
        ("fluid.kinematic_viscosity", nu_f),
    ] {
        if !(val.is_finite() && val > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!("{label} must be positive finite, got {val}"),
            });
        }
    }

    let parse_count = |opt: Option<f64>, fallback: usize, label: &str| -> Result<usize, LoweringError> {
        match opt {
            Some(v) => {
                if !(v.is_finite() && v >= 1.0 && (v - v.round()).abs() <= 1.0e-9 && v <= 256.0) {
                    return Err(LoweringError::Invalid {
                        item: scope.clone(),
                        detail: format!("{label} must be an integer in 1..=256, got {v}"),
                    });
                }
                Ok(v.round() as usize)
            }
            None => Ok(fallback),
        }
    };
    let nx = parse_count(nx_opt, ((l_x / dx_target).round() as usize).clamp(4, 128), "nx")?;
    let ny_f = parse_count(
        ny_fl_opt,
        ((y_fl / dx_target).round() as usize).clamp(2, 64),
        "ny-fluid",
    )?;
    let ny_s = parse_count(
        ny_sol_opt,
        ((y_solid / dx_target).round() as usize).clamp(2, 64),
        "ny-solid",
    )?;
    let nz = parse_count(nz_opt, ((h_f / dx_target).round() as usize).clamp(4, 128), "nz")?;
    let ny = ny_f + ny_s;
    let total_cells = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .unwrap_or(usize::MAX);
    if total_cells > MAX_CELLS {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("voxel grid {nx}x({ny_f}+{ny_s})x{nz} = {total_cells} exceeds limit {MAX_CELLS}"),
        });
    }

    // Channel hydraulic diameter for parallel flat-strip fins of full channel width b = 2 * y_fl.
    let b_full = 2.0 * y_fl;
    let d_h = 2.0 * b_full * h_f / (b_full + h_f);
    let re = v_inlet * d_h / nu_f;
    if !(re.is_finite() && re > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "Reynolds number must be finite and positive".to_owned(),
        });
    }
    if re > MAX_LAMINAR_FLAT_FIN_RE {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "Reynolds number {re:.3} exceeds laminar CHT ceiling {MAX_LAMINAR_FLAT_FIN_RE:.3}"
            ),
        });
    }
    let Some(gate) = ctx.setup_gate else {
        recorder.record_declared_field(
            "voxel_count",
            total_cells as f64,
            Dims::NONE,
            &scope,
            "nx * (ny_fluid + ny_solid) * nz",
        );
        let (property_receipts, parameter_sources) = recorder.finish();
        return Ok(LoweredPartOutput {
            created_nodes: Vec::new(),
            property_receipts,
            parameter_sources,
        });
    };
    if gate.is_requested() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "cancelled before laminar flow setup".to_owned(),
        });
    }

    let wx = vec![l_x / (nx as f64); nx];
    let mut wy = Vec::with_capacity(ny);
    wy.extend(std::iter::repeat_n(y_fl / (ny_f as f64), ny_f));
    wy.extend(std::iter::repeat_n(y_solid / (ny_s as f64), ny_s));
    let wz = vec![h_f / (nz as f64); nz];

    let domain = VoxelDomain::graded_from_fn([wx, wy, wz], |[_x, y, _z]| {
        if y >= y_fl {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("VoxelDomain refused: {err}"),
    })?;

    let fluid = FluidProperties {
        density_kg_m3: rho_f,
        specific_heat_j_kg_k: cp_f,
        conductivity_w_m_k: k_f,
        kinematic_viscosity_m2_s: nu_f,
    };
    let mut solid = SolidMaterial::new(card.id().to_string(), k_solid);
    solid.volumetric_heat_capacity_j_m3_k = Some(rho_s.value * cp_s.value);

    let flow_faces = [
        FvBoundary::Inlet {
            velocity: [v_inlet, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
        FvBoundary::wall(),
        FvBoundary::wall(),
    ];
    let mut flow_config = SimpleConfig::new(flow_faces);
    flow_config.scheme = ConvectionScheme::Upwind;
    flow_config.momentum_reconstruction = MomentumReconstruction::Minmod;
    flow_config.tolerance = 1.0e-6;

    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);
    let t_in = inlet_temp.unwrap_or(ctx.draft.input().environment.base.ambient_temperature.value);
    let t_b = base_temp.unwrap_or(t_init);

    let thermal_faces = [
        ThermalFace::Inflow { temperature: t_in },
        ThermalFace::Outflow {
            backflow_temperature: t_in,
        },
        ThermalFace::Adiabatic,
        ThermalFace::Adiabatic,
        ThermalFace::Temperature(t_b),
        ThermalFace::Adiabatic,
    ];
    let thermal_setup = ThermalSetup::new(thermal_faces);
    let energy_config = EnergyConfig {
        scheme: ConvectionScheme::Exponential,
        tolerance: 1.0e-12,
        max_iterations: 50_000,
    };

    let pool = ArenaPool::new(ArenaConfig::default());
    let cht = pool.scope(|arena| {
        let key = StreamKey {
            seed: 0,
            kernel_id: 1119,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        VoxelChtDomain::from_laminar_flow(
            domain,
            fluid,
            vec![solid],
            &flow_config,
            thermal_setup,
            energy_config,
            Face3::ZMin,
            Face3::XMin,
            Face3::XMax,
            re,
            MAX_LAMINAR_FLAT_FIN_RE,
            &cx,
        )
    })
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("VoxelChtDomain laminar flow refused: {err}"),
    })?;

    let state = cht.uniform_state(t_init).map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("VoxelChtState refused: {err}"),
    })?;

    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "hydraulic_diameter",
        d_h,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "2 * (2 * channel_half_width) * lz / (2 * channel_half_width + lz)",
    );
    recorder.record_geometry_derived(
        "domain_volume",
        l_x * y_tot * h_f,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "lx * ly * lz",
    );
    recorder.record_declared_field(
        "reynolds_number",
        re,
        Dims::NONE,
        &scope,
        "inlet_velocity * hydraulic_diameter / fluid_kinematic_viscosity",
    );
    recorder.record_declared_field(
        "voxel_count",
        total_cells as f64,
        Dims::NONE,
        &scope,
        "nx * (ny_fluid + ny_solid) * nz",
    );

    // At t=0 there is no accepted port output. Use the owner's identical
    // half-cell conduction law on the initial state, before moving it.
    let initial_w = observed_base.map(|tb| cht.base_face_inflow_w(&state.temperature_k, tb));
    let node = graph.add_with_tangent(&node_name, Some(ctx.part.entity), cht, state)?;
    let base_port = graph.port(node, "base_heat")?;
    let conv_port = graph.port(node, "convection_sink")?;
    let src_port = graph.port(node, "source_heat")?;

    graph.builder_mut().boundary(
        conv_port,
        Box::new(move |_, _, values| values[0] = t_in),
    )?;
    if let Some(tb) = base_temp {
        graph
            .builder_mut()
            .boundary(base_port, Box::new(move |_, _, values| values[0] = tb))?;
    } else {
        graph.expose_port(ctx.part.entity, "base-thermal", base_port);
        graph.expose_port(ctx.part.entity, "z_min", base_port);
    }
    graph.expose_port(ctx.part.entity, "thermal", src_port);
    graph.expose_port(ctx.part.entity, "source-heat", src_port);
    graph.bind_zero_boundary_if_unconnected(src_port);

    graph.observers.insert(
        ctx.part.entity,
        Box::new(move |sys| {
            let st = sys.state::<VoxelChtState>(node)?;
            let max_t = st
                .temperature_k
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if !max_t.is_finite() {
                return None;
            }
            let Some(initial_w) = initial_w else {
                return Some(Observed::Cell(max_t));
            };
            let base_heat_w = if sys.steps() == 0 {
                initial_w
            } else {
                *sys.last_output(base_port).first()?
            };
            base_heat_w.is_finite().then_some(Observed::VoxelCht {
                peak_temperature_k: max_t,
                base_heat_w,
            })
        }),
    );

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}
