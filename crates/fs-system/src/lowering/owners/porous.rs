//! 1-D Luikov coupled heat-and-moisture porous body lowering onto
//! `fs_porous::component::PorousBody1d`.
//!
//! Lowers `(Solid, {Thermal, Fluid}, OneDField { cells })` parts (`cells in 2..=512`)
//! from `Box { lx, ly, lz }` (`Geometry1d::Slab`, thickness along `x`, face area
//! `ly * lz`, exposing `"thermal"`/`"x_max"` on `surface_heat_outer` and
//! `"x_min"`/`"inner-thermal"` on `surface_heat_inner`), `Cylinder { radius, height }`,
//! or `Sphere { radius }`.
//!
//! Thermophysical properties (`density`, `specific_heat_capacity` /
//! `specific-heat-capacity`, and `thermal_conductivity` / `thermal-conductivity`)
//! are queried from the part's declared `MaterialCard` with full provenance.
//! Luikov mass-transfer and Soret thermodiffusion parameters are supplied as
//! constant sources targeting the part:
//! - `:port "moisture-diffusivity"` (required, `[m^2/s]`, `Dims([2, 0, -1, 0, 0, 0])`)
//! - `:port "thermogradient-coeff"` (optional Soret `delta_T`, `[1/K]`, `Dims([0, 0, 0, -1, 0, 0])`, default `0.0`)
//! - `:port "initial-moisture"` (optional dry-basis mass ratio `X_0 > 0`, dimensionless, default `0.20`)
//! - `:port "phase-change-criterion"` (optional Luikov `epsilon in [0, 1]`, dimensionless, default `0.0`)
//!
//! Unconnected thermal faces and the `surface_gas_stream` port fall back to
//! zero-flux (insulated / impermeable) boundaries via
//! `bind_zero_boundary_if_unconnected`, while `Observed::Cell` reports the
//! outer-surface temperature [K] for declarative `thermocouple` probes.

#![deny(unsafe_code)]

use core::f64::consts::PI;

use fs_matdb::MaterialCard;
use fs_porous::component::{PorousBody1d, PorousBody1dConfig, PorousBodyState};
use fs_porous::kinetics::KineticsPack;
use fs_porous::solver1d::{
    AleDeformationSpec, CapillaryClosureSpec, ConstantThermalOverride, Geometry1d,
    LuikovCouplingSpec, PorousMaterialSpec, StepConfig1d,
};
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, FidelityRung, PhysicsDomain, PrimitiveShape, SourceTarget,
    TimeHistory,
};

use crate::lowering::{
    AREA_DIMS, FidelityRungKind, LENGTH_DIMS, LoweredPartOutput, LoweringError, LoweringGraph,
    LoweringRegistry, Observed, PartLoweringContext, PartLoweringKey, ProvenanceRecorder,
    SourceLoweringReceipt, VOLUME_DIMS, geometry_generator_label, lumped_initial_temp,
};

const POROUS_COMPONENT: &str = "fs_porous::component::PorousBody1d";
const DIFFUSIVITY_DIMS: Dims = Dims([2, 0, -1, 0, 0, 0]);
const INV_TEMP_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);
const DEFAULT_INITIAL_MOISTURE: f64 = 0.20;

/// Register the 1-D Luikov coupled heat-moisture porous body part constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Solid,
        [PhysicsDomain::Thermal, PhysicsDomain::Fluid],
        FidelityRungKind::OneDField,
    );
    registry.register_part_verified(key, &[POROUS_COMPONENT], lower_luikov_porous_body)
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
                        "duplicate `{port_name}` source on Luikov porous body part `{}`",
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
                            "source `{}` on `{port_name}` must be constant for Luikov porous lowering",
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
fn lower_luikov_porous_body(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let n_cells = match ctx.chosen_rung {
        FidelityRung::OneDField { cells } if (2..=512).contains(cells) => *cells as usize,
        FidelityRung::OneDField { cells } => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "Luikov PorousBody1d requires 2..=512 1-D cells, got {cells}"
                ),
            });
        }
        other => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "Luikov PorousBody1d requires OneDField fidelity rung, got {other:?}"
                ),
            });
        }
    };

    let (geometry, include_inner_heat, vol_m3, area_m2, thick_m, vol_formula, area_formula) =
        match &ctx.part.geometry {
            DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
                let (t, w, h) = (lx.value, ly.value, lz.value);
                if !(t.is_finite() && t > 0.0 && w.is_finite() && w > 0.0 && h.is_finite() && h > 0.0)
                {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: "Luikov porous slab box dimensions must be positive finite"
                            .to_owned(),
                    });
                }
                let area = w * h;
                (
                    Geometry1d::Slab {
                        area_m2: area,
                        thickness_m: t,
                    },
                    true,
                    area * t,
                    area,
                    t,
                    "lx * ly * lz",
                    "ly * lz",
                )
            }
            DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
                let (r, l) = (radius.value, height.value);
                if !(r.is_finite() && r > 0.0 && l.is_finite() && l > 0.0) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: "Luikov porous cylinder radius and height must be positive finite"
                            .to_owned(),
                    });
                }
                let area = 2.0 * PI * r * l;
                (
                    Geometry1d::Cylinder {
                        radius_m: r,
                        length_m: l,
                    },
                    false,
                    PI * r * r * l,
                    area,
                    r,
                    "pi * radius^2 * height",
                    "2 * pi * radius * height",
                )
            }
            DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius }) => {
                let r = radius.value;
                if !(r.is_finite() && r > 0.0) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: "Luikov porous sphere radius must be positive finite".to_owned(),
                    });
                }
                let area = 4.0 * PI * r * r;
                (
                    Geometry1d::Sphere { radius_m: r },
                    false,
                    (4.0 / 3.0) * PI * r * r * r,
                    area,
                    r,
                    "(4/3) * pi * radius^3",
                    "4 * pi * radius^2",
                )
            }
            _ => {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "Luikov porous body requires Box, Cylinder, or Sphere primitive geometry"
                        .to_owned(),
                });
            }
        };

    let mut recorder = ProvenanceRecorder::default();
    let mat_ref = ctx
        .part
        .materials
        .first()
        .ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "Luikov porous body requires a material card".to_owned(),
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
    let k_prop = pick_property_name(card, &["thermal_conductivity", "thermal-conductivity"])
        .unwrap_or("thermal_conductivity");

    let (rho, _) = ctx.query_material(&mut recorder, 0, rho_prop, "density")?;
    let (cp, _) = ctx.query_material(&mut recorder, 0, cp_prop, "specific_heat_capacity")?;
    let (k_th, _) = ctx.query_material(&mut recorder, 0, k_prop, "thermal_conductivity")?;

    let node_name = format!("{}.porous", ctx.part.name);
    let d_m = consume_constant_port_param(
        ctx,
        graph,
        "moisture-diffusivity",
        DIFFUSIVITY_DIMS,
        &scope,
        &node_name,
    )?
    .ok_or_else(|| LoweringError::Invalid {
        item: scope.clone(),
        detail: "Luikov porous body requires a constant `moisture-diffusivity` [m^2/s] source on the part"
            .to_owned(),
    })?;
    let delta_t = consume_constant_port_param(
        ctx,
        graph,
        "thermogradient-coeff",
        INV_TEMP_DIMS,
        &scope,
        &node_name,
    )?
    .unwrap_or(0.0);
    let x0 = consume_constant_port_param(
        ctx,
        graph,
        "initial-moisture",
        Dims::NONE,
        &scope,
        &node_name,
    )?
    .unwrap_or(DEFAULT_INITIAL_MOISTURE);
    let eps_pc = consume_constant_port_param(
        ctx,
        graph,
        "phase-change-criterion",
        Dims::NONE,
        &scope,
        &node_name,
    )?
    .unwrap_or(0.0);

    if !(d_m.is_finite() && d_m > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("moisture-diffusivity must be positive finite, got {d_m}"),
        });
    }
    if !(x0.is_finite() && x0 > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("initial-moisture must be positive finite, got {x0}"),
        });
    }

    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "characteristic_thickness",
        thick_m,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "1-D transport depth (lx for Slab, radius for Cylinder/Sphere)",
    );
    recorder.record_geometry_derived(
        "outer_surface_area",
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
    recorder.record_declared_field(
        "n_cells",
        n_cells as f64,
        Dims::NONE,
        &scope,
        "fidelity.one_d_field.cells",
    );
    recorder.record_declared_field(
        "luikov.moisture_diffusivity",
        d_m,
        DIFFUSIVITY_DIMS,
        &scope,
        "source:moisture-diffusivity",
    );
    recorder.record_declared_field(
        "luikov.thermogradient_coeff",
        delta_t,
        INV_TEMP_DIMS,
        &scope,
        "source:thermogradient-coeff (default 0)",
    );
    recorder.record_declared_field(
        "luikov.initial_moisture",
        x0,
        Dims::NONE,
        &scope,
        "source:initial-moisture (default 0.20)",
    );
    recorder.record_declared_field(
        "luikov.phase_change_criterion",
        eps_pc,
        Dims::NONE,
        &scope,
        "source:phase-change-criterion (default 0)",
    );

    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);

    let mut mat = PorousMaterialSpec::potato_fry().map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("base porous material spec failed: {err}"),
    })?;
    mat.solid_density_kg_m3 = rho.value;
    mat.initial_gas_volume_fraction = 0.005;
    mat.capillary = CapillaryClosureSpec::zero_transport();
    mat.ale = AleDeformationSpec::rigid();
    mat.kinetics = KineticsPack::inert();
    mat.luikov = LuikovCouplingSpec {
        enabled: true,
        moisture_diffusivity_m2_s: d_m,
        thermogradient_coeff_1_per_k: delta_t,
        phase_change_criterion: eps_pc,
        latent_vaporization_j_kg: 2_260_000.0,
    };
    mat.constant_thermal_override = Some(ConstantThermalOverride {
        cp_liquid_j_kg_k: 4_182.0,
        cp_ice_j_kg_k: 2_050.0,
        cp_solid_j_kg_k: cp.value,
        k_liquid_w_m_k: k_th.value,
        k_ice_w_m_k: k_th.value,
        latent_fusion_j_kg: 0.0,
        t_freeze_k: 200.0,
        mushy_delta_t_k: 1.0,
    });

    let body = PorousBody1d::new(PorousBody1dConfig {
        geometry,
        n_cells,
        material: mat,
        step_config: StepConfig1d {
            theta: 0.5,
            max_newton_iters: 16,
            thermal_rel_tol: 1.0e-12,
        },
        include_inner_heat_port: include_inner_heat,
        include_liquid_stream: false,
        include_volumetric_heat: false,
    })
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("PorousBody1d refused config: {err}"),
    })?;

    let state = body
        .initial_profile_state(&vec![t_init; n_cells], &vec![x0; n_cells], None)
        .map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("PorousBody1d initial state refused: {err}"),
        })?;

    let node = graph.add(&node_name, Some(ctx.part.entity), body, state)?;
    let outer_heat = graph.port(node, "surface_heat_outer")?;
    let gas_stream = graph.port(node, "surface_gas_stream")?;

    graph.expose_port(ctx.part.entity, "thermal", outer_heat);
    graph.bind_zero_boundary_if_unconnected(outer_heat);
    graph.bind_zero_boundary_if_unconnected(gas_stream);

    if include_inner_heat {
        let inner_heat = graph.port(node, "surface_heat_inner")?;
        graph.expose_port(ctx.part.entity, "x_max", outer_heat);
        graph.expose_port(ctx.part.entity, "x_min", inner_heat);
        graph.expose_port(ctx.part.entity, "inner-thermal", inner_heat);
        graph.bind_zero_boundary_if_unconnected(inner_heat);
    }

    graph.observers.insert(
        ctx.part.entity,
        Box::new(move |sys| {
            let st = sys.state::<PorousBodyState>(node)?;
            st.inner.cells.last().map(|c| Observed::Cell(c.temperature_k))
        }),
    );

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}
