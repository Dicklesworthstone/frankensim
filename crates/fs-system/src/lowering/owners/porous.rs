//! 1-D Luikov coupled heat-and-moisture / Neumann Stefan phase-change porous
//! body lowering onto `fs_porous::component::PorousBody1d`.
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
//!
//! Two physics modes are admitted via constant sources targeting the part:
//! - **Luikov heat + moisture mode** (`:port "moisture-diffusivity"` `[m^2/s]`):
//!   optional `"thermogradient-coeff"` `[1/K]`, `"initial-moisture"` (default `0.20`),
//!   `"phase-change-criterion"` (default `0.0`).
//! - **Stefan melting/freezing front mode** (`:port "latent-fusion"` `[J/kg] > 0`):
//!   requires `"melting-temp"` `[K]`; optional `"mushy-delta-t"` `[K]` (default `0.25`),
//!   `"liquid-specific-heat"` / `"solid-specific-heat"` `[J/(kg K)]`,
//!   `"liquid-conductivity"` / `"solid-conductivity"` `[W/(m K)]`.
//! - Optional convective/Dirichlet face baths via paired `("x_min-temp", "x_min-htc")`
//!   (Slab only) and/or `("x_max-temp", "x_max-htc")` (`[K]` + `[W/(m^2 K)]`),
//!   wired through conservative `Conductance` + fixed-temperature boundary elements.
//!
//! Unconnected thermal faces and the `surface_gas_stream` port fall back to
//! zero-flux (insulated / impermeable) boundaries via
//! `bind_zero_boundary_if_unconnected`, while `Observed::Cell` reports the
//! outer-surface temperature [K] for declarative `thermocouple` probes.

#![deny(unsafe_code)]

use core::f64::consts::PI;

use fs_matdb::{MaterialCard, PropertyKey, PropertySample, QueryPoint};
use fs_porous::component::{PorousBody1d, PorousBody1dConfig, PorousBodyState};
use fs_porous::kinetics::KineticsPack;
use fs_porous::solver1d::{
    AleDeformationSpec, CapillaryClosureSpec, ConstantThermalOverride, Geometry1d,
    LuikovCouplingSpec, PorousMaterialSpec, StepConfig1d,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, FidelityRung, PhysicsDomain, PrimitiveShape, SourceTarget,
    TimeHistory,
};

use crate::elements::Conductance;
use crate::lowering::{
    AREA_DIMS, CONDUCTANCE_DIMS, FidelityRungKind, LENGTH_DIMS, LoweredPartOutput, LoweringError,
    LoweringGraph, LoweringRegistry, Observed, PartLoweringContext, PartLoweringKey,
    ProvenanceRecorder, SourceLoweringReceipt, TEMPERATURE_DIMS, VOLUME_DIMS,
    geometry_generator_label, lumped_initial_temp, require_mentioned,
};

const POROUS_COMPONENT: &str = "fs_porous::component::PorousBody1d";
const PRESSURE_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const DIFFUSIVITY_DIMS: Dims = Dims([2, 0, -1, 0, 0, 0]);
const INV_TEMP_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);
const SPECIFIC_ENERGY_DIMS: Dims = Dims([2, 0, -2, 0, 0, 0]);
const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);
const CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);
const HTC_DIMS: Dims = Dims([0, 1, -3, -1, 0, 0]);
const DEFAULT_INITIAL_MOISTURE: f64 = 0.20;
const DEFAULT_STEFAN_MUSHY_DT_K: f64 = 0.25;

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

pub(super) fn query_porous_property(
    ctx: &PartLoweringContext<'_>,
    recorder: &mut ProvenanceRecorder,
    card: &MaterialCard,
    property: &str,
    parameter_name: &str,
    scope: &str,
) -> Result<PropertySample, LoweringError> {
    let pressure_spec = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::Pressure,
        ValueForm::Static,
    ));
    let abs_temp_spec = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let list = card.claims().claims_for(property);
    let uses_semantic_thermo_axes = list.iter().any(|(_, c)| {
        let axes = c.validity.axis_quantities();
        axes.get("pressure") == Some(&pressure_spec)
            || axes.get("P") == Some(&pressure_spec)
            || axes.get("temperature") == Some(&abs_temp_spec)
    });
    if !uses_semantic_thermo_axes {
        return ctx
            .query_material(recorder, 0, property, parameter_name)
            .map(|(sample, _)| sample);
    }

    let mat_ref = &ctx.part.materials[0];
    if mat_ref.require_known(property).is_err() {
        return Err(LoweringError::UnknownPropertyDefaulted {
            item: scope.to_owned(),
            property: property.to_owned(),
        });
    }
    require_mentioned(scope, &mat_ref.query_point, card)?;
    let env = &ctx.draft.input().environment.base;
    let mut point = QueryPoint::new();
    let mut has_temp = false;
    let mut has_pressure = false;
    for (k, q) in &mat_ref.query_point {
        let name = k.name.as_str();
        let is_temp = name == "T" || name == "temperature";
        let is_pres = name == "P" || name == "pressure";
        has_temp |= is_temp;
        has_pressure |= is_pres;
        let declared_spec = list
            .iter()
            .find_map(|(_, c)| c.validity.axis_quantities().get(name).copied());
        point = if is_temp && q.dims == TEMPERATURE_DIMS {
            point.with_quantity(name, abs_temp_spec, q.value)
        } else if is_pres && q.dims == PRESSURE_DIMS {
            point.with_quantity(name, pressure_spec, q.value)
        } else if let Some(s) =
            declared_spec.filter(|s| s.semantic_type().is_none() && s.dims() == q.dims)
        {
            point.with_quantity(name, s, q.value)
        } else {
            point.with(name, q.value)
        }
        .map_err(|source| LoweringError::MatDb {
            item: scope.to_owned(),
            source: Box::new(source),
        })?;
    }
    if !has_temp && env.ambient_temperature.value.is_finite() {
        let t_key = if list
            .iter()
            .any(|(_, c)| c.validity.axis_quantities().contains_key("temperature"))
        {
            "temperature"
        } else {
            "T"
        };
        point = point
            .with_quantity(t_key, abs_temp_spec, env.ambient_temperature.value)
            .map_err(|source| LoweringError::MatDb {
                item: scope.to_owned(),
                source: Box::new(source),
            })?;
    }
    if !has_pressure && env.ambient_pressure.value.is_finite() {
        let p_key = if list
            .iter()
            .any(|(_, c)| c.validity.axis_quantities().contains_key("pressure"))
        {
            "pressure"
        } else {
            "P"
        };
        point = point
            .with_quantity(p_key, pressure_spec, env.ambient_pressure.value)
            .map_err(|source| LoweringError::MatDb {
                item: scope.to_owned(),
                source: Box::new(source),
            })?;
    }
    let k_spec = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::ThermalConductivity,
        ValueForm::Static,
    ));
    let is_semantic_k = matches!(property, "thermal-conductivity" | "thermal_conductivity")
        && !list.is_empty()
        && list.iter().all(|(_, c)| c.key.quantity() == k_spec);
    let answer = if is_semantic_k {
        let key = PropertyKey::with_quantity(property, k_spec);
        card.claims().query_typed(&key, &point, ctx.selection_policy)
    } else {
        card.claims().query(property, &point, ctx.selection_policy)
    }
    .map_err(|source| LoweringError::MatDb {
        item: scope.to_owned(),
        source: Box::new(source),
    })?;
    let sample = answer.evidence.value;
    recorder.record_matdb_claim(parameter_name, &sample, mat_ref.card, &answer.receipt);
    Ok(sample)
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

    let rho = query_porous_property(ctx, &mut recorder, card, rho_prop, "density", &scope)?;
    let cp = query_porous_property(
        ctx,
        &mut recorder,
        card,
        cp_prop,
        "specific_heat_capacity",
        &scope,
    )?;
    let k_th = query_porous_property(
        ctx,
        &mut recorder,
        card,
        k_prop,
        "thermal_conductivity",
        &scope,
    )?;

    let node_name = format!("{}.porous", ctx.part.name);
    let d_m_opt = consume_constant_port_param(
        ctx,
        graph,
        "moisture-diffusivity",
        DIFFUSIVITY_DIMS,
        &scope,
        &node_name,
    )?;
    let latent_fusion = consume_constant_port_param(
        ctx,
        graph,
        "latent-fusion",
        SPECIFIC_ENERGY_DIMS,
        &scope,
        &node_name,
    )?
    .unwrap_or(0.0);
    if !(latent_fusion.is_finite() && latent_fusion >= 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("latent-fusion must be finite and nonnegative, got {latent_fusion}"),
        });
    }
    if d_m_opt.is_none() && latent_fusion == 0.0 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "PorousBody1d requires either `moisture-diffusivity` [m^2/s] or positive `latent-fusion` [J/kg]"
                .to_owned(),
        });
    }
    let delta_t = consume_constant_port_param(
        ctx,
        graph,
        "thermogradient-coeff",
        INV_TEMP_DIMS,
        &scope,
        &node_name,
    )?
    .unwrap_or(0.0);
    let x0_opt = consume_constant_port_param(
        ctx,
        graph,
        "initial-moisture",
        Dims::NONE,
        &scope,
        &node_name,
    )?;
    let eps_pc = consume_constant_port_param(
        ctx,
        graph,
        "phase-change-criterion",
        Dims::NONE,
        &scope,
        &node_name,
    )?
    .unwrap_or(0.0);
    let melting_temp_opt = consume_constant_port_param(
        ctx,
        graph,
        "melting-temp",
        TEMPERATURE_DIMS,
        &scope,
        &node_name,
    )?;
    let mushy_dt_opt = consume_constant_port_param(
        ctx,
        graph,
        "mushy-delta-t",
        TEMPERATURE_DIMS,
        &scope,
        &node_name,
    )?;
    let cp_liq_opt = consume_constant_port_param(
        ctx,
        graph,
        "liquid-specific-heat",
        SPECIFIC_HEAT_DIMS,
        &scope,
        &node_name,
    )?;
    let cp_sol_opt = consume_constant_port_param(
        ctx,
        graph,
        "solid-specific-heat",
        SPECIFIC_HEAT_DIMS,
        &scope,
        &node_name,
    )?;
    let k_liq_opt = consume_constant_port_param(
        ctx,
        graph,
        "liquid-conductivity",
        CONDUCTIVITY_DIMS,
        &scope,
        &node_name,
    )?;
    let k_sol_opt = consume_constant_port_param(
        ctx,
        graph,
        "solid-conductivity",
        CONDUCTIVITY_DIMS,
        &scope,
        &node_name,
    )?;
    let x_min_temp = consume_constant_port_param(
        ctx,
        graph,
        "x_min-temp",
        TEMPERATURE_DIMS,
        &scope,
        &node_name,
    )?;
    let x_min_htc = consume_constant_port_param(
        ctx,
        graph,
        "x_min-htc",
        HTC_DIMS,
        &scope,
        &node_name,
    )?;
    let x_max_temp = consume_constant_port_param(
        ctx,
        graph,
        "x_max-temp",
        TEMPERATURE_DIMS,
        &scope,
        &node_name,
    )?;
    let x_max_htc = consume_constant_port_param(
        ctx,
        graph,
        "x_max-htc",
        HTC_DIMS,
        &scope,
        &node_name,
    )?;

    if x_min_temp.is_some() != x_min_htc.is_some() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "x_min-temp and x_min-htc must be declared together".to_owned(),
        });
    }
    if x_min_temp.is_some() && !include_inner_heat {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "x_min-temp / x_min-htc convective bath requires Box (Slab) geometry"
                .to_owned(),
        });
    }
    if x_max_temp.is_some() != x_max_htc.is_some() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "x_max-temp and x_max-htc must be declared together".to_owned(),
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

    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);

    let pure_stefan = d_m_opt.is_none();
    let (mat, max_newton_iters, x0_profile) = if pure_stefan {
        let t_freeze = melting_temp_opt.ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "Stefan phase-change PorousBody1d requires `melting-temp` [K]".to_owned(),
        })?;
        let mushy_dt = mushy_dt_opt.unwrap_or(DEFAULT_STEFAN_MUSHY_DT_K);
        let cp_liq = cp_liq_opt.unwrap_or(cp.value);
        let cp_sol = cp_sol_opt.unwrap_or(cp.value);
        let k_liq = k_liq_opt.unwrap_or(k_th.value);
        let k_sol = k_sol_opt.unwrap_or(k_th.value);
        for (label, val) in [
            ("melting-temp", t_freeze),
            ("mushy-delta-t", mushy_dt),
            ("liquid-specific-heat", cp_liq),
            ("solid-specific-heat", cp_sol),
            ("liquid-conductivity", k_liq),
            ("solid-conductivity", k_sol),
        ] {
            if !(val.is_finite() && val > 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!("{label} must be positive finite, got {val}"),
                });
            }
        }
        recorder.record_declared_field(
            "stefan.latent_fusion",
            latent_fusion,
            SPECIFIC_ENERGY_DIMS,
            &scope,
            "source:latent-fusion",
        );
        recorder.record_declared_field(
            "stefan.melting_temp",
            t_freeze,
            TEMPERATURE_DIMS,
            &scope,
            "source:melting-temp",
        );
        recorder.record_declared_field(
            "stefan.mushy_delta_t",
            mushy_dt,
            TEMPERATURE_DIMS,
            &scope,
            "source:mushy-delta-t",
        );
        let mut mat =
            PorousMaterialSpec::stefan_water_slab(t_freeze).map_err(|err| LoweringError::Invalid {
                item: scope.clone(),
                detail: format!("Stefan water slab preset failed: {err}"),
            })?;
        mat.solid_density_kg_m3 = rho.value;
        mat.constant_thermal_override = Some(ConstantThermalOverride {
            cp_liquid_j_kg_k: cp_liq,
            cp_ice_j_kg_k: cp_sol,
            cp_solid_j_kg_k: cp_liq,
            k_liquid_w_m_k: k_liq,
            k_ice_w_m_k: k_sol,
            latent_fusion_j_kg: latent_fusion,
            t_freeze_k: t_freeze,
            mushy_delta_t_k: mushy_dt,
        });
        (mat, 64, None)
    } else {
        let d_m = d_m_opt.expect("checked Some");
        let x0 = x0_opt.unwrap_or(DEFAULT_INITIAL_MOISTURE);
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
            cp_liquid_j_kg_k: cp_liq_opt.unwrap_or(4_182.0),
            cp_ice_j_kg_k: cp_sol_opt.unwrap_or(2_050.0),
            cp_solid_j_kg_k: cp.value,
            k_liquid_w_m_k: k_liq_opt.unwrap_or(k_th.value),
            k_ice_w_m_k: k_sol_opt.unwrap_or(k_th.value),
            latent_fusion_j_kg: latent_fusion,
            t_freeze_k: melting_temp_opt.unwrap_or(200.0),
            mushy_delta_t_k: mushy_dt_opt.unwrap_or(1.0),
        });
        (mat, 16, Some(x0))
    };

    let body = PorousBody1d::new(PorousBody1dConfig {
        geometry,
        n_cells,
        material: mat,
        step_config: StepConfig1d {
            theta: 0.5,
            max_newton_iters,
            thermal_rel_tol: 1.0e-14,
        },
        include_inner_heat_port: include_inner_heat,
        include_liquid_stream: false,
        include_volumetric_heat: false,
    })
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("PorousBody1d refused config: {err}"),
    })?;

    let state = match x0_profile {
        Some(x0) => body.initial_profile_state(&vec![t_init; n_cells], &vec![x0; n_cells], None),
        None => body.initial_uniform_state(t_init, 0.0),
    }
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("PorousBody1d initial state refused: {err}"),
    })?;

    let node = if body.supports_exact_thermal_tangent() {
        graph.add_with_tangent(&node_name, Some(ctx.part.entity), body, state)?
    } else {
        graph.add(&node_name, Some(ctx.part.entity), body, state)?
    };
    let outer_heat = graph.port(node, "surface_heat_outer")?;
    let gas_stream = graph.port(node, "surface_gas_stream")?;
    let mut created_nodes = vec![node_name];

    graph.bind_zero_boundary_if_unconnected(gas_stream);

    if let (Some(t_bath), Some(htc)) = (x_max_temp, x_max_htc) {
        if !(t_bath.is_finite() && t_bath > 0.0 && htc.is_finite() && htc > 0.0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "x_max-temp and x_max-htc must be positive finite".to_owned(),
            });
        }
        let g_w_k = htc * area_m2;
        recorder.record_geometry_derived(
            "x_max_bath_conductance",
            g_w_k,
            CONDUCTANCE_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            "x_max-htc * outer_surface_area",
        );
        let cond_name = format!("{}.x_max.cond", ctx.part.name);
        let cond = Conductance::new(g_w_k).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let cond_node = graph.add_with_tangent_and_residual(&cond_name, None, cond, ())?;
        let cond_a = graph.port(cond_node, "a")?;
        let cond_b = graph.port(cond_node, "b")?;
        graph
            .builder_mut()
            .boundary(cond_a, Box::new(move |_, _, values| values[0] = t_bath))?;
        graph.builder_mut().bond(cond_b, outer_heat)?;
        let k_guess = if t_bath < melting_temp_opt.unwrap_or(0.0) {
            k_sol_opt.unwrap_or(k_th.value)
        } else {
            k_liq_opt.unwrap_or(k_th.value)
        };
        let g_half = k_guess * area_m2 / (0.5 * thick_m / (n_cells as f64));
        let g_series = (g_w_k * g_half) / (g_w_k + g_half);
        let t_face_guess = (g_w_k * t_bath + g_half * t_init) / (g_w_k + g_half);
        graph.set_initial_guess(cond_b, vec![t_face_guess]);
        graph.set_initial_guess(outer_heat, vec![g_series * (t_bath - t_init)]);
        created_nodes.push(cond_name);
    } else {
        graph.expose_port(ctx.part.entity, "thermal", outer_heat);
        graph.bind_zero_boundary_if_unconnected(outer_heat);
        if include_inner_heat {
            graph.expose_port(ctx.part.entity, "x_max", outer_heat);
        }
    }

    if include_inner_heat {
        let inner_heat = graph.port(node, "surface_heat_inner")?;
        if let (Some(t_bath), Some(htc)) = (x_min_temp, x_min_htc) {
            if !(t_bath.is_finite() && t_bath > 0.0 && htc.is_finite() && htc > 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "x_min-temp and x_min-htc must be positive finite".to_owned(),
                });
            }
            let g_w_k = htc * area_m2;
            recorder.record_geometry_derived(
                "x_min_bath_conductance",
                g_w_k,
                CONDUCTANCE_DIMS,
                ctx.geometry_fingerprint,
                &gen_label,
                "x_min-htc * outer_surface_area",
            );
            let cond_name = format!("{}.x_min.cond", ctx.part.name);
            let cond = Conductance::new(g_w_k).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
            let cond_node = graph.add_with_tangent_and_residual(&cond_name, None, cond, ())?;
            let cond_a = graph.port(cond_node, "a")?;
            let cond_b = graph.port(cond_node, "b")?;
            graph
                .builder_mut()
                .boundary(cond_a, Box::new(move |_, _, values| values[0] = t_bath))?;
            graph.builder_mut().bond(cond_b, inner_heat)?;
            let k_guess = if t_bath < melting_temp_opt.unwrap_or(0.0) {
                k_sol_opt.unwrap_or(k_th.value)
            } else {
                k_liq_opt.unwrap_or(k_th.value)
            };
            let g_half = k_guess * area_m2 / (0.5 * thick_m / (n_cells as f64));
            let g_series = (g_w_k * g_half) / (g_w_k + g_half);
            let t_face_guess = (g_w_k * t_bath + g_half * t_init) / (g_w_k + g_half);
            graph.set_initial_guess(cond_b, vec![t_face_guess]);
            graph.set_initial_guess(inner_heat, vec![g_series * (t_bath - t_init)]);
            created_nodes.push(cond_name);
        } else {
            graph.expose_port(ctx.part.entity, "x_min", inner_heat);
            graph.expose_port(ctx.part.entity, "inner-thermal", inner_heat);
            graph.bind_zero_boundary_if_unconnected(inner_heat);
        }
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
        created_nodes,
        property_receipts,
        parameter_sources,
    })
}
