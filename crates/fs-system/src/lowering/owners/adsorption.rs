//! Lumped packed-bed multicomponent adsorption column lowering onto
//! `fs_porous::adsorption_bed::AdsorptionBed` (competitive Langmuir + LDF
//! kinetics with exact mass, species, and exothermic/endothermic energy
//! accounting and analytical IFT `PortTangent`).
//!
//! Lowers `(Solid, {Thermal, Fluid}, Lumped)` parts from uniform
//! `Cylinder { radius, height }`, `Box { lx, ly, lz }`, or `Sphere { radius }`
//! geometry (total column volume `V_total`) and `3..=(1 + MAX_ADSORPTION_SPECIES)`
//! (`3..=7`) material cards:
//! - `materials[0]` is the solid sorbent card:
//!   - `porosity` (dimensionless, strictly in `(0, 1)`) splitting
//!     `V_void = porosity * V_total` and `V_solid = (1 - porosity) * V_total`
//!   - `density` (`[kg/m^3]`, strictly positive skeletal sorbent density)
//!   - `specific_heat_capacity` (or `specific-heat-capacity`, `[J/(kg·K)]`, strictly positive)
//!   - optional `reference_temperature` (`[K]`, strictly positive; defaults to ambient)
//!   - optional `minimum_gas_mass` (`[kg]`, strictly positive; defaults to `1e-12 * m_gas_total_0`)
//!   - explicit positive non-degenerate `"T"` (or `"temperature"`) claim validity interval
//!     bounding the initial bed temperature
//! - `materials[1..]` are the `2..=6` gas/adsorbate species cards, each providing:
//!   - `molar_mass` (`[kg/mol]`, `> 0`)
//!   - `specific_heat_capacity_v` (`[J/(kg·K)]`, `> 0`)
//!   - `langmuir_max_capacity` (dimensionless `[kg_adsorbate / kg_sorbent]`, `>= 0`; `0` for inert carrier)
//!   - `langmuir_affinity_ref` (`[1/Pa]`, `>= 0`)
//!   - `isosteric_heat_of_adsorption` (`[J/kg]`, finite; `> 0` exothermic)
//!   - `ldf_rate_constant` (`[1/s]`, `>= 0`)
//!   - per-species `query_point` entries: required `initial_gas_mass` (`[kg]`, `>= 0`)
//!     and optional `initial_adsorbed_mass` (`[kg]`, `>= 0`, default `0 kg`), stripped
//!     before evaluating MatDb claim validity axes.
//!
//! Ports exposed on the part entity:
//! - `"stream"` (`Carrier::Stream`, `PortRole::FlowIn`, `carried = species_count - 1`)
//! - `"thermal"` (`Carrier::Heat`, `PortRole::FlowIn`, accepting heaters or thermal contacts)
//!
//! Unconnected `"stream"` and `"thermal"` ports fall back to zero flux via
//! [`LoweringGraph::bind_zero_boundary_if_unconnected`] (sealed adiabatic packed bed)
//! without pre-empting attached boundaries or interfaces. Declarative temperature
//! observers report [`AdsorptionBed::temperature_k`].

#![deny(unsafe_code)]

use core::f64::consts::PI;

use fs_matdb::{MaterialCard, PropertySample, PropertyUsageReceipt};
use fs_porous::adsorption_bed::{
    AdsorbateSpecies, AdsorptionBed, AdsorptionBedState, MAX_ADSORPTION_SPECIES,
};
use fs_qty::Dims;
use fs_scenario::assembly::MaterialRef;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, PhysicsDomain, PrimitiveShape,
};

use crate::lowering::{
    FidelityRungKind, HEAT_CAPACITY_DIMS, LoweredPartOutput, LoweringError, LoweringGraph,
    LoweringRegistry, MASS_DIMS, MatDbQueryEnv, Observed, PartLoweringContext, PartLoweringKey,
    ProvenanceRecorder, TEMPERATURE_DIMS, VOLUME_DIMS, geometry_generator_label,
    lumped_initial_temp,
};

const ADSORPTION_COMPONENT: &str = "fs_porous::adsorption_bed::AdsorptionBed";
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);
const SPECIFIC_ENERGY_DIMS: Dims = Dims([2, 0, -2, 0, 0, 0]);
const MOLAR_MASS_DIMS: Dims = Dims([0, 1, 0, 0, 0, -1]);
const INV_PRESSURE_DIMS: Dims = Dims([1, -1, 2, 0, 0, 0]);
const RATE_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
const INITIAL_GAS_MASS_KEY: &str = "initial_gas_mass";
const INITIAL_ADSORBED_MASS_KEY: &str = "initial_adsorbed_mass";
const DEFAULT_MIN_GAS_MASS_FRACTION: f64 = 1.0e-12;

/// Register the lumped packed-bed adsorption column part constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Solid,
        [PhysicsDomain::Thermal, PhysicsDomain::Fluid],
        FidelityRungKind::Lumped,
    );
    registry.register_part_verified(key, &[ADSORPTION_COMPONENT], lower_lumped_adsorption_bed)
}

pub(super) fn bed_volume(
    geometry: &DraftGeometrySource,
    scope: &str,
) -> Result<(f64, &'static str), LoweringError> {
    let (vol, formula) = match geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
            let (r, h) = (radius.value, height.value);
            if !(r.is_finite() && r > 0.0 && h.is_finite() && h > 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: "adsorption bed cylinder radius and height must be positive finite"
                        .to_owned(),
                });
            }
            (PI * r * r * h, "pi * radius^2 * height")
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            let (x, y, z) = (lx.value, ly.value, lz.value);
            if !(x.is_finite() && x > 0.0 && y.is_finite() && y > 0.0 && z.is_finite() && z > 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: "adsorption bed box dimensions must be positive finite".to_owned(),
                });
            }
            (x * y * z, "lx * ly * lz")
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius }) => {
            let r = radius.value;
            if !(r.is_finite() && r > 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: "adsorption bed sphere radius must be positive finite".to_owned(),
                });
            }
            ((4.0 / 3.0) * PI * r * r * r, "4/3 * pi * radius^3")
        }
        _ => {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: "lumped adsorption bed requires Cylinder, Box, or Sphere geometry"
                    .to_owned(),
            });
        }
    };
    if !(vol.is_finite() && vol > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "adsorption bed volume must be positive finite".to_owned(),
        });
    }
    Ok((vol, formula))
}

pub(super) fn has_claim(card: &MaterialCard, property: &str) -> bool {
    !card.claims().claims_for(property).is_empty()
}

pub(super) fn claim_temperature_bound(
    card: &MaterialCard,
    receipt: &PropertyUsageReceipt,
) -> Option<(f64, f64)> {
    let claim = card.claims().claim(receipt.selected)?;
    claim
        .validity
        .bound("T")
        .or_else(|| claim.validity.bound("temperature"))
}

pub(super) fn query_checked_scalar(
    ctx: &PartLoweringContext<'_>,
    recorder: &mut ProvenanceRecorder,
    scope: &str,
    mat_ref: &MaterialRef,
    property: &str,
    parameter_name: &str,
    expected_dims: Dims,
    env: MatDbQueryEnv,
) -> Result<(PropertySample, PropertyUsageReceipt), LoweringError> {
    let (sample, receipt) = recorder.query_material_property(
        scope,
        ctx.cards,
        mat_ref,
        property,
        parameter_name,
        env,
    )?;
    if sample.dims != expected_dims {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!(
                "property '{parameter_name}' dimensions {:?} do not match expected {:?}",
                sample.dims.0, expected_dims.0
            ),
        });
    }
    if !sample.value.is_finite() {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("property '{parameter_name}' must be finite"),
        });
    }
    Ok((sample, receipt))
}

fn extract_species_initial_masses(
    mat_ref: &MaterialRef,
    species_idx: usize,
    scope: &str,
) -> Result<(f64, f64, MaterialRef), LoweringError> {
    let mut gas_mass: Option<f64> = None;
    let mut ads_mass: Option<f64> = None;
    let mut filtered = mat_ref.clone();
    filtered.query_point.clear();

    for (key, qty) in &mat_ref.query_point {
        let slot = match key.name.as_str() {
            INITIAL_GAS_MASS_KEY => &mut gas_mass,
            INITIAL_ADSORBED_MASS_KEY => &mut ads_mass,
            _ => {
                filtered.query_point.push((key.clone(), *qty));
                continue;
            }
        };
        if slot.is_some() {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "species[{species_idx}] declares duplicate query_point entry '{}'",
                    key.name
                ),
            });
        }
        if qty.dims != MASS_DIMS {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "species[{species_idx}].{} dimensions {:?} do not match mass {:?}",
                    key.name, qty.dims.0, MASS_DIMS.0
                ),
            });
        }
        if !(qty.value.is_finite() && qty.value >= 0.0) {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "species[{species_idx}].{} must be non-negative finite",
                    key.name
                ),
            });
        }
        *slot = Some(qty.value);
    }

    let mg = gas_mass.ok_or_else(|| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!(
            "species[{species_idx}] requires query_point entry '{INITIAL_GAS_MASS_KEY}' [kg]"
        ),
    })?;
    Ok((mg, ads_mass.unwrap_or(0.0), filtered))
}

fn lower_lumped_adsorption_bed(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();

    let (total_vol_m3, vol_formula) = bed_volume(&ctx.part.geometry, &scope)?;
    let n_mats = ctx.part.materials.len();
    if !(3..=(1 + MAX_ADSORPTION_SPECIES)).contains(&n_mats) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "lumped adsorption bed requires 1 sorbent card plus 2..={MAX_ADSORPTION_SPECIES} species cards (got {n_mats} material cards)"
            ),
        });
    }

    let env = ctx.query_env();
    let sorbent_ref = &ctx.part.materials[0];
    let sorbent_card = ctx
        .cards
        .material(&sorbent_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: scope.clone(),
            card_kind: "material",
            card_hash: sorbent_ref.card,
        })?;
    let cp_prop = if has_claim(sorbent_card, "specific_heat_capacity") {
        "specific_heat_capacity"
    } else if has_claim(sorbent_card, "specific-heat-capacity") {
        "specific-heat-capacity"
    } else {
        "specific_heat_capacity"
    };

    let (porosity, _) = query_checked_scalar(
        ctx,
        &mut recorder,
        &scope,
        sorbent_ref,
        "porosity",
        "sorbent.porosity",
        Dims::NONE,
        env,
    )?;
    if !(porosity.value > 0.0 && porosity.value < 1.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "sorbent.porosity must lie strictly in (0, 1), got {}",
                porosity.value
            ),
        });
    }
    let (rho, rho_receipt) = query_checked_scalar(
        ctx,
        &mut recorder,
        &scope,
        sorbent_ref,
        "density",
        "sorbent.density",
        DENSITY_DIMS,
        env,
    )?;
    let (cp, cp_receipt) = query_checked_scalar(
        ctx,
        &mut recorder,
        &scope,
        sorbent_ref,
        cp_prop,
        "sorbent.specific_heat_capacity",
        SPECIFIC_HEAT_DIMS,
        env,
    )?;

    let temp_bounds = match (
        claim_temperature_bound(sorbent_card, &rho_receipt),
        claim_temperature_bound(sorbent_card, &cp_receipt),
    ) {
        (Some((lo_a, hi_a)), Some((lo_b, hi_b))) => (lo_a.max(lo_b), hi_a.min(hi_b)),
        (Some(b), None) | (None, Some(b)) => b,
        (None, None) => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "sorbent material card requires an explicit positive 'T' or 'temperature' validity interval on density or specific_heat_capacity".to_owned(),
            });
        }
    };
    let (t_min_k, t_max_k) = temp_bounds;
    if !(t_min_k.is_finite() && t_max_k.is_finite() && t_min_k > 0.0 && t_min_k < t_max_k) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "sorbent temperature validity interval [{t_min_k}, {t_max_k}] K must be positive and non-degenerate"
            ),
        });
    }

    let t_ref_k = if has_claim(sorbent_card, "reference_temperature") {
        query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            sorbent_ref,
            "reference_temperature",
            "sorbent.reference_temperature",
            TEMPERATURE_DIMS,
            env,
        )?
        .0
        .value
    } else {
        recorder.record_declared_field(
            "sorbent.reference_temperature",
            env.ambient_temp_k,
            TEMPERATURE_DIMS,
            &scope,
            "environment.ambient_temperature",
        );
        env.ambient_temp_k
    };

    let t_init_k = lumped_initial_temp(ctx, &scope, &mut recorder);
    if !(t_init_k.is_finite() && t_init_k >= t_min_k && t_init_k <= t_max_k) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "initial bed temperature {t_init_k} K lies outside sorbent validity interval [{t_min_k}, {t_max_k}] K"
            ),
        });
    }

    let void_volume_m3 = porosity.value * total_vol_m3;
    let solid_volume_m3 = (1.0 - porosity.value) * total_vol_m3;
    let sorbent_mass_kg = rho.value * solid_volume_m3;
    let solid_heat_capacity_j_k = sorbent_mass_kg * cp.value;
    if !(void_volume_m3.is_finite()
        && void_volume_m3 > 0.0
        && sorbent_mass_kg.is_finite()
        && sorbent_mass_kg > 0.0
        && solid_heat_capacity_j_k.is_finite()
        && solid_heat_capacity_j_k > 0.0)
    {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "derived adsorption bed void volume, sorbent mass, and solid heat capacity must be positive finite".to_owned(),
        });
    }

    let species_count = n_mats - 1;
    let mut species = Vec::with_capacity(species_count);
    let mut gas_masses = Vec::with_capacity(species_count);
    let mut adsorbed_masses = Vec::with_capacity(species_count);
    let mut total_gas_mass_kg = 0.0_f64;
    let mut total_adsorbed_mass_kg = 0.0_f64;

    for (k, mat_ref) in ctx.part.materials[1..].iter().enumerate() {
        let (mg, ma, filtered_ref) = extract_species_initial_masses(mat_ref, k, &scope)?;
        let prefix = format!("species.{k}");
        let molar_mass = query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            &filtered_ref,
            "molar_mass",
            &format!("{prefix}.molar_mass"),
            MOLAR_MASS_DIMS,
            env,
        )?
        .0
        .value;
        let cv = query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            &filtered_ref,
            "specific_heat_capacity_v",
            &format!("{prefix}.specific_heat_capacity_v"),
            SPECIFIC_HEAT_DIMS,
            env,
        )?
        .0
        .value;
        let q_max = query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            &filtered_ref,
            "langmuir_max_capacity",
            &format!("{prefix}.langmuir_max_capacity"),
            Dims::NONE,
            env,
        )?
        .0
        .value;
        let affinity_ref = query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            &filtered_ref,
            "langmuir_affinity_ref",
            &format!("{prefix}.langmuir_affinity_ref"),
            INV_PRESSURE_DIMS,
            env,
        )?
        .0
        .value;
        let isosteric_heat = query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            &filtered_ref,
            "isosteric_heat_of_adsorption",
            &format!("{prefix}.isosteric_heat_of_adsorption"),
            SPECIFIC_ENERGY_DIMS,
            env,
        )?
        .0
        .value;
        let ldf_rate = query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            &filtered_ref,
            "ldf_rate_constant",
            &format!("{prefix}.ldf_rate_constant"),
            RATE_DIMS,
            env,
        )?
        .0
        .value;

        recorder.record_declared_field(
            &format!("{prefix}.{INITIAL_GAS_MASS_KEY}"),
            mg,
            MASS_DIMS,
            &scope,
            "material.query_point.initial_gas_mass",
        );
        recorder.record_declared_field(
            &format!("{prefix}.{INITIAL_ADSORBED_MASS_KEY}"),
            ma,
            MASS_DIMS,
            &scope,
            "material.query_point.initial_adsorbed_mass",
        );

        total_gas_mass_kg += mg;
        total_adsorbed_mass_kg += ma;
        gas_masses.push(mg);
        adsorbed_masses.push(ma);
        species.push(AdsorbateSpecies {
            molar_mass_kg_mol: molar_mass,
            cv_j_kg_k: cv,
            q_max_kg_per_kg: q_max,
            affinity_ref_pa_inv: affinity_ref,
            isosteric_heat_j_kg: isosteric_heat,
            ldf_rate_s_inv: ldf_rate,
        });
    }

    if !(total_gas_mass_kg.is_finite()
        && total_gas_mass_kg > 0.0
        && total_adsorbed_mass_kg.is_finite())
    {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "initial total gas mass in adsorption bed must be positive finite".to_owned(),
        });
    }

    let min_gas_mass_kg = if has_claim(sorbent_card, "minimum_gas_mass") {
        query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            sorbent_ref,
            "minimum_gas_mass",
            "sorbent.minimum_gas_mass",
            MASS_DIMS,
            env,
        )?
        .0
        .value
    } else {
        let floor = total_gas_mass_kg * DEFAULT_MIN_GAS_MASS_FRACTION;
        recorder.record_declared_field(
            "sorbent.minimum_gas_mass",
            floor,
            MASS_DIMS,
            &scope,
            "1e-12 * initial_total_gas_mass",
        );
        floor
    };

    let bed = AdsorptionBed::new(
        None,
        void_volume_m3,
        sorbent_mass_kg,
        solid_heat_capacity_j_k,
        t_ref_k,
        [t_min_k, t_max_k],
        min_gas_mass_kg,
        &species,
    )
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("AdsorptionBed rejected resolved configuration: {err}"),
    })?;
    let init_state =
        bed.state_at(&gas_masses, &adsorbed_masses, t_init_k)
            .map_err(|err| LoweringError::Invalid {
                item: scope.clone(),
                detail: format!("AdsorptionBed rejected initial state: {err}"),
            })?;

    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "total_volume",
        total_vol_m3,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        vol_formula,
    );
    recorder.record_geometry_derived(
        "void_volume",
        void_volume_m3,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "porosity * total_volume",
    );
    recorder.record_geometry_derived(
        "sorbent_mass",
        sorbent_mass_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "density * (1 - porosity) * total_volume",
    );
    recorder.record_geometry_derived(
        "solid_heat_capacity",
        solid_heat_capacity_j_k,
        HEAT_CAPACITY_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "sorbent_mass * specific_heat_capacity",
    );
    recorder.record_declared_field(
        "validity.temperature.lower",
        t_min_k,
        TEMPERATURE_DIMS,
        &scope,
        "sorbent.claim.validity.lower",
    );
    recorder.record_declared_field(
        "validity.temperature.upper",
        t_max_k,
        TEMPERATURE_DIMS,
        &scope,
        "sorbent.claim.validity.upper",
    );

    let bed_obs = bed.clone();
    let node = graph.add_with_tangent(&ctx.part.name, Some(ctx.part.entity), bed, init_state)?;
    let stream_port = graph.port(node, "stream")?;
    let heat_port = graph.port(node, "heat")?;

    graph.expose_port(ctx.part.entity, "stream", stream_port);
    graph.expose_port(ctx.part.entity, "thermal", heat_port);
    graph.bind_zero_boundary_if_unconnected(stream_port);
    graph.bind_zero_boundary_if_unconnected(heat_port);
    let total_mass_kg = sorbent_mass_kg + total_gas_mass_kg + total_adsorbed_mass_kg;
    if total_mass_kg.is_finite() {
        graph.record_mass(ctx, total_mass_kg);
    }
    graph.observers.insert(
        ctx.part.entity,
        Box::new(move |sys| {
            let st = sys.state::<AdsorptionBedState>(node)?;
            bed_obs.temperature_k(st).ok().map(Observed::Cell)
        }),
    );

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}
