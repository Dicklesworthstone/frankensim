//! Lumped point-reactor nuclear fuel lowering onto
//! `fs_nuclear::component::PointReactor` bonded to lumped thermal storage
//! (`fs_system::elements::HeatCapacity`) from cited `fs-matdb` cards
//! (bead `frankensim-rc-1109-root-3gc12.11.21.5`).
//!
//! Lowers `(Solid, {Thermal, Nuclear}, Lumped)` parts from:
//! - Any closed primitive geometry supported by [`geometry_volume_m3`];
//! - One fuel material card providing `density`, `specific_heat_capacity`
//!   (or `specific-heat-capacity`), and `molar_mass` (or `molar-mass`);
//! - One `:nuclear-data` material card providing Keepin-style delayed-neutron
//!   groups (`delayed_neutron_group_fraction`, `delayed_neutron_decay_constant`),
//!   `prompt_neutron_generation_time`, `fission_feedback_reference_temperature`
//!   (queried with semantic `AbsoluteTemperature` when the claim declares it),
//!   a linear or logarithmic Doppler coefficient, `u235_mass_enrichment`,
//!   `fission_energy_prompt_deposited`, optional `fission_energy_escaped_neutrino`,
//!   `fission_energy_delayed_source_flag`, and either 23-group (or N-group)
//!   decay-heat curves (`decay_heat_group_alpha`, `decay_heat_group_lambda`,
//!   flag = `1`, excluding ENDF MT458 delayed terms to prevent double-counting)
//!   or `fission_energy_delayed_recoverable_mt458` (flag = `2`);
//! - An explicit declared `initial.fission_power` `[W]` (`>= 0`).
//!
//! # Explicit initial-state assumptions (recorded in provenance receipts)
//!
//! 1. **Precursors:** equilibrium at `initial.fission_power`,
//!    `C_i(0) = (beta_i / (Lambda * lambda_i)) * n(0)`.
//! 2. **Delayed-energy reservoirs:** `FissionState` carries no implicit
//!    prehistory. By default lowering sets equilibrium reservoirs
//!    `E_k(0) = (q_k / lambda_k) * F(0)` (infinite prior operation at
//!    `initial.fission_power`, so initial delivered heat equals declared power).
//!    Setting `initial_decay_heat_equilibrium = 0` on `nuclear_data.query_point`
//!    selects fresh fuel `E_k(0) = 0`.
//!
//! # Reactivity sources
//!
//! Exposes `"thermal"` (`HeatCapacity::heat`), `"reactivity"`
//! (`PointReactor::reactivity`, dimensionless `SignalIn`), and `"power"`
//! (`PointReactor::power`, 4-lane `SignalOut`:
//! `[fission_power_w, decay_power_w, n, escaped_power_w]`).
//! A single reactivity source uses the standard `lower_source` path (preserving
//! interactive boundary support); if zero sources target `"reactivity"`, it is
//! bound to zero when unconnected; if two or more dimensionless sources target
//! `"reactivity"`, their histories are summed into one scheduled boundary whose
//! event queue contains the sorted union of switch/knot timestamps.

#![deny(unsafe_code)]

use std::sync::Arc;

use fs_matdb::nuclear::{
    DELAYED_ENERGY_SOURCE_DECAY_HEAT_GROUPS, DELAYED_ENERGY_SOURCE_MT458_DELAYED,
    nuclear_property_key,
};
use fs_matdb::{MaterialCard, PropertySample, PropertyUsageReceipt, QueryPoint};
use fs_nuclear::component::PointReactor;
use fs_nuclear::kinetics::{
    DelayedNeutronGroup, KineticsBudget, PointKineticsModel, TemperatureFeedback,
    TemperatureFeedbackLaw,
};
use fs_nuclear::{DecayHeatGroup, EnergyChannels, FissionBudget, FissionModel};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};
use fs_scenario::assembly::MaterialRef;
use fs_scenario::assembly::draft::{DraftPartKind, PhysicsDomain, SourceTarget, TimeHistory};

use super::super::builtins::{evaluate_time_history, record_time_history_provenance};
use super::super::control;
use crate::elements::HeatCapacity;
use crate::lowering::{
    FidelityRungKind, HEAT_CAPACITY_DIMS, LoweredPartOutput, LoweringError, LoweringGraph,
    LoweringRegistry, MASS_DIMS, POWER_DIMS, PartLoweringContext, PartLoweringKey,
    ProvenanceRecorder, SourceLoweringReceipt, TEMPERATURE_DIMS, VOLUME_DIMS,
    geometry_generator_label, geometry_volume_m3, lumped_initial_temp,
};

const POINT_REACTOR_COMPONENT: &str = "fs_nuclear::component::PointReactor";
const HEAT_CAPACITY_COMPONENT: &str = "fs_system::elements::HeatCapacity";

const ENERGY_DIMS: Dims = Dims([2, 1, -2, 0, 0, 0]);
const RATE_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const INV_TEMP_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);
const MOLAR_MASS_DIMS: Dims = Dims([0, 1, 0, 0, 0, -1]);

/// Standard atomic weight of O2 (`2 * 15.999 g/mol`) for stoichiometric UO2 [kg/mol].
const O2_MOLAR_MASS_KG_PER_MOL: f64 = 2.0 * 0.015_999;
/// AME2020 atomic mass of U-235 [kg/mol].
const U235_MOLAR_MASS_KG_PER_MOL: f64 = 0.235_043_929_9;
/// Exact 2019 SI Avogadro constant [mol^-1].
const AVOGADRO_PER_MOL: f64 = 6.022_140_76e23;

const DEFAULT_MAX_SQUARINGS: u32 = 128;
const DEFAULT_MAX_TAYLOR_TERMS: usize = 128;
const DEFAULT_KINETICS_REL_TOL: f64 = 1.0e-11;

/// Query-point selector on `nuclear_data`: `1` = equilibrium reservoirs (default), `0` = fresh fuel.
pub const RESERVOIR_EQUILIBRIUM_AXIS: &str = "initial_decay_heat_equilibrium";
/// Query-point selector on `nuclear_data`: `1` = linear Doppler (default), `2` = logarithmic Doppler.
pub const FEEDBACK_LAW_AXIS: &str = "feedback_law";

/// Register the lumped nuclear fuel part constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Solid,
        [PhysicsDomain::Thermal, PhysicsDomain::Nuclear],
        FidelityRungKind::Lumped,
    );
    registry.register_part_verified(
        key,
        &[POINT_REACTOR_COMPONENT, HEAT_CAPACITY_COMPONENT],
        lower_nuclear_fuel_lumped,
    )
}

fn abs_temp_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ))
}

fn pressure_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(QuantityKind::Pressure, ValueForm::Static))
}

fn pick_property_name<'a>(card: &MaterialCard, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

fn extract_optional_selector(
    mat_ref: &MaterialRef,
    axis: &str,
    scope: &str,
) -> Result<Option<f64>, LoweringError> {
    let mut found = None;
    for (k, q) in &mat_ref.query_point {
        if k.name == axis {
            if q.dims != Dims::NONE || !q.value.is_finite() {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: format!(
                        "nuclear_data query selector `{axis}` must be finite dimensionless, got {} {:?}",
                        q.value, q.dims.0
                    ),
                });
            }
            if found.replace(q.value).is_some() {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: format!("duplicate nuclear_data query selector `{axis}`"),
                });
            }
        }
    }
    Ok(found)
}

fn build_card_query_point(
    scope: &str,
    card: &MaterialCard,
    mat_ref: &MaterialRef,
    property: &str,
    default_temp_k: f64,
    default_pressure_pa: f64,
    extra_axis: Option<(&str, f64)>,
) -> Result<QueryPoint, LoweringError> {
    let claims = card.claims().claims_for(property);
    let abs_t = abs_temp_spec();
    let press = pressure_spec();

    let axis_spec = |name: &str, dims: Dims| -> Result<Option<QuantitySpec>, LoweringError> {
        let mut bounding = claims
            .iter()
            .filter(|(_, c)| c.validity.bound(name).is_some());
        let first = bounding
            .next()
            .and_then(|(_, c)| c.validity.axis_quantities().get(name).copied());
        let agreed = bounding
            .all(|(_, c)| c.validity.axis_quantities().get(name).copied() == first);
        if !agreed {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "query key `{name}` on `{property}`: claims disagree on its quantity spec"
                ),
            });
        }
        match first {
            Some(s) if s.dims() != dims => Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "query key `{name}` on `{property}`: dims {:?} != expected {:?}",
                    dims.0,
                    s.dims().0
                ),
            }),
            Some(s) if s.semantic_type().is_none() || s == abs_t || s == press => Ok(Some(s)),
            _ => Ok(None),
        }
    };

    let mut point = QueryPoint::new();
    let mut has_temp = false;
    let mut has_pressure = false;
    for (k, q) in &mat_ref.query_point {
        if k.name == RESERVOIR_EQUILIBRIUM_AXIS || k.name == FEEDBACK_LAW_AXIS {
            continue;
        }
        if extra_axis.is_some_and(|(axis, _)| axis == k.name) {
            continue;
        }
        if k.name == "temperature" || k.name == "T" {
            has_temp = true;
        }
        if k.name == "pressure" || k.name == "P" {
            has_pressure = true;
        }
        point = match axis_spec(&k.name, q.dims)? {
            Some(s) => point.with_quantity(&k.name, s, q.value),
            None => point.with(&k.name, q.value),
        }
        .map_err(|source| LoweringError::MatDb {
            item: scope.to_owned(),
            source: Box::new(source),
        })?;
    }

    if let Some((axis, val)) = extra_axis {
        point = match axis_spec(axis, Dims::NONE)? {
            Some(s) => point.with_quantity(axis, s, val),
            None => point.with_quantity(axis, QuantitySpec::dimensional(Dims::NONE), val),
        }
        .map_err(|source| LoweringError::MatDb {
            item: scope.to_owned(),
            source: Box::new(source),
        })?;
    }

    if !has_temp && default_temp_k.is_finite() {
        let uses_temperature = claims
            .iter()
            .any(|(_, c)| c.validity.bound("temperature").is_some());
        let uses_short_t = claims.iter().any(|(_, c)| c.validity.bound("T").is_some());
        if uses_temperature {
            point = match axis_spec("temperature", TEMPERATURE_DIMS)? {
                Some(s) => point.with_quantity("temperature", s, default_temp_k),
                None => point.with_quantity("temperature", abs_t, default_temp_k),
            }
            .map_err(|source| LoweringError::MatDb {
                item: scope.to_owned(),
                source: Box::new(source),
            })?;
        } else if uses_short_t {
            point = match axis_spec("T", TEMPERATURE_DIMS)? {
                Some(s) => point.with_quantity("T", s, default_temp_k),
                None => point.with("T", default_temp_k),
            }
            .map_err(|source| LoweringError::MatDb {
                item: scope.to_owned(),
                source: Box::new(source),
            })?;
        }
    }

    if !has_pressure && default_pressure_pa.is_finite() {
        let uses_pressure = claims
            .iter()
            .any(|(_, c)| c.validity.bound("pressure").is_some());
        let uses_short_p = claims.iter().any(|(_, c)| c.validity.bound("P").is_some());
        if uses_pressure {
            point = match axis_spec("pressure", Dims([-1, 1, -2, 0, 0, 0]))? {
                Some(s) => point.with_quantity("pressure", s, default_pressure_pa),
                None => point.with_quantity("pressure", press, default_pressure_pa),
            }
            .map_err(|source| LoweringError::MatDb {
                item: scope.to_owned(),
                source: Box::new(source),
            })?;
        } else if uses_short_p {
            point = match axis_spec("P", Dims([-1, 1, -2, 0, 0, 0]))? {
                Some(s) => point.with_quantity("P", s, default_pressure_pa),
                None => point.with("P", default_pressure_pa),
            }
            .map_err(|source| LoweringError::MatDb {
                item: scope.to_owned(),
                source: Box::new(source),
            })?;
        }
    }

    Ok(point)
}

#[allow(clippy::too_many_arguments)]
fn query_card_property(
    ctx: &PartLoweringContext<'_>,
    recorder: &mut ProvenanceRecorder,
    scope: &str,
    card: &MaterialCard,
    mat_ref: &MaterialRef,
    property: &str,
    parameter_name: &str,
    expected_dims: Dims,
    default_temp_k: f64,
    extra_axis: Option<(&str, f64)>,
) -> Result<(PropertySample, PropertyUsageReceipt), LoweringError> {
    if mat_ref.require_known(property).is_err() {
        return Err(LoweringError::UnknownPropertyDefaulted {
            item: scope.to_owned(),
            property: property.to_owned(),
        });
    }
    let point = build_card_query_point(
        scope,
        card,
        mat_ref,
        property,
        default_temp_k,
        ctx.ambient_pressure_pa(),
        extra_axis,
    )?;
    let list = card.claims().claims_for(property);
    let semantic_key = nuclear_property_key(property).filter(|key| {
        key.quantity().semantic_type().is_some()
            && !list.is_empty()
            && list.iter().all(|(_, c)| c.key.quantity() == key.quantity())
    });
    let answer = if let Some(key) = semantic_key {
        card.claims().query_typed(&key, &point, ctx.selection_policy)
    } else {
        card.claims().query(property, &point, ctx.selection_policy)
    }
    .map_err(|source| LoweringError::MatDb {
        item: scope.to_owned(),
        source: Box::new(source),
    })?;
    let sample = answer.evidence.value;
    if sample.dims != expected_dims || !sample.value.is_finite() {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!(
                "property `{property}` returned {} {:?}, expected finite dims {:?}",
                sample.value, sample.dims.0, expected_dims.0
            ),
        });
    }
    let receipt = answer.receipt;
    recorder.record_matdb_claim(parameter_name, &sample, mat_ref.card, &receipt);
    Ok((sample, receipt))
}

fn integer_group_bounds(
    card: &MaterialCard,
    property: &str,
    axis: &str,
    scope: &str,
) -> Result<(usize, usize), LoweringError> {
    let claims = card.claims().claims_for(property);
    if claims.is_empty() {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("nuclear-data card lacks required curve `{property}`"),
        });
    }
    let mut range: Option<(f64, f64)> = None;
    for (_, claim) in claims {
        let Some((lo, hi)) = claim.validity.bound(axis) else {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!("curve `{property}` lacks validity bound on axis `{axis}`"),
            });
        };
        if let Some(prev) = range {
            if prev != (lo, hi) {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: format!(
                        "curve `{property}` claims disagree on `{axis}` bounds: {prev:?} vs ({lo}, {hi})"
                    ),
                });
            }
        } else {
            range = Some((lo, hi));
        }
    }
    let (lo, hi) = range.expect("non-empty claims");
    if !(lo.is_finite()
        && hi.is_finite()
        && lo >= 1.0
        && hi >= lo
        && (lo.round() - lo).abs() == 0.0
        && (hi.round() - hi).abs() == 0.0
        && hi <= 256.0)
    {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!(
                "curve `{property}` axis `{axis}` bounds [{lo}, {hi}] must be exact integers in [1, 256]"
            ),
        });
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok((lo as usize, hi as usize))
}

fn feedback_temp_bounds_from_claims(
    card: &MaterialCard,
    property: &str,
    scope: &str,
) -> Result<(f64, f64), LoweringError> {
    let claims = card.claims().claims_for(property);
    let mut bounds: Option<(f64, f64)> = None;
    for (_, claim) in claims {
        let b = claim
            .validity
            .bound("temperature")
            .or_else(|| claim.validity.bound("T"));
        let Some((lo, hi)) = b else {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "feedback coefficient `{property}` must declare a temperature validity domain"
                ),
            });
        };
        if !(lo.is_finite() && hi.is_finite() && lo > 0.0 && hi >= lo) {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "feedback coefficient `{property}` temperature validity domain [{lo}, {hi}] K is invalid"
                ),
            });
        }
        bounds = Some(match bounds {
            None => (lo, hi),
            Some((a, b)) => (a.min(lo), b.max(hi)),
        });
    }
    bounds.ok_or_else(|| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!("nuclear-data card lacks feedback coefficient `{property}`"),
    })
}

fn wire_multi_reactivity_sources(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
    reactivity_port: crate::PortRef,
    reactor_name: &str,
) -> Result<(), LoweringError> {
    let matching: Vec<usize> = ctx
        .draft
        .input()
        .sources
        .iter()
        .enumerate()
        .filter_map(|(idx, src)| match &src.target {
            SourceTarget::Port { entity, port }
                if *entity == ctx.part.entity && port == "reactivity" =>
            {
                Some(idx)
            }
            _ => None,
        })
        .collect();
    if matching.len() < 2 {
        // Leave 0 or 1 source for `lower_source` (preserving interactive
        // `boundary_backed` support) and `bind_zero_boundary_if_unconnected`.
        return Ok(());
    }

    let mut histories: Vec<TimeHistory> = Vec::with_capacity(matching.len());
    let mut events: Vec<f64> = Vec::new();
    for idx in matching {
        let src = &ctx.draft.input().sources[idx];
        let src_scope = format!("source:{}", src.name);
        let mut src_rec = ProvenanceRecorder::default();
        let dims = record_time_history_provenance(&src_scope, &src.history, &mut src_rec);
        if dims != Dims::NONE {
            return Err(LoweringError::Invalid {
                item: src_scope,
                detail: format!(
                    "reactivity source history dimensions {:?} must be dimensionless [0, 0, 0, 0, 0, 0]",
                    dims.0
                ),
            });
        }
        match &src.history {
            TimeHistory::Constant(_) | TimeHistory::Harmonic { .. } => {}
            TimeHistory::Step { t_switch, .. } => events.push(t_switch.value),
            TimeHistory::PiecewiseLinear { knots } => {
                events.extend(knots.iter().map(|(t, _)| t.value));
            }
        }
        histories.push(src.history.clone());
        let (_, parameter_sources) = src_rec.finish();
        graph.consume_source(
            idx,
            SourceLoweringReceipt {
                source_name: src.name.clone(),
                target_description: format!("{}.reactivity", ctx.part.entity.token()),
                created_nodes: vec![reactor_name.to_owned()],
                parameter_sources,
            },
        );
    }

    events.sort_by(f64::total_cmp);
    events.dedup_by(|a, b| a.to_bits() == b.to_bits());
    let boundary_fn: crate::BoundaryFn = Box::new(move |t_s: f64, dt_s: f64, out: &mut [f64]| {
        let t_mid = t_s + 0.5 * dt_s;
        let mut total = 0.0_f64;
        for history in &histories {
            total += evaluate_time_history(history, t_mid);
        }
        out.fill(total);
    });
    graph
        .builder_mut()
        .scheduled_boundary(reactivity_port, boundary_fn, events)?;
    Ok(())
}

fn lower_nuclear_fuel_lumped(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();

    // 1. Require nuclear-data card reference and resolve both cards from CardStore.
    let nuc_ref = ctx
        .part
        .nuclear_data
        .as_ref()
        .ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "missing nuclear-data card (`:nuclear-data`) on lumped nuclear fuel part"
                .to_owned(),
        })?;
    let nuc_card = ctx
        .cards
        .material(&nuc_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: scope.clone(),
            card_kind: "nuclear-data",
            card_hash: nuc_ref.card,
        })?;

    let [mat_ref] = ctx.part.materials.as_slice() else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "lumped nuclear fuel part requires exactly one fuel material card".to_owned(),
        });
    };
    let fuel_card = ctx
        .cards
        .material(&mat_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: scope.clone(),
            card_kind: "material",
            card_hash: mat_ref.card,
        })?;

    // 2. Require explicit initial fission power [W].
    let p0_qty = ctx
        .part
        .initial
        .as_ref()
        .and_then(|init| init.fission_power)
        .ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "missing initial fission power (`initial.fission_power`) on lumped nuclear fuel part"
                .to_owned(),
        })?;
    if p0_qty.dims != POWER_DIMS || !p0_qty.value.is_finite() || p0_qty.value < 0.0 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "initial fission power must be finite nonnegative power [W], got {} {:?}",
                p0_qty.value, p0_qty.dims.0
            ),
        });
    }
    let p0_w = p0_qty.value;
    recorder.record_declared_field(
        "initial.fission_power_w",
        p0_w,
        POWER_DIMS,
        &scope,
        "part.initial.fission_power",
    );

    // 3. Extract initial temperature and validate it against the feedback temperature domain
    //    before running any other point-reactor queries so out-of-domain temperatures produce
    //    an unambiguous named refusal.
    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);
    if !(t_init.is_finite() && t_init > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("initial temperature {t_init} K must be finite and strictly positive"),
        });
    }

    let law_selector = extract_optional_selector(nuc_ref, FEEDBACK_LAW_AXIS, &scope)?;
    let has_linear = !nuc_card
        .claims()
        .claims_for("fuel_temperature_reactivity_coefficient_linear")
        .is_empty();
    let has_log = !nuc_card
        .claims()
        .claims_for("fuel_temperature_reactivity_coefficient_logarithmic")
        .is_empty();
    let use_logarithmic = match law_selector {
        None => {
            if has_linear {
                false
            } else if has_log {
                true
            } else {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "nuclear-data card lacks fuel_temperature_reactivity_coefficient_linear or _logarithmic"
                        .to_owned(),
                });
            }
        }
        Some(v) if (v - 1.0).abs() == 0.0 => {
            if !has_linear {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "feedback_law=1 (linear) selected, but nuclear-data card lacks fuel_temperature_reactivity_coefficient_linear"
                        .to_owned(),
                });
            }
            false
        }
        Some(v) if (v - 2.0).abs() == 0.0 => {
            if !has_log {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "feedback_law=2 (logarithmic) selected, but nuclear-data card lacks fuel_temperature_reactivity_coefficient_logarithmic"
                        .to_owned(),
                });
            }
            true
        }
        Some(other) => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "unsupported nuclear_data selector `{FEEDBACK_LAW_AXIS}`={other}; expected 1 (linear) or 2 (logarithmic)"
                ),
            });
        }
    };
    let doppler_prop = if use_logarithmic {
        "fuel_temperature_reactivity_coefficient_logarithmic"
    } else {
        "fuel_temperature_reactivity_coefficient_linear"
    };
    let (fb_envelope_min_k, fb_envelope_max_k) =
        feedback_temp_bounds_from_claims(nuc_card, doppler_prop, &scope)?;
    if t_init < fb_envelope_min_k || t_init > fb_envelope_max_k {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "initial temperature {t_init} K is outside feedback temperature domain [{fb_envelope_min_k}, {fb_envelope_max_k}] K on `{doppler_prop}`"
            ),
        });
    }

    let eq_decay_heat = match extract_optional_selector(nuc_ref, RESERVOIR_EQUILIBRIUM_AXIS, &scope)? {
        None => true,
        Some(v) if (v - 1.0).abs() == 0.0 => true,
        Some(v) if v == 0.0 => false,
        Some(other) => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "unsupported nuclear_data selector `{RESERVOIR_EQUILIBRIUM_AXIS}`={other}; expected 0 (fresh) or 1 (equilibrium)"
                ),
            });
        }
    };

    // 4. Geometry volume and UO2 fuel material card queries (mass, heat capacity, molar mass).
    let (vol_m3, vol_formula) =
        geometry_volume_m3(&ctx.part.geometry).ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "lumped nuclear fuel part requires a closed primitive geometry with analytic volume"
                .to_owned(),
        })?;
    if !(vol_m3.is_finite() && vol_m3 > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("fuel geometry volume must be finite positive, got {vol_m3} m^3"),
        });
    }

    let cp_prop = pick_property_name(
        fuel_card,
        &["specific_heat_capacity", "specific-heat-capacity"],
    )
    .unwrap_or("specific_heat_capacity");
    let molar_mass_prop =
        pick_property_name(fuel_card, &["molar_mass", "molar-mass"]).unwrap_or("molar_mass");

    let (rho, _) = query_card_property(
        ctx,
        &mut recorder,
        &scope,
        fuel_card,
        mat_ref,
        "density",
        "fuel.density",
        Dims([-3, 1, 0, 0, 0, 0]),
        t_init,
        None,
    )?;
    let (cp, _) = query_card_property(
        ctx,
        &mut recorder,
        &scope,
        fuel_card,
        mat_ref,
        cp_prop,
        "fuel.specific_heat_capacity",
        Dims([2, 0, -2, -1, 0, 0]),
        t_init,
        None,
    )?;
    let (molar_mass, _) = query_card_property(
        ctx,
        &mut recorder,
        &scope,
        fuel_card,
        mat_ref,
        molar_mass_prop,
        "fuel.molar_mass",
        MOLAR_MASS_DIMS,
        t_init,
        None,
    )?;
    if !(rho.value > 0.0 && cp.value > 0.0 && molar_mass.value > O2_MOLAR_MASS_KG_PER_MOL) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "invalid fuel material properties: density={} kg/m^3, cp={} J/(kg*K), molar_mass={} kg/mol",
                rho.value, cp.value, molar_mass.value
            ),
        });
    }

    let mass_kg = rho.value * vol_m3;
    let capacity_j_k = mass_kg * cp.value;
    let gen_label = geometry_generator_label(&ctx.part.geometry);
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

    // 5. Query nuclear card: delayed-neutron groups, generation time, feedback, enrichment, energies.
    let (dg_lo, dg_hi) =
        integer_group_bounds(nuc_card, "delayed_neutron_decay_constant", "delayed_group", &scope)?;
    let use_abs_group_frac = !nuc_card
        .claims()
        .claims_for("delayed_neutron_group_fraction")
        .is_empty();
    let beta_total_fallback = if use_abs_group_frac {
        let (fg_lo, fg_hi) = integer_group_bounds(
            nuc_card,
            "delayed_neutron_group_fraction",
            "delayed_group",
            &scope,
        )?;
        if (fg_lo, fg_hi) != (dg_lo, dg_hi) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "delayed_neutron_group_fraction bounds [{fg_lo}, {fg_hi}] != decay_constant bounds [{dg_lo}, {dg_hi}]"
                ),
            });
        }
        None
    } else {
        let (rg_lo, rg_hi) = integer_group_bounds(
            nuc_card,
            "delayed_neutron_relative_yield",
            "delayed_group",
            &scope,
        )?;
        if (rg_lo, rg_hi) != (dg_lo, dg_hi) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "delayed_neutron_relative_yield bounds [{rg_lo}, {rg_hi}] != decay_constant bounds [{dg_lo}, {dg_hi}]"
                ),
            });
        }
        let (beta_tot, _) = query_card_property(
            ctx,
            &mut recorder,
            &scope,
            nuc_card,
            nuc_ref,
            "delayed_neutron_total_fraction",
            "nuclear.delayed_neutron_total_fraction",
            Dims::NONE,
            t_init,
            None,
        )?;
        Some(beta_tot.value)
    };

    let mut delayed_groups = Vec::with_capacity(dg_hi - dg_lo + 1);
    for idx in dg_lo..=dg_hi {
        #[allow(clippy::cast_precision_loss)]
        let idx_f = idx as f64;
        let beta_i = if let Some(beta_tot) = beta_total_fallback {
            let (a_i, _) = query_card_property(
                ctx,
                &mut recorder,
                &scope,
                nuc_card,
                nuc_ref,
                "delayed_neutron_relative_yield",
                &format!("nuclear.delayed_group[{idx}].relative_yield"),
                Dims::NONE,
                t_init,
                Some(("delayed_group", idx_f)),
            )?;
            a_i.value * beta_tot
        } else {
            let (b_i, _) = query_card_property(
                ctx,
                &mut recorder,
                &scope,
                nuc_card,
                nuc_ref,
                "delayed_neutron_group_fraction",
                &format!("nuclear.delayed_group[{idx}].fraction"),
                Dims::NONE,
                t_init,
                Some(("delayed_group", idx_f)),
            )?;
            b_i.value
        };
        let (lam_i, _) = query_card_property(
            ctx,
            &mut recorder,
            &scope,
            nuc_card,
            nuc_ref,
            "delayed_neutron_decay_constant",
            &format!("nuclear.delayed_group[{idx}].decay_constant"),
            RATE_DIMS,
            t_init,
            Some(("delayed_group", idx_f)),
        )?;
        delayed_groups.push(DelayedNeutronGroup {
            delayed_fraction: beta_i,
            decay_constant_s_inv: lam_i.value,
        });
    }

    let (lambda_gen, _) = query_card_property(
        ctx,
        &mut recorder,
        &scope,
        nuc_card,
        nuc_ref,
        "prompt_neutron_generation_time",
        "nuclear.prompt_neutron_generation_time",
        TIME_DIMS,
        t_init,
        None,
    )?;

    let (t_ref, _) = query_card_property(
        ctx,
        &mut recorder,
        &scope,
        nuc_card,
        nuc_ref,
        "fission_feedback_reference_temperature",
        "nuclear.feedback.reference_temperature_k",
        TEMPERATURE_DIMS,
        t_init,
        None,
    )?;

    let doppler_dims = if use_logarithmic {
        Dims::NONE
    } else {
        INV_TEMP_DIMS
    };
    let (doppler_coeff, doppler_receipt) = query_card_property(
        ctx,
        &mut recorder,
        &scope,
        nuc_card,
        nuc_ref,
        doppler_prop,
        "nuclear.feedback.coefficient",
        doppler_dims,
        t_init,
        None,
    )?;
    let selected_doppler_claim = nuc_card.claims().claim(doppler_receipt.selected);
    let (fb_min_k, fb_max_k) = selected_doppler_claim
        .and_then(|c| {
            c.validity
                .bound("temperature")
                .or_else(|| c.validity.bound("T"))
        })
        .unwrap_or((fb_envelope_min_k, fb_envelope_max_k));
    if t_init < fb_min_k || t_init > fb_max_k {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "initial temperature {t_init} K is outside selected feedback temperature domain [{fb_min_k}, {fb_max_k}] K on `{doppler_prop}`"
            ),
        });
    }
    recorder.record_declared_field(
        "nuclear.feedback.validity.temperature.lower",
        fb_min_k,
        TEMPERATURE_DIMS,
        &scope,
        "nuclear_data.feedback.claim.validity.lower",
    );
    recorder.record_declared_field(
        "nuclear.feedback.validity.temperature.upper",
        fb_max_k,
        TEMPERATURE_DIMS,
        &scope,
        "nuclear_data.feedback.claim.validity.upper",
    );

    let (feedback_law, feedback_formula) = if use_logarithmic {
        (
            TemperatureFeedbackLaw::Logarithmic {
                coefficient: doppler_coeff.value,
            },
            "rho_fb(T) = alpha_log * ln(T / T_ref)",
        )
    } else {
        (
            TemperatureFeedbackLaw::Linear {
                coefficient_per_kelvin: doppler_coeff.value,
            },
            "rho_fb(T) = alpha_lin * (T - T_ref)",
        )
    };
    let nuc_card_id = format!("matdb:{}", nuc_ref.card.to_hex());
    let feedback = TemperatureFeedback::new(
        format!("{nuc_card_id}:{doppler_prop}"),
        t_ref.value,
        fb_min_k,
        fb_max_k,
        feedback_law,
    )
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("invalid temperature feedback from nuclear-data card: {err}"),
    })?;
    let rho_fb_init = feedback
        .reactivity_shift(t_init)
        .map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!(
                "initial temperature {t_init} K outside feedback domain [{fb_min_k}, {fb_max_k}] K: {err}"
            ),
        })?;
    recorder.record_geometry_derived(
        "nuclear.feedback.initial_shift",
        rho_fb_init,
        Dims::NONE,
        ctx.geometry_fingerprint,
        &gen_label,
        feedback_formula,
    );

    // 6. Fuel U-235 inventory from UO2 mass, molar mass, and U-235 enrichment.
    let (enrichment, _) = query_card_property(
        ctx,
        &mut recorder,
        &scope,
        nuc_card,
        nuc_ref,
        "u235_mass_enrichment",
        "nuclear.u235_mass_enrichment",
        Dims::NONE,
        t_init,
        None,
    )?;
    if !(enrichment.value > 0.0 && enrichment.value <= 1.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "u235_mass_enrichment must lie in (0, 1], got {}",
                enrichment.value
            ),
        });
    }
    let m_u_kg_per_mol = molar_mass.value - O2_MOLAR_MASS_KG_PER_MOL;
    let uranium_mass_kg = mass_kg * (m_u_kg_per_mol / molar_mass.value);
    let u235_mass_kg = uranium_mass_kg * enrichment.value;
    let n_u235 = (u235_mass_kg / U235_MOLAR_MASS_KG_PER_MOL) * AVOGADRO_PER_MOL;
    if !(n_u235.is_finite() && n_u235 > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!("derived initial U-235 inventory must be finite positive, got {n_u235}"),
        });
    }
    recorder.record_geometry_derived(
        "nuclear.uranium_mass_kg",
        uranium_mass_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "mass * (molar_mass - M_O2) / molar_mass",
    );
    recorder.record_geometry_derived(
        "nuclear.u235_mass_kg",
        u235_mass_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "uranium_mass_kg * u235_mass_enrichment",
    );
    recorder.record_geometry_derived(
        "nuclear.initial_u235_nuclei",
        n_u235,
        Dims::NONE,
        ctx.geometry_fingerprint,
        &gen_label,
        "(u235_mass_kg / 0.2350439299) * 6.02214076e23",
    );

    // 7. Fission prompt & delayed energy channels honoring the delayed-energy authority flag.
    let (e_prompt, _) = query_card_property(
        ctx,
        &mut recorder,
        &scope,
        nuc_card,
        nuc_ref,
        "fission_energy_prompt_deposited",
        "nuclear.fission_energy_prompt_deposited",
        ENERGY_DIMS,
        t_init,
        None,
    )?;
    let e_escaped_j = if nuc_card
        .claims()
        .claims_for("fission_energy_escaped_neutrino")
        .is_empty()
    {
        0.0
    } else {
        query_card_property(
            ctx,
            &mut recorder,
            &scope,
            nuc_card,
            nuc_ref,
            "fission_energy_escaped_neutrino",
            "nuclear.fission_energy_escaped_neutrino",
            ENERGY_DIMS,
            t_init,
            None,
        )?
        .0
        .value
    };
    let (flag_sample, _) = query_card_property(
        ctx,
        &mut recorder,
        &scope,
        nuc_card,
        nuc_ref,
        "fission_energy_delayed_source_flag",
        "nuclear.fission_energy_delayed_source_flag",
        Dims::NONE,
        t_init,
        None,
    )?;

    let (prompt_deposited_j, decay_groups, total_dep_formula) =
        if (flag_sample.value - DELAYED_ENERGY_SOURCE_DECAY_HEAT_GROUPS).abs() == 0.0 {
            let (dh_lo, dh_hi) =
                integer_group_bounds(nuc_card, "decay_heat_group_alpha", "decay_group", &scope)?;
            let (dl_lo, dl_hi) =
                integer_group_bounds(nuc_card, "decay_heat_group_lambda", "decay_group", &scope)?;
            if (dh_lo, dh_hi) != (dl_lo, dl_hi) {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "decay_heat_group_alpha bounds [{dh_lo}, {dh_hi}] != decay_heat_group_lambda bounds [{dl_lo}, {dl_hi}]"
                    ),
                });
            }
            let mut groups = Vec::with_capacity(dh_hi - dh_lo + 1);
            let mut delayed_sum_j = 0.0_f64;
            for k in dh_lo..=dh_hi {
                #[allow(clippy::cast_precision_loss)]
                let k_f = k as f64;
                let (alpha_k, _) = query_card_property(
                    ctx,
                    &mut recorder,
                    &scope,
                    nuc_card,
                    nuc_ref,
                    "decay_heat_group_alpha",
                    &format!("nuclear.decay_group[{k}].alpha"),
                    POWER_DIMS,
                    t_init,
                    Some(("decay_group", k_f)),
                )?;
                let (lambda_k, _) = query_card_property(
                    ctx,
                    &mut recorder,
                    &scope,
                    nuc_card,
                    nuc_ref,
                    "decay_heat_group_lambda",
                    &format!("nuclear.decay_group[{k}].lambda"),
                    RATE_DIMS,
                    t_init,
                    Some(("decay_group", k_f)),
                )?;
                if !(alpha_k.value > 0.0 && lambda_k.value > 0.0) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!(
                            "decay_group {k} requires positive alpha and lambda, got alpha={}, lambda={}",
                            alpha_k.value, lambda_k.value
                        ),
                    });
                }
                let q_k = alpha_k.value / lambda_k.value;
                delayed_sum_j += q_k;
                groups.push(DecayHeatGroup {
                    decay_constant_s_inv: lambda_k.value,
                    energy_per_fission: EnergyChannels {
                        deposited_j: q_k,
                        radiation_j: 0.0,
                        escaped_j: 0.0,
                    },
                });
            }
            recorder.record_declared_field(
                "nuclear.delayed_energy_authority",
                DELAYED_ENERGY_SOURCE_DECAY_HEAT_GROUPS,
                Dims::NONE,
                &scope,
                "decay-heat groups authoritative; ENDF MT458 delayed beta/gamma excluded (no double-count)",
            );
            recorder.record_geometry_derived(
                "nuclear.decay_heat_deposited_per_fission_j",
                delayed_sum_j,
                ENERGY_DIMS,
                ctx.geometry_fingerprint,
                &gen_label,
                "sum_k decay_heat_group_alpha[k] / decay_heat_group_lambda[k]",
            );
            (
                e_prompt.value,
                groups,
                "fission_energy_prompt_deposited + sum_k (decay_heat_group_alpha[k] / decay_heat_group_lambda[k])",
            )
        } else if (flag_sample.value - DELAYED_ENERGY_SOURCE_MT458_DELAYED).abs() == 0.0 {
            let (e_delayed, _) = query_card_property(
                ctx,
                &mut recorder,
                &scope,
                nuc_card,
                nuc_ref,
                "fission_energy_delayed_recoverable_mt458",
                "nuclear.fission_energy_delayed_recoverable_mt458",
                ENERGY_DIMS,
                t_init,
                None,
            )?;
            recorder.record_declared_field(
                "nuclear.delayed_energy_authority",
                DELAYED_ENERGY_SOURCE_MT458_DELAYED,
                Dims::NONE,
                &scope,
                "ENDF MT458 delayed recoverable energy authoritative; separate decay-heat groups excluded",
            );
            (
                e_prompt.value + e_delayed.value,
                Vec::new(),
                "fission_energy_prompt_deposited + fission_energy_delayed_recoverable_mt458",
            )
        } else {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "unsupported fission_energy_delayed_source_flag={}; expected 1 (decay-heat groups) or 2 (MT458 delayed)",
                    flag_sample.value
                ),
            });
        };

    // 8. Build PointKineticsModel, FissionModel, PointReactor, and explicit initial state.
    let kinetics_model = Arc::new(
        PointKineticsModel::new(
            format!("{nuc_card_id}:kinetics"),
            lambda_gen.value,
            delayed_groups,
        )
        .map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("PointKineticsModel refused: {err}"),
        })?,
    );
    recorder.record_geometry_derived(
        "nuclear.delayed_neutron_total_fraction_sum",
        kinetics_model.delayed_fraction(),
        Dims::NONE,
        ctx.geometry_fingerprint,
        &gen_label,
        if beta_total_fallback.is_some() {
            "sum_i (delayed_neutron_relative_yield[i] * delayed_neutron_total_fraction)"
        } else {
            "sum_i delayed_neutron_group_fraction[i]"
        },
    );

    let fission_model = Arc::new(
        FissionModel::new(
            format!("{nuc_card_id}:fission"),
            EnergyChannels {
                deposited_j: prompt_deposited_j,
                radiation_j: 0.0,
                escaped_j: e_escaped_j,
            },
            decay_groups,
        )
        .map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("FissionModel refused: {err}"),
        })?,
    );

    let total_dep_j = fission_model.prompt_energy_per_fission().deposited_j
        + fission_model
            .decay_groups()
            .iter()
            .map(|g| g.energy_per_fission.deposited_j)
            .sum::<f64>();
    recorder.record_geometry_derived(
        "nuclear.total_deposited_energy_per_fission_j",
        total_dep_j,
        ENERGY_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        total_dep_formula,
    );

    let (ref_power_w, n0) = if p0_w > 0.0 { (p0_w, 1.0) } else { (1.0, 0.0) };
    let eq_precursors = kinetics_model
        .equilibrium_precursors(n0)
        .map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("equilibrium precursor initialization refused: {err}"),
        })?;
    let precursor_sum: f64 = eq_precursors.iter().sum();
    let f0 = p0_w / total_dep_j;
    let init_delayed_j: Vec<f64> = fission_model
        .decay_groups()
        .iter()
        .map(|g| {
            if eq_decay_heat && f0 > 0.0 {
                g.energy_per_fission.total_j() * f0 / g.decay_constant_s_inv
            } else {
                0.0
            }
        })
        .collect();
    let init_delayed_total_j: f64 = init_delayed_j.iter().sum();
    if !init_delayed_total_j.is_finite() {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "equilibrium initial delayed-energy reservoir total overflowed f64".to_owned(),
        });
    }

    let kinetics_budget = KineticsBudget {
        max_delayed_groups: kinetics_model.groups().len().max(8),
        max_squarings: DEFAULT_MAX_SQUARINGS,
        max_taylor_terms: DEFAULT_MAX_TAYLOR_TERMS,
        population_tolerance: 1.0e-12 * (1.0 + precursor_sum),
        integral_tolerance_population_s: 1.0e-12 * (1.0 + precursor_sum),
    };
    let fission_budget = FissionBudget {
        max_decay_groups: fission_model.decay_groups().len().max(24),
        energy_tolerance_j: (1.0e-12 * (p0_w.max(1.0) + init_delayed_total_j)).max(1.0e-12),
        fuel_tolerance_nuclei: (1.0e-15 * n_u235).max(1.0),
    };

    let reactor = PointReactor::from_reference_power_w(
        Arc::clone(&kinetics_model),
        Arc::clone(&fission_model),
        Some(feedback),
        ref_power_w,
        0.0,
        kinetics_budget,
        DEFAULT_KINETICS_REL_TOL,
        fission_budget,
    )
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("PointReactor construction refused: {err}"),
    })?;
    let init_state = reactor
        .initial_state(n0, eq_precursors, n_u235, init_delayed_j)
        .map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("PointReactor initial state refused: {err}"),
        })?;

    // Record both explicit initial-state assumptions in the lowering receipt.
    recorder.record_declared_field(
        "nuclear.initial_precursors_assumption",
        1.0,
        Dims::NONE,
        &scope,
        "assumption: equilibrium precursors C_i(0) = (beta_i / (Lambda * lambda_i)) * n(0)",
    );
    recorder.record_declared_field(
        "nuclear.initial_delayed_reservoirs_assumption",
        if eq_decay_heat { 1.0 } else { 0.0 },
        Dims::NONE,
        &scope,
        if eq_decay_heat {
            "assumption: equilibrium delayed-energy reservoirs E_k(0) = (q_k / lambda_k) * F(0) (infinite prior operation at initial.fission_power)"
        } else {
            "assumption: fresh-fuel delayed-energy reservoirs E_k(0) = 0 (zero prior irradiation)"
        },
    );
    recorder.record_geometry_derived(
        "nuclear.initial_delayed_energy_total_j",
        init_delayed_total_j,
        ENERGY_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        if eq_decay_heat {
            "sum_k (q_k / lambda_k) * (initial.fission_power / total_deposited_energy_per_fission_j)"
        } else {
            "0.0 (fresh fuel)"
        },
    );
    recorder.record_geometry_derived(
        "nuclear.initial_fission_rate_s_inv",
        f0,
        RATE_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "initial.fission_power / total_deposited_energy_per_fission_j",
    );

    // 9. Instantiate HeatCapacity + PointReactor, bond heat-to-heat, expose ports.
    let therm_name = format!("{}.thermal", ctx.part.name);
    let reactor_name = format!("{}.reactor", ctx.part.name);
    let cap = HeatCapacity::new(capacity_j_k).map_err(|source| LoweringError::Element {
        item: scope,
        source,
    })?;
    let cap = control::publish_heat_if_sensed(ctx, cap);

    let therm_node =
        graph.add_with_tangent_and_residual(&therm_name, Some(ctx.part.entity), cap, t_init)?;
    let reactor_node = graph.add(&reactor_name, Some(ctx.part.entity), reactor, init_state)?;

    let therm_p = graph.port(therm_node, "heat")?;
    let reactor_heat = graph.port(reactor_node, "heat")?;
    let reactor_reactivity = graph.port(reactor_node, "reactivity")?;
    let reactor_power = graph.port(reactor_node, "power")?;

    let p_th_0 = if eq_decay_heat {
        p0_w
    } else {
        f0 * prompt_deposited_j
    };
    graph.attach_common_effort(therm_p, reactor_heat, 1.0);
    graph.set_initial_guess(therm_p, vec![p_th_0]);
    graph.set_initial_guess(reactor_heat, vec![t_init]);

    wire_multi_reactivity_sources(ctx, graph, reactor_reactivity, &reactor_name)?;
    graph.bind_zero_boundary_if_unconnected(reactor_reactivity);

    graph.expose_port(ctx.part.entity, "thermal", therm_p);
    graph.expose_port(ctx.part.entity, "reactivity", reactor_reactivity);
    graph.expose_port(ctx.part.entity, "power", reactor_power);
    graph.record_mass(ctx, mass_kg);
    control::expose_signals(graph, ctx.part.entity, therm_node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![therm_name, reactor_name],
        property_receipts,
        parameter_sources,
    })
}
