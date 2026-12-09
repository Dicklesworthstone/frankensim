//! Multicomponent reacting-gas volume and permselective membrane separator
//! lowering onto `fs_gas::process_components::{ReactionVolume, MembraneSeparator}`.
//!
//! 1. **`part:(cavity, {thermal, fluid, chemistry}, lumped)`** →
//!    [`ReactionVolume`]: uniform `Cylinder`, `Box`, or `Sphere` volume with
//!    `1 + n + r` material cards (`n in 2..=MAX_PROCESS_SPECIES`,
//!    `r in 1..=MAX_REACTIONS`):
//!    - `materials[0]` (reactor descriptor card): integer `species_count` (`n`),
//!      integer `reaction_count` (`r`), optional `reference_temperature` (`[K]`,
//!      defaults to ambient), optional `minimum_mass` (`[kg]`, defaults to
//!      `1e-12 * initial_total_mass`), and an explicit positive non-degenerate
//!      `"T"` (or `"temperature"`) claim validity interval bounding `t_init`.
//!    - `materials[1..=n]` (species cards): `molar_mass` `[kg/mol]`,
//!      `specific_heat_capacity_v` `[J/(kg·K)]`, `formation_internal_energy`
//!      `[J/kg]`, optional integer `element_atoms_0..element_atoms_3` (`0..=255`,
//!      at least one nonzero per species), and required `initial_mass` `[kg]` on
//!      each species `query_point` (stripped prior to MatDb axis evaluation).
//!    - `materials[1 + n .. 1 + n + r]` (elementary reaction cards): optional
//!      integer `stoich_nu_{k}` (`i8`), `forward_order_{k}` (`u8`),
//!      `reverse_order_{k}` (`u8`) for `k in 0..n` (out-of-range indices for
//!      `k >= n` are refused), `arrhenius_a_f` with exact SI molar-concentration
//!      dimensions matching `sum_k forward_order_k`, `activation_temp_f` `[K]`,
//!      and either full reverse kinetics (`arrhenius_a_r` with matching order
//!      dimensions plus `activation_temp_r` `[K]`) or irreversible omission of
//!      all reverse claims. Exact elemental atom and molar-mass conservation are
//!      enforced by [`ReactionVolume::new`].
//!    - Exposes `"stream"` and `"thermal"` with zero-flux unconnected fallbacks
//!      via [`LoweringGraph::bind_zero_boundary_if_unconnected`] and registers a
//!      temperature observer via [`ReactionVolume::temperature_k`].
//!
//! 2. **`interface:(thermal_contact, family="membrane-separator")`** →
//!    [`MembraneSeparator`]: connects two distinct parts exposing compatible
//!    `(Carrier::Stream, PortRole::FlowIn)` `"stream"` ports (`width == n + 1`)
//!    via an `InterfaceSystemCard` (no `third_body`) supplying integer
//!    `species_count` (`n in 2..=MAX_PROCESS_SPECIES`) plus `molar_mass_{k}`
//!    `[kg/mol]` (`> 0`) and `permeance_{k}` `[kg/(s·Pa) = m·s]` (`>= 0`) for
//!    `k in 0..n` (out-of-range claims for `k >= n` are refused). Attached with
//!    `attach_common_effort` on both stream ports so connected control volumes
//!    may share multiple membranes or restrictions and override their zero-flux
//!    stream fallbacks.

#![deny(unsafe_code)]

use fs_gas::process_components::{
    ElementaryReaction, MAX_ELEMENTS, MAX_PROCESS_SPECIES, MAX_REACTIONS, MembraneSeparator,
    MembraneSpecies, ReactionVolume, ReactionVolumeState, ReactorSpecies,
};
use fs_matdb::MaterialCard;
use fs_ports::component::{Carrier, PortRole};
use fs_qty::Dims;
use fs_scenario::assembly::MaterialRef;
use fs_scenario::assembly::draft::{DraftInterfaceKind, DraftPartKind, PhysicsDomain};

use super::adsorption::{bed_volume, claim_temperature_bound, has_claim, query_checked_scalar};
use crate::lowering::{
    FidelityRungKind, InterfaceKindTag, InterfaceLoweringContext, InterfaceLoweringKey,
    LoweredInterfaceOutput, LoweredPartOutput, LoweringError, LoweringGraph, LoweringRegistry,
    MASS_DIMS, MatDbQueryEnv, Observed, PartLoweringContext, PartLoweringKey, ProvenanceRecorder,
    ResolvedInterfaceCard, TEMPERATURE_DIMS, VOLUME_DIMS, geometry_generator_label,
    lumped_initial_temp,
};

const REACTION_VOLUME_COMPONENT: &str = "fs_gas::process_components::ReactionVolume";
const MEMBRANE_SEPARATOR_COMPONENT: &str = "fs_gas::process_components::MembraneSeparator";
/// Interface card family for permselective multicomponent stream separation.
pub const MEMBRANE_SEPARATOR_FAMILY: &str = "membrane-separator";

const MOLAR_MASS_DIMS: Dims = Dims([0, 1, 0, 0, 0, -1]);
const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);
const SPECIFIC_ENERGY_DIMS: Dims = Dims([2, 0, -2, 0, 0, 0]);
/// Mass permeance `[kg / (s * Pa)] = [m * s]`.
const PERMEANCE_DIMS: Dims = Dims([1, 0, 1, 0, 0, 0]);
const INITIAL_MASS_KEY: &str = "initial_mass";
const DEFAULT_MIN_MASS_FRACTION: f64 = 1.0e-12;
const MAX_TOTAL_REACTION_ORDER: u32 = 20;

/// Register the lumped multicomponent `ReactionVolume` part constructor and the
/// `MembraneSeparator` stream interface constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let reactor_key = PartLoweringKey::new(
        DraftPartKind::Cavity,
        [
            PhysicsDomain::Thermal,
            PhysicsDomain::Fluid,
            PhysicsDomain::Chemistry,
        ],
        FidelityRungKind::Lumped,
    );
    registry.register_part_verified(
        reactor_key,
        &[REACTION_VOLUME_COMPONENT],
        lower_lumped_reaction_volume,
    )?;
    let membrane_key =
        InterfaceLoweringKey::new(InterfaceKindTag::ThermalContact, MEMBRANE_SEPARATOR_FAMILY);
    registry.register_interface_verified(
        membrane_key,
        &[MEMBRANE_SEPARATOR_COMPONENT],
        lower_membrane_separator,
    )
}

fn exact_int_in_range(
    value: f64,
    lo: i64,
    hi: i64,
    label: &str,
    scope: &str,
) -> Result<i64, LoweringError> {
    if !(value.is_finite() && value.fract() == 0.0 && value >= lo as f64 && value <= hi as f64) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("{label} must be an integer in [{lo}, {hi}], got {value}"),
        });
    }
    Ok(value as i64)
}

fn arrhenius_dims(total_order: u32, label: &str, scope: &str) -> Result<Dims, LoweringError> {
    if total_order > MAX_TOTAL_REACTION_ORDER {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!(
                "{label} total reaction order {total_order} exceeds representable limit {MAX_TOTAL_REACTION_ORDER}"
            ),
        });
    }
    let n = total_order as i8;
    Ok(Dims([3 * (n - 1), 0, -1, 0, 0, 1 - n]))
}

fn extract_initial_mass(
    mat_ref: &MaterialRef,
    species_idx: usize,
    scope: &str,
) -> Result<(f64, MaterialRef), LoweringError> {
    let mut initial_mass: Option<f64> = None;
    let mut filtered = mat_ref.clone();
    filtered.query_point.clear();

    for (key, qty) in &mat_ref.query_point {
        if key.name != INITIAL_MASS_KEY {
            filtered.query_point.push((key.clone(), *qty));
            continue;
        }
        if initial_mass.is_some() {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "species[{species_idx}] declares duplicate query_point entry '{INITIAL_MASS_KEY}'"
                ),
            });
        }
        if qty.dims != MASS_DIMS {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "species[{species_idx}].{INITIAL_MASS_KEY} dimensions {:?} do not match mass {:?}",
                    qty.dims.0, MASS_DIMS.0
                ),
            });
        }
        if !(qty.value.is_finite() && qty.value >= 0.0) {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "species[{species_idx}].{INITIAL_MASS_KEY} must be non-negative finite"
                ),
            });
        }
        initial_mass = Some(qty.value);
    }
    let mass = initial_mass.ok_or_else(|| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!(
            "species[{species_idx}] requires query_point entry '{INITIAL_MASS_KEY}' [kg]"
        ),
    })?;
    Ok((mass, filtered))
}

fn query_optional_int(
    ctx: &PartLoweringContext<'_>,
    recorder: &mut ProvenanceRecorder,
    scope: &str,
    card: &MaterialCard,
    mat_ref: &MaterialRef,
    property: &str,
    param_name: &str,
    lo: i64,
    hi: i64,
    env: MatDbQueryEnv,
) -> Result<(i64, bool), LoweringError> {
    if !has_claim(card, property) {
        return Ok((0, false));
    }
    let (sample, _) = query_checked_scalar(
        ctx,
        recorder,
        scope,
        mat_ref,
        property,
        param_name,
        Dims::NONE,
        env,
    )?;
    let val = exact_int_in_range(sample.value, lo, hi, param_name, scope)?;
    Ok((val, true))
}

fn lower_lumped_reaction_volume(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();

    let (volume_m3, vol_formula) = bed_volume(&ctx.part.geometry, &scope)?;
    let Some(meta_ref) = ctx.part.materials.first() else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "lumped reaction volume requires a reactor descriptor card followed by species and reaction cards".to_owned(),
        });
    };
    let meta_card = ctx
        .cards
        .material(&meta_ref.card)
        .ok_or(LoweringError::MissingCard {
            item: scope.clone(),
            card_kind: "material",
            card_hash: meta_ref.card,
        })?;
    let env = ctx.query_env();

    let (n_sample, n_receipt) = query_checked_scalar(
        ctx,
        &mut recorder,
        &scope,
        meta_ref,
        "species_count",
        "reactor.species_count",
        Dims::NONE,
        env,
    )?;
    let (r_sample, r_receipt) = query_checked_scalar(
        ctx,
        &mut recorder,
        &scope,
        meta_ref,
        "reaction_count",
        "reactor.reaction_count",
        Dims::NONE,
        env,
    )?;
    let species_count = exact_int_in_range(
        n_sample.value,
        2,
        MAX_PROCESS_SPECIES as i64,
        "reactor.species_count",
        &scope,
    )? as usize;
    let reaction_count = exact_int_in_range(
        r_sample.value,
        1,
        MAX_REACTIONS as i64,
        "reactor.reaction_count",
        &scope,
    )? as usize;

    let expected_cards = 1 + species_count + reaction_count;
    if ctx.part.materials.len() != expected_cards {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "reaction volume expects {expected_cards} material cards (1 descriptor + {species_count} species + {reaction_count} reactions), got {}",
                ctx.part.materials.len()
            ),
        });
    }

    let (t_min_k, t_max_k) = match (
        claim_temperature_bound(meta_card, &n_receipt),
        claim_temperature_bound(meta_card, &r_receipt),
    ) {
        (Some((lo_a, hi_a)), Some((lo_b, hi_b))) => (lo_a.max(lo_b), hi_a.min(hi_b)),
        (Some(b), None) | (None, Some(b)) => b,
        (None, None) => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "reactor descriptor card requires an explicit positive 'T' or 'temperature' validity interval on species_count or reaction_count".to_owned(),
            });
        }
    };
    if !(t_min_k.is_finite() && t_max_k.is_finite() && t_min_k > 0.0 && t_min_k < t_max_k) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "reactor temperature validity interval [{t_min_k}, {t_max_k}] K must be positive and non-degenerate"
            ),
        });
    }

    let t_ref_k = if has_claim(meta_card, "reference_temperature") {
        query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            meta_ref,
            "reference_temperature",
            "reactor.reference_temperature",
            TEMPERATURE_DIMS,
            env,
        )?
        .0
        .value
    } else {
        recorder.record_declared_field(
            "reactor.reference_temperature",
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
                "initial reactor temperature {t_init_k} K lies outside descriptor validity interval [{t_min_k}, {t_max_k}] K"
            ),
        });
    }

    let mut species = Vec::with_capacity(species_count);
    let mut initial_masses = Vec::with_capacity(species_count);
    let mut total_mass_kg = 0.0_f64;

    for (k, mat_ref) in ctx.part.materials[1..=species_count].iter().enumerate() {
        let card = ctx
            .cards
            .material(&mat_ref.card)
            .ok_or(LoweringError::MissingCard {
                item: scope.clone(),
                card_kind: "material",
                card_hash: mat_ref.card,
            })?;
        let (mass_k, filtered_ref) = extract_initial_mass(mat_ref, k, &scope)?;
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
        let u_form = query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            &filtered_ref,
            "formation_internal_energy",
            &format!("{prefix}.formation_internal_energy"),
            SPECIFIC_ENERGY_DIMS,
            env,
        )?
        .0
        .value;

        let mut element_atoms = [0_u8; MAX_ELEMENTS];
        for (e, slot) in element_atoms.iter_mut().enumerate() {
            let prop = format!("element_atoms_{e}");
            let (count, _) = query_optional_int(
                ctx,
                &mut recorder,
                &scope,
                card,
                &filtered_ref,
                &prop,
                &format!("{prefix}.{prop}"),
                0,
                i64::from(u8::MAX),
                env,
            )?;
            *slot = count as u8;
        }
        if element_atoms.iter().all(|&a| a == 0) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "species[{k}] must declare at least one nonzero element_atoms_0..element_atoms_{} entry",
                    MAX_ELEMENTS - 1
                ),
            });
        }

        recorder.record_declared_field(
            &format!("{prefix}.{INITIAL_MASS_KEY}"),
            mass_k,
            MASS_DIMS,
            &scope,
            "material.query_point.initial_mass",
        );
        total_mass_kg += mass_k;
        initial_masses.push(mass_k);
        species.push(ReactorSpecies {
            molar_mass_kg_mol: molar_mass,
            cv_j_kg_k: cv,
            u_form_j_kg: u_form,
            element_atoms,
        });
    }

    if !(total_mass_kg.is_finite() && total_mass_kg > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "initial total mass in reaction volume must be positive finite".to_owned(),
        });
    }

    let mut reactions = Vec::with_capacity(reaction_count);
    for (r, rxn_ref) in ctx.part.materials[(1 + species_count)..expected_cards]
        .iter()
        .enumerate()
    {
        let rxn_card = ctx
            .cards
            .material(&rxn_ref.card)
            .ok_or(LoweringError::MissingCard {
                item: scope.clone(),
                card_kind: "material",
                card_hash: rxn_ref.card,
            })?;
        let prefix = format!("reaction.{r}");
        for extra in species_count..MAX_PROCESS_SPECIES {
            for stem in ["stoich_nu", "forward_order", "reverse_order"] {
                let prop = format!("{stem}_{extra}");
                if has_claim(rxn_card, &prop) {
                    return Err(LoweringError::Invalid {
                        item: scope,
                        detail: format!(
                            "{prefix} declares '{prop}' for species index {extra} >= species_count ({species_count})"
                        ),
                    });
                }
            }
        }

        let mut stoich_nu = [0_i8; MAX_PROCESS_SPECIES];
        let mut forward_order = [0_u8; MAX_PROCESS_SPECIES];
        let mut reverse_order = [0_u8; MAX_PROCESS_SPECIES];
        let mut total_fwd_order = 0_u32;
        let mut total_rev_order = 0_u32;
        let mut any_rev_order = false;

        for k in 0..species_count {
            let nu_prop = format!("stoich_nu_{k}");
            let (nu, _) = query_optional_int(
                ctx,
                &mut recorder,
                &scope,
                rxn_card,
                rxn_ref,
                &nu_prop,
                &format!("{prefix}.{nu_prop}"),
                i64::from(i8::MIN),
                i64::from(i8::MAX),
                env,
            )?;
            stoich_nu[k] = nu as i8;

            let f_prop = format!("forward_order_{k}");
            let (fo, _) = query_optional_int(
                ctx,
                &mut recorder,
                &scope,
                rxn_card,
                rxn_ref,
                &f_prop,
                &format!("{prefix}.{f_prop}"),
                0,
                i64::from(u8::MAX),
                env,
            )?;
            forward_order[k] = fo as u8;
            total_fwd_order += fo as u32;

            let r_prop = format!("reverse_order_{k}");
            let (ro, present) = query_optional_int(
                ctx,
                &mut recorder,
                &scope,
                rxn_card,
                rxn_ref,
                &r_prop,
                &format!("{prefix}.{r_prop}"),
                0,
                i64::from(u8::MAX),
                env,
            )?;
            reverse_order[k] = ro as u8;
            total_rev_order += ro as u32;
            any_rev_order |= present;
        }

        let fwd_dims = arrhenius_dims(total_fwd_order, &format!("{prefix}.arrhenius_a_f"), &scope)?;
        let arrhenius_a_f = query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            rxn_ref,
            "arrhenius_a_f",
            &format!("{prefix}.arrhenius_a_f"),
            fwd_dims,
            env,
        )?
        .0
        .value;
        let activation_temp_f_k = query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            rxn_ref,
            "activation_temp_f",
            &format!("{prefix}.activation_temp_f"),
            TEMPERATURE_DIMS,
            env,
        )?
        .0
        .value;

        let (arrhenius_a_r, activation_temp_r_k) = if has_claim(rxn_card, "arrhenius_a_r") {
            let rev_dims =
                arrhenius_dims(total_rev_order, &format!("{prefix}.arrhenius_a_r"), &scope)?;
            let a_r = query_checked_scalar(
                ctx,
                &mut recorder,
                &scope,
                rxn_ref,
                "arrhenius_a_r",
                &format!("{prefix}.arrhenius_a_r"),
                rev_dims,
                env,
            )?
            .0
            .value;
            let ta_r = query_checked_scalar(
                ctx,
                &mut recorder,
                &scope,
                rxn_ref,
                "activation_temp_r",
                &format!("{prefix}.activation_temp_r"),
                TEMPERATURE_DIMS,
                env,
            )?
            .0
            .value;
            (a_r, ta_r)
        } else if has_claim(rxn_card, "activation_temp_r") || any_rev_order {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "{prefix} declares reverse activation temperature or reverse_order without arrhenius_a_r"
                ),
            });
        } else {
            (0.0, 0.0)
        };

        reactions.push(ElementaryReaction {
            stoich_nu,
            forward_order,
            reverse_order,
            arrhenius_a_f,
            activation_temp_f_k,
            arrhenius_a_r,
            activation_temp_r_k,
        });
    }

    let min_mass_kg = if has_claim(meta_card, "minimum_mass") {
        query_checked_scalar(
            ctx,
            &mut recorder,
            &scope,
            meta_ref,
            "minimum_mass",
            "reactor.minimum_mass",
            MASS_DIMS,
            env,
        )?
        .0
        .value
    } else {
        let floor = total_mass_kg * DEFAULT_MIN_MASS_FRACTION;
        recorder.record_declared_field(
            "reactor.minimum_mass",
            floor,
            MASS_DIMS,
            &scope,
            "1e-12 * initial_total_mass",
        );
        floor
    };

    let reactor = ReactionVolume::new(
        None,
        volume_m3,
        t_ref_k,
        [t_min_k, t_max_k],
        min_mass_kg,
        &species,
        &reactions,
    )
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("ReactionVolume rejected resolved configuration: {err}"),
    })?;
    let init_state =
        reactor
            .state_at(&initial_masses, t_init_k)
            .map_err(|err| LoweringError::Invalid {
                item: scope.clone(),
                detail: format!("ReactionVolume rejected initial state: {err}"),
            })?;

    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "volume",
        volume_m3,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        vol_formula,
    );
    recorder.record_declared_field(
        "validity.temperature.lower",
        t_min_k,
        TEMPERATURE_DIMS,
        &scope,
        "reactor.claim.validity.lower",
    );
    recorder.record_declared_field(
        "validity.temperature.upper",
        t_max_k,
        TEMPERATURE_DIMS,
        &scope,
        "reactor.claim.validity.upper",
    );

    let rx_obs = reactor.clone();
    let node = graph.add_with_tangent(&ctx.part.name, Some(ctx.part.entity), reactor, init_state)?;
    let stream_port = graph.port(node, "stream")?;
    let heat_port = graph.port(node, "heat")?;

    graph.expose_port(ctx.part.entity, "stream", stream_port);
    graph.expose_port(ctx.part.entity, "thermal", heat_port);
    graph.bind_zero_boundary_if_unconnected(stream_port);
    graph.bind_zero_boundary_if_unconnected(heat_port);
    graph.record_mass(ctx, total_mass_kg);
    graph.observers.insert(
        ctx.part.entity,
        Box::new(move |sys| {
            let st = sys.state::<ReactionVolumeState>(node)?;
            rx_obs.temperature_k(st).ok().map(Observed::Cell)
        }),
    );

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![ctx.part.name.clone()],
        property_receipts,
        parameter_sources,
    })
}

fn lower_membrane_separator(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    let DraftInterfaceKind::ThermalContact {
        third_body, state, ..
    } = &ctx.interface.kind
    else {
        return Err(inv(
            "membrane-separator requires a ThermalContact interface declaration".to_owned(),
        ));
    };
    if third_body.is_some() {
        return Err(inv(
            "membrane-separator refuses a third_body film; encode per-species permeance on the interface card".to_owned(),
        ));
    }
    let ResolvedInterfaceCard::System(entry) = ctx.card else {
        return Err(inv(
            "membrane-separator requires an InterfaceSystemCard".to_owned(),
        ));
    };

    let mut recorder = ProvenanceRecorder::default();
    let env = ctx.query_env();
    let (n_sample, _) = recorder.query_interface_property(
        &scope,
        entry,
        state,
        "species_count",
        "species_count",
        env,
    )?;
    if n_sample.dims != Dims::NONE {
        return Err(inv(format!(
            "species_count must be dimensionless, got dims {:?}",
            n_sample.dims.0
        )));
    }
    let species_count = exact_int_in_range(
        n_sample.value,
        2,
        MAX_PROCESS_SPECIES as i64,
        "species_count",
        &scope,
    )? as usize;

    for extra in species_count..MAX_PROCESS_SPECIES {
        for stem in ["molar_mass", "permeance"] {
            let prop = format!("{stem}_{extra}");
            if !entry.card.claims().claims_for(&prop).is_empty() {
                return Err(inv(format!(
                    "membrane-separator card declares '{prop}' for species index {extra} >= species_count ({species_count})"
                )));
            }
        }
    }

    let mut species = Vec::with_capacity(species_count);
    for k in 0..species_count {
        let m_prop = format!("molar_mass_{k}");
        let (m_sample, _) =
            recorder.query_interface_property(&scope, entry, state, &m_prop, &m_prop, env)?;
        if m_sample.dims != MOLAR_MASS_DIMS {
            return Err(inv(format!(
                "{m_prop} must have molar-mass dimensions {:?}, got {:?}",
                MOLAR_MASS_DIMS.0, m_sample.dims.0
            )));
        }
        let p_prop = format!("permeance_{k}");
        let (p_sample, _) =
            recorder.query_interface_property(&scope, entry, state, &p_prop, &p_prop, env)?;
        if p_sample.dims != PERMEANCE_DIMS {
            return Err(inv(format!(
                "{p_prop} must have mass-permeance [kg/(s*Pa)] dimensions {:?}, got {:?}",
                PERMEANCE_DIMS.0, p_sample.dims.0
            )));
        }
        species.push(MembraneSpecies {
            molar_mass_kg_mol: m_sample.value,
            permeance_kg_s_pa: p_sample.value,
        });
    }

    let catalog = &ctx.draft.input().catalog;
    let resolve_stream = |feat, label: &str| {
        let port = graph
            .resolve_entity_port(catalog, feat, "stream")
            .ok_or_else(|| inv(format!("membrane-separator {label} lacks a 'stream' port")))?;
        let Some(&(carrier, role, width)) = graph.port_meta.get(&port) else {
            return Err(inv(format!(
                "membrane-separator {label} stream port has no carrier metadata"
            )));
        };
        let expected_width = species_count + 1;
        if carrier != Carrier::Stream || role != PortRole::FlowIn || width != expected_width {
            return Err(inv(format!(
                "membrane-separator {label} requires a Stream FlowIn port of width {expected_width} ({species_count} species)"
            )));
        }
        Ok(port)
    };
    let stream_a = resolve_stream(ctx.interface.feature_a, "feature_a")?;
    let stream_b = resolve_stream(ctx.interface.feature_b, "feature_b")?;
    if stream_a == stream_b {
        return Err(inv(
            "membrane-separator cannot connect a stream port to itself".to_owned(),
        ));
    }

    let membrane = MembraneSeparator::new(None, &species).map_err(|err| inv(err.to_string()))?;
    let node_name = format!("interface.{}", ctx.interface.name);
    let node = graph.add_with_tangent(&node_name, Some(ctx.interface.entity), membrane, ())?;
    let side_a = graph.port(node, "side_a")?;
    let side_b = graph.port(node, "side_b")?;

    graph.attach_common_effort(stream_a, side_a, 1.0);
    graph.attach_common_effort(stream_b, side_b, 1.0);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}
