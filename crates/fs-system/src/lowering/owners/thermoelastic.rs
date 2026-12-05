//! Zener (1937) / Lifshitz--Roukes (2000) / Norris--Photiadis (2005)
//! thermoelastic bending beam lowering onto
//! `fs_material::visco::slab_ted::component::ZenerThermoelasticBeam` coupled
//! to fundamental cantilever modal `Mass` and lumped beam `HeatCapacity`.
//!
//! Lowers `(Solid, {Mechanics, Thermal}, Modal { modes })` parts (`modes in 1..=16`)
//! from a `Box { lx, ly, lz }` rectangular beam (`length = lx`, `width = ly`,
//! bending `thickness = lz`) and one solid material card providing `density`,
//! `young_modulus`, `poisson_ratio`, `thermal_expansion`,
//! `specific_heat_capacity`, and `thermal_conductivity`.
//!
//! Fundamental cantilever Euler--Bernoulli mode (`beta_1 L = 1.8751040687119613`,
//! normalized at tip deflection `w(L) = q`):
//! - Effective modal mass `m_eff = (1/4) * rho * b * h * L`
//! - Isothermal modal bending stiffness `k_iso = (beta_1 L)^4 * E * b * h^3 / (48 * L^3)`
//! - Total beam heat capacity `C_th = rho * c_p * b * h * L`
//!
//! Through-thickness thermal diffusion is lowered via
//! `SlabThermoelasticBending::new_coupled` + `lower_to_prony` with up to `modes`
//! odd diffusion modes (`tau_j = tau_0 / (2j+1)^2`), routing irreversible
//! thermoelastic dissipation `P_ted >= 0` into the beam's `HeatCapacity` node.

#![deny(unsafe_code)]

use fs_matdb::MaterialCard;
use fs_material::visco::slab_ted::component::{
    MAX_BEAM_BRANCHES, ZenerBeamSpec, ZenerBeamState, ZenerThermoelasticBeam,
};
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, FidelityRung, PhysicsDomain, PrimitiveShape,
};

use super::super::control;
use crate::elements::{HeatCapacity, Mass, Motion};
use crate::lowering::{
    FidelityRungKind, HEAT_CAPACITY_DIMS, LENGTH_DIMS, LoweredPartOutput, LoweringError,
    LoweringGraph, LoweringRegistry, MASS_DIMS, PartLoweringContext, PartLoweringKey,
    ProvenanceRecorder, STIFFNESS_DIMS, TIME_DIMS, VOLUME_DIMS, geometry_generator_label,
    lumped_initial_temp,
};

const ZENER_BEAM_COMPONENT: &str = "fs_material::visco::slab_ted::component::ZenerThermoelasticBeam";
const MASS_COMPONENT: &str = "fs_system::elements::Mass";
const HEAT_CAPACITY_COMPONENT: &str = "fs_system::elements::HeatCapacity";

/// Exact fundamental cantilever eigenvalue `beta_1 L` satisfying `cos(x) cosh(x) = -1`.
const CANTILEVER_LAMBDA1: f64 = 1.875_104_068_711_961_3;

/// Register the modal thermoelastic bending beam part constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Solid,
        [PhysicsDomain::Mechanics, PhysicsDomain::Thermal],
        FidelityRungKind::Modal,
    );
    registry.register_part_verified(
        key,
        &[ZENER_BEAM_COMPONENT, MASS_COMPONENT, HEAT_CAPACITY_COMPONENT],
        lower_zener_thermoelastic_beam,
    )
}

fn pick_property_name<'a>(card: &MaterialCard, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

#[allow(clippy::too_many_lines)]
fn lower_zener_thermoelastic_beam(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let max_branches = match ctx.chosen_rung {
        FidelityRung::Modal { mode_count } if (1..=MAX_BEAM_BRANCHES as u32).contains(mode_count) => {
            *mode_count as usize
        }
        FidelityRung::Modal { mode_count } => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "ZenerThermoelasticBeam requires 1..={MAX_BEAM_BRANCHES} thermal modes, got {mode_count}"
                ),
            });
        }
        other => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "ZenerThermoelasticBeam requires Modal fidelity rung, got {other:?}"
                ),
            });
        }
    };

    let (len_m, width_m, thick_m) = match &ctx.part.geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            let (l, b, h) = (lx.value, ly.value, lz.value);
            if !(l.is_finite() && l > 0.0 && b.is_finite() && b > 0.0 && h.is_finite() && h > 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "thermoelastic beam box dimensions must be positive finite".to_owned(),
                });
            }
            (l, b, h)
        }
        _ => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "thermoelastic beam requires Box primitive geometry (lx=L, ly=b, lz=h)"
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
            detail: "thermoelastic beam requires a material card".to_owned(),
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
    let e_prop =
        pick_property_name(card, &["young_modulus", "young-modulus"]).unwrap_or("young_modulus");
    let nu_prop =
        pick_property_name(card, &["poisson_ratio", "poisson-ratio"]).unwrap_or("poisson_ratio");
    let alpha_prop = pick_property_name(
        card,
        &[
            "thermal_expansion",
            "linear_thermal_expansion_coefficient",
            "linear-thermal-expansion-coefficient",
        ],
    )
    .unwrap_or("thermal_expansion");
    let cp_prop = pick_property_name(
        card,
        &["specific_heat_capacity", "specific-heat-capacity"],
    )
    .unwrap_or("specific_heat_capacity");
    let k_prop = pick_property_name(card, &["thermal_conductivity", "thermal-conductivity"])
        .unwrap_or("thermal_conductivity");

    let (rho, _) = ctx.query_material(&mut recorder, 0, rho_prop, "density")?;
    let (e_mod, _) = ctx.query_material(&mut recorder, 0, e_prop, "young_modulus")?;
    let (nu, _) = ctx.query_material(&mut recorder, 0, nu_prop, "poisson_ratio")?;
    let (alpha, _) = ctx.query_material(&mut recorder, 0, alpha_prop, "thermal_expansion")?;
    let (cp, _) = ctx.query_material(&mut recorder, 0, cp_prop, "specific_heat_capacity")?;
    let (k_th, _) = ctx.query_material(&mut recorder, 0, k_prop, "thermal_conductivity")?;

    let t_init = lumped_initial_temp(ctx, &scope, &mut recorder);

    let volume_m3 = len_m * width_m * thick_m;
    let total_mass_kg = rho.value * volume_m3;
    let m_eff_kg = 0.25 * total_mass_kg;
    let lambda4 = CANTILEVER_LAMBDA1.powi(4);
    let k_iso_n_m =
        (lambda4 / 48.0) * e_mod.value * width_m * thick_m.powi(3) / len_m.powi(3);
    let capacity_j_k = total_mass_kg * cp.value;
    let omega1 = (k_iso_n_m / m_eff_kg).sqrt();

    if !(m_eff_kg.is_finite()
        && m_eff_kg > 0.0
        && k_iso_n_m.is_finite()
        && k_iso_n_m > 0.0
        && capacity_j_k.is_finite()
        && capacity_j_k > 0.0
        && omega1.is_finite()
        && omega1 > 0.0)
    {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "derived thermoelastic beam modal mass, stiffness, or heat capacity is invalid"
                .to_owned(),
        });
    }

    // Certify the Prony spectrum across [0, 10 * max(omega1, 1/tau_est)] with a
    // budget-respecting tolerance that guarantees convergence within max_branches.
    let tau_est = (rho.value * cp.value / k_th.value)
        * (thick_m / core::f64::consts::PI).powi(2);
    let omega_hi = (10.0 * omega1).max(10.0 / tau_est.max(1.0e-12));
    // Exact upper bound for max_branches terms + safety headroom for outward rounding.
    let n2 = (2 * max_branches) as f64;
    let coeff_hi = 96.0 / core::f64::consts::PI.powi(4);
    let min_achievable_tol = ((coeff_hi / (6.0 * n2.powi(3)))
        .min((coeff_hi * omega_hi * tau_est) / (10.0 * n2.powi(5)))
        * 1.25
        + 1.0e-12)
        .max(1.0e-6);
    let trunc_tol = ctx
        .part
        .fidelity
        .error_budget
        .relative_tol
        .max(min_achievable_tol);

    let beam = ZenerThermoelasticBeam::new(ZenerBeamSpec {
        young_modulus_pa: e_mod.value,
        poisson_ratio: nu.value,
        thermal_expansion_per_k: alpha.value,
        density_kg_m3: rho.value,
        specific_heat_j_kg_k: cp.value,
        conductivity_w_m_k: k_th.value,
        reference_temperature_k: t_init,
        thickness_m: thick_m,
        isothermal_stiffness_n_m: k_iso_n_m,
        band_rad_s: (0.0, omega_hi),
        truncation_tolerance: trunc_tol,
        max_branches,
    })
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("ZenerThermoelasticBeam refused parameters: {err}"),
    })?;

    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "beam_length",
        len_m,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "box.lx",
    );
    recorder.record_geometry_derived(
        "beam_thickness",
        thick_m,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "box.lz",
    );
    recorder.record_geometry_derived(
        "volume",
        volume_m3,
        VOLUME_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "lx * ly * lz",
    );
    recorder.record_geometry_derived(
        "modal_mass",
        m_eff_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "0.25 * density * lx * ly * lz (fundamental cantilever tip-normalized)",
    );
    recorder.record_geometry_derived(
        "isothermal_modal_stiffness",
        k_iso_n_m,
        STIFFNESS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "(beta_1 L)^4 * E * ly * lz^3 / (48 * lx^3)",
    );
    recorder.record_geometry_derived(
        "heat_capacity",
        capacity_j_k,
        HEAT_CAPACITY_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "density * specific_heat_capacity * volume",
    );
    recorder.record_declared_field(
        "zener.relaxation_strength",
        beam.relaxation_strength(),
        Dims::NONE,
        &scope,
        "SlabThermoelasticBending::new_coupled uniaxial anticlastic Delta_E",
    );
    recorder.record_declared_field(
        "zener.first_relaxation_time",
        beam.first_relaxation_time_s(),
        TIME_DIMS,
        &scope,
        "SlabThermoelasticBending::first_relaxation_time_s",
    );
    recorder.record_declared_field(
        "zener.retained_branches",
        beam.branch_count() as f64,
        Dims::NONE,
        &scope,
        "SlabPronySpectrum::terms().len()",
    );
    recorder.record_declared_field(
        "zener.normalized_error_bound",
        beam.normalized_error_bound(),
        Dims::NONE,
        &scope,
        "SlabPronySpectrum::normalized_error_bound()",
    );

    let (q0, v0) = match &ctx.part.initial {
        Some(init) => {
            // Bending deflection is along thickness axis z; fall back to x if z is zero.
            let qz = init.position[2].value;
            let vz = init.linear_velocity[2].value;
            if qz != 0.0 || vz != 0.0 {
                (qz, vz)
            } else {
                (init.position[0].value, init.linear_velocity[0].value)
            }
        }
        None => (0.0, 0.0),
    };
    recorder.record_declared_field(
        "initial.modal_displacement",
        q0,
        LENGTH_DIMS,
        &scope,
        "part.initial.position",
    );
    recorder.record_declared_field(
        "initial.modal_velocity",
        v0,
        Dims([1, 0, -1, 0, 0, 0]),
        &scope,
        "part.initial.linear_velocity",
    );

    let mass_name = format!("{}.mass", ctx.part.name);
    let therm_name = format!("{}.thermal", ctx.part.name);
    let beam_name = format!("{}.zener", ctx.part.name);

    let mass = Mass::new(m_eff_kg).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let cap = HeatCapacity::new(capacity_j_k).map_err(|source| LoweringError::Element {
        item: scope.clone(),
        source,
    })?;
    let cap = control::publish_heat_if_sensed(ctx, cap);
    // In common_flow(mass_p, beam_a, 1.0), v_beam = -v_mass, so q_beam = -q_mass.
    let beam_state = ZenerBeamState::at_displacement(-q0, beam.branch_count()).map_err(|err| {
        LoweringError::Invalid {
            item: scope,
            detail: format!("ZenerBeamState refused initial displacement: {err}"),
        }
    })?;

    let mass_node = graph.add_with_tangent_and_residual(
        &mass_name,
        Some(ctx.part.entity),
        mass,
        Motion {
            position_m: q0,
            velocity_m_s: v0,
        },
    )?;
    let therm_node =
        graph.add_with_tangent_and_residual(&therm_name, Some(ctx.part.entity), cap, t_init)?;
    let beam_node = graph.add_with_tangent_and_residual(&beam_name, None, beam, beam_state)?;

    let mass_p = graph.port(mass_node, "p")?;
    let therm_p = graph.port(therm_node, "heat")?;
    let beam_a = graph.port(beam_node, "a")?;
    let beam_heat = graph.port(beam_node, "heat")?;

    graph.attach_common_flow(mass_p, beam_a, 1.0);
    graph.attach_common_effort(therm_p, beam_heat, 1.0);
    graph.set_initial_guess(mass_p, vec![-k_iso_n_m * q0]);
    graph.set_initial_guess(beam_a, vec![-v0]);
    graph.set_initial_guess(therm_p, vec![0.0]);
    graph.set_initial_guess(beam_heat, vec![t_init]);

    graph.expose_port(ctx.part.entity, "mechanics", mass_p);
    graph.expose_port(ctx.part.entity, "thermal", therm_p);
    graph.record_mass(ctx, total_mass_kg);
    control::expose_signals(graph, ctx.part.entity, therm_node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![mass_name, therm_name, beam_name],
        property_receipts,
        parameter_sources,
    })
}
