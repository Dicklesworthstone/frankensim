//! 2-D D2Q9 incompressible channel fluid-structure interaction (FSI) lowering
//! onto `fs_lbm::core2::component::ChannelFsi2d` coupled bidirectionally to an
//! optional Euler-Bernoulli cantilever flag (`Mass` + `Spring` + `Damper`).
//!
//! Lowers `(Cavity, {Fluid, Mechanics}, LatticeBoltzmann { dx })` parts from a
//! `Box { lx, ly, lz }` (`length = lx`, `height = ly`, `span = lz`) and one
//! fluid material card providing `density` (and `kinematic_viscosity` or
//! `dynamic_viscosity`, with optional explicit benchmark overrides via
//! `:port "fluid-kinematic-viscosity"` / `"fluid-density"`).
//!
//! Declared `:port` sources:
//! - Required: `"inlet-velocity"` `[m/s]` (constant or time-varying `U_bar(t)`).
//! - Optional fluid/lattice: `"tau"` (dimensionless BGK relaxation time in
//!   `[0.505, 2.0]`, default `0.56`), `"fluid-density"` `[kg/m^3]`,
//!   `"fluid-kinematic-viscosity"` `[m^2/s]`.
//! - Optional rigid circular obstacle: `"cylinder-x"`, `"cylinder-y"`,
//!   `"cylinder-radius"` `[m]`.
//! - Optional deformable trailing cantilever flag: `"flag-root-x"`,
//!   `"flag-center-y"`, `"flag-length"`, `"flag-thickness"` `[m]`,
//!   `"flag-density"` `[kg/m^3]`, `"flag-young-modulus"` `[Pa]`, and optional
//!   `"flag-damping-ratio"` (dimensionless, default `0.02`).
//!
//! When a flag is declared, its fundamental Euler-Bernoulli cantilever mode
//! (`beta_1 L = 1.8751040687119613`, tip-normalized):
//! - `m_eff = 0.25 * rho_s * W_z * h * L`
//! - `k_eff = (beta_1 L)^4 * E * W_z * h^3 / (48 * L^3)`
//! - `c_eff = 2 * zeta * sqrt(m_eff * k_eff)`
//! is wired bidirectionally to `ChannelFsi2d.structure` on a `common_flow` hub
//! (`ratio = -1.0` so `+v_mass = +v_tip` and `F_mass += +F_fluid_on_flag`).

#![deny(unsafe_code)]

use std::f64::consts::PI;
use std::sync::Arc;

use fs_lbm::core2::component::{
    ChannelFsi2d, ChannelFsiSpec, CylinderObstacle2d, ElasticFlag2d, MAX_LBM_SPEED_LU,
};
use fs_matdb::MaterialCard;
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, FidelityRung, PhysicsDomain, PrimitiveShape, SourceTarget,
    TimeHistory,
};

use super::porous::query_porous_property;
use crate::elements::{Damper, Mass, Motion, Spring};
use crate::lowering::{
    DAMPING_DIMS, FidelityRungKind, LENGTH_DIMS, LoweredPartOutput, LoweringError, LoweringGraph,
    LoweringRegistry, MASS_DIMS, PartLoweringContext, PartLoweringKey, ProvenanceRecorder,
    STIFFNESS_DIMS, SourceLoweringReceipt, VELOCITY_DIMS, geometry_generator_label,
};
use crate::{RouteTemperature, heat_sink};

const CHANNEL_FSI_COMPONENT: &str = "fs_lbm::core2::component::ChannelFsi2d";
const MASS_COMPONENT: &str = "fs_system::elements::Mass";
const SPRING_COMPONENT: &str = "fs_system::elements::Spring";
const DAMPER_COMPONENT: &str = "fs_system::elements::Damper";

/// Exact fundamental cantilever eigenvalue `beta_1 L` (`cos(x) cosh(x) = -1`).
const CANTILEVER_LAMBDA1: f64 = 1.875_104_068_711_961_3;

/// Register the 2-D D2Q9 channel FSI part constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Cavity,
        [PhysicsDomain::Fluid, PhysicsDomain::Mechanics],
        FidelityRungKind::LatticeBoltzmann,
    );
    registry.register_part_verified(
        key,
        &[
            CHANNEL_FSI_COMPONENT,
            MASS_COMPONENT,
            SPRING_COMPONENT,
            DAMPER_COMPONENT,
        ],
        lower_channel_fsi,
    )
}

fn find_port_source<'a>(
    ctx: &'a PartLoweringContext<'a>,
    port: &str,
) -> Option<(usize, &'a str, &'a TimeHistory)> {
    ctx.draft
        .input()
        .sources
        .iter()
        .enumerate()
        .find_map(|(idx, src)| match &src.target {
            SourceTarget::Port { entity, port: p } if *entity == ctx.part.entity && p == port => {
                Some((idx, src.name.as_str(), &src.history))
            }
            _ => None,
        })
}

fn find_port_constant(
    ctx: &PartLoweringContext<'_>,
    port: &str,
    scope: &str,
    consumed: &mut Vec<(usize, String, String, f64, Dims)>,
) -> Result<Option<(f64, Dims)>, LoweringError> {
    match find_port_source(ctx, port) {
        Some((idx, name, TimeHistory::Constant(q))) => {
            consumed.push((idx, name.to_owned(), port.to_owned(), q.value, q.dims));
            Ok(Some((q.value, q.dims)))
        }
        Some(_) => Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: format!("ChannelFsi2d `:port \"{port}\"` parameter must be constant"),
        }),
        None => Ok(None),
    }
}

fn pick_property_name<'a>(card: &MaterialCard, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|name| !card.claims().claims_for(name).is_empty())
}

fn eval_time_history(history: &TimeHistory, t_s: f64) -> f64 {
    match history {
        TimeHistory::Constant(v) => v.value,
        TimeHistory::Harmonic {
            amplitude,
            frequency,
            phase,
            offset,
        } => offset.value + amplitude.value * (2.0 * PI * frequency.value * t_s + phase.value).sin(),
        TimeHistory::PiecewiseLinear { knots } => {
            if knots.is_empty() {
                return 0.0;
            }
            if t_s <= knots[0].0.value {
                return knots[0].1.value;
            }
            for w in knots.windows(2) {
                let (t0, v0) = (w[0].0.value, w[0].1.value);
                let (t1, v1) = (w[1].0.value, w[1].1.value);
                if t_s <= t1 {
                    let frac = if (t1 - t0).abs() > 0.0 {
                        (t_s - t0) / (t1 - t0)
                    } else {
                        1.0
                    };
                    return v0 + frac * (v1 - v0);
                }
            }
            knots.last().map_or(0.0, |p| p.1.value)
        }
        TimeHistory::Step {
            t_switch,
            before,
            after,
        } => {
            if t_s < t_switch.value {
                before.value
            } else {
                after.value
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn lower_channel_fsi(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let dx_target = match ctx.chosen_rung {
        FidelityRung::LatticeBoltzmann { dx } if dx.value.is_finite() && dx.value > 0.0 => dx.value,
        other => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "ChannelFsi2d requires LatticeBoltzmann fidelity with positive dx, got {other:?}"
                ),
            });
        }
    };

    let (length_m, height_m, span_m) = match &ctx.part.geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            let (l, h, w) = (lx.value, ly.value, lz.value);
            if !(l.is_finite() && l > 0.0 && h.is_finite() && h > 0.0 && w.is_finite() && w > 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: "ChannelFsi2d box dimensions (lx=L, ly=H, lz=W_z) must be positive finite"
                        .to_owned(),
                });
            }
            (l, h, w)
        }
        _ => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "ChannelFsi2d requires Box primitive geometry (lx=L, ly=H, lz=W_z)".to_owned(),
            });
        }
    };

    let ny_fluid = (height_m / dx_target).round().max(1.0) as usize;
    let mut recorder = ProvenanceRecorder::default();
    let mut consumed_sources: Vec<(usize, String, String, f64, Dims)> = Vec::new();
    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "channel_length",
        length_m,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "box.lx",
    );
    recorder.record_geometry_derived(
        "channel_height",
        height_m,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "box.ly",
    );
    recorder.record_geometry_derived(
        "channel_span",
        span_m,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "box.lz",
    );
    recorder.record_declared_field(
        "ny_fluid",
        ny_fluid as f64,
        Dims::NONE,
        &scope,
        "round(height_m / fidelity.dx)",
    );

    if ctx.part.materials.len() != 1 {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "ChannelFsi2d requires exactly one fluid material card".to_owned(),
        });
    }
    let mat_ref = &ctx.part.materials[0];
    let card = ctx
        .cards
        .material(&mat_ref.card)
        .ok_or_else(|| LoweringError::MissingCard {
            item: scope.clone(),
            card_kind: "material",
            card_hash: mat_ref.card,
        })?;

    let rho_prop = pick_property_name(card, &["density", "mass_density"]).ok_or_else(|| {
        LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("fluid card `{}` lacks `density`", card.id()),
        }
    })?;
    let rho_sample = query_porous_property(ctx, &mut recorder, card, rho_prop, "density", &scope)?;
    let rho_fluid = match find_port_constant(ctx, "fluid-density", &scope, &mut consumed_sources)? {
        Some((v, dims)) => {
            recorder.record_declared_field("fluid_density", v, dims, &scope, "source:fluid-density");
            v
        }
        None => rho_sample.value,
    };

    let nu_fluid =
        match find_port_constant(ctx, "fluid-kinematic-viscosity", &scope, &mut consumed_sources)? {
        Some((v, dims)) => {
            recorder.record_declared_field(
                "fluid_kinematic_viscosity",
                v,
                dims,
                &scope,
                "source:fluid-kinematic-viscosity",
            );
            v
        }
        None => {
            if let Some(nu_prop) =
                pick_property_name(card, &["kinematic_viscosity", "kinematic-viscosity"])
            {
                let s = query_porous_property(
                    ctx,
                    &mut recorder,
                    card,
                    nu_prop,
                    "kinematic_viscosity",
                    &scope,
                )?;
                s.value
            } else if let Some(mu_prop) =
                pick_property_name(card, &["dynamic_viscosity", "dynamic-viscosity", "viscosity"])
            {
                let s = query_porous_property(
                    ctx,
                    &mut recorder,
                    card,
                    mu_prop,
                    "dynamic_viscosity",
                    &scope,
                )?;
                s.value / rho_fluid
            } else {
                return Err(LoweringError::Invalid {
                    item: scope,
                    detail: format!(
                        "fluid card `{}` lacks viscosity and no `:port \"fluid-kinematic-viscosity\"` source declared",
                        card.id()
                    ),
                });
            }
        }
    };

    let tau = match find_port_constant(ctx, "tau", &scope, &mut consumed_sources)? {
        Some((v, dims)) => {
            recorder.record_declared_field("lbm_tau", v, dims, &scope, "source:tau");
            v
        }
        None => 0.56,
    };

    let (inlet_idx, inlet_src_name, inlet_history_ref) = find_port_source(ctx, "inlet-velocity")
        .ok_or_else(|| LoweringError::Invalid {
            item: scope.clone(),
            detail: "ChannelFsi2d requires `:port \"inlet-velocity\"` [m/s] source".to_owned(),
        })?;
    let inlet_history = inlet_history_ref.clone();
    let u_peak_check = match &inlet_history {
        TimeHistory::Constant(q) => q.value,
        TimeHistory::Step { before, after, .. } => before.value.max(after.value),
        TimeHistory::PiecewiseLinear { knots } => {
            knots.iter().map(|p| p.1.value).fold(0.0_f64, f64::max)
        }
        TimeHistory::Harmonic {
            offset, amplitude, ..
        } => offset.value + amplitude.value.abs(),
    };
    recorder.record_declared_field(
        "inlet_velocity_peak",
        u_peak_check,
        VELOCITY_DIMS,
        &scope,
        "source:inlet-velocity",
    );
    consumed_sources.push((
        inlet_idx,
        inlet_src_name.to_owned(),
        "inlet-velocity".to_owned(),
        u_peak_check,
        VELOCITY_DIMS,
    ));

    let cylinder = match (
        find_port_constant(ctx, "cylinder-x", &scope, &mut consumed_sources)?,
        find_port_constant(ctx, "cylinder-y", &scope, &mut consumed_sources)?,
        find_port_constant(ctx, "cylinder-radius", &scope, &mut consumed_sources)?,
    ) {
        (Some((cx, _)), Some((cy, _)), Some((r, _))) => {
            recorder.record_declared_field("cylinder_x", cx, LENGTH_DIMS, &scope, "source:cylinder-x");
            recorder.record_declared_field("cylinder_y", cy, LENGTH_DIMS, &scope, "source:cylinder-y");
            recorder.record_declared_field(
                "cylinder_radius",
                r,
                LENGTH_DIMS,
                &scope,
                "source:cylinder-radius",
            );
            Some(CylinderObstacle2d {
                center_x_m: cx,
                center_y_m: cy,
                radius_m: r,
            })
        }
        (None, None, None) => None,
        _ => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "cylinder requires all three ports: `cylinder-x`, `cylinder-y`, `cylinder-radius`"
                    .to_owned(),
            });
        }
    };

    let flag_spec = match (
        find_port_constant(ctx, "flag-root-x", &scope, &mut consumed_sources)?,
        find_port_constant(ctx, "flag-center-y", &scope, &mut consumed_sources)?,
        find_port_constant(ctx, "flag-length", &scope, &mut consumed_sources)?,
        find_port_constant(ctx, "flag-thickness", &scope, &mut consumed_sources)?,
    ) {
        (Some((rx, _)), Some((cy, _)), Some((fl, _)), Some((fh, _))) => {
            recorder.record_declared_field("flag_root_x", rx, LENGTH_DIMS, &scope, "source:flag-root-x");
            recorder.record_declared_field(
                "flag_center_y",
                cy,
                LENGTH_DIMS,
                &scope,
                "source:flag-center-y",
            );
            recorder.record_declared_field(
                "flag_length",
                fl,
                LENGTH_DIMS,
                &scope,
                "source:flag-length",
            );
            recorder.record_declared_field(
                "flag_thickness",
                fh,
                LENGTH_DIMS,
                &scope,
                "source:flag-thickness",
            );
            Some(ElasticFlag2d {
                root_x_m: rx,
                center_y_m: cy,
                length_m: fl,
                thickness_m: fh,
            })
        }
        (None, None, None, None) => None,
        _ => {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "flag requires all four ports: `flag-root-x`, `flag-center-y`, `flag-length`, `flag-thickness`"
                    .to_owned(),
            });
        }
    };

    let fsi = ChannelFsi2d::new(ChannelFsiSpec {
        length_m,
        height_m,
        span_width_m: span_m,
        ny_fluid,
        fluid_density_kg_m3: rho_fluid,
        fluid_kinematic_viscosity_m2_s: nu_fluid,
        tau,
        cylinder,
        flag: flag_spec,
    })
    .map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("ChannelFsi2d admission refused: {err}"),
    })?;

    // Check peak inlet Mach number eagerly at lowering time so supercritical inputs refuse loudly.
    let u_max_lu = 1.5 * u_peak_check * fsi.dt_lbm_s() / fsi.dx_m();
    if !u_max_lu.is_finite() || u_peak_check < 0.0 || u_max_lu >= MAX_LBM_SPEED_LU {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: format!(
                "inlet velocity {u_peak_check} m/s violates D2Q9 low-Mach limit: u_max_lu={u_max_lu:.4} >= {MAX_LBM_SPEED_LU}"
            ),
        });
    }

    let u0 = eval_time_history(&inlet_history, 0.0);
    let fsi_state = if u0 > 0.0 {
        fsi.poiseuille_state(u0).map_err(|err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("initial poiseuille state refused: {err}"),
        })?
    } else {
        fsi.rest_state()
    };

    let fsi_name = format!("{}.fsi", ctx.part.name);
    let fsi_entity = if flag_spec.is_some() {
        None
    } else {
        Some(ctx.part.entity)
    };
    let fsi_node = graph.add_with_tangent(&fsi_name, fsi_entity, fsi, fsi_state)?;
    let p_struct = graph.port(fsi_node, "structure")?;
    let p_pump = graph.port(fsi_node, "channel_pump")?;
    let p_heat = graph.port(fsi_node, "heat")?;

    let t_amb = ctx
        .draft
        .input()
        .environment
        .base
        .ambient_temperature
        .value;
    graph
        .builder_mut()
        .boundary(p_heat, Box::new(move |_, _, out| out[0] = t_amb))?;

    let cross_area = height_m * span_m;
    let hist_arc = Arc::new(inlet_history);
    graph.builder_mut().boundary(
        p_pump,
        Box::new(move |t_s, dt_s, out| {
            let u_mid = eval_time_history(&hist_arc, t_s + 0.5 * dt_s);
            out[0] = u_mid * cross_area;
        }),
    )?;

    let mut created_nodes = vec![fsi_name];

    if let Some(flag) = flag_spec {
        let (rho_s, rho_s_dims) =
            find_port_constant(ctx, "flag-density", &scope, &mut consumed_sources)?.ok_or_else(
                || LoweringError::Invalid {
                    item: scope.clone(),
                    detail: "elastic flag requires `:port \"flag-density\"` [kg/m^3]".to_owned(),
                },
            )?;
        let (e_s, e_s_dims) =
            find_port_constant(ctx, "flag-young-modulus", &scope, &mut consumed_sources)?
                .ok_or_else(|| LoweringError::Invalid {
                    item: scope.clone(),
                    detail: "elastic flag requires `:port \"flag-young-modulus\"` [Pa]".to_owned(),
                })?;
        let zeta = match find_port_constant(ctx, "flag-damping-ratio", &scope, &mut consumed_sources)? {
            Some((z, dims)) => {
                recorder.record_declared_field(
                    "flag_damping_ratio",
                    z,
                    dims,
                    &scope,
                    "source:flag-damping-ratio",
                );
                z
            }
            None => 0.02,
        };
        if !(rho_s.is_finite()
            && rho_s > 0.0
            && e_s.is_finite()
            && e_s > 0.0
            && zeta.is_finite()
            && zeta >= 0.0)
        {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: "flag density, Young's modulus must be positive finite and damping ratio >= 0"
                    .to_owned(),
            });
        }
        recorder.record_declared_field("flag_density", rho_s, rho_s_dims, &scope, "source:flag-density");
        recorder.record_declared_field(
            "flag_young_modulus",
            e_s,
            e_s_dims,
            &scope,
            "source:flag-young-modulus",
        );

        let m_eff = 0.25 * rho_s * span_m * flag.thickness_m * flag.length_m;
        let k_eff = CANTILEVER_LAMBDA1.powi(4) * e_s * span_m * flag.thickness_m.powi(3)
            / (48.0 * flag.length_m.powi(3));
        let c_eff = 2.0 * zeta * (m_eff * k_eff).sqrt();
        recorder.record_geometry_derived(
            "flag_modal_mass",
            m_eff,
            MASS_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            "0.25 * rho_s * W_z * h * L",
        );
        recorder.record_geometry_derived(
            "flag_modal_stiffness",
            k_eff,
            STIFFNESS_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            "(beta_1 L)^4 * E * W_z * h^3 / (48 * L^3)",
        );
        recorder.record_geometry_derived(
            "flag_modal_damping",
            c_eff,
            DAMPING_DIMS,
            ctx.geometry_fingerprint,
            &gen_label,
            "2 * zeta * sqrt(m_eff * k_eff)",
        );

        let mass_name = format!("{}.flag_mass", ctx.part.name);
        let spring_name = format!("{}.flag_spring", ctx.part.name);
        let mass = Mass::new(m_eff).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let spring = Spring::new(k_eff, 0.0).map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
        let mass_node = graph.add_with_tangent_and_residual(
            &mass_name,
            Some(ctx.part.entity),
            mass,
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )?;
        let spring_node = graph.add_with_tangent_and_residual(&spring_name, None, spring, 0.0)?;
        let p_mass = graph.port(mass_node, "p")?;
        let p_spring_a = graph.port(spring_node, "a")?;
        let p_spring_b = graph.port(spring_node, "b")?;
        graph
            .builder_mut()
            .boundary(p_spring_b, Box::new(|_, _, out| out[0] = 0.0))?;

        // Sign convention:
        // - Spring/Damper port "a" at ratio +1.0: v_a = -v_mass, F_mass += +effort_a = -k*q - c*v.
        // - ChannelFsi2d at ratio -1.0: v_tip = +v_mass, F_mass += -effort_fsi = +F_fluid_on_flag.
        graph.attach_common_flow(p_mass, p_spring_a, 1.0);
        graph.attach_common_flow(p_mass, p_struct, -1.0);
        graph.set_initial_guess(p_mass, vec![0.0]);
        graph.set_initial_guess(p_spring_a, vec![0.0]);
        graph.set_initial_guess(p_struct, vec![0.0]);
        created_nodes.push(mass_name);
        created_nodes.push(spring_name);

        if c_eff > 0.0 {
            let damp_name = format!("{}.flag_damper", ctx.part.name);
            let damper = Damper::new(c_eff).map_err(|source| LoweringError::Element {
                item: scope.clone(),
                source,
            })?;
            let damp_node = graph.add_with_tangent_and_residual(&damp_name, None, damper, ())?;
            let p_damp_a = graph.port(damp_node, "a")?;
            let p_damp_b = graph.port(damp_node, "b")?;
            let p_damp_heat = graph.port(damp_node, "heat")?;
            graph
                .builder_mut()
                .boundary(p_damp_b, Box::new(|_, _, out| out[0] = 0.0))?;
            graph.attach_common_flow(p_mass, p_damp_a, 1.0);
            graph.set_initial_guess(p_damp_a, vec![0.0]);
            let sink = heat_sink("ambient", t_amb).map_err(|err| LoweringError::Invalid {
                item: scope.clone(),
                detail: format!("ambient heat sink refused: {err:?}"),
            })?;
            graph.add_heat_route(
                p_damp_heat,
                Vec::new(),
                Some(sink),
                RouteTemperature::Fixed(t_amb),
            );
            created_nodes.push(damp_name);
        }

        graph.expose_port(ctx.part.entity, "mechanics", p_mass);
    } else {
        graph
            .builder_mut()
            .boundary(p_struct, Box::new(|_, _, out| out[0] = 0.0))?;
        graph.expose_port(ctx.part.entity, "mechanics", p_struct);
    }

    graph.expose_port(ctx.part.entity, "fluid", p_pump);

    let fsi_target = created_nodes[0].clone();
    for (idx, src_name, port_name, val, dims) in consumed_sources {
        let mut src_rec = ProvenanceRecorder::default();
        src_rec.record_declared_field(
            &port_name,
            val,
            dims,
            &format!("source:{src_name}"),
            "source.port",
        );
        let (_, parameter_sources) = src_rec.finish();
        graph.consume_source(
            idx,
            SourceLoweringReceipt {
                source_name: src_name,
                target_description: format!("{}.{port_name}", ctx.part.entity.token()),
                created_nodes: vec![fsi_target.clone()],
                parameter_sources,
            },
        );
    }

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes,
        property_receipts,
        parameter_sources,
    })
}
