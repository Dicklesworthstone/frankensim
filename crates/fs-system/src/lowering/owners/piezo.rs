//! Longitudinal electromechanical piezoelectric bar/stack lowering onto
//! `fs_material::piezoelectric::component::PiezoTransducer` coupled to a lumped
//! axial mass (`fs_system::elements::Mass`).
//!
//! Lowers `(Solid, {Mechanics, Electromagnetics}, Lumped)` parts from a uniform
//! `Cylinder { radius, height }` (`L = height`, `A = pi * r^2`) or
//! `Box { lx, ly, lz }` (`L = lx`, `A = ly * lz`) and exactly one material card
//! providing IEEE Std 176 longitudinal axis-3 properties at a single admitted
//! material state point:
//! - `density` `[kg/m^3]` (strictly positive)
//! - `piezoelectric_compliance_33_at_constant_field` (`s33^E`, `[1/Pa]`, strictly positive)
//! - `piezoelectric_strain_charge_33` (`d33`, `[m/V = C/N]`, finite)
//! - `piezoelectric_permittivity_33_at_constant_stress` (`epsilon33^T`, `[F/m]`, strictly positive)
//!
//! Thermodynamic stability (`epsilon_axial = epsilon33^T - d33^2 / s33^E > 0`,
//! equivalently `k_33^2 < 1`) and property admissibility are enforced directly by
//! [`LongitudinalPiezoelectric::resolve`] with card provenance bound onto the
//! constructed [`PiezoTransducer`].
//!
//! Coupling and sign conventions:
//! - Mechanical axis 1 (`x`) of `part.initial` couples to `PiezoTransducer`'s
//!   `"mechanical"` port through `common_flow(mass.p, piezo.mechanical, 1.0)`,
//!   where power-inward `v_mass + v_piezo = 0` gives `x_piezo = -x_mass`.
//!   Nonzero off-axis translational or angular initial state components are
//!   refused rather than silently dropped.
//! - Because `DraftInitialState` declares no electrode charge or voltage, the
//!   bar starts electrically neutral (`Q(0) = q_free(0) + alpha * x_piezo(0) = 0`,
//!   so `q_free(0) = alpha * x_mass(0)`), which reduces to `(0, 0)` at `x0 = 0`
//!   and avoids injecting phantom trapped charge when released from rest at
//!   nonzero `x0`.
//! - Ports exposed on the part entity: `"mechanics"` (`mass.p`, axial
//!   force/velocity), plus `"electrical"` and alias `"current"`
//!   (`piezo.electrical`, terminal voltage/current `FlowIn` accepting scalar
//!   current sources in `[A]`). If nothing connects to `piezo.electrical`,
//!   [`LoweringGraph::bind_zero_boundary_if_unconnected`] holds `I = 0 A`
//!   (true open circuit) so free axial motion oscillates at the stiffened
//!   IEEE Std 176 anti-resonance `omega_p = sqrt(k_D / m)`.

#![deny(unsafe_code)]

use core::f64::consts::PI;

use fs_matdb::SelectionPolicy;
use fs_material::piezoelectric::component::{PiezoState, PiezoTransducer};
use fs_material::piezoelectric::{
    COMPLIANCE_33_E_PROPERTY, LongitudinalPiezoelectric, PERMITTIVITY_33_T_PROPERTY,
    STRAIN_CHARGE_33_PROPERTY,
};
use fs_material::state_point::MaterialPropertySelection;
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartKind, PhysicsDomain, PrimitiveShape,
};

use super::super::control;
use crate::elements::{Mass, Motion};
use crate::lowering::{
    AREA_DIMS, FidelityRungKind, LENGTH_DIMS, LoweredPartOutput, LoweringError, LoweringGraph,
    LoweringRegistry, MASS_DIMS, PartLoweringContext, PartLoweringKey, ProvenanceRecorder,
    VOLUME_DIMS, build_query_point, geometry_generator_label,
};

const PIEZO_COMPONENT: &str = "fs_material::piezoelectric::component::PiezoTransducer";
const MASS_COMPONENT: &str = "fs_system::elements::Mass";
const VELOCITY_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);
const CHARGE_DIMS: Dims = Dims([0, 0, 1, 0, 1, 0]);

/// Register the lumped longitudinal piezoelectric solid part constructor.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    let key = PartLoweringKey::new(
        DraftPartKind::Solid,
        [PhysicsDomain::Mechanics, PhysicsDomain::Electromagnetics],
        FidelityRungKind::Lumped,
    );
    registry.register_part_verified(
        key,
        &[PIEZO_COMPONENT, MASS_COMPONENT],
        lower_lumped_piezo_solid,
    )
}

fn prism_geometry(
    geometry: &DraftGeometrySource,
    scope: &str,
) -> Result<(f64, f64, f64, &'static str, &'static str), LoweringError> {
    match geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
            let (r, l) = (radius.value, height.value);
            if !(r.is_finite() && r > 0.0 && l.is_finite() && l > 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: "piezoelectric cylinder radius and height must be positive finite"
                        .to_owned(),
                });
            }
            let area = PI * r * r;
            let volume = area * l;
            if !(area.is_finite() && area > 0.0 && volume.is_finite() && volume > 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: "piezoelectric cylinder cross-section and volume must be positive finite"
                        .to_owned(),
                });
            }
            Ok((l, area, volume, "pi * radius^2", "pi * radius^2 * height"))
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            let (l, w, h) = (lx.value, ly.value, lz.value);
            if !(l.is_finite() && l > 0.0 && w.is_finite() && w > 0.0 && h.is_finite() && h > 0.0)
            {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: "piezoelectric box dimensions must be positive finite".to_owned(),
                });
            }
            let area = w * h;
            let volume = l * area;
            if !(area.is_finite() && area > 0.0 && volume.is_finite() && volume > 0.0) {
                return Err(LoweringError::Invalid {
                    item: scope.to_owned(),
                    detail: "piezoelectric box cross-section and volume must be positive finite"
                        .to_owned(),
                });
            }
            Ok((l, area, volume, "ly * lz", "lx * ly * lz"))
        }
        _ => Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "lumped piezoelectric solid requires Cylinder or Box primitive geometry"
                .to_owned(),
        }),
    }
}

fn axial_initial_motion(
    ctx: &PartLoweringContext<'_>,
    scope: &str,
) -> Result<(f64, f64), LoweringError> {
    let Some(init) = &ctx.part.initial else {
        return Ok((0.0, 0.0));
    };
    let pos = [
        init.position[0].value,
        init.position[1].value,
        init.position[2].value,
    ];
    let vel = [
        init.linear_velocity[0].value,
        init.linear_velocity[1].value,
        init.linear_velocity[2].value,
    ];
    let omega = [
        init.angular_velocity[0].value,
        init.angular_velocity[1].value,
        init.angular_velocity[2].value,
    ];
    if !pos
        .into_iter()
        .chain(vel)
        .chain(omega)
        .all(f64::is_finite)
    {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "piezoelectric solid initial kinematics must be finite".to_owned(),
        });
    }
    if pos[1] != 0.0 || pos[2] != 0.0 || vel[1] != 0.0 || vel[2] != 0.0 {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "lumped longitudinal piezoelectric solid is 1-D along axis x; off-axis initial position or linear velocity must be zero".to_owned(),
        });
    }
    if omega.into_iter().any(|w| w != 0.0) {
        return Err(LoweringError::Invalid {
            item: scope.to_owned(),
            detail: "lumped longitudinal piezoelectric solid is translational; initial angular velocity must be zero".to_owned(),
        });
    }
    Ok((pos[0], vel[0]))
}

fn lower_lumped_piezo_solid(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let mut recorder = ProvenanceRecorder::default();

    let (length_m, area_m2, vol_m3, area_formula, vol_formula) =
        prism_geometry(&ctx.part.geometry, &scope)?;
    let (x0, v0) = axial_initial_motion(ctx, &scope)?;

    let [mat_ref] = ctx.part.materials.as_slice() else {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "lumped piezoelectric solid requires exactly one material card".to_owned(),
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

    // Record property usage receipts through the standard lowering seam before
    // resolving the coupled IEEE Std 176 state point via the physics owner.
    for prop in [
        "density",
        COMPLIANCE_33_E_PROPERTY,
        STRAIN_CHARGE_33_PROPERTY,
        PERMITTIVITY_33_T_PROPERTY,
    ] {
        ctx.query_material(&mut recorder, 0, prop, prop)?;
    }

    let env = ctx.query_env();
    let query_point = build_query_point(
        &scope,
        &mat_ref.query_point,
        env.ambient_temp_k,
        env.ambient_pressure_pa,
        (card.claims(), COMPLIANCE_33_E_PROPERTY),
    )?;
    let material_selection = match env.policy {
        SelectionPolicy::SingleClaimOnly => MaterialPropertySelection::SingleClaimOnly,
        SelectionPolicy::PreferObservationBacked => {
            MaterialPropertySelection::PreferObservationBacked
        }
    };
    let law = LongitudinalPiezoelectric::resolve(card, &query_point, material_selection).map_err(
        |err| LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("material card refused by LongitudinalPiezoelectric: {err}"),
        },
    )?;
    let piezo = PiezoTransducer::from_material(&law, area_m2, length_m).map_err(|err| {
        LoweringError::Invalid {
            item: scope.clone(),
            detail: format!("PiezoTransducer rejected resolved parameters: {err}"),
        }
    })?;

    let mass_kg = law.density_kg_m3() * vol_m3;
    if !(mass_kg.is_finite() && mass_kg > 0.0) {
        return Err(LoweringError::Invalid {
            item: scope,
            detail: "piezoelectric solid mass must be positive finite".to_owned(),
        });
    }

    let gen_label = geometry_generator_label(&ctx.part.geometry);
    recorder.record_geometry_derived(
        "length",
        length_m,
        LENGTH_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "axial poling length L",
    );
    recorder.record_geometry_derived(
        "cross_section_area",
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
    recorder.record_geometry_derived(
        "mass",
        mass_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "density * volume",
    );
    recorder.record_declared_field(
        "initial.position_x",
        x0,
        LENGTH_DIMS,
        &scope,
        "part.initial.position[0]",
    );
    recorder.record_declared_field(
        "initial.velocity_x",
        v0,
        VELOCITY_DIMS,
        &scope,
        "part.initial.linear_velocity[0]",
    );
    recorder.record_declared_field(
        "initial.electrode_charge",
        0.0,
        CHARGE_DIMS,
        &scope,
        "electrically neutral isolated electrode default Q(0) = q_free(0) + alpha * x_piezo(0) = 0",
    );

    // common_flow(mass.p, piezo.mechanical, 1.0) enforces v_mass + v_piezo = 0,
    // so x_piezo = -x_mass. Choosing q_free = alpha * x_mass keeps Q(0) = 0.
    let x_piezo0 = if x0 == 0.0 { 0.0 } else { -x0 };
    let q_free0 = if x0 == 0.0 {
        0.0
    } else {
        piezo.coupling_alpha_c_per_m() * x0
    };
    let piezo_state = PiezoState::new(x_piezo0, q_free0).map_err(|err| LoweringError::Invalid {
        item: scope.clone(),
        detail: format!("PiezoState refused initial state: {err}"),
    })?;
    let (f_piezo0, _) = piezo.efforts(&piezo_state);

    let mass_name = format!("{}.mass", ctx.part.name);
    let piezo_name = format!("{}.piezo", ctx.part.name);
    let mass = Mass::new(mass_kg).map_err(|source| LoweringError::Element {
        item: scope,
        source,
    })?;
    let mass = control::publish_if_sensed(ctx, mass);

    let mass_node = graph.add_with_tangent_and_residual(
        &mass_name,
        Some(ctx.part.entity),
        mass,
        Motion {
            position_m: x0,
            velocity_m_s: v0,
        },
    )?;
    let piezo_node = graph.add_with_tangent(&piezo_name, None, piezo, piezo_state)?;

    let mass_p = graph.port(mass_node, "p")?;
    let piezo_mech = graph.port(piezo_node, "mechanical")?;
    let piezo_elec = graph.port(piezo_node, "electrical")?;

    graph.attach_common_flow(mass_p, piezo_mech, 1.0);
    graph.set_initial_guess(mass_p, vec![f_piezo0]);
    graph.set_initial_guess(piezo_mech, vec![if v0 == 0.0 { 0.0 } else { -v0 }]);
    graph.bind_zero_boundary_if_unconnected(piezo_elec);

    graph.expose_port(ctx.part.entity, "mechanics", mass_p);
    graph.expose_port(ctx.part.entity, "electrical", piezo_elec);
    graph.expose_port(ctx.part.entity, "current", piezo_elec);
    graph.record_mass(ctx, mass_kg);
    control::expose_signals(graph, ctx.part.entity, mass_node);

    let (property_receipts, parameter_sources) = recorder.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![mass_name, piezo_name],
        property_receipts,
        parameter_sources,
    })
}
