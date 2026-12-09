//! Aerodynamic owner lowering behind `feature = "aero-slices"`
//! (bead `frankensim-rc-1109-root-3gc12.11.20.6`).
//!
//! Provides two verified lowering registrations against the tracked Component
//! oracle table (`data/validation/component_oracles.json`):
//!
//! 1. **Flight bodies (`group:owners.aero.flight-body`)** — selects each free
//!    `rigid_body` (no joint with `child == body`) that owns at least one fixed
//!    `{mechanics, aerodynamics}` `shell` part (`PrimitiveShape::Planform`,
//!    `FidelityRung::BoundaryElement { panels }`), together with any additional
//!    `{mechanics}` `rigid_body` / `solid` ballast parts joined to that same
//!    body via `JointKind::Fixed`. Lowers the composite mass/inertia (exact
//!    full 3×3 parallel-axis theorem + Jacobi principal-frame reduction when
//!    off-diagonal products of inertia are nonzero) to one
//!    [`fs_mbd::component::RigidBody`] (6-DOF) and all attached planforms onto
//!    one shared [`fs_wing::component::LiftingSurfaceComponent`] (preserving
//!    multi-surface Biot–Savart interference across wings, tails, and biplane
//!    stacks). World and body frames follow the repository's Z-up right-handed
//!    convention (`+x` forward, `+y` port/left, `+z` up, matching
//!    `Environment::earth_lab()` gravity `[0, 0, -9.80665] m/s²`).
//! 2. **Axial rotors (`part:(rigid_body, {mechanics, aerodynamics}, one_d_field)`)** —
//!    lowers a `PrimitiveShape::Rotor` part mounted on a single `JointKind::Revolute`
//!    joint to a rotational [`fs_system::elements::Mass`] bonded on a shared
//!    common-flow hub to [`fs_airscrew::component::RotorComponent`] operating in
//!    [`fs_airscrew::component::RotorInflowMode::DynamicInflow`] (explicitly
//!    recorded in the lowering receipt). Mount bonds to a parent axial mechanical
//!    port or to a zero-flow boundary when grounded; wind is prescribed on the
//!    width-1 `wind` port from `environment.wind` projected onto `-joint_axis`
//!    (headwind convention matching `RotorComponent::propose`); aerodynamic heat
//!    routes to `heat_sink("ambient", T_amb)`.
//!
//! Ambient air density `rho` and dynamic viscosity `mu` are derived strictly
//! from `fs_material::gas::GasState::try_new_moist_air(T_amb, p_amb, RH)` —
//! never hard-coded. Section polars are constructed directly from cited
//! `fs-matdb` airfoil cards via [`SectionPolar::from_material_card`] with
//! [`SeparatedModel::CardTable`] (zero silent extrapolation outside card
//! Reynolds-number or angle-of-attack domains).

#![deny(unsafe_code)]

use core::f64::consts::PI;
use std::collections::{BTreeMap, BTreeSet};

use fs_airfoil::polar::{MeanLine, SectionPolar, SeparatedModel};
use fs_airscrew::component::{RotorComponent, RotorInflowMode, RotorInflowState};
use fs_airscrew::{BladeStation, PolarRotorSections, Rotor, RotorInput};
use fs_matdb::MaterialCard;
use fs_material::gas::GasState;
use fs_math::det;
use fs_mbd::component::RigidBody;
use fs_mbd::{Gravity, MassProperties, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3};
use fs_ports::PortKind;
use fs_ports::component::{Carrier, PortRole};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftEnvironment, DraftGeometrySource, DraftPartDecl, DraftPartKind,
    FidelityRung, JointKind, PhysicsDomain, PrimitiveShape,
};
use fs_scenario::entity::EntityId;
use fs_wing::component::{
    LiftingSurfaceComponent, LiftingSurfaceConfig, SectionModel, SectionSample,
};
use fs_wing::nonlinear::StripSpec;
use fs_wing::prepared::{GenericPanel, GenericSurface};

use super::super::control;
use super::mbd::principal_inertia_per_mass;
use super::Scoped;
use crate::elements::{Mass, Motion};
use crate::lowering::{
    AREA_DIMS, CardStore, FidelityRungKind, GroupLoweringContext, GroupSelection, INERTIA_DIMS,
    LENGTH_DIMS, LoweredGroupOutput, LoweredJointOutput, LoweredPartOutput, LoweringError,
    LoweringGraph, LoweringRegistry, MASS_DIMS, Observed, PartLoweringContext, PartLoweringKey,
    ProvenanceRecorder, TEMPERATURE_DIMS, VELOCITY_DIMS, VOLUME_DIMS, geometry_generator_label,
    geometry_volume_m3,
};
use crate::{RouteTemperature, System, heat_sink};

/// Group name of the free-flight aerodynamic body lowering owner.
pub const FLIGHT_BODY_GROUP: &str = "owners.aero.flight-body";

const RIGID_BODY_COMPONENT: &str = "fs_mbd::component::RigidBody";
const LIFTING_SURFACE_COMPONENT: &str = "fs_wing::component::LiftingSurfaceComponent";
const ROTOR_COMPONENT: &str = "fs_airscrew::component::RotorComponent";
const MASS_COMPONENT: &str = "fs_system::elements::Mass";

const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const VISCOSITY_DIMS: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const PRESSURE_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const FREQUENCY_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);

/// Exact analytical cross-sectional area fill factor `A / (t * c)` of the
/// NACA 4-digit symmetric thickness distribution (Abbott & von Doenhoff,
/// NACA Report No. 824, 1945, p. 113):
/// `2 * 5 * int_0^1 (0.2969 sqrt(x) - 0.1260 x - 0.3516 x^2 + 0.2843 x^3 - 0.1015 x^4) dx`.
const NACA4_SECTION_AREA_FACTOR: f64 =
    10.0 * (0.2969 * (2.0 / 3.0) - 0.1260 / 2.0 - 0.3516 / 3.0 + 0.2843 / 4.0 - 0.1015 / 5.0);

const NACA4_AREA_FORMULA: &str =
    "solid airfoil cross-section A(c) = k_naca4 * (t/c) * c^2, k_naca4 = 0.6850833333 (Abbott & von Doenhoff 1945, NACA TR-824 p. 113)";

/// Register the flight-body group owner and axial rotor part slot.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    registry.register_group_verified(
        FLIGHT_BODY_GROUP,
        &[RIGID_BODY_COMPONENT, LIFTING_SURFACE_COMPONENT],
        select_flight_bodies,
        lower_flight_body,
    )?;
    let rotor_key = PartLoweringKey::new(
        DraftPartKind::RigidBody,
        [PhysicsDomain::Mechanics, PhysicsDomain::Aerodynamics],
        FidelityRungKind::OneDField,
    );
    registry.register_part_verified(
        rotor_key,
        &[MASS_COMPONENT, ROTOR_COMPONENT],
        lower_rotor_part,
    )
}

/// Per-strip section-polar multiplexer enabling different cited airfoil cards
/// on the main wing, tailplane, and fin of one [`LiftingSurfaceComponent`].
#[derive(Clone, Debug)]
struct MultiSectionPolar {
    polars: Vec<SectionPolar>,
    strip_polar: Vec<usize>,
}

impl SectionModel for MultiSectionPolar {
    fn re_min(&self, strip: usize) -> Option<f64> {
        self.strip_polar
            .get(strip)
            .and_then(|&idx| self.polars.get(idx))
            .map(|p| p.reynolds_domain().0)
    }

    fn in_domain(&self, strip: usize, alpha_rad: f64, reynolds: f64) -> bool {
        self.strip_polar
            .get(strip)
            .and_then(|&idx| self.polars.get(idx))
            .is_some_and(|p| p.in_domain(alpha_rad, reynolds))
    }

    fn eval(
        &self,
        strip: usize,
        alpha_rad: f64,
        reynolds: f64,
    ) -> Result<SectionSample, fs_wing::Refusal> {
        let idx = *self.strip_polar.get(strip).ok_or_else(|| fs_wing::Refusal {
            code: "section-strip-oob",
            message: format!("strip index {strip} out of bounds"),
            ranked_repairs: vec!["align strip_polar mapping with PreparedLattice strip count".into()],
        })?;
        <SectionPolar as SectionModel>::eval(&self.polars[idx], 0, alpha_rad, reynolds)
    }

    fn append_identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x4D55_4C54_4950_4F4C_u64); // "MULTIPOL"
        words.push(self.polars.len() as u64);
        for p in &self.polars {
            p.append_identity_words(words);
        }
        words.push(self.strip_polar.len() as u64);
        for &idx in &self.strip_polar {
            words.push(idx as u64);
        }
    }
}

/// Owned `'static` wrapper validated once via [`fs_airscrew::PolarRotorSections`]
/// that evaluates [`SectionPolar`] in `O(1)` per station with exact `r_hub / R`.
#[derive(Clone, Debug)]
struct OwnedPolarRotorSections {
    rotor: Rotor,
    hub_radius_ratio: f64,
    polar: SectionPolar,
    dynamic_viscosity_pa_s: f64,
}

impl OwnedPolarRotorSections {
    fn new(
        rotor: Rotor,
        hub_radius_ratio: f64,
        polar: SectionPolar,
        dynamic_viscosity_pa_s: f64,
    ) -> Result<Self, fs_airscrew::Refusal> {
        // Validate geometry and viscosity once via the canonical borrowed owner.
        let _ = PolarRotorSections::new(&rotor, &polar, dynamic_viscosity_pa_s)?;
        if !(hub_radius_ratio.is_finite()
            && hub_radius_ratio >= 0.0
            && hub_radius_ratio < rotor.stations[0].r_over_r)
        {
            return Err(fs_airscrew::Refusal {
                code: "rotor-section-invalid",
                message: "hub_radius_ratio must be finite, nonnegative, and below first station r/R"
                    .to_owned(),
                ranked_repairs: vec!["declare 0 <= hub_radius < radius with at least one station".into()],
            });
        }
        Ok(Self {
            rotor,
            hub_radius_ratio,
            polar,
            dynamic_viscosity_pa_s,
        })
    }
}

impl RotorInput for OwnedPolarRotorSections {
    fn geometry(&self) -> &Rotor {
        &self.rotor
    }

    fn hub_radius_ratio(&self) -> Option<f64> {
        Some(self.hub_radius_ratio)
    }

    fn section_cl_cd(
        &self,
        station_index: usize,
        alpha_rad: f64,
        density_kg_m3: f64,
        relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal> {
        let Some(station) = self.rotor.stations.get(station_index) else {
            return Err(fs_airfoil::Refusal {
                code: "rotor-section-invalid",
                message: "station index is outside the prepared rotor".to_owned(),
                ranked_repairs: vec!["query a valid station index within the rotor geometry".into()],
            });
        };
        if !density_kg_m3.is_finite()
            || density_kg_m3 <= 0.0
            || !relative_speed_mps.is_finite()
            || relative_speed_mps <= 0.0
        {
            return Err(fs_airfoil::Refusal {
                code: "rotor-section-invalid",
                message: "local density and relative speed must be finite and positive".to_owned(),
                ranked_repairs: vec!["supply positive finite density and relative speed".into()],
            });
        }
        let reynolds =
            density_kg_m3 * relative_speed_mps * station.chord_m / self.dynamic_viscosity_pa_s;
        let coeff = self.polar.eval(alpha_rad, reynolds)?;
        if !coeff.cl.is_finite() || !coeff.cd.is_finite() || coeff.cd < 0.0 {
            return Err(fs_airfoil::Refusal {
                code: "rotor-section-invalid",
                message: "section polar returned nonfinite lift or negative/nonfinite profile drag"
                    .to_owned(),
                ranked_repairs: vec!["verify airfoil card lift and drag tables".into()],
            });
        }
        Ok((coeff.cl, coeff.cd))
    }
}

fn is_aero_shell(part: &DraftPartDecl) -> bool {
    part.kind == DraftPartKind::Shell
        && part.physics.len() == 2
        && part.physics.contains(&PhysicsDomain::Mechanics)
        && part.physics.contains(&PhysicsDomain::Aerodynamics)
}

fn is_mech_only_body(part: &DraftPartDecl) -> bool {
    matches!(part.kind, DraftPartKind::RigidBody | DraftPartKind::Solid)
        && part.physics.len() == 1
        && part.physics.contains(&PhysicsDomain::Mechanics)
}

fn mean_line_camber(ml: MeanLine) -> f64 {
    match ml {
        MeanLine::Symmetric => 0.0,
        MeanLine::Parabolic { camber_ratio } => camber_ratio,
        MeanLine::NacaFourDigit { max_camber, .. } => max_camber,
    }
}

fn moist_air_from_env(
    env: &DraftEnvironment,
    scope: &str,
    rec: &mut ProvenanceRecorder,
) -> Result<GasState, LoweringError> {
    let t_k = env.base.ambient_temperature.value;
    let p_pa = env.base.ambient_pressure.value;
    let rh = env.relative_humidity;
    rec.record_declared_field(
        "environment.ambient_temperature",
        t_k,
        TEMPERATURE_DIMS,
        "environment",
        "base.ambient_temperature",
    );
    rec.record_declared_field(
        "environment.ambient_pressure",
        p_pa,
        PRESSURE_DIMS,
        "environment",
        "base.ambient_pressure",
    );
    rec.record_declared_field(
        "environment.relative_humidity",
        rh,
        Dims::NONE,
        "environment",
        "relative_humidity",
    );
    let gas = GasState::try_new_moist_air(t_k, p_pa, rh).map_err(|e| LoweringError::Invalid {
        item: scope.to_owned(),
        detail: format!("moist-air environment state refused: {e}"),
    })?;
    rec.record_declared_field(
        "air.density",
        gas.density,
        DENSITY_DIMS,
        "environment",
        "GasState::try_new_moist_air(T_amb, p_amb, RH).density",
    );
    rec.record_declared_field(
        "air.dynamic_viscosity",
        gas.dynamic_viscosity,
        VISCOSITY_DIMS,
        "environment",
        "GasState::try_new_moist_air(T_amb, p_amb, RH).dynamic_viscosity",
    );
    rec.record_declared_field(
        "air.water_mole_fraction",
        gas.water_mole_fraction,
        Dims::NONE,
        "environment",
        "GasState::try_new_moist_air(T_amb, p_amb, RH).water_mole_fraction",
    );
    Ok(gas)
}

fn load_section_polar<'a>(
    cards: &'a CardStore,
    card_hash: fs_blake3::ContentHash,
    scope: &str,
    part: &DraftPartDecl,
    rec: &mut ProvenanceRecorder,
) -> Result<(&'a MaterialCard, SectionPolar), LoweringError> {
    let card = cards
        .material(&card_hash)
        .ok_or_else(|| LoweringError::MissingCard {
            item: scope.to_owned(),
            card_kind: "section airfoil material",
            card_hash,
        })?;
    let polar =
        SectionPolar::from_material_card(card, SeparatedModel::CardTable).map_err(|e| {
            LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "section card `{}` ({}) refused [{}]: {}",
                    card.id(),
                    card_hash.to_hex(),
                    e.code,
                    e.message
                ),
            }
        })?;
    let (re_min, re_max) = polar.reynolds_domain();
    let fp = crate::lowering::resolve_geometry_fingerprint(&part.geometry);
    let label = geometry_generator_label(&part.geometry);
    let card_tag = format!("section card `{}` ({})", card.id(), card_hash.to_hex());
    rec.record_geometry_derived(
        "section.thickness_ratio",
        polar.thickness_ratio(),
        Dims::NONE,
        fp,
        &label,
        &format!("airfoil_thickness_ratio from {card_tag}"),
    );
    rec.record_geometry_derived(
        "section.max_camber_ratio",
        mean_line_camber(polar.mean_line()),
        Dims::NONE,
        fp,
        &label,
        &format!("airfoil_max_camber_ratio from {card_tag}"),
    );
    rec.record_geometry_derived(
        "section.re_min",
        re_min,
        Dims::NONE,
        fp,
        &label,
        &format!("admitted minimum Reynolds number from {card_tag}"),
    );
    rec.record_geometry_derived(
        "section.re_max",
        re_max,
        Dims::NONE,
        fp,
        &label,
        &format!("admitted maximum Reynolds number from {card_tag}"),
    );
    Ok((card, polar))
}

fn select_flight_bodies(
    draft: &DraftAssembly,
    _cards: &CardStore,
) -> Result<Vec<GroupSelection>, LoweringError> {
    let input = draft.input();
    let mut entity_to_part: BTreeMap<EntityId, usize> = BTreeMap::new();
    for (idx, part) in input.parts.iter().enumerate() {
        entity_to_part.insert(part.entity, idx);
    }

    // Map child part -> list of incoming joints.
    let mut incoming: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (jidx, joint) in input.joints.iter().enumerate() {
        if let Some(&child_idx) = entity_to_part.get(&joint.child) {
            incoming.entry(child_idx).or_default().push(jidx);
        }
    }

    let mut body_wings: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (pidx, part) in input.parts.iter().enumerate() {
        if !is_aero_shell(part) {
            continue;
        }
        let scope = format!("part:{}", part.name);
        let all_incoming = incoming.get(&pidx).map_or(&[][..], Vec::as_slice);
        let fixed_joints: Vec<usize> = all_incoming
            .iter()
            .copied()
            .filter(|&j| input.joints[j].kind == JointKind::Fixed)
            .collect();
        if all_incoming.len() != 1 || fixed_joints.len() != 1 {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "lifting surface `{}` is not fixed exclusively to a rigid body (found {} total, {} fixed)",
                    part.name,
                    all_incoming.len(),
                    fixed_joints.len()
                ),
            });
        }
        let joint = &input.joints[fixed_joints[0]];
        if joint.parent == input.root {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "lifting surface `{}` must be fixed to a free rigid body, not root",
                    part.name
                ),
            });
        }
        let Some(&parent_idx) = entity_to_part.get(&joint.parent) else {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "lifting surface `{}` fixed joint `{}` references unknown parent entity",
                    part.name, joint.name
                ),
            });
        };
        let parent = &input.parts[parent_idx];
        if parent.kind != DraftPartKind::RigidBody || !is_mech_only_body(parent) {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "lifting surface `{}` parent `{}` must be a mechanics rigid-body part",
                    part.name, parent.name
                ),
            });
        }
        if incoming
            .get(&parent_idx)
            .is_some_and(|joints| !joints.is_empty())
        {
            return Err(LoweringError::Invalid {
                item: scope,
                detail: format!(
                    "lifting surface `{}` parent `{}` must be a free rigid body with no joint to root or another body",
                    part.name, parent.name
                ),
            });
        }
        body_wings.entry(parent_idx).or_default().push(pidx);
    }

    let mut selections = Vec::with_capacity(body_wings.len());
    for (body_idx, wings) in body_wings {
        let mut chosen = BTreeSet::new();
        chosen.insert(body_idx);
        for w in wings {
            chosen.insert(w);
        }
        // Pull in any mechanical-only rigid/solid ballast parts fixed directly to this body.
        let body_entity = input.parts[body_idx].entity;
        for (pidx, part) in input.parts.iter().enumerate() {
            if chosen.contains(&pidx) || !is_mech_only_body(part) {
                continue;
            }
            if let Some(js) = incoming.get(&pidx)
                && js.len() == 1
                && input.joints[js[0]].kind == JointKind::Fixed
                && input.joints[js[0]].parent == body_entity
            {
                chosen.insert(pidx);
            }
        }
        selections.push(GroupSelection {
            parts: chosen.into_iter().collect(),
            interfaces: Vec::new(),
            sources: Vec::new(),
        });
    }
    Ok(selections)
}

fn quat_to_mat3(q: UnitQuaternion) -> [[f64; 3]; 3] {
    let ex = q.rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
    let ey = q.rotate_body_to_world(Vec3::new(0.0, 1.0, 0.0));
    let ez = q.rotate_body_to_world(Vec3::new(0.0, 0.0, 1.0));
    [
        [ex.x, ey.x, ez.x],
        [ex.y, ey.y, ez.y],
        [ex.z, ey.z, ez.z],
    ]
}

fn rotate_diag_inertia(r: [[f64; 3]; 3], diag: [f64; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] =
                r[i][0] * diag[0] * r[j][0] + r[i][1] * diag[1] * r[j][1] + r[i][2] * diag[2] * r[j][2];
        }
    }
    out
}

fn add_parallel_axis(acc: &mut [[f64; 3]; 3], local: [[f64; 3]; 3], mass: f64, d: [f64; 3]) {
    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    for i in 0..3 {
        for j in 0..3 {
            let kron = if i == j { d2 } else { 0.0 };
            acc[i][j] += local[i][j] + mass * (kron - d[i] * d[j]);
        }
    }
}

fn mat3_to_unit_quat(m: [[f64; 3]; 3]) -> Option<UnitQuaternion> {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let (w, x, y, z) = if trace > 0.0 {
        let s = det::sqrt(trace + 1.0) * 2.0;
        (
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        )
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = det::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0;
        (
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        )
    } else if m[1][1] > m[2][2] {
        let s = det::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0;
        (
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        )
    } else {
        let s = det::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0;
        (
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
        )
    };
    UnitQuaternion::new(w, x, y, z).ok()
}

/// Exact deterministic 3×3 symmetric cyclic Jacobi eigendecomposition
/// returning `(principal_moments, principal_to_body_quaternion)`.
fn mass_properties_from_sym_tensor(
    total_mass: f64,
    tensor: [[f64; 3]; 3],
    scope: &str,
) -> Result<MassProperties, LoweringError> {
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.to_owned(),
        detail,
    };
    if !tensor.iter().flatten().all(|x| x.is_finite()) {
        return Err(inv("composite inertia tensor contains non-finite entries".to_owned()));
    }
    let trace = tensor[0][0] + tensor[1][1] + tensor[2][2];
    if !(trace.is_finite() && trace > 0.0) {
        return Err(inv(format!(
            "composite inertia tensor trace {trace} must be finite and positive"
        )));
    }
    let off_max = tensor[0][1]
        .abs()
        .max(tensor[0][2].abs())
        .max(tensor[1][2].abs());
    if off_max <= 1.0e-14 * trace {
        return MassProperties::new(
            total_mass,
            Vec3::ZERO,
            Vec3::new(tensor[0][0], tensor[1][1], tensor[2][2]),
        )
        .map_err(|e| inv(format!("composite mass properties refused: {e:?}")));
    }

    let mut a = [
        [tensor[0][0], 0.5 * (tensor[0][1] + tensor[1][0]), 0.5 * (tensor[0][2] + tensor[2][0])],
        [0.5 * (tensor[0][1] + tensor[1][0]), tensor[1][1], 0.5 * (tensor[1][2] + tensor[2][1])],
        [0.5 * (tensor[0][2] + tensor[2][0]), 0.5 * (tensor[1][2] + tensor[2][1]), tensor[2][2]],
    ];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let tol = 1.0e-15 * trace;
    for _ in 0..64 {
        let mut p = 0;
        let mut q = 1;
        let mut best = a[0][1].abs();
        if a[0][2].abs() > best {
            best = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > best {
            best = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if best <= tol {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau.abs() > 1.0e8 {
            0.5 / tau
        } else if tau >= 0.0 {
            1.0 / (tau + det::sqrt(1.0 + tau * tau))
        } else {
            -1.0 / (-tau + det::sqrt(1.0 + tau * tau))
        };
        let c = 1.0 / det::sqrt(1.0 + t * t);
        let s = t * c;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    let det_v = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1])
        - v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0])
        + v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
    if det_v < 0.0 {
        for row in &mut v {
            row[2] = -row[2];
        }
    }
    let q_p2b = mat3_to_unit_quat(v)
        .ok_or_else(|| inv("failed to extract unit principal-axis quaternion".to_owned()))?;
    MassProperties::from_principal_frame(
        total_mass,
        Vec3::ZERO,
        Vec3::new(a[0][0], a[1][1], a[2][2]),
        q_p2b,
    )
    .map_err(|e| inv(format!("composite principal mass properties refused: {e:?}")))
}

fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn vec3_norm(a: [f64; 3]) -> f64 {
    det::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
}

fn relative_pose(
    it: &mut Scoped,
    child: &DraftPartDecl,
    fuse_pos: Vec3,
    fuse_q: UnitQuaternion,
) -> Result<(Vec3, UnitQuaternion), LoweringError> {
    if let Some(init) = &child.initial {
        let child_pose = it.pose(init)?;
        let dp_w = Vec3::new(
            child_pose.position_world().x - fuse_pos.x,
            child_pose.position_world().y - fuse_pos.y,
            child_pose.position_world().z - fuse_pos.z,
        );
        let p_rel = fuse_q.rotate_world_to_body(dp_w);
        let [fw, fx, fy, fz] = fuse_q.components();
        let [cw, cx, cy, cz] = child_pose.orientation().components();
        // q_rel = conj(fuse_q) * child_q
        let rw = fw * cw + fx * cx + fy * cy + fz * cz;
        let rx = fw * cx - fx * cw - fy * cz + fz * cy;
        let ry = fw * cy + fx * cz - fy * cw - fz * cx;
        let rz = fw * cz - fx * cy + fy * cx - fz * cw;
        let q_rel = UnitQuaternion::new(rw, rx, ry, rz)
            .map_err(|e| it.invalid(format!("relative orientation refused: {e:?}")))?;
        Ok((p_rel, q_rel))
    } else {
        it.r.record_declared_field(
            "relative_offset_norm",
            0.0,
            LENGTH_DIMS,
            &it.item,
            "coincident with fuselage origin (no :initial declared)",
        );
        Ok((Vec3::ZERO, UnitQuaternion::IDENTITY))
    }
}

#[allow(clippy::too_many_lines)]
fn lower_flight_body(
    ctx: &GroupLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredGroupOutput, LoweringError> {
    let input = ctx.draft.input();
    let sel_parts = &ctx.selection.parts;
    let mut incoming_fixed: BTreeMap<usize, usize> = BTreeMap::new();
    for (jidx, j) in input.joints.iter().enumerate() {
        if j.kind == JointKind::Fixed
            && let Some(&c_idx) = sel_parts.iter().find(|&&p| input.parts[p].entity == j.child)
        {
            incoming_fixed.insert(c_idx, jidx);
        }
    }

    let fuse_idx = sel_parts
        .iter()
        .copied()
        .find(|idx| !incoming_fixed.contains_key(idx))
        .ok_or_else(|| {
            Scoped::new("group", FLIGHT_BODY_GROUP)
                .invalid("flight body selection missing free root rigid body")
        })?;
    let fuse = &input.parts[fuse_idx];
    let fuse_scope = format!("part:{}", fuse.name);
    let aero_node_name = format!("aero.{}", fuse.name);

    let mut fuse_it = Scoped::new("part", &fuse.name);
    for (axis, g) in input.environment.base.gravity.iter().enumerate() {
        fuse_it.declare_on("environment", &format!("base.gravity[{axis}]"), *g);
    }
    let gravity_vec = Vec3::new(
        input.environment.base.gravity[0].value,
        input.environment.base.gravity[1].value,
        input.environment.base.gravity[2].value,
    );
    let gravity = Gravity::new(gravity_vec)
        .map_err(|e| fuse_it.invalid(format!("environment gravity refused: {e:?}")))?;

    let air = moist_air_from_env(&input.environment, &fuse_scope, &mut fuse_it.r)?;
    let wind_w = match input.environment.wind {
        Some(w) => {
            for (axis, q) in w.iter().enumerate() {
                fuse_it.declare_on("environment", &format!("wind[{axis}]"), *q);
            }
            [w[0].value, w[1].value, w[2].value]
        }
        None => {
            for axis in 0..3 {
                fuse_it.r.record_declared_field(
                    &format!("wind[{axis}]"),
                    0.0,
                    VELOCITY_DIMS,
                    "environment",
                    "still air (no :wind declared)",
                );
            }
            [0.0; 3]
        }
    };

    let fuse_init = fuse
        .initial
        .as_ref()
        .ok_or_else(|| fuse_it.invalid("a free flight body must declare :initial state"))?;
    let fuse_pose = fuse_it.pose(fuse_init)?;
    let fuse_pos = fuse_pose.position_world();
    let fuse_q = fuse_pose.orientation();
    for (axis, q) in fuse_init.linear_velocity.iter().enumerate() {
        fuse_it.declare(&format!("initial.linear_velocity[{axis}]"), *q);
    }
    for (axis, q) in fuse_init.angular_velocity.iter().enumerate() {
        fuse_it.declare(&format!("initial.angular_velocity[{axis}]"), *q);
    }
    let v_fuse_w = Vec3::new(
        fuse_init.linear_velocity[0].value,
        fuse_init.linear_velocity[1].value,
        fuse_init.linear_velocity[2].value,
    );
    let omega_w = Vec3::new(
        fuse_init.angular_velocity[0].value,
        fuse_init.angular_velocity[1].value,
        fuse_init.angular_velocity[2].value,
    );

    // Collect mass contributions `(mass_kg, com_in_fuse_frame, inertia_in_fuse_frame)` across
    // the fuselage, any fixed ballast parts, and any fixed wing/tail shells declaring `:material`.
    let mut mass_items: Vec<(f64, [f64; 3], [[f64; 3]; 3])> = Vec::with_capacity(sel_parts.len());

    // Fuselage mass/inertia.
    let Some(((f_vol, f_vol_formula), (f_per_mass, f_i_formula))) =
        geometry_volume_m3(&fuse.geometry).zip(principal_inertia_per_mass(&fuse.geometry))
    else {
        return Err(fuse_it.invalid("flight body root must be a box, cylinder, sphere, or tube"));
    };
    let f_mat = fuse
        .materials
        .first()
        .ok_or_else(|| fuse_it.invalid("flight body root requires a structural :material card"))?;
    let f_rho = fuse_it.material(ctx, f_mat, "density", DENSITY_DIMS)?;
    let f_mass = f_rho * f_vol;
    fuse_it.derive(fuse, "volume", f_vol, VOLUME_DIMS, f_vol_formula);
    fuse_it.derive(fuse, "mass", f_mass, MASS_DIMS, "mass = density * volume");
    let f_idiag = f_per_mass.map(|v| f_mass * v);
    for (name, value) in ["inertia_x", "inertia_y", "inertia_z"].into_iter().zip(f_idiag) {
        fuse_it.derive(fuse, name, value, INERTIA_DIMS, f_i_formula);
    }
    mass_items.push((
        f_mass,
        [0.0, 0.0, 0.0],
        [
            [f_idiag[0], 0.0, 0.0],
            [0.0, f_idiag[1], 0.0],
            [0.0, 0.0, f_idiag[2]],
        ],
    ));

    let mut surfaces: Vec<GenericSurface> = Vec::new();
    let mut panels: Vec<GenericPanel> = Vec::new();
    let mut strips: Vec<StripSpec> = Vec::new();
    let mut polars: Vec<SectionPolar> = Vec::new();
    let mut polar_index_by_hash: BTreeMap<fs_blake3::ContentHash, usize> = BTreeMap::new();
    let mut strip_polar: Vec<usize> = Vec::new();
    let mut per_part_outputs: BTreeMap<usize, LoweredPartOutput> = BTreeMap::new();
    let mut wing_entities: Vec<EntityId> = Vec::new();

    for &pidx in sel_parts {
        if pidx == fuse_idx {
            continue;
        }
        let part = &input.parts[pidx];
        let p_scope = format!("part:{}", part.name);
        let mut it = Scoped::new("part", &part.name);
        let (p_rel, q_rel) = relative_pose(&mut it, part, fuse_pos, fuse_q)?;
        let r_rel = quat_to_mat3(q_rel);

        if is_aero_shell(part) {
            let n_span = part
                .fidelity
                .rungs
                .iter()
                .find_map(|r| match *r {
                    FidelityRung::BoundaryElement { panels } => Some(panels as usize),
                    _ => None,
                })
                .ok_or_else(|| {
                    it.invalid(format!(
                        "lifting surface `{}` requires a (boundary-element <panels>) fidelity rung",
                        part.name
                    ))
                })?;
            let DraftGeometrySource::Primitive(ref shape @ PrimitiveShape::Planform {
                span,
                root_chord,
                tip_chord,
                sweep,
                dihedral,
                twist,
                camber,
                ref section,
            }) = part.geometry
            else {
                return Err(it.invalid(format!(
                    "lifting surface `{}` requires (planform ...) geometry",
                    part.name
                )));
            };
            if (sweep.value != 0.0 || dihedral.value != 0.0) && !n_span.is_multiple_of(2) {
                return Err(it.invalid(format!(
                    "swept or dihedral planform `{}` requires an even spanwise panel count in (boundary-element <panels>), got {n_span}",
                    part.name
                )));
            }

            let (_card, polar) =
                load_section_polar(ctx.cards, section.card, &p_scope, part, &mut it.r)?;
            let card_camber = mean_line_camber(polar.mean_line());
            if (camber.value - card_camber).abs() > 1.0e-4 {
                return Err(it.invalid(format!(
                    "planform `{}` declared :camber {} disagrees with section card `{}` camber {} (max tolerance 1e-4)",
                    part.name,
                    camber.value,
                    polar.pack_id(),
                    card_camber
                )));
            }
            let p_idx = if let Some(&existing) = polar_index_by_hash.get(&section.card) {
                existing
            } else {
                let next = polars.len();
                polars.push(polar.clone());
                polar_index_by_hash.insert(section.card, next);
                next
            };

            let area = shape
                .planform_area_m2()
                .ok_or_else(|| it.invalid("degenerate planform area"))?;
            let ar = shape
                .planform_aspect_ratio()
                .ok_or_else(|| it.invalid("degenerate planform aspect ratio"))?;
            let mac = shape
                .planform_mean_aerodynamic_chord_m()
                .ok_or_else(|| it.invalid("degenerate planform mean aerodynamic chord"))?;
            it.derive(part, "planform_area", area, AREA_DIMS, "S = 0.5 * span * (c_r + c_t)");
            it.derive(part, "aspect_ratio", ar, Dims::NONE, "AR = span^2 / S");
            it.derive(
                part,
                "mean_aerodynamic_chord",
                mac,
                LENGTH_DIMS,
                "MAC = (2/3) * (c_r^2 + c_r*c_t + c_t^2) / (c_r + c_t)",
            );

            if let Some(mat_ref) = part.materials.first() {
                let rho = it.material(ctx, mat_ref, "density", DENSITY_DIMS)?;
                let (m_w, com_loc, i_loc) = shape
                    .planform_mass_and_inertia_kg(rho, polar.thickness_ratio(), NACA4_SECTION_AREA_FACTOR)
                    .ok_or_else(|| it.invalid("failed to derive solid planform mass and inertia"))?;
                it.derive(part, "mass", m_w, MASS_DIMS, NACA4_AREA_FORMULA);
                for (name, val) in ["inertia_x", "inertia_y", "inertia_z"].into_iter().zip(i_loc) {
                    it.derive(
                        part,
                        name,
                        val,
                        INERTIA_DIMS,
                        "3-pt Gauss-Legendre exact trapezoidal planform inertia about section COM",
                    );
                }
                let com_rot = q_rel.rotate_body_to_world(Vec3::new(com_loc[0], com_loc[1], com_loc[2]));
                let com_fuse = [p_rel.x + com_rot.x, p_rel.y + com_rot.y, p_rel.z + com_rot.z];
                mass_items.push((m_w, com_fuse, rotate_diag_inertia(r_rel, i_loc)));
            } else {
                it.derive(
                    part,
                    "mass",
                    0.0,
                    MASS_DIMS,
                    "no structural :material card declared on shell; zero added structural mass",
                );
            }

            // Cosine-clustered spanwise horseshoe panels in Z-up body convention
            // (`+x` forward, `+y` port/left, `+z` up; bound segments run port -> starboard
            // so `span_dir ~ [0, -1, 0]` and `normal ~ [0, 0, +1]`, giving `chord_dir = [+1, 0, 0]`).
            let surf_idx = surfaces.len();
            surfaces.push(GenericSurface::new(surf_idx, part.name.clone()));
            let half_b = 0.5 * span.value;
            let cr = root_chord.value;
            let ct = tip_chord.value;
            let tan_sw = det::tan(sweep.value);
            let tan_di = det::tan(dihedral.value);
            let xform_pt = |pt: [f64; 3]| -> [f64; 3] {
                let v = q_rel.rotate_body_to_world(Vec3::new(pt[0], pt[1], pt[2]));
                [p_rel.x + v.x, p_rel.y + v.y, p_rel.z + v.z]
            };
            let xform_dir = |dir: [f64; 3]| -> [f64; 3] {
                let v = q_rel.rotate_body_to_world(Vec3::new(dir[0], dir[1], dir[2]));
                [v.x, v.y, v.z]
            };

            for k in 0..n_span {
                let th0 = PI * (k as f64) / (n_span as f64);
                let th1 = PI * ((k + 1) as f64) / (n_span as f64);
                let y0 = half_b * det::cos(th0);
                let y1 = half_b * det::cos(th1);
                let ay0 = y0.abs();
                let ay1 = y1.abs();
                let eta0 = ay0 / half_b;
                let eta1 = ay1 / half_b;
                let etam = if y0 > 0.0 && y1 < 0.0 {
                    // Exact piecewise-linear mean of `|y| / half_b` across an odd-`n_span`
                    // center panel straddling the `y = 0` root kink (preserves exact planform
                    // area `0.5 * span * (c_r + c_t)` and mean twist for all `n_span >= 1`).
                    0.5 * (eta0 * eta0 + eta1 * eta1) / (eta0 + eta1)
                } else {
                    0.5 * (eta0 + eta1)
                };
                let cm = cr + (ct - cr) * etam;
                let a_loc = [-ay0 * tan_sw, y0, ay0 * tan_di];
                let b_loc = [-ay1 * tan_sw, y1, ay1 * tan_di];
                let xm_qc = 0.5 * (a_loc[0] + b_loc[0]);
                let ym = 0.5 * (y0 + y1);
                let zm = 0.5 * (a_loc[2] + b_loc[2]);
                let ctrl_loc = [xm_qc - 0.5 * cm, ym, zm];
                let seg_yz = [0.0, b_loc[1] - a_loc[1], b_loc[2] - a_loc[2]];
                let n_raw = vec3_cross(seg_yz, [1.0, 0.0, 0.0]);
                let n_mag = vec3_norm(n_raw);
                if !(n_mag > 0.0 && n_mag.is_finite()) {
                    return Err(it.invalid("degenerate planform panel normal"));
                }
                let normal_loc = [n_raw[0] / n_mag, n_raw[1] / n_mag, n_raw[2] / n_mag];
                let seg_full = [b_loc[0] - a_loc[0], b_loc[1] - a_loc[1], b_loc[2] - a_loc[2]];
                let width_m = vec3_norm(seg_full);
                // `LiftingSurfaceComponent` uses `span_m = |b - a|` and `chord_dir` normal to
                // the swept quarter-chord line, so scale chord by `|seg_yz| / |seg_full|` on
                // swept wings to preserve exact panel area `cm * |seg_yz|` (0-ULP no-op when unswept).
                let chord_strip = if sweep.value == 0.0 {
                    cm
                } else {
                    cm * (n_mag / width_m)
                };
                let panel_idx = panels.len();
                panels.push(GenericPanel {
                    surface_index: surf_idx,
                    a: xform_pt(a_loc),
                    b: xform_pt(b_loc),
                    ctrl: xform_pt(ctrl_loc),
                    normal: xform_dir(normal_loc),
                    width_m,
                });
                strips.push(StripSpec {
                    panel_indices: vec![panel_idx],
                    chord_m: chord_strip,
                    twist_rad: etam * twist.value,
                });
                strip_polar.push(p_idx);
            }

            wing_entities.push(part.entity);
            per_part_outputs.insert(pidx, it.part(&aero_node_name));
        } else {
            // Fixed mechanical ballast/payload part summed into composite rigid body.
            let Some(((vol, vol_formula), (per_mass, i_formula))) =
                geometry_volume_m3(&part.geometry).zip(principal_inertia_per_mass(&part.geometry))
            else {
                return Err(it.invalid(format!(
                    "fixed ballast part `{}` must be a box, cylinder, sphere, or tube",
                    part.name
                )));
            };
            let mat = part.materials.first().ok_or_else(|| {
                it.invalid(format!(
                    "fixed ballast part `{}` requires a :material card",
                    part.name
                ))
            })?;
            let rho = it.material(ctx, mat, "density", DENSITY_DIMS)?;
            let m = rho * vol;
            it.derive(part, "volume", vol, VOLUME_DIMS, vol_formula);
            it.derive(part, "mass", m, MASS_DIMS, "mass = density * volume");
            let idiag = per_mass.map(|v| m * v);
            for (name, val) in ["inertia_x", "inertia_y", "inertia_z"].into_iter().zip(idiag) {
                it.derive(part, name, val, INERTIA_DIMS, i_formula);
            }
            mass_items.push((m, [p_rel.x, p_rel.y, p_rel.z], rotate_diag_inertia(r_rel, idiag)));
            per_part_outputs.insert(pidx, it.part(&fuse.name));
        }

        if let Some(&jidx) = incoming_fixed.get(&pidx) {
            let joint = &input.joints[jidx];
            if joint.stiffness.is_some()
                || joint.damping.is_some()
                || joint.limits.is_some()
                || joint.spring.is_some()
                || joint.rest.is_some()
                || joint.pitch.is_some()
            {
                return Err(LoweringError::Invalid {
                    item: format!("joint:{}", joint.name),
                    detail: format!(
                        "fixed joint `{}` into `{FLIGHT_BODY_GROUP}` is rigidly welded and \
                         refuses declared stiffness, damping, limits, spring, rest, or pitch",
                        joint.name
                    ),
                });
            }
            let j_scope = format!("joint:{}", joint.name);
            let mut j_rec = ProvenanceRecorder::default();
            for (axis_i, comp) in joint.axis.iter().enumerate() {
                j_rec.record_declared_field(
                    &format!("axis[{axis_i}]"),
                    *comp,
                    Dims::NONE,
                    &j_scope,
                    &format!("axis[{axis_i}] (rigidly welded into {FLIGHT_BODY_GROUP})"),
                );
            }
            let (_, parameter_sources) = j_rec.finish();
            graph.consume_joint(
                jidx,
                &joint.name,
                FLIGHT_BODY_GROUP,
                LoweredJointOutput {
                    created_nodes: vec![fuse.name.clone(), aero_node_name.clone()],
                    parameter_sources,
                },
            )?;
        }
    }

    // Exact composite mass, center of mass in fuselage frame, and parallel-axis inertia tensor.
    let total_mass: f64 = mass_items.iter().map(|(m, _, _)| *m).sum();
    if !(total_mass.is_finite() && total_mass > 0.0) {
        return Err(fuse_it.invalid("composite flight-body mass must be positive and finite"));
    }
    let mut cg_fuse = [0.0_f64; 3];
    for &(m, r, _) in &mass_items {
        cg_fuse[0] += m * r[0];
        cg_fuse[1] += m * r[1];
        cg_fuse[2] += m * r[2];
    }
    cg_fuse[0] /= total_mass;
    cg_fuse[1] /= total_mass;
    cg_fuse[2] /= total_mass;

    let mut inertia_tot = [[0.0_f64; 3]; 3];
    for &(m, r, local_i) in &mass_items {
        let d = [r[0] - cg_fuse[0], r[1] - cg_fuse[1], r[2] - cg_fuse[2]];
        add_parallel_axis(&mut inertia_tot, local_i, m, d);
    }
    fuse_it.derive(
        fuse,
        "composite_mass",
        total_mass,
        MASS_DIMS,
        "sum of fuselage, fixed ballast, and material-bearing lifting-surface masses",
    );
    for (axis, label) in ["composite_cg_x", "composite_cg_y", "composite_cg_z"]
        .into_iter()
        .enumerate()
    {
        fuse_it.derive(
            fuse,
            label,
            cg_fuse[axis],
            LENGTH_DIMS,
            "cg = (sum m_i * r_i) / (sum m_i) in fuselage frame",
        );
    }
    for (label, val) in [
        ("composite_ixx", inertia_tot[0][0]),
        ("composite_iyy", inertia_tot[1][1]),
        ("composite_izz", inertia_tot[2][2]),
    ] {
        fuse_it.derive(
            fuse,
            label,
            val,
            INERTIA_DIMS,
            "parallel-axis composite inertia tensor about composite COM",
        );
    }

    let mass_props = mass_properties_from_sym_tensor(total_mass, inertia_tot, &fuse_scope)?;
    let cg_offset_w = fuse_q.rotate_body_to_world(Vec3::new(cg_fuse[0], cg_fuse[1], cg_fuse[2]));
    let p_cg_w = Vec3::new(
        fuse_pos.x + cg_offset_w.x,
        fuse_pos.y + cg_offset_w.y,
        fuse_pos.z + cg_offset_w.z,
    );
    let oxr = vec3_cross(
        [omega_w.x, omega_w.y, omega_w.z],
        [cg_offset_w.x, cg_offset_w.y, cg_offset_w.z],
    );
    let v_cg_w = Vec3::new(v_fuse_w.x + oxr[0], v_fuse_w.y + oxr[1], v_fuse_w.z + oxr[2]);
    let omega_b = fuse_q.rotate_world_to_body(omega_w);
    let cg_pose = fs_mbd::Pose::new(p_cg_w, fuse_q)
        .map_err(|e| fuse_it.invalid(format!("composite pose refused: {e:?}")))?;
    let ang_mom = mass_props
        .angular_momentum_body_checked(omega_b)
        .map_err(|e| fuse_it.invalid(format!("angular momentum refused: {e:?}")))?;
    let rb_state = RigidBodyState::new(cg_pose, v_cg_w.scale(total_mass), ang_mom)
        .map_err(|e| fuse_it.invalid(format!("rigid body state refused: {e:?}")))?;
    let rb_comp = RigidBody::new(RigidBodyIntegrator::new(gravity), mass_props)
        .map_err(|e| fuse_it.invalid(format!("rigid body component refused: {e}")))?;

    let mut aero_cfg = LiftingSurfaceConfig::new(air.density, air.dynamic_viscosity);
    aero_cfg.cg_m = cg_fuse;
    aero_cfg.wake_dir_body = [1.0, 0.0, 0.0];
    // Drive the inner strip-circulation fixed point two orders tighter than the
    // kernel's default 1e-12 outer tolerance so `carried_beyond` never stalls on
    // inner Newton termination jitter near zero-torque crossings.
    aero_cfg.newton_tol = 1.0e-14;
    let section_model = MultiSectionPolar {
        polars,
        strip_polar,
    };
    let aero_comp =
        LiftingSurfaceComponent::new(surfaces, panels, &strips, section_model, aero_cfg).map_err(
            |e| fuse_it.invalid(format!("lifting-surface component build refused: {e}")),
        )?;
    let q_arr = fuse_q.components();
    let aero_state = aero_comp
        .initial_state([p_cg_w.x, p_cg_w.y, p_cg_w.z], q_arr, None)
        .map_err(|e| fuse_it.invalid(format!("lifting-surface initial state refused: {e}")))?;

    let rb_node = graph.add_with_tangent(&fuse.name, Some(fuse.entity), rb_comp, rb_state)?;
    let aero_node = graph.add_with_tangent(&aero_node_name, None, aero_comp, aero_state)?;
    // Expose composite-body linear and angular velocity in world frame for CLI probes
    // (`velocity-x|y|z`, `angular-velocity-x|y|z`), matching `owners::mbd::observe_bodies`.
    let read_fuse = move |system: &System| {
        let state = *system.state::<RigidBodyState>(rb_node)?;
        let velocity = state.center_of_mass_velocity_world(mass_props).ok()?;
        let omega_b = mass_props
            .angular_velocity_body_checked(state.angular_momentum_body())
            .ok()?;
        let omega_w = state.pose().orientation().rotate_body_to_world(omega_b);
        Some(Observed::Body {
            velocity_m_s: [velocity.x, velocity.y, velocity.z],
            angular_velocity_rad_s: [omega_w.x, omega_w.y, omega_w.z],
        })
    };
    graph.observers.insert(fuse.entity, Box::new(read_fuse));

    let rb_force = graph.port(rb_node, "force")?;
    let rb_torque = graph.port(rb_node, "torque")?;
    let aero_force = graph.port(aero_node, "body_force")?;
    let aero_torque = graph.port(aero_node, "body_torque")?;
    let aero_wind = graph.port(aero_node, "wind")?;
    let aero_heat = graph.port(aero_node, "heat")?;
    let aero_loads = graph.port(aero_node, "loads")?;

    // Energy-conserving common-flow junctions (force-to-force, torque-to-torque).
    graph.attach_common_flow(rb_force, aero_force, 1.0);
    graph.attach_common_flow(rb_torque, aero_torque, 1.0);

    // Seed initial velocity/spin guesses so Newton starts inside the valid Re/u_c domain.
    graph.set_initial_guess(aero_force, vec![-v_cg_w.x, -v_cg_w.y, -v_cg_w.z]);
    graph.set_initial_guess(aero_torque, vec![-omega_b.x, -omega_b.y, -omega_b.z]);

    // Width-3 ambient wind prescribed directly via SystemBuilder::boundary.
    graph.builder_mut().boundary(
        aero_wind,
        Box::new(move |_t_s: f64, _dt_s: f64, out: &mut [f64]| {
            out[0] = wind_w[0];
            out[1] = wind_w[1];
            out[2] = wind_w[2];
        }),
    )?;

    // Aerodynamic dissipation routed to the ambient heat sink at T_amb.
    let t_amb = air.temperature;
    let sink = heat_sink("ambient", t_amb)
        .map_err(|e| fuse_it.invalid(format!("ambient heat sink refused: {e:?}")))?;
    graph.add_heat_route(aero_heat, Vec::new(), Some(sink), RouteTemperature::Fixed(t_amb));

    graph.expose_port(fuse.entity, "force", rb_force);
    graph.expose_port(fuse.entity, "torque", rb_torque);
    graph.expose_port(fuse.entity, "loads", aero_loads);
    for w_entity in wing_entities {
        graph.expose_port(w_entity, "loads", aero_loads);
    }

    let (fuse_receipts, fuse_sources) = fuse_it.r.finish();
    per_part_outputs.insert(
        fuse_idx,
        LoweredPartOutput {
            created_nodes: vec![fuse.name.clone(), aero_node_name],
            property_receipts: fuse_receipts,
            parameter_sources: fuse_sources,
        },
    );

    let mut out = LoweredGroupOutput::default();
    for &pidx in sel_parts {
        out.parts.push(
            per_part_outputs
                .remove(&pidx)
                .expect("every selected part received a receipt"),
        );
    }
    Ok(out)
}

fn interp_clamped(table: &[(QtyAny, QtyAny)], r: f64) -> f64 {
    if r <= table[0].0.value {
        return table[0].1.value;
    }
    let last = table.len() - 1;
    if r >= table[last].0.value {
        return table[last].1.value;
    }
    for w in table.windows(2) {
        let (ra, va) = (w[0].0.value, w[0].1.value);
        let (rb, vb) = (w[1].0.value, w[1].1.value);
        if r >= ra && r <= rb {
            let t = (r - ra) / (rb - ra);
            return va + (vb - va) * t;
        }
    }
    table[last].1.value
}

#[allow(clippy::too_many_lines)]
fn lower_rotor_part(
    ctx: &PartLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredPartOutput, LoweringError> {
    let part = ctx.part;
    let input = ctx.draft.input();
    let scope = format!("part:{}", part.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };

    let FidelityRung::OneDField { cells } = *ctx.chosen_rung else {
        return Err(inv(format!(
            "rotor `{}` requires (one-d-field <stations>) fidelity, got {:?}",
            part.name, ctx.chosen_rung
        )));
    };
    let n_stations = cells as usize;
    let DraftGeometrySource::Primitive(ref shape @ PrimitiveShape::Rotor {
        radius,
        hub_radius,
        blades,
        ref chord,
        ref twist,
        ref section,
    }) = part.geometry
    else {
        return Err(inv(format!(
            "rotor `{}` requires (rotor ...) geometry, got `{}`",
            part.name,
            geometry_generator_label(&part.geometry)
        )));
    };

    // Locate the single revolute joint mounting this rotor (reject extra incoming joints).
    let all_joints: Vec<_> = input
        .joints
        .iter()
        .filter(|j| j.child == part.entity)
        .collect();
    let rev_joints: Vec<_> = all_joints
        .iter()
        .copied()
        .filter(|j| j.kind == JointKind::Revolute)
        .collect();
    if all_joints.len() != 1 || rev_joints.len() != 1 {
        return Err(inv(format!(
            "rotor `{}` requires exactly one revolute joint (found {} total, {} revolute)",
            part.name,
            all_joints.len(),
            rev_joints.len()
        )));
    }
    let joint = rev_joints[0];
    let ax_mag = vec3_norm(joint.axis);
    if !(ax_mag > 0.0 && ax_mag.is_finite()) {
        return Err(inv(format!(
            "rotor `{}` revolute joint `{}` has zero axis",
            part.name, joint.name
        )));
    }
    let axis = [
        joint.axis[0] / ax_mag,
        joint.axis[1] / ax_mag,
        joint.axis[2] / ax_mag,
    ];

    let mut rec = ProvenanceRecorder::default();
    let air = moist_air_from_env(&input.environment, &scope, &mut rec)?;
    let (_sec_card, polar) = load_section_polar(ctx.cards, section.card, &scope, part, &mut rec)?;

    // Structural density for rotor blade mass & spin-axis inertia.
    let (rho_blade, _) = ctx.query_material(&mut rec, 0, "density", "density")?;
    if rho_blade.dims != DENSITY_DIMS {
        return Err(inv(format!(
            "rotor `{}` density has dimensions {:?}, expected kg/m^3",
            part.name, rho_blade.dims.0
        )));
    }
    let disk_area = shape
        .rotor_disk_area_m2()
        .ok_or_else(|| inv("degenerate rotor disk area".to_owned()))?;
    let blade_area = shape
        .rotor_blade_area_m2()
        .ok_or_else(|| inv("degenerate rotor blade area".to_owned()))?;
    let (mass_kg, inertia_diag) = shape
        .rotor_mass_and_inertia_kg(
            rho_blade.value,
            polar.thickness_ratio(),
            NACA4_SECTION_AREA_FACTOR,
        )
        .ok_or_else(|| inv("failed to derive rotor blade mass and spin inertia".to_owned()))?;
    let j_spin = inertia_diag[2];
    let gen_label = geometry_generator_label(&part.geometry);
    rec.record_geometry_derived(
        "rotor_disk_area",
        disk_area,
        AREA_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "A_disk = pi * R^2",
    );
    rec.record_geometry_derived(
        "rotor_blade_area",
        blade_area,
        AREA_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "A_blades = B * R * int_{r_hub/R}^{1} c(r) dr",
    );
    rec.record_geometry_derived(
        "mass",
        mass_kg,
        MASS_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        NACA4_AREA_FORMULA,
    );
    rec.record_geometry_derived(
        "inertia_z",
        j_spin,
        INERTIA_DIMS,
        ctx.geometry_fingerprint,
        &gen_label,
        "J_spin = B * int_{r_hub}^{R} (r^2 + c(r)^2 / 12) dm (exact 3-pt Gauss-Legendre per chord segment)",
    );

    // Explicit inflow mode recorded in provenance receipt.
    let mode = RotorInflowMode::DynamicInflow;
    rec.record_declared_field(
        "rotor.inflow_mode",
        1.0,
        Dims::NONE,
        &scope,
        "RotorInflowMode::DynamicInflow (Carpenter-Fridovich uniform axial dynamic inflow, order-2 implicit midpoint)",
    );

    // Sample `n_stations` midpoint blade-element stations over `(r_hub / R, 1.0)`.
    let r_hub_frac = hub_radius.value / radius.value;
    let dr = (1.0 - r_hub_frac) / (n_stations as f64);
    let mut stations = Vec::with_capacity(n_stations);
    for i in 0..n_stations {
        let r_over_r = r_hub_frac + (i as f64 + 0.5) * dr;
        stations.push(BladeStation {
            r_over_r,
            chord_m: interp_clamped(chord, r_over_r),
            beta_rad: interp_clamped(twist, r_over_r),
        });
    }
    let rotor_geom = Rotor {
        radius_m: radius.value,
        n_blades: blades,
        camber_ratio: mean_line_camber(polar.mean_line()),
        stations,
    };
    let rotor_input =
        OwnedPolarRotorSections::new(rotor_geom, r_hub_frac, polar, air.dynamic_viscosity)
            .map_err(|e| inv(format!("rotor section binding refused [{}]: {}", e.code, e.message)))?;
    let rotor_comp = RotorComponent::new(rotor_input, air.density, mode)
        .map_err(|e| inv(format!("rotor component build refused: {e}")))?;

    let init_motion = match &part.initial {
        Some(init) => super::super::gear::revolute_initial_motion(init, &scope, axis, &mut rec)?,
        None => {
            rec.record_declared_field(
                "initial_turn_rad",
                0.0,
                Dims::NONE,
                &scope,
                "default 0 rad (no :initial declared)",
            );
            rec.record_declared_field(
                "initial_angular_velocity_rad_s",
                0.0,
                FREQUENCY_DIMS,
                &scope,
                "default 0 rad/s (no :initial declared)",
            );
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            }
        }
    };
    let omega_0 = init_motion.velocity_m_s;
    if !(omega_0.is_finite() && omega_0 >= 0.0) {
        return Err(inv(format!(
            "rotor `{}` initial axial angular velocity {omega_0} rad/s must be finite and nonnegative",
            part.name
        )));
    }

    let wind_w = match input.environment.wind {
        Some(w) => {
            for (k, q) in w.iter().enumerate() {
                rec.record_declared_field(
                    &format!("wind[{k}]"),
                    q.value,
                    q.dims,
                    "environment",
                    &format!("wind[{k}]"),
                );
            }
            [w[0].value, w[1].value, w[2].value]
        }
        None => {
            rec.record_declared_field(
                "wind.headwind_axial",
                0.0,
                VELOCITY_DIMS,
                "environment",
                "still air (no :wind declared)",
            );
            [0.0; 3]
        }
    };
    // RotorComponent::propose uses `v_rel = v_axial + v_wind`, so headwind into `+axis` is `-dot(w, axis)`.
    let v_headwind = -(wind_w[0] * axis[0] + wind_w[1] * axis[1] + wind_w[2] * axis[2]);

    let shaft_mass = Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, j_spin)
        .map_err(|source| LoweringError::Element {
            item: scope.clone(),
            source,
        })?;
    let shaft_mass = control::publish_if_sensed(ctx, shaft_mass);
    let rotor_node_name = format!("aero.rotor.{}", part.name);
    let shaft_node =
        graph.add_with_tangent_and_residual(&part.name, Some(part.entity), shaft_mass, init_motion)?;
    let rotor_node = graph.add(&rotor_node_name, None, rotor_comp, RotorInflowState::new(0.0))?;

    let shaft_p = graph.port(shaft_node, "p")?;
    let rotor_shaft = graph.port(rotor_node, "shaft")?;
    let rotor_mount = graph.port(rotor_node, "mount")?;
    let rotor_wind = graph.port(rotor_node, "wind")?;
    let rotor_heat = graph.port(rotor_node, "heat")?;
    let rotor_loads = graph.port(rotor_node, "loads")?;

    // Share one rotational common-flow hub so torque sources, journal bearings,
    // and revolute joint damping/stiffness all sum onto the same rotor shaft.
    graph.attach_common_flow(shaft_p, rotor_shaft, 1.0);
    graph.set_initial_guess(rotor_shaft, vec![-omega_0]);

    // Mount bonds to parent axial coordinate when non-ground, or zero-flow boundary on ground.
    if joint.parent == input.root || graph.is_ground_feature(&input.catalog, joint.parent, input.root)
    {
        graph.bind_zero_boundary(rotor_mount);
    } else if let Some(parent_mech) =
        graph.resolve_entity_port(&input.catalog, joint.parent, "mechanics")
    {
        let meta = graph.port_meta(parent_mech);
        if meta == Some((Carrier::Power(PortKind::MechanicalForceVelocity), PortRole::EffortIn)) {
            graph.attach_common_flow(parent_mech, rotor_mount, 1.0);
        } else {
            return Err(inv(format!(
                "rotor `{}` parent axial port `mechanics` has incompatible carrier/role {meta:?}",
                part.name
            )));
        }
    } else {
        return Err(inv(format!(
            "rotor `{}` revolute joint `{}` parent has no scalar axial `mechanics` port (declare parent before rotor or mount to root)",
            part.name, joint.name
        )));
    }

    // Axial wind boundary (headwind into `+joint_axis`).
    if v_headwind == 0.0 {
        graph.bind_zero_boundary(rotor_wind);
    } else {
        graph.builder_mut().boundary(
            rotor_wind,
            Box::new(move |_t_s: f64, _dt_s: f64, out: &mut [f64]| {
                out[0] = v_headwind;
            }),
        )?;
    }

    // Route aerodynamic wake/profile dissipation to the ambient heat sink at T_amb.
    let t_amb = air.temperature;
    let sink = heat_sink("ambient", t_amb)
        .map_err(|e| inv(format!("ambient heat sink refused: {e:?}")))?;
    graph.add_heat_route(rotor_heat, Vec::new(), Some(sink), RouteTemperature::Fixed(t_amb));

    // Expose both `rotation` and `mechanics` matching `lower_lumped_rigid_body`.
    graph.expose_port(part.entity, "rotation", shaft_p);
    graph.expose_port(part.entity, "mechanics", shaft_p);
    graph.expose_port(part.entity, "loads", rotor_loads);
    graph.observers.insert(
        part.entity,
        Box::new(move |sys| {
            let out = sys.last_output(rotor_loads);
            (out.len() >= 3).then(|| crate::lowering::Observed::RotorLoads {
                thrust_n: out[0],
                torque_nm: out[1],
                induced_velocity_m_s: out[2],
            })
        }),
    );
    control::expose_signals(graph, part.entity, shaft_node);

    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredPartOutput {
        created_nodes: vec![part.name.clone(), rotor_node_name],
        property_receipts,
        parameter_sources,
    })
}
