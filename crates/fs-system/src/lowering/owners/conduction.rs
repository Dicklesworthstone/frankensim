//! 3-D finite-element thermal conduction bodies and mapped trace contacts.
//!
//! Lowers axis-aligned thermal-only `Solid` box parts declaring
//! `FidelityRung::FiniteElement { order: 1, h_target }` onto owned
//! `fs_conduction::component::ConductionBody<'static>` components, and lowers
//! `thermal-contact-resistance` interfaces between touching faces onto
//! `ConductanceMatrix` via `ConductionBody::mapped_contact`.
//! Unmatched box faces expose scalar heat ports named `x_min` through `z_max`.
//! Sources prescribe total heat rate [W], distributed uniformly over that face;
//! unused faces remain insulated.
//! A source targeting the part's `heat_source` port supplies total power [W]
//! uniformly through its volume, using the same native thermal owner.
//! A directly owned surface with the same declared name as a free face exposes
//! that face as `thermal` to scalar conductance and gray-radiation interfaces.
//! These use the face's area-mean temperature and return uniform heat flux;
//! they do not impose pointwise convection or radiation on the FE trace.
//!
//! Bulk density and specific heat are held at their reference values. A linear
//! conductivity curve over T is pinned at the reference query and evaluated
//! from the finite-element temperature field by the nonlinear conduction owner.
//! Scalar conductivities with a positive-width temperature band keep that band.
//! A scalar observed only at the reference temperature is held there by declaration.
//! An authored `heat-capacity` or `equilibrium-enthalpy` model selects the
//! existing enthalpy owner, retaining its exact Cp integral or latent chart.
//! Without a caloric model, heat capacity retains its held reference value.
//! Contact resistance follows the local mean of both interpolated trace temperatures at every mapped
//! quadrature point. Its claim is pinned at the declared reference state
//! (ambient T when omitted), and non-temperature coordinates stay fixed.
//! Scalar laws and the owner's admitted linear curves retain live validity
//! checks; a temperature surface or unsupported interpolation is refused.
//! These checks cover the contact quadrature, not every point of the traces.
//! Non-box geometry, rotated boxes, and polynomial orders
//! other than 1 are refused.

use std::collections::BTreeSet;
use std::sync::Arc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::component::{
    ConductionBody, EnthalpyBody, HeatTrace, PatchPort, TraceResistanceLaw,
};
use fs_conduction::fixtures::box_grid;
use fs_conduction::interface::NonmatchingOptions;
use fs_conduction::interface::temperature::TemperatureContactCoordinates;
use fs_conduction::transient::VolumetricHeatCapacity;
use fs_conduction::transient::backward_euler::{NonlinearStepConfig, StepConfig};
use fs_conduction::transient::enthalpy::EnthalpyStepConfig;
use fs_conduction::{
    AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY, ConductionMesh, ConductivityModel,
    ConductivityTable, LinearConfig, ThermalBc, ThermalBoundaryBuilder,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{InterpolationPolicy, PropertyValue};
use fs_material::phase::EquilibriumEnthalpyPhaseCurve;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QtyAny, QuantitySpec};
use fs_scenario::assembly::MaterialRef;
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftGeometrySource, DraftInterfaceKind, DraftPartDecl, DraftPartKind,
    FidelityRung, PhysicsDomain, PrimitiveShape, ProbeKind, SourceTarget,
};
use fs_scenario::entity::{EntityId, EntityKind};
use fs_solver::NewtonKrylovConfig;

use super::{Scoped, family_entry, of_family, owning_part, query_env, slot, thermal};
use crate::elements::{ConductanceLaw, ConductanceMatrix, InterfacePoint};
use crate::lowering::{
    AREA_DIMS, CONDUCTANCE_DIMS, CardStore, GroupLoweringContext, GroupSelection,
    LoweredGroupOutput, LoweringError, LoweringGraph, LoweringRegistry, Observed,
    ProvenanceRecorder, TEMPERATURE_DIMS, build_query_point,
};
use crate::{NodeId, System};

/// Group name of the finite-element thermal conduction owner.
pub const GROUP: &str = "owners.conduction.bodies";
/// Total power [W] distributed uniformly through a declared FE body's volume.
pub const HEAT_SOURCE_PORT: &str = "heat_source";

const CONTACT_FAMILY: &str = "thermal-contact-resistance";
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);
const CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);
const VOL_CAP_DIMS: Dims = Dims([-1, 1, -2, -1, 0, 0]);
const MAX_CELLS_PER_AXIS: usize = 64;
const MAX_CELLS: usize = 4096;
const FACE_NAMES: [[&str; 2]; 3] = [["x_min", "x_max"], ["y_min", "y_max"], ["z_min", "z_max"]];

/// Register the finite-element thermal conduction group.
pub(crate) fn register(registry: &mut LoweringRegistry) -> Result<(), LoweringError> {
    registry.register_group_verified(
        GROUP,
        &[
            "fs_conduction::component::ConductionBody",
            "fs_conduction::component::enthalpy::EnthalpyBody",
            "fs_system::elements::conductance_matrix::ConductanceMatrix",
        ],
        select,
        lower,
    )
}

fn is_fe_thermal_solid(part: &DraftPartDecl) -> bool {
    part.kind == DraftPartKind::Solid
        && part.physics.iter().eq([&PhysicsDomain::Thermal])
        && part
            .fidelity
            .rungs
            .iter()
            .any(|rung| matches!(rung, FidelityRung::FiniteElement { .. }))
}

#[allow(clippy::unnecessary_wraps)] // Signature required by GroupSelector.
fn select(draft: &DraftAssembly, cards: &CardStore) -> Result<Vec<GroupSelection>, LoweringError> {
    let input = draft.input();
    let parts: Vec<usize> = (0..input.parts.len())
        .filter(|&i| is_fe_thermal_solid(&input.parts[i]))
        .collect();
    if parts.is_empty() {
        return Ok(Vec::new());
    }
    let has = |end| owning_part(input, end).is_some_and(|p| parts.contains(&p));
    let interfaces = of_family(draft, cards, CONTACT_FAMILY)
        .interfaces
        .into_iter()
        .filter(|&idx| {
            let iface = &input.interfaces[idx];
            has(iface.feature_a) && has(iface.feature_b)
        })
        .collect();
    Ok(vec![GroupSelection {
        parts,
        interfaces,
        ..GroupSelection::default()
    }])
}

type FaceTag = (&'static str, usize, bool);
type ContactGeom = (FaceTag, FaceTag, [f64; 3]);

struct BoxSpec {
    entity: EntityId,
    name: String,
    extent: [f64; 3],
    min: [f64; 3],
    max: [f64; 3],
    cells: [usize; 3],
    t0_k: f64,
    conductivity: ConductivityModel,
    storage: StorageSpec,
    faces: Vec<FaceTag>,
    volume_heat: bool,
}

enum StorageSpec {
    Capacity(f64),
    Enthalpy {
        curve: Arc<EquilibriumEnthalpyPhaseCurve>,
        reference_density_kg_m3: f64,
        initial_h_j_kg: f64,
    },
}

/// The description chooses storage; both variants use the same heat ports
/// and native contact geometry before entering the generic system graph.
enum PreparedBody {
    Temperature(Box<ConductionBody<'static>>),
    Enthalpy(Box<EnthalpyBody<'static, 'static>>),
}

impl PreparedBody {
    fn heat_trace(&self, port: usize) -> Option<HeatTrace<'_>> {
        match self {
            Self::Temperature(body) => body.heat_trace(port),
            Self::Enthalpy(body) => body.heat_trace(port),
        }
    }
}

struct ContactSpec {
    iface_idx: usize,
    a: usize,
    b: usize,
    face_a: &'static str,
    face_b: &'static str,
    offset_m: [f64; 3],
    law: TraceResistanceLaw,
}

/// Use the physics owner's pinned card evaluation and its analytic derivative
/// at each mapped contact quadrature point.
#[derive(Debug)]
struct ContactResistanceLaw(TraceResistanceLaw);

impl ConductanceLaw for ContactResistanceLaw {
    fn factor(&self, a: f64, b: f64) -> Result<(f64, [f64; 2]), String> {
        self.0.factor(a, b).map_err(|error| error.to_string())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.0.identity_words(words);
    }
}

fn step_config() -> StepConfig {
    StepConfig {
        linear: LinearConfig {
            tolerance: 1.0e-13,
            max_iterations: 4000,
            restart: 20,
        },
        energy_tolerance_j: 1.0e-8,
    }
}

fn enthalpy_config() -> EnthalpyStepConfig {
    EnthalpyStepConfig {
        newton: NewtonKrylovConfig {
            absolute_tolerance: 1.0e-10,
            relative_tolerance: 1.0e-12,
            linear_restart: 20,
            max_linear_cycles: 8,
            forcing_minimum: 1.0e-12,
            forcing_maximum: 1.0e-4,
            ..NewtonKrylovConfig::default()
        },
        max_newton_iterations: 32,
        energy_tolerance_j: step_config().energy_tolerance_j,
    }
}

fn refinement_options() -> NonmatchingOptions {
    NonmatchingOptions {
        plane_tolerance_m: 1.0e-12,
        coverage_relative_tolerance: 1.0e-10,
        max_pair_tests: 100_000,
        max_overlap_triangles: 10_000,
    }
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 0,
            kernel_id: 0xC0AD_0005,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

/// Material packs use both historical underscore keys and the normalized
/// hyphenated vocabulary. Neither spelling may bypass an explicit unknown.
fn material_key(
    ctx: &GroupLoweringContext<'_>,
    material: &MaterialRef,
    it: &Scoped,
    [legacy, normalized]: [&'static str; 2],
) -> Result<&'static str, LoweringError> {
    for name in [legacy, normalized] {
        if material.require_known(name).is_err() {
            return Err(LoweringError::UnknownPropertyDefaulted {
                item: it.item.clone(),
                property: name.to_owned(),
            });
        }
    }
    let card = ctx
        .cards
        .material(&material.card)
        .ok_or(LoweringError::MissingCard {
            item: it.item.clone(),
            card_kind: "material",
            card_hash: material.card,
        })?;
    let has = |name| !card.claims().claims_for(name).is_empty();
    match (has(legacy), has(normalized)) {
        (true, true) => Err(it.invalid(format!(
            "both {legacy} and {normalized} are declared; the material property is ambiguous"
        ))),
        (false, true) => Ok(normalized),
        _ => Ok(legacy),
    }
}

fn box_conductivity(
    ctx: &GroupLoweringContext<'_>,
    material: &MaterialRef,
    it: &mut Scoped,
) -> Result<ConductivityModel, LoweringError> {
    let property = material_key(
        ctx,
        material,
        it,
        ["thermal_conductivity", "thermal-conductivity"],
    )?;
    if material.query_point.iter().any(|(key, value)| {
        matches!(key.name.as_str(), "T" | "temperature")
            && (key.dims != TEMPERATURE_DIMS || value.dims != TEMPERATURE_DIMS)
    }) {
        return Err(it.invalid("thermal_conductivity reference T requires kelvin"));
    }
    let (card, point, answer) = ProvenanceRecorder::select_material_property(
        &it.item,
        ctx.cards,
        material,
        property,
        query_env(ctx),
    )?;
    let sample = &answer.evidence.value;
    if sample.dims != CONDUCTIVITY_DIMS || !(sample.value > 0.0 && sample.value.is_finite()) {
        return Err(it.invalid("thermal_conductivity must be finite and positive in W/(m K)"));
    }
    let selected = answer.receipt.selected;
    let claim = card
        .claims()
        .claim(selected)
        .ok_or_else(|| it.invalid("the selected thermal_conductivity claim is missing"))?;
    // The normalized coordinate is a source-declared absolute temperature.
    // Other axes in a pack, including source-identity flags, stay fixed.
    let absolute_temperature = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let named_temperature =
        claim.validity.axis_quantities().get("temperature") == Some(&absolute_temperature);
    if !named_temperature
        && (claim.validity.bound("temperature").is_some()
            || claim.value.axes().any(|(axis, _)| axis == "temperature"))
    {
        return Err(
            it.invalid("thermal_conductivity named temperature must declare absolute temperature")
        );
    }
    let temperature_axis = if named_temperature {
        if claim.validity.bound("T").is_some() || claim.value.axes().any(|(axis, _)| axis == "T") {
            return Err(it.invalid("thermal_conductivity has two candidate live temperature axes"));
        }
        "temperature"
    } else {
        "T"
    };
    let validity = claim.validity.bound(temperature_axis);
    let span = match &claim.value {
        PropertyValue::Curve {
            abscissa,
            abscissa_dims,
            knots,
            ..
        } if abscissa == temperature_axis => {
            if *abscissa_dims != TEMPERATURE_DIMS
                || claim.interpolation != InterpolationPolicy::LinearInside
            {
                return Err(
                    it.invalid("thermal_conductivity(T) requires a LinearInside curve over kelvin")
                );
            }
            let (lo, hi) = validity.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
            Some((lo.max(knots[0].0), hi.min(knots[knots.len() - 1].0)))
        }
        PropertyValue::Curve { abscissa, .. } if abscissa == "temperature" => {
            return Err(
                it.invalid("the named temperature coordinate must declare absolute temperature")
            );
        }
        PropertyValue::Surface2D { axes, .. }
            if axes
                .iter()
                .any(|axis| matches!(axis.as_str(), "T" | "temperature")) =>
        {
            return Err(it.invalid(
                "temperature-dependent thermal_conductivity requires a one-dimensional curve over T",
            ));
        }
        // A scalar observed at only its reference temperature cannot define
        // a live interval. Preserve the explicitly held bulk approximation
        // used by the NBS single-temperature aluminum gallery.
        PropertyValue::Scalar { .. }
            if claim.interpolation == InterpolationPolicy::ConstantWithinValidity
                && validity.is_some_and(|(lo, hi)| lo == hi) =>
        {
            None
        }
        _ => validity,
    };
    let source = if span.is_some() {
        "thermal_conductivity.reference"
    } else {
        "thermal_conductivity.held"
    };
    it.r.record_matdb_claim(source, sample, material.card, &answer.receipt);
    let invalid =
        |err: fs_conduction::ConductionError| it.invalid(format!("thermal_conductivity: {err}"));
    let Some((low, high)) = span else {
        return ConductivityModel::isotropic_declared(sample.value).map_err(invalid);
    };
    let query_at = |t| {
        point
            .clone()
            .with(temperature_axis, t)
            .map_err(|err| it.invalid(format!("thermal_conductivity: {err}")))
    };
    let endpoints = [query_at(low.max(f64::from_bits(1)))?, query_at(high)?];
    let table = ConductivityTable::from_claims_pinned_at_query_points(
        card.claims(),
        &claim.key,
        temperature_axis,
        &endpoints,
        selected,
    )
    .map_err(invalid)?;
    Ok(ConductivityModel::isotropic(table))
}

fn query_box_material(
    ctx: &GroupLoweringContext<'_>,
    part: &DraftPartDecl,
    temperature_k: f64,
    it: &mut Scoped,
) -> Result<(ConductivityModel, StorageSpec), LoweringError> {
    let [material] = part.materials.as_slice() else {
        return Err(it.invalid("finite-element body requires exactly one material card"));
    };
    let env = query_env(ctx);
    let card = ctx
        .cards
        .material(&material.card)
        .ok_or(LoweringError::MissingCard {
            item: it.item.clone(),
            card_kind: "material",
            card_hash: material.card,
        })?;
    let mut caloric_models = card.models().iter().filter(|model| {
        matches!(
            model.law.0.as_str(),
            thermal::HEAT_CAPACITY_LAW
                | thermal::EQUILIBRIUM_ENTHALPY_LAW
                | thermal::SENSIBLE_HEAT_LAW
        )
    });
    let model = caloric_models.next();
    if caloric_models.next().is_some() {
        return Err(it.invalid("finite-element body requires one unambiguous caloric model"));
    }
    if let Some(model) = model.filter(|model| model.law.0 != thermal::SENSIBLE_HEAT_LAW) {
        let request = thermal::CaloricRequest {
            item: &it.item,
            cards: ctx.cards,
            material,
            model,
            env,
            temperature_k,
            implicit: false,
        };
        let (curve, initial_h_j_kg) = thermal::prepare_caloric_chart(&request, &mut it.r)?;
        // Both chart factories record the held reference density at every knot.
        // Storage uses that fixed mass; evolving phase never changes body mass.
        let reference_density_kg_m3 = curve.knots()[0].bulk_density_kg_m3;
        let conductivity = box_conductivity(ctx, material, it)?;
        return Ok((
            conductivity,
            StorageSpec::Enthalpy {
                curve: Arc::new(curve),
                reference_density_kg_m3,
                initial_h_j_kg,
            },
        ));
    }
    let rho = it.material(ctx, material, "density", DENSITY_DIMS)?;
    let cp = material_key(
        ctx,
        material,
        it,
        ["specific_heat_capacity", "specific-heat-capacity"],
    )?;
    let (cp_q, _) = it.r.query_material_property(
        &it.item,
        ctx.cards,
        material,
        cp,
        "specific_heat_capacity.held",
        env,
    )?;
    if !(rho > 0.0 && cp_q.dims == SPECIFIC_HEAT_DIMS && cp_q.value > 0.0) {
        return Err(
            it.invalid("material card requires positive density and specific_heat_capacity")
        );
    }
    let conductivity = box_conductivity(ctx, material, it)?;
    let rho_c = rho * cp_q.value;
    it.r.record_declared_field(
        "volumetric_heat_capacity.held",
        rho_c,
        VOL_CAP_DIMS,
        &it.item,
        "density * specific_heat_capacity (held)",
    );
    Ok((conductivity, StorageSpec::Capacity(rho_c)))
}

fn parse_box_part(
    ctx: &GroupLoweringContext<'_>,
    part: &DraftPartDecl,
) -> Result<(BoxSpec, Scoped), LoweringError> {
    let mut it = Scoped::new("part", &part.name);
    let [FidelityRung::FiniteElement { order, h_target }] = part.fidelity.rungs.as_slice() else {
        return Err(it.invalid("finite-element conduction requires one FiniteElement rung"));
    };
    if *order != 1 {
        return Err(it.invalid("finite-element conduction supports only P1 (:order 1)"));
    }
    let h = h_target.value;
    if !(h.is_finite() && h > 0.0) {
        return Err(it.invalid("finite-element :h-target must be positive and finite"));
    }
    it.declare("fidelity.h_target", *h_target);
    let DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) = part.geometry else {
        return Err(it.invalid("finite-element conduction requires box geometry"));
    };
    let initial = part
        .initial
        .as_ref()
        .ok_or_else(|| it.invalid("finite-element box requires :initial pose and temperature"))?;
    let [w, qi, qj, qk] = initial.orientation;
    if !((w.abs() - 1.0).abs() <= 1.0e-12
        && qi.abs() <= 1.0e-12
        && qj.abs() <= 1.0e-12
        && qk.abs() <= 1.0e-12)
    {
        return Err(it.invalid("finite-element conduction box requires axis-aligned orientation"));
    }
    let _ = it.pose(initial)?;
    let ambient = ctx.draft.input().environment.base.ambient_temperature;
    let temp = if let Some(t) = initial.temperature {
        it.declare("initial.temperature", t);
        t
    } else {
        it.declare_on("environment", "base.ambient_temperature", ambient);
        ambient
    };
    if !(temp.value.is_finite() && temp.value > 0.0) {
        return Err(it.invalid("initial temperature must be positive and finite"));
    }
    let extent = [lx.value, ly.value, lz.value];
    let pos = initial.position.map(|q| q.value);
    let min = [
        pos[0] - 0.5 * extent[0],
        pos[1] - 0.5 * extent[1],
        pos[2] - 0.5 * extent[2],
    ];
    let max = [
        pos[0] + 0.5 * extent[0],
        pos[1] + 0.5 * extent[1],
        pos[2] + 0.5 * extent[2],
    ];
    let mut cells = [0_usize; 3];
    for (axis, (&side, slot_n)) in extent.iter().zip(&mut cells).enumerate() {
        let ratio = (side / h).round();
        if !(1.0..=(MAX_CELLS_PER_AXIS as f64)).contains(&ratio) {
            return Err(it.invalid(format!(
                "axis {axis} cell count {ratio} exceeds 1..={MAX_CELLS_PER_AXIS}"
            )));
        }
        *slot_n = ratio as usize;
    }
    if cells[0] * cells[1] * cells[2] > MAX_CELLS {
        return Err(it.invalid(format!(
            "box mesh {}x{}x{} exceeds MAX_CELLS={MAX_CELLS}",
            cells[0], cells[1], cells[2]
        )));
    }
    for (name, count) in ["cells_x", "cells_y", "cells_z"].into_iter().zip(cells) {
        it.derive(
            part,
            name,
            count as f64,
            Dims::NONE,
            "round(side / h_target)",
        );
    }
    let (conductivity, storage) = query_box_material(ctx, part, temp.value, &mut it)?;
    conductivity
        .temperature_span()
        .check(temp.value)
        .map_err(|err| {
            it.invalid(format!(
                "initial temperature outside thermal_conductivity support: {err}"
            ))
        })?;
    // Allocate a volume port only when the description uses it. Face-only
    // bodies retain the native cached pure-Neumann solve and port layout.
    let input = ctx.draft.input();
    let is_this_part = |entity| {
        owning_part(input, entity).is_some_and(|index| input.parts[index].entity == part.entity)
    };
    let volume_heat = input.sources.iter().any(|source| {
        matches!(&source.target, SourceTarget::Port { entity, port }
            if is_this_part(*entity) && port == HEAT_SOURCE_PORT)
    }) || input.controllers.iter().any(|controller| {
        is_this_part(controller.actuator_port.0) && controller.actuator_port.1 == HEAT_SOURCE_PORT
    });
    Ok((
        BoxSpec {
            entity: part.entity,
            name: part.name.clone(),
            extent,
            min,
            max,
            cells,
            t0_k: temp.value,
            conductivity,
            storage,
            faces: Vec::new(),
            volume_heat,
        },
        it,
    ))
}

fn touching_faces(
    a: &BoxSpec,
    b: &BoxSpec,
    area_m2: f64,
    it: &Scoped,
) -> Result<ContactGeom, LoweringError> {
    let mut found = None;
    for (axis, names) in FACE_NAMES.iter().enumerate() {
        let tol = 1.0e-9 * (a.extent[axis] + b.extent[axis]);
        let hit = if (a.max[axis] - b.min[axis]).abs() <= tol {
            Some((true, false))
        } else if (a.min[axis] - b.max[axis]).abs() <= tol {
            Some((false, true))
        } else {
            None
        };
        let Some((a_hi, b_hi)) = hit else {
            continue;
        };
        let mut tang = [0.0; 2];
        let mut t_i = 0;
        let mut aligned = true;
        for other in 0..3 {
            if other == axis {
                continue;
            }
            let t_tol = 1.0e-9 * a.extent[other].max(b.extent[other]);
            if (a.min[other] - b.min[other]).abs() > t_tol
                || (a.max[other] - b.max[other]).abs() > t_tol
            {
                aligned = false;
                break;
            }
            tang[t_i] = a.extent[other];
            t_i += 1;
        }
        if !aligned {
            return Err(it.invalid("touching finite-element box faces must cover each other"));
        }
        let face_area = tang[0] * tang[1];
        if (face_area - area_m2).abs() > 1.0e-9 * area_m2 {
            return Err(it.invalid(format!(
                "declared :area {area_m2} m^2 does not match touching face area {face_area} m^2"
            )));
        }
        if found.is_some() {
            return Err(it.invalid("finite-element boxes abut on more than one axis"));
        }
        let fa = (names[usize::from(a_hi)], axis, a_hi);
        let fb = (names[usize::from(b_hi)], axis, b_hi);
        let offset = [
            b.min[0] - a.min[0],
            b.min[1] - a.min[1],
            b.min[2] - a.min[2],
        ];
        found = Some((fa, fb, offset));
    }
    found.ok_or_else(|| it.invalid("finite-element boxes do not abut on any shared face"))
}

fn parse_contacts(
    ctx: &GroupLoweringContext<'_>,
    specs: &mut [BoxSpec],
) -> Result<(Vec<ContactSpec>, Vec<Scoped>), LoweringError> {
    let input = ctx.draft.input();
    let env = query_env(ctx);
    let mut contacts = Vec::new();
    let mut scopes = Vec::new();
    let mut used_faces: BTreeSet<(usize, &'static str)> = BTreeSet::new();
    for &idx in &ctx.selection.interfaces {
        let iface = &input.interfaces[idx];
        let mut it = Scoped::new("interface", &iface.name);
        let Some((entry, state)) = family_entry(ctx.cards, iface, CONTACT_FAMILY) else {
            return Err(it.invalid("expected thermal-contact-resistance interface"));
        };
        if let DraftInterfaceKind::ThermalContact {
            third_body: Some(_),
            ..
        } = &iface.kind
        {
            return Err(it.invalid("finite-element contact with third body is unsupported"));
        }
        let (Some(a), Some(b)) = (
            slot(input, &ctx.selection.parts, iface.feature_a),
            slot(input, &ctx.selection.parts, iface.feature_b),
        ) else {
            return Err(it.invalid("contact must join two finite-element conduction bodies"));
        };
        if a == b {
            return Err(it.invalid("contact must join two distinct bodies"));
        }
        let area = state
            .iter()
            .find(|(k, _)| k.name == "area")
            .filter(|(_, q)| q.dims == AREA_DIMS && q.value.is_finite() && q.value > 0.0)
            .map(|(_, q)| *q)
            .ok_or_else(|| it.invalid("thermal-contact-resistance requires positive :area"))?;
        it.declare("state.area", area);
        let (fa, fb, offset_m) = touching_faces(&specs[a], &specs[b], area.value, &it)?;
        if !used_faces.insert((a, fa.0)) || !used_faces.insert((b, fb.0)) {
            return Err(it.invalid("a box face may participate in at most one trace contact"));
        }
        if !specs[a].faces.contains(&fa) {
            specs[a].faces.push(fa);
        }
        if !specs[b].faces.contains(&fb) {
            specs[b].faces.push(fb);
        }
        let prop = AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY;
        if state
            .iter()
            .any(|(key, value)| key.name == "T" && value.dims != TEMPERATURE_DIMS)
        {
            return Err(it.invalid("contact reference T must be an absolute temperature [K]"));
        }
        it.r.query_interface_property(
            &it.item,
            entry,
            state,
            prop,
            &format!("{prop}.reference"),
            env,
        )?;
        let point = build_query_point(
            &it.item,
            state,
            env.ambient_temp_k,
            env.ambient_pressure_pa,
            (entry.card.claims(), prop),
        )?;
        let law = TraceResistanceLaw::bind(
            &iface.name,
            &entry.card,
            &point,
            TemperatureContactCoordinates::Mean("T".into()),
            env.policy,
        )
        .map_err(|err| it.invalid(format!("contact resistance: {err}")))?;
        // The declared T selects the reference claim; it must not replace the
        // live interface temperature even on the first step.
        law.factor(specs[a].t0_k, specs[b].t0_k)
            .map_err(|err| it.invalid(format!("initial contact temperatures: {err}")))?;
        contacts.push(ContactSpec {
            iface_idx: idx,
            a,
            b,
            face_a: fa.0,
            face_b: fb.0,
            offset_m,
            law,
        });
        scopes.push(it);
    }
    Ok((contacts, scopes))
}

fn build_body(cx: &Cx<'_>, spec: &BoxSpec, it: &Scoped) -> Result<PreparedBody, LoweringError> {
    let (complex, positions) = box_grid(spec.cells, spec.extent);
    let mesh = ConductionMesh::new(complex, positions)
        .map_err(|err| it.invalid(format!("mesh construction: {err}")))?;
    let mut b_builder = ThermalBoundaryBuilder::new(&mesh);
    for (name, axis, high) in spec.faces.iter().copied().chain(mean_faces(spec)) {
        let target = if high { spec.extent[axis] } else { 0.0 };
        let h_axis = spec.extent[axis] / spec.cells[axis] as f64;
        let tol = (1.0e-9 * spec.extent[axis]).min(0.25 * h_axis);
        b_builder = b_builder
            .region(
                name,
                move |face| (face.centroid[axis] - target).abs() < tol,
                ThermalBc::adiabatic(),
            )
            .map_err(|err| it.invalid(format!("boundary face {name}: {err}")))?;
    }
    let boundary = b_builder
        .adiabatic_remainder()
        .finish()
        .map_err(|err| it.invalid(format!("boundary finish: {err}")))?;
    let ports: Vec<PatchPort<'_>> = spec
        .faces
        .iter()
        .map(|&(n, _, _)| PatchPort::Trace(n))
        .chain(mean_faces(spec).map(|(n, _, _)| PatchPort::Mean(n)))
        .chain(
            spec.volume_heat
                .then_some(PatchPort::Volume(HEAT_SOURCE_PORT)),
        )
        .collect();
    match &spec.storage {
        StorageSpec::Capacity(rho_c) => {
            let nonlinear = spec
                .conductivity
                .is_temperature_dependent()
                .then(NonlinearStepConfig::default);
            let cap = VolumetricHeatCapacity::declared(*rho_c)
                .map_err(|err| it.invalid(format!("heat capacity: {err}")))?;
            ConductionBody::owned_with_policy(
                cx,
                mesh,
                boundary,
                spec.conductivity.clone(),
                cap,
                &ports,
                step_config(),
                nonlinear,
            )
            .map(|body| PreparedBody::Temperature(Box::new(body)))
            .map_err(|err| it.invalid(format!("conduction body: {err}")))
        }
        StorageSpec::Enthalpy {
            curve,
            reference_density_kg_m3,
            ..
        } => EnthalpyBody::owned(
            cx,
            mesh,
            boundary,
            spec.conductivity.clone(),
            curve.as_ref().clone(),
            *reference_density_kg_m3,
            &ports,
            enthalpy_config(),
            step_config().linear,
        )
        .map(|body| PreparedBody::Enthalpy(Box::new(body)))
        .map_err(|err| it.invalid(format!("enthalpy body: {err}"))),
    }
}

/// Contact traces keep their original port order. Every other geometric face
/// is a scalar port whose heat load is integrated over the whole face.
fn mean_faces(spec: &BoxSpec) -> impl Iterator<Item = FaceTag> + '_ {
    FACE_NAMES
        .iter()
        .enumerate()
        .flat_map(|(axis, names)| {
            names
                .iter()
                .enumerate()
                .map(move |(side, &name)| (name, axis, side == 1))
        })
        .filter(move |face| !spec.faces.contains(face))
}

fn observe_body(
    graph: &mut LoweringGraph,
    node: NodeId,
    entity: EntityId,
    weights: Vec<f64>,
    total_c: f64,
) {
    let read = move |system: &System| {
        let field = system.state::<Vec<f64>>(node)?;
        if field.len() != weights.len() || !(total_c > 0.0) {
            return None;
        }
        let energy: f64 = weights.iter().zip(field).map(|(w, t)| w * t).sum();
        energy
            .is_finite()
            .then_some(Observed::Cell(energy / total_c))
    };
    graph.observers.insert(entity, Box::new(read));
}

fn trilinear_stencil(
    cells: [usize; 3],
    extent: [f64; 3],
    local_pos: [f64; 3],
) -> Option<[(usize, f64); 8]> {
    let [_nx, ny, nz] = cells;
    let (py, pz) = (ny + 1, nz + 1);
    let mut i0 = [0usize; 3];
    let mut i1 = [0usize; 3];
    let mut t = [0.0f64; 3];
    for axis in 0..3 {
        let s = local_pos[axis] / extent[axis];
        if !(s.is_finite() && (-1.0e-12..=1.0 + 1.0e-12).contains(&s)) {
            return None;
        }
        let u = s.clamp(0.0, 1.0) * (cells[axis] as f64);
        let lo = (u.floor() as usize).min(cells[axis]);
        let hi = (lo + 1).min(cells[axis]);
        i0[axis] = lo;
        i1[axis] = hi;
        t[axis] = (u - lo as f64).clamp(0.0, 1.0);
    }
    let idx = |ix: usize, iy: usize, iz: usize| ix * py * pz + iy * pz + iz;
    let (wx0, wx1) = (1.0 - t[0], t[0]);
    let (wy0, wy1) = (1.0 - t[1], t[1]);
    let (wz0, wz1) = (1.0 - t[2], t[2]);
    Some([
        (idx(i0[0], i0[1], i0[2]), wx0 * wy0 * wz0),
        (idx(i0[0], i0[1], i1[2]), wx0 * wy0 * wz1),
        (idx(i0[0], i1[1], i0[2]), wx0 * wy1 * wz0),
        (idx(i0[0], i1[1], i1[2]), wx0 * wy1 * wz1),
        (idx(i1[0], i0[1], i0[2]), wx1 * wy0 * wz0),
        (idx(i1[0], i0[1], i1[2]), wx1 * wy0 * wz1),
        (idx(i1[0], i1[1], i0[2]), wx1 * wy1 * wz0),
        (idx(i1[0], i1[1], i1[2]), wx1 * wy1 * wz1),
    ])
}

fn observe_positioned_probes(
    graph: &mut LoweringGraph,
    input: &fs_scenario::assembly::draft::DraftAssemblyInput,
    spec: &BoxSpec,
    node: NodeId,
    enthalpy_curve: Option<Arc<EquilibriumEnthalpyPhaseCurve>>,
) -> Result<(), LoweringError> {
    for probe in &input.probes {
        let ProbeKind::Thermocouple {
            location, position, ..
        } = &probe.kind
        else {
            continue;
        };
        if *location != spec.entity {
            continue;
        }
        let pos = [position[0].value, position[1].value, position[2].value];
        if pos == [0.0, 0.0, 0.0] {
            continue;
        }
        let stencil = trilinear_stencil(spec.cells, spec.extent, pos).ok_or_else(|| {
            LoweringError::Invalid {
                item: format!("probe:{}", probe.name),
                detail: format!(
                    "thermocouple :position ({}, {}, {}) m lies outside box extent ({}, {}, {}) m",
                    pos[0], pos[1], pos[2], spec.extent[0], spec.extent[1], spec.extent[2]
                ),
            }
        })?;
        let curve = enthalpy_curve.clone();
        let read = move |system: &System| {
            let field = system.state::<Vec<f64>>(node)?;
            let mut value = 0.0;
            for (v_idx, weight) in stencil {
                if weight == 0.0 {
                    continue;
                }
                let raw = *field.get(v_idx)?;
                let temp = match &curve {
                    Some(c) => c.values_at_specific_enthalpy(raw).ok()?.temperature_k,
                    None => raw,
                };
                value += weight * temp;
            }
            value.is_finite().then_some(Observed::Cell(value))
        };
        graph
            .probe_observers
            .insert(probe.name.clone(), Box::new(read));
    }
    Ok(())
}

fn observe_enthalpy_body(
    graph: &mut LoweringGraph,
    node: NodeId,
    entity: EntityId,
    masses: Vec<f64>,
    curve: Arc<EquilibriumEnthalpyPhaseCurve>,
) {
    let total_mass: f64 = masses.iter().sum();
    let read = move |system: &System| {
        let field = system.state::<Vec<f64>>(node)?;
        if field.len() != masses.len() || !(total_mass.is_finite() && total_mass > 0.0) {
            return None;
        }
        let mut temperature = 0.0;
        for (mass, h) in masses.iter().zip(field) {
            temperature += mass * curve.values_at_specific_enthalpy(*h).ok()?.temperature_k;
        }
        let mean = temperature / total_mass;
        mean.is_finite().then_some(Observed::Cell(mean))
    };
    graph.observers.insert(entity, Box::new(read));
}

fn lower(
    ctx: &GroupLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredGroupOutput, LoweringError> {
    let input = ctx.draft.input();
    let mut specs = Vec::with_capacity(ctx.selection.parts.len());
    let mut part_scopes = Vec::with_capacity(ctx.selection.parts.len());
    for &idx in &ctx.selection.parts {
        let (spec, scope) = parse_box_part(ctx, &input.parts[idx])?;
        specs.push(spec);
        part_scopes.push(scope);
    }
    let (contacts, mut contact_scopes) = parse_contacts(ctx, &mut specs)?;

    let (bodies, walls) = with_cx(|cx| {
        let mut bodies = Vec::with_capacity(specs.len());
        for (spec, scope) in specs.iter().zip(&part_scopes) {
            bodies.push(build_body(cx, spec, scope)?);
        }
        let mut walls = Vec::with_capacity(contacts.len());
        for (c, scope) in contacts.iter().zip(&mut contact_scopes) {
            let port_a = specs[c.a]
                .faces
                .iter()
                .position(|&(n, _, _)| n == c.face_a)
                .ok_or_else(|| scope.invalid("missing trace port on side a"))?;
            let port_b = specs[c.b]
                .faces
                .iter()
                .position(|&(n, _, _)| n == c.face_b)
                .ok_or_else(|| scope.invalid("missing trace port on side b"))?;
            let trace_a = bodies[c.a]
                .heat_trace(port_a)
                .ok_or_else(|| scope.invalid("missing heat trace on side a"))?;
            let trace_b = bodies[c.b]
                .heat_trace(port_b)
                .ok_or_else(|| scope.invalid("missing heat trace on side b"))?;
            let joint = trace_a
                .mapped_contact(
                    cx,
                    trace_b,
                    c.offset_m,
                    c.law.reference_resistance(),
                    refinement_options(),
                )
                .map_err(|err| scope.invalid(format!("mapped contact: {err}")))?;
            let total_g: f64 = joint.points.iter().map(|p| p.conductance_w_k).sum();
            scope.r.record_declared_field(
                "contact_conductance.reference",
                total_g,
                CONDUCTANCE_DIMS,
                &scope.item,
                "sum of mapped reference quadrature conductances (A / R''_ref)",
            );
            scope.declare(
                "trace_a_vertices",
                QtyAny::dimensionless(joint.width_a as f64),
            );
            scope.declare(
                "trace_b_vertices",
                QtyAny::dimensionless(joint.width_b as f64),
            );
            scope.declare(
                "overlap_quadrature_points",
                QtyAny::dimensionless(joint.points.len() as f64),
            );
            let pts: Vec<InterfacePoint> = joint
                .points
                .iter()
                .map(|p| InterfacePoint {
                    a: p.a,
                    b: p.b,
                    conductance_w_k: p.conductance_w_k,
                })
                .collect();
            let wall = ConductanceMatrix::new(joint.width_a, joint.width_b, pts)
                .map_err(|err| scope.invalid(format!("conductance matrix: {err}")))?
                .following(Arc::new(ContactResistanceLaw(c.law.clone())));
            walls.push((wall, joint.width_a, joint.width_b));
        }
        Ok::<_, LoweringError>((bodies, walls))
    })?;

    let mut out = LoweredGroupOutput::default();
    let mut body_nodes = Vec::with_capacity(bodies.len());
    for ((spec, body), scope) in specs.iter().zip(bodies).zip(part_scopes) {
        let node_name = format!("fe_conduction.{}", spec.name);
        let node = match (body, &spec.storage) {
            (PreparedBody::Temperature(body), StorageSpec::Capacity(_)) => {
                let start = vec![spec.t0_k; body.vertex_count()];
                let weights = body.capacitance_weights().to_vec();
                let total_c = body.total_capacitance_j_per_k();
                let node = graph.add_with_tangent_and_residual(
                    &node_name,
                    Some(spec.entity),
                    *body,
                    start,
                )?;
                observe_body(graph, node, spec.entity, weights, total_c);
                observe_positioned_probes(graph, input, spec, node, None)?;
                node
            }
            (
                PreparedBody::Enthalpy(body),
                StorageSpec::Enthalpy {
                    curve,
                    initial_h_j_kg,
                    ..
                },
            ) => {
                let start = vec![*initial_h_j_kg; body.vertex_count()];
                let masses = body.reference_nodal_masses_kg().to_vec();
                let node = graph.add_with_tangent_and_residual(
                    &node_name,
                    Some(spec.entity),
                    *body,
                    start,
                )?;
                observe_enthalpy_body(graph, node, spec.entity, masses, Arc::clone(curve));
                observe_positioned_probes(graph, input, spec, node, Some(Arc::clone(curve)))?;
                node
            }
            _ => return Err(scope.invalid("prepared thermal owner does not match its storage")),
        };
        for (name, _, _) in spec.faces.iter().copied().chain(mean_faces(spec)) {
            graph.expose_port(spec.entity, name, graph.port(node, name)?);
        }
        if spec.volume_heat {
            let port = graph.port(node, HEAT_SOURCE_PORT)?;
            graph.expose_port(spec.entity, HEAT_SOURCE_PORT, port);
            graph.bind_zero_boundary_if_unconnected(port);
        }
        for (name, _, _) in mean_faces(spec) {
            let port = graph.port(node, name)?;
            for surface in input.catalog.entities().iter().filter(|entity| {
                entity.kind() == EntityKind::Surface
                    && entity.parent() == Some(spec.entity)
                    && entity.declared_name() == name
            }) {
                graph.expose_port(surface.id(), "thermal", port);
            }
            graph.bind_zero_boundary_if_unconnected(port);
        }
        body_nodes.push(node);
        out.parts.push(scope.part(&node_name));
    }
    for ((c, (wall, width_a, width_b)), scope) in contacts.iter().zip(walls).zip(contact_scopes) {
        let iface = &input.interfaces[c.iface_idx];
        let wall_name = format!("fe_contact.{}", iface.name);
        let wall_node =
            graph.add_with_tangent_and_residual(&wall_name, Some(iface.entity), wall, ())?;
        let port_a = graph.port(body_nodes[c.a], c.face_a)?;
        let port_b = graph.port(body_nodes[c.b], c.face_b)?;
        let wall_a = graph.port(wall_node, "a")?;
        let wall_b = graph.port(wall_node, "b")?;
        graph.builder_mut().bond(port_a, wall_a)?;
        graph.builder_mut().bond(wall_b, port_b)?;
        graph.set_initial_guess(wall_a, vec![specs[c.a].t0_k; width_a]);
        graph.set_initial_guess(wall_b, vec![specs[c.b].t0_k; width_b]);
        out.interfaces
            .push(scope.interface_output(Some(&wall_name)));
    }
    Ok(out)
}
