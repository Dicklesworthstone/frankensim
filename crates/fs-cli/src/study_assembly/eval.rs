//! Assembly parameter mutation, kernel evaluation via `assembly_run`, probe QoI
//! extraction, card-uncertainty extraction, and optimum 8-term verdict budgets.

use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::ContentHash;
use fs_evidence::uncertainty::RequirementRelation;
use fs_fsim::codec::AdmittedAssembly;
use fs_matdb::{
    ClaimId, ClaimSet, MaterialCard, NormalizedMaterialCardPack, PropertyValue, UncertaintyModel,
};
use fs_qty::{Dims, QtyAny};
use fs_scenario::Scenario;
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftGeometrySource, DraftInitialState, PrimitiveShape, TimeHistory,
};

use super::spec::{
    AdmittedStudy, ConstraintSpec, Failure, ObjectiveSense, ObjectiveSpec, ProbeStatistic, Result,
    VarTarget, verify_runtime_unit_matches,
};
use crate::assembly_run::budget::EvaluatedQoiBudget;
use crate::assembly_run::report::EvaluatedProbe;
use crate::assembly_run::{
    StudyEvalOutcome, assess_admitted_optimum_budget, evaluate_admitted_assembly,
};

/// One uncertain card claim discovered in the base assembly's admitted cards.
#[derive(Debug, Clone)]
pub(super) struct CardUncertaintyParam {
    pub(super) name: String,
    pub(super) card_hash: ContentHash,
    pub(super) claim_id: ClaimId,
    pub(super) nominal: f64,
    pub(super) half_width: f64,
    pub(super) unit: String,
}

/// Complete single-point design evaluation output.
#[derive(Debug, Clone)]
pub(super) struct DesignEvalPoint {
    pub(super) x: Vec<f64>,
    pub(super) discrete: Vec<usize>,
    pub(super) raw_objective_qoi: f64,
    pub(super) objective_unit: String,
    pub(super) scalar_objective: f64,
    pub(super) constraint_values: Vec<f64>,
    pub(super) constraint_units: Vec<String>,
    /// Positive value = violation (`val - limit` for AtMost, `limit - val` for AtLeast).
    pub(super) constraint_violations: Vec<f64>,
    pub(super) max_violation: f64,
    pub(super) feasible: bool,
    pub(super) energy_residual_j: Option<f64>,
    pub(super) steps: usize,
    pub(super) plan_hash: String,
}

/// Build a mutated `AdmittedAssembly` at continuous coordinates `x`, discrete
/// card indices `discrete`, and optional card-claim standardized shifts `card_shifts`
/// (`shift` in `[-1, +1]` multiplies each claim's declared `half_width`).
#[allow(clippy::too_many_lines)]
pub(super) fn materialize_assembly(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    card_edits: &BTreeMap<(ContentHash, ClaimId), f64>,
) -> Result<AdmittedAssembly> {
    if x.len() != study.spec.continuous_vars.len() {
        return Err(Failure::refused(
            "cli-assembly-study-eval",
            format!(
                "continuous vector length {} != {}",
                x.len(),
                study.spec.continuous_vars.len()
            ),
        ));
    }
    if discrete.len() != study.spec.discrete_vars.len() {
        return Err(Failure::refused(
            "cli-assembly-study-eval",
            format!(
                "discrete vector length {} != {}",
                discrete.len(),
                study.spec.discrete_vars.len()
            ),
        ));
    }
    let base = &study.base_assembly;
    let mut inp = base.draft.input().clone();
    let mut store = base.card_store.clone();

    // 1. Apply discrete material-card swaps.
    for (dv, &opt_idx) in study.spec.discrete_vars.iter().zip(discrete) {
        let Some(bytes) = dv.option_bytes.get(opt_idx) else {
            return Err(Failure::refused(
                "cli-assembly-study-eval",
                format!("discrete option {opt_idx} out of range for `{}`", dv.name),
            ));
        };
        let pack = NormalizedMaterialCardPack::from_bytes(bytes).map_err(|e| {
            Failure::refused(
                "cli-assembly-study-pack",
                format!("option pack `{}` invalid: {e}", dv.option_paths[opt_idx]),
            )
        })?;
        let new_hash = store.insert_material(pack.card().clone());
        let part = inp
            .parts
            .iter_mut()
            .find(|p| p.name == dv.part)
            .ok_or_else(|| {
                Failure::refused(
                    "cli-assembly-study-eval",
                    format!(
                        "card variable `{}` references unknown part `{}`",
                        dv.name, dv.part
                    ),
                )
            })?;
        let mat = part.materials.first_mut().ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-eval",
                format!("part `{}` has no material card to swap", dv.part),
            )
        })?;
        mat.card = new_hash;
    }

    // 2. Apply continuous parameter mutations.
    for (var, &val) in study.spec.continuous_vars.iter().zip(x) {
        if !val.is_finite() {
            return Err(Failure::refused(
                "cli-assembly-study-eval",
                format!("variable `{}` received non-finite value {val}", var.name),
            ));
        }
        let qty = QtyAny::new(val, var.initial.dims);
        match &var.target {
            VarTarget::Source { name } => {
                let src = inp
                    .sources
                    .iter_mut()
                    .find(|s| s.name == *name)
                    .ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-eval",
                            format!("variable `{}` references unknown source `{name}`", var.name),
                        )
                    })?;
                match &mut src.history {
                    TimeHistory::Constant(q) => {
                        if q.dims != qty.dims {
                            return Err(Failure::refused(
                                "cli-assembly-study-eval",
                                format!(
                                    "variable `{}` dimensions do not match source `{name}`",
                                    var.name
                                ),
                            ));
                        }
                        *q = qty;
                    }
                    _ => {
                        return Err(Failure::refused(
                            "cli-assembly-study-eval",
                            format!("source `{name}` must have constant history to vary as scalar"),
                        ));
                    }
                }
            }
            VarTarget::Geometry { part, field } => {
                let p = inp
                    .parts
                    .iter_mut()
                    .find(|p| p.name == *part)
                    .ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-eval",
                            format!("variable `{}` references unknown part `{part}`", var.name),
                        )
                    })?;
                if !(val > 0.0) {
                    return Err(Failure::refused(
                        "cli-assembly-study-eval",
                        format!(
                            "geometry variable `{}` must be positive (got {val})",
                            var.name
                        ),
                    ));
                }
                apply_geometry_field(&mut p.geometry, field, qty, &var.name)?;
            }
            VarTarget::Joint { name, field } => {
                let j = inp
                    .joints
                    .iter_mut()
                    .find(|j| j.name == *name)
                    .ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-eval",
                            format!("variable `{}` references unknown joint `{name}`", var.name),
                        )
                    })?;
                match field.as_str() {
                    "stiffness" => {
                        let slot = j.stiffness.as_mut().ok_or_else(|| {
                            Failure::refused(
                                "cli-assembly-study-eval",
                                format!("joint `{name}` has no declared stiffness"),
                            )
                        })?;
                        if slot.dims != qty.dims {
                            return Err(Failure::refused(
                                "cli-assembly-study-eval",
                                format!(
                                    "variable `{}` dimensions do not match joint `{name}` stiffness",
                                    var.name
                                ),
                            ));
                        }
                        *slot = qty;
                    }
                    "damping" => {
                        let slot = j.damping.as_mut().ok_or_else(|| {
                            Failure::refused(
                                "cli-assembly-study-eval",
                                format!("joint `{name}` has no declared damping"),
                            )
                        })?;
                        if slot.dims != qty.dims {
                            return Err(Failure::refused(
                                "cli-assembly-study-eval",
                                format!(
                                    "variable `{}` dimensions do not match joint `{name}` damping",
                                    var.name
                                ),
                            ));
                        }
                        *slot = qty;
                    }
                    other => {
                        return Err(Failure::refused(
                            "cli-assembly-study-eval",
                            format!("unknown joint field `{other}` on `{name}`"),
                        ));
                    }
                }
            }
            VarTarget::Initial { part, field } => {
                let p = inp
                    .parts
                    .iter_mut()
                    .find(|p| p.name == *part)
                    .ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-eval",
                            format!("variable `{}` references unknown part `{part}`", var.name),
                        )
                    })?;
                let init = p.initial.get_or_insert_with(default_initial_state);
                apply_initial_field(init, field, qty, &var.name)?;
            }
            VarTarget::Card { .. } => unreachable!("card targets live in discrete_vars"),
        }
    }

    // 3. Apply optional card-claim value perturbations (for UQ propagation).
    if !card_edits.is_empty() {
        let mut by_card: BTreeMap<ContentHash, BTreeMap<ClaimId, f64>> = BTreeMap::new();
        for (&(h, cid), &delta) in card_edits {
            by_card.entry(h).or_default().insert(cid, delta);
        }
        let mut remap = BTreeMap::new();
        for (h, edits) in by_card {
            let Some(card) = store.material(&h).cloned() else {
                continue;
            };
            let new_claims = shift_material_claims(card.claims(), &edits)?;
            let new_card = MaterialCard::supersede(&card, new_claims, card.models().to_vec())
                .map_err(|e| Failure::refused("cli-assembly-study-uq", format!("{e}")))?;
            let nh = store.insert_material(new_card);
            remap.insert(h, nh);
        }
        for p in &mut inp.parts {
            for m in &mut p.materials {
                if let Some(&nh) = remap.get(&m.card) {
                    m.card = nh;
                }
            }
        }
    }

    let scen = Scenario::new(&base.name, base.seed, inp.environment.base.clone());
    let draft = DraftAssembly::admit(inp, &scen).map_err(|e| {
        Failure::refused(
            "cli-assembly-study-eval",
            format!("mutated assembly refused admission: {e}"),
        )
    })?;
    Ok(AdmittedAssembly {
        canonical_source: base.canonical_source.clone(),
        source_hash: base.source_hash,
        name: base.name.clone(),
        seed: base.seed,
        constellation: base.constellation.clone(),
        workspace: base.workspace.clone(),
        wall_budget_s: study.effective_wall_budget_s,
        mem_budget_bytes: study.effective_mem_budget_bytes,
        cores: base.cores,
        granted_ops: study.effective_assembly_ops.clone(),
        draft,
        card_store: store,
        entity_names: base.entity_names.clone(),
        harmonic_frequencies_hz: base.harmonic_frequencies_hz.clone(),
        modal_max_modes: base.modal_max_modes,
        requirements: base.requirements.clone(),
        envelopes: base.envelopes.clone(),
        precision: base.precision,
        literal_warnings: base.literal_warnings.clone(),
        resolved_options: base.resolved_options.clone(),
    })
}

fn default_initial_state() -> DraftInitialState {
    let m = Dims([1, 0, 0, 0, 0, 0]);
    let v = Dims([1, 0, -1, 0, 0, 0]);
    let w = Dims([0, 0, -1, 0, 0, 0]);
    DraftInitialState {
        position: [QtyAny::new(0.0, m); 3],
        orientation: [1.0, 0.0, 0.0, 0.0],
        linear_velocity: [QtyAny::new(0.0, v); 3],
        angular_velocity: [QtyAny::new(0.0, w); 3],
        temperature: None,
        fission_power: None,
    }
}

#[allow(clippy::too_many_lines)]
fn apply_geometry_field(
    geom: &mut DraftGeometrySource,
    field: &str,
    qty: QtyAny,
    var_name: &str,
) -> Result<()> {
    let mismatch = |want: Dims| {
        Failure::refused(
            "cli-assembly-study-eval",
            format!(
                "geometry variable `{var_name}` dims {:?} != expected {:?}",
                qty.dims.0, want.0
            ),
        )
    };
    match geom {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => match field {
            "lx" => {
                if qty.dims != lx.dims {
                    return Err(mismatch(lx.dims));
                }
                *lx = qty;
            }
            "ly" => {
                if qty.dims != ly.dims {
                    return Err(mismatch(ly.dims));
                }
                *ly = qty;
            }
            "lz" => {
                if qty.dims != lz.dims {
                    return Err(mismatch(lz.dims));
                }
                *lz = qty;
            }
            other => {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("unknown box geometry field `{other}` on `{var_name}`"),
                ));
            }
        },
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
            match field {
                "radius" => {
                    if qty.dims != radius.dims {
                        return Err(mismatch(radius.dims));
                    }
                    *radius = qty;
                }
                "height" => {
                    if qty.dims != height.dims {
                        return Err(mismatch(height.dims));
                    }
                    *height = qty;
                }
                other => {
                    return Err(Failure::refused(
                        "cli-assembly-study-eval",
                        format!("unknown cylinder geometry field `{other}` on `{var_name}`"),
                    ));
                }
            }
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius }) => match field {
            "radius" => {
                if qty.dims != radius.dims {
                    return Err(mismatch(radius.dims));
                }
                *radius = qty;
            }
            other => {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("unknown sphere geometry field `{other}` on `{var_name}`"),
                ));
            }
        },
        DraftGeometrySource::SpiralSpring(s) => match field {
            "inner-radius" | "inner_radius" => {
                if qty.dims != s.inner_radius.dims {
                    return Err(mismatch(s.inner_radius.dims));
                }
                s.inner_radius = qty;
            }
            "outer-radius" | "outer_radius" => {
                if qty.dims != s.outer_radius.dims {
                    return Err(mismatch(s.outer_radius.dims));
                }
                s.outer_radius = qty;
            }
            "turns" => {
                if qty.dims != Dims::NONE {
                    return Err(mismatch(Dims::NONE));
                }
                s.turns = qty.value;
            }
            "blade-thickness" | "blade_thickness" => {
                if qty.dims != s.blade_thickness.dims {
                    return Err(mismatch(s.blade_thickness.dims));
                }
                s.blade_thickness = qty;
            }
            "blade-height" | "blade_height" => {
                if qty.dims != s.blade_height.dims {
                    return Err(mismatch(s.blade_height.dims));
                }
                s.blade_height = qty;
            }
            other => {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("unknown spiral-spring geometry field `{other}` on `{var_name}`"),
                ));
            }
        },
        DraftGeometrySource::TensionedDisk(d) => match field {
            "radius" => {
                if qty.dims != d.radius.dims {
                    return Err(mismatch(d.radius.dims));
                }
                d.radius = qty;
            }
            "thickness" => {
                if qty.dims != d.thickness.dims {
                    return Err(mismatch(d.thickness.dims));
                }
                d.thickness = qty;
            }
            "tension" => {
                if qty.dims != d.tension.dims {
                    return Err(mismatch(d.tension.dims));
                }
                d.tension = qty;
            }
            other => {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("unknown tensioned-disk geometry field `{other}` on `{var_name}`"),
                ));
            }
        },
        _ => {
            return Err(Failure::refused(
                "cli-assembly-study-eval",
                format!(
                    "geometry of part for `{var_name}` is not a parameterized primitive/spring/disk"
                ),
            ));
        }
    }
    Ok(())
}

fn apply_initial_field(
    init: &mut DraftInitialState,
    field: &str,
    qty: QtyAny,
    var_name: &str,
) -> Result<()> {
    let m = Dims([1, 0, 0, 0, 0, 0]);
    let v = Dims([1, 0, -1, 0, 0, 0]);
    let w = Dims([0, 0, -1, 0, 0, 0]);
    let t = Dims([0, 0, 0, 1, 0, 0]);
    match field {
        "position-x" | "position_x" => {
            if qty.dims != m {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("`{var_name}` requires [m]"),
                ));
            }
            init.position[0] = qty;
        }
        "velocity-x" | "velocity_x" => {
            if qty.dims != v {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("`{var_name}` requires [m/s]"),
                ));
            }
            init.linear_velocity[0] = qty;
        }
        "angular-velocity-z" | "angular_velocity_z" => {
            if qty.dims != w {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("`{var_name}` requires [rad/s]"),
                ));
            }
            init.angular_velocity[2] = qty;
        }
        "temperature" => {
            if qty.dims != t || !(qty.value > 0.0) {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("`{var_name}` requires positive [K]"),
                ));
            }
            init.temperature = Some(qty);
        }
        other => {
            return Err(Failure::refused(
                "cli-assembly-study-eval",
                format!("unknown initial-state field `{other}` on `{var_name}`"),
            ));
        }
    }
    Ok(())
}

fn shift_material_claims(src: &ClaimSet, edits: &BTreeMap<ClaimId, f64>) -> Result<ClaimSet> {
    let mut cs = ClaimSet::new();
    for oid in src.observation_ids() {
        if let Some(obs) = src.observation(oid) {
            cs.register_observation(obs.clone())
                .map_err(|e| Failure::refused("cli-assembly-study-uq", format!("{e}")))?;
        }
    }
    for (cid, cl) in src.claims_ordered() {
        let mut next = cl.clone();
        if let Some(&delta) = edits.get(&cid) {
            next.value = match &cl.value {
                PropertyValue::Scalar { value, dims } => {
                    let y = value + delta;
                    if !y.is_finite() {
                        return Err(Failure::refused(
                            "cli-assembly-study-uq",
                            "non-finite shifted claim",
                        ));
                    }
                    PropertyValue::Scalar {
                        value: y,
                        dims: *dims,
                    }
                }
                PropertyValue::Curve {
                    abscissa,
                    abscissa_dims,
                    knots,
                    dims,
                } => {
                    let mut nk = Vec::with_capacity(knots.len());
                    for &(x, y) in knots {
                        let ny = y + delta;
                        if !ny.is_finite() {
                            return Err(Failure::refused(
                                "cli-assembly-study-uq",
                                "non-finite shifted curve",
                            ));
                        }
                        nk.push((x, ny));
                    }
                    PropertyValue::Curve {
                        abscissa: abscissa.clone(),
                        abscissa_dims: *abscissa_dims,
                        knots: nk,
                        dims: *dims,
                    }
                }
                PropertyValue::Surface2D {
                    axes,
                    axis_dims,
                    samples,
                    triangles,
                    dims,
                } => {
                    let mut ns = Vec::with_capacity(samples.len());
                    for &(pt, v) in samples {
                        let y = v + delta;
                        if !y.is_finite() {
                            return Err(Failure::refused(
                                "cli-assembly-study-uq",
                                "non-finite shifted surface",
                            ));
                        }
                        ns.push((pt, y));
                    }
                    PropertyValue::Surface2D {
                        axes: axes.clone(),
                        axis_dims: *axis_dims,
                        samples: ns,
                        triangles: triangles.clone(),
                        dims: *dims,
                    }
                }
            };
        }
        cs.insert_claim(next)
            .map_err(|e| Failure::refused("cli-assembly-study-uq", format!("{e}")))?;
    }
    Ok(cs)
}

/// Extract a scalar QoI from evaluated probe series.
pub(super) fn extract_probe_qoi(
    probes: &[EvaluatedProbe],
    times_s: &[f64],
    probe_name: &str,
    stat: ProbeStatistic,
) -> Result<(f64, String)> {
    let p = probes
        .iter()
        .find(|p| p.name == probe_name)
        .ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-probe",
                format!("probe `{probe_name}` not found in assembly output"),
            )
        })?;
    if p.values.is_empty() {
        return Err(Failure::refused(
            "cli-assembly-study-probe",
            format!("probe `{probe_name}` produced zero samples"),
        ));
    }
    let val = match stat {
        ProbeStatistic::Final => *p.values.last().unwrap(),
        ProbeStatistic::Max => p.values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ProbeStatistic::Min => p.values.iter().copied().fold(f64::INFINITY, f64::min),
        ProbeStatistic::PeakToPeak => {
            let hi = p.values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lo = p.values.iter().copied().fold(f64::INFINITY, f64::min);
            hi - lo
        }
        ProbeStatistic::BeatFrequency => {
            let freq = estimate_zero_crossing_frequency(times_s, &p.values)?;
            return Ok((freq, "Hz".to_owned()));
        }
    };
    if !val.is_finite() {
        return Err(Failure::refused(
            "cli-assembly-study-probe",
            format!(
                "probe `{probe_name}` stat `{}` is non-finite",
                stat.as_str()
            ),
        ));
    }
    Ok((val, p.unit.clone()))
}

/// Estimate oscillation frequency [Hz] from linear-interpolated zero crossings
/// of a uniformly or monotonically sampled series.
fn estimate_zero_crossing_frequency(times_s: &[f64], values: &[f64]) -> Result<f64> {
    let n = values.len();
    if n < 3 {
        return Err(Failure::refused(
            "cli-assembly-study-probe",
            "beat-frequency requires at least 3 time samples",
        ));
    }
    let mut crossings = Vec::new();
    for i in 0..(n - 1) {
        let (y0, y1) = (values[i], values[i + 1]);
        if !y0.is_finite() || !y1.is_finite() {
            continue;
        }
        if (y0 < 0.0 && y1 >= 0.0) || (y0 > 0.0 && y1 <= 0.0) {
            let t0 = times_s.get(i).copied().unwrap_or(i as f64);
            let t1 = times_s.get(i + 1).copied().unwrap_or((i + 1) as f64);
            let frac = (-y0) / (y1 - y0);
            crossings.push(t0 + frac * (t1 - t0));
        }
    }
    if crossings.len() < 2 {
        return Err(Failure::refused(
            "cli-assembly-study-probe",
            format!(
                "beat-frequency requires at least 2 zero crossings (found {})",
                crossings.len()
            ),
        ));
    }
    let span = crossings.last().unwrap() - crossings.first().unwrap();
    let half_cycles = (crossings.len() - 1) as f64;
    if !(span > 0.0 && span.is_finite()) {
        return Err(Failure::refused(
            "cli-assembly-study-probe",
            "beat-frequency zero crossings had non-positive span",
        ));
    }
    Ok(0.5 * half_cycles / span)
}

/// Transform raw objective QoI `q` into the scalar minimization objective `J(q)`
/// and return `(J, dJ/dq)`.
pub(super) fn scalarize_objective(obj: &ObjectiveSpec, q: f64) -> (f64, f64) {
    match obj.sense {
        ObjectiveSense::Minimize => (q, 1.0),
        ObjectiveSense::Maximize => (-q, -1.0),
        ObjectiveSense::Target => {
            let t = obj.target.map_or(0.0, |v| v.value);
            let err = q - t;
            (0.5 * err * err, err)
        }
    }
}

/// Signed constraint residual `g(x) <= 0` when feasible; positive when violated.
pub(super) fn constraint_residual(c: &ConstraintSpec, q: f64) -> f64 {
    match c.relation {
        RequirementRelation::AtMost => q - c.limit.value,
        RequirementRelation::AtLeast => c.limit.value - q,
    }
}

/// Run the full assembly at `(x, discrete)` and evaluate objective + constraints.
pub(super) fn evaluate_design_point(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
) -> Result<(DesignEvalPoint, AdmittedAssembly, StudyEvalOutcome)> {
    let asm = materialize_assembly(study, x, discrete, &BTreeMap::new())?;
    let outcome = evaluate_admitted_assembly(&asm, study.spec.analysis)
        .map_err(|e| Failure::refused(e.code, e.what))?;
    let obj = study.spec.objective.as_ref().ok_or_else(|| {
        Failure::refused("cli-assembly-study-eval", "design study missing objective")
    })?;
    let (raw_qoi, obj_unit) = extract_probe_qoi(
        &outcome.probes,
        &outcome.trace.times_s,
        &obj.probe,
        obj.stat,
    )?;
    verify_runtime_unit_matches(
        "objective",
        &obj.probe,
        obj.stat,
        &obj.resolved_unit,
        obj.resolved_dims,
        &obj_unit,
    )?;
    let (scalar_objective, _) = scalarize_objective(obj, raw_qoi);

    let mut c_vals = Vec::with_capacity(study.spec.constraints.len());
    let mut c_units = Vec::with_capacity(study.spec.constraints.len());
    let mut c_viols = Vec::with_capacity(study.spec.constraints.len());
    let mut max_viol = 0.0_f64;
    for c in &study.spec.constraints {
        let (v, u) =
            extract_probe_qoi(&outcome.probes, &outcome.trace.times_s, &c.probe, c.stat)?;
        let role = format!("constraint `{}`", c.name);
        verify_runtime_unit_matches(
            &role,
            &c.probe,
            c.stat,
            &c.resolved_unit,
            c.resolved_dims,
            &u,
        )?;
        let g = constraint_residual(c, v);
        c_vals.push(v);
        c_units.push(u);
        c_viols.push(g);
        max_viol = max_viol.max(g.max(0.0));
    }
    let pt = DesignEvalPoint {
        x: x.to_vec(),
        discrete: discrete.to_vec(),
        raw_objective_qoi: raw_qoi,
        objective_unit: obj_unit,
        scalar_objective,
        constraint_values: c_vals,
        constraint_units: c_units,
        constraint_violations: c_viols,
        max_violation: max_viol,
        feasible: max_viol <= study.spec.optimizer.kkt_tol.max(1.0e-12),
        energy_residual_j: outcome.energy_residual_j,
        steps: outcome.steps,
        plan_hash: outcome.plan_hash.clone(),
    };
    Ok((pt, asm, outcome))
}

/// Evaluate the full eight-term QoI uncertainty budget at an optimum assembly.
pub(super) fn evaluate_optimum_verdict_table(
    asm: &AdmittedAssembly,
    analysis: fs_fsim::codec::AssemblyAnalysisMode,
    eval: &StudyEvalOutcome,
    consumed_wall_s: f64,
) -> Result<Option<(EvaluatedQoiBudget, String)>> {
    assess_admitted_optimum_budget(asm, analysis, eval, consumed_wall_s)
        .map_err(|e| Failure::refused(e.code, e.what))
}

/// Discover all material-card claims with declared positive uncertainty consumed
/// by the nominal assembly (used when `:propagate-cards true` in uncertainty studies).
pub(super) fn discover_card_uncertainties(
    study: &AdmittedStudy,
) -> Result<Vec<CardUncertaintyParam>> {
    discover_card_uncertainties_from_assembly(&study.base_assembly)
}

/// Discover uncertain material-card claims directly from an admitted base assembly
/// (shared between preflight admission and UQ execution).
pub(super) fn discover_card_uncertainties_from_assembly(
    base: &AdmittedAssembly,
) -> Result<Vec<CardUncertaintyParam>> {
    let lowered = crate::assembly_run::lowering_registry_for(
        base.precision,
        fs_system::FidelitySelectionPolicy::FirstRegistered,
    )
    .lower(&base.draft, &base.card_store)
        .map_err(|e| {
            Failure::refused(
                "cli-assembly-study-uq",
                format!("nominal lower failed: {e}"),
            )
        })?;
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for comp in &lowered.receipt.components {
        for ps in &comp.parameter_sources {
            let fs_system::ParameterSource::MatDbClaim {
                card_hash,
                property,
                selected_claim,
                ..
            } = &ps.source
            else {
                continue;
            };
            let cid = ClaimId(*selected_claim);
            if !seen.insert((*card_hash, cid)) {
                continue;
            }
            let Some(card) = base.card_store.material(card_hash) else {
                continue;
            };
            let Some(claim) = card.claims().claim(cid) else {
                continue;
            };
            let nom = ps.value;
            let hw = match claim.uncertainty {
                UncertaintyModel::HalfWidth { half_width, .. } if half_width > 0.0 => half_width,
                UncertaintyModel::RelativeHalfWidth { fraction, .. } if fraction > 0.0 => {
                    nom.abs() * fraction
                }
                _ => continue,
            };
            if hw.is_finite() && hw > 0.0 {
                let unit = fs_fsim::dims_to_unit(ps.dims).unwrap_or("1").to_owned();
                out.push(CardUncertaintyParam {
                    name: format!("card.{}.{}", comp.part_name, property),
                    card_hash: *card_hash,
                    claim_id: cid,
                    nominal: nom,
                    half_width: hw,
                    unit,
                });
            }
        }
    }
    Ok(out)
}

/// Evaluate a single UQ sample point `(x_cont, card_deltas)` and return the target
/// probe QoI scalar plus kernel energy residual.
pub(super) fn evaluate_uq_sample(
    study: &AdmittedStudy,
    x_cont: &[f64],
    card_edits: &BTreeMap<(ContentHash, ClaimId), f64>,
    probe: &str,
    stat: ProbeStatistic,
) -> Result<(f64, String, Option<f64>)> {
    let asm = materialize_assembly(study, x_cont, &[], card_edits)?;
    let outcome = evaluate_admitted_assembly(&asm, study.spec.analysis)
        .map_err(|e| Failure::refused(e.code, e.what))?;
    let (val, unit) = extract_probe_qoi(&outcome.probes, &outcome.trace.times_s, probe, stat)?;
    if let Some(uq) = study.spec.uncertainty.as_ref()
        && uq.probe == probe
        && uq.stat == stat
    {
        verify_runtime_unit_matches(
            "uncertainty",
            probe,
            stat,
            &uq.resolved_unit,
            uq.resolved_dims,
            &unit,
        )?;
    }
    Ok((val, unit, outcome.energy_residual_j))
}
