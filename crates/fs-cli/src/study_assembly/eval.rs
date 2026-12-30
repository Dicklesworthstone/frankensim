//! Assembly parameter mutation, kernel evaluation via `assembly_run`, probe QoI
//! extraction, card-uncertainty extraction, and optimum 8-term verdict budgets.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use fs_blake3::ContentHash;
use fs_evidence::uncertainty::RequirementRelation;
use fs_fsim::codec::{AdmittedAssembly, AssemblyRequirement, ProbeStat};
use fs_matdb::{ClaimId, ClaimSet, MaterialCard, NormalizedMaterialCardPack, PropertyValue};
use fs_qty::{Dims, QtyAny};
use fs_scenario::Scenario;
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftGeometrySource, DraftInitialState, PrimitiveShape, TimeHistory,
};

use super::spec::{
    AdmittedStudy, ConstraintSpec, Failure, ObjectiveSense, ObjectiveSpec, OperatingScenarioSpec,
    ProbeStatistic, Result, VarTarget, verify_runtime_unit_matches,
};
use crate::assembly_run::budget::{BudgetEvalOut, worst_of_cases};
use crate::assembly_run::report::{EntitySample, at_declared_rate, plan_step_s};
use crate::assembly_run::{
    MidSolveEvalResult, StudyEvalOutcome, assess_admitted_optimum_budget,
    evaluate_admitted_assembly, evaluate_admitted_assembly_interruptible,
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

/// Per-scenario evaluation summary recorded for multi-scenario operating-envelope
/// robust design sweeps / optimization (`f85xj.6.14.2`).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ScenarioEvalSummary {
    pub(super) name: String,
    pub(super) steps: usize,
    pub(super) unknowns: usize,
    pub(super) raw_objective_qoi: f64,
    pub(super) scalar_objective: f64,
    pub(super) max_violation: f64,
    pub(super) feasible: bool,
}

/// Complete single-point design evaluation output.
#[derive(Debug, Clone, PartialEq)]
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
    /// Binding worst-case operating scenario name when `(scenario ...)` clauses are declared.
    pub(super) worst_scenario: Option<String>,
    /// Per-scenario evaluation breakdown in declared scenario order (empty when nominal-only).
    pub(super) scenario_results: Vec<ScenarioEvalSummary>,
}

impl DesignEvalPoint {
    /// The binding scenario supplies the decision artifact, not the work
    /// of the other scenarios. Price every step on its actual grid.
    pub(super) fn unknown_steps(&self, nominal_unknowns: usize) -> u64 {
        if self.scenario_results.is_empty() {
            return (self.steps as u64).saturating_mul(nominal_unknowns as u64);
        }
        self.scenario_results.iter().fold(0u64, |sum, s| {
            sum.saturating_add((s.steps as u64).saturating_mul(s.unknowns as u64))
        })
    }
}

/// Validate that every declared operating scenario override addresses an existing
/// base-assembly target with matching SI dimensions before any solve runs.
pub(super) fn validate_scenario_overrides(
    base: &AdmittedAssembly,
    scenarios: &[OperatingScenarioSpec],
) -> Result<()> {
    for sc in scenarios {
        let mut inp = base.draft.input().clone();
        for ov in &sc.overrides {
            apply_var_target_mutation(
                &mut inp,
                &ov.target,
                ov.value,
                &format!("scenario `{}`", sc.name),
            )?;
        }
        let scen = Scenario::new(&base.name, base.seed, inp.environment.base.clone());
        DraftAssembly::admit(inp, &scen).map_err(|e| {
            Failure::refused(
                "cli-assembly-study-admit",
                format!(
                    "operating scenario `{}` fails assembly admission: {e}",
                    sc.name
                ),
            )
        })?;
    }
    Ok(())
}

/// Apply one typed continuous parameter mutation to a cloned `DraftAssemblyInput`.
fn apply_var_target_mutation(
    inp: &mut fs_scenario::assembly::draft::DraftAssemblyInput,
    target: &VarTarget,
    qty: QtyAny,
    label: &str,
) -> Result<()> {
    let val = qty.value;
    if !val.is_finite() {
        return Err(Failure::refused(
            "cli-assembly-study-eval",
            format!("{label} received non-finite value {val}"),
        ));
    }
    match target {
        VarTarget::Source { name } => {
            let src = inp
                .sources
                .iter_mut()
                .find(|s| s.name == *name)
                .ok_or_else(|| {
                    Failure::refused(
                        "cli-assembly-study-eval",
                        format!("{label} references unknown source `{name}`"),
                    )
                })?;
            match &mut src.history {
                TimeHistory::Constant(q) => {
                    if q.dims != qty.dims {
                        return Err(Failure::refused(
                            "cli-assembly-study-eval",
                            format!("{label} dimensions do not match source `{name}`"),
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
                        format!("{label} references unknown part `{part}`"),
                    )
                })?;
            if !(val > 0.0) {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("geometry target on {label} must be positive (got {val})"),
                ));
            }
            apply_geometry_field(&mut p.geometry, field, qty, label)?;
        }
        VarTarget::Joint { name, field } => {
            let j = inp
                .joints
                .iter_mut()
                .find(|j| j.name == *name)
                .ok_or_else(|| {
                    Failure::refused(
                        "cli-assembly-study-eval",
                        format!("{label} references unknown joint `{name}`"),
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
                            format!("{label} dimensions do not match joint `{name}` stiffness"),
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
                            format!("{label} dimensions do not match joint `{name}` damping"),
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
                        format!("{label} references unknown part `{part}`"),
                    )
                })?;
            let init = p.initial.get_or_insert_with(default_initial_state);
            apply_initial_field(init, field, qty, label)?;
        }
        VarTarget::Card { .. } => {
            return Err(Failure::refused(
                "cli-assembly-study-eval",
                format!("card target cannot be mutated continuously on {label}"),
            ));
        }
    }
    Ok(())
}

/// Build a mutated `AdmittedAssembly` at continuous coordinates `x`, discrete
/// card indices `discrete`, and optional card-claim standardized shifts.
pub(super) fn materialize_assembly(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    card_edits: &BTreeMap<(ContentHash, ClaimId), f64>,
) -> Result<AdmittedAssembly> {
    materialize_assembly_for_scenario(study, x, discrete, card_edits, None)
}

/// Build a mutated `AdmittedAssembly` at `(x, discrete)` with optional operating
/// scenario overrides applied on top of the candidate design.
#[allow(clippy::too_many_lines)]
fn materialize_assembly_for_scenario(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    card_edits: &BTreeMap<(ContentHash, ClaimId), f64>,
    scenario: Option<&OperatingScenarioSpec>,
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
        let qty = QtyAny::new(val, var.initial.dims);
        apply_var_target_mutation(&mut inp, &var.target, qty, &format!("variable `{}`", var.name))?;
    }

    // 2b. Apply operating-envelope scenario overrides (if evaluating a declared scenario).
    if let Some(sc) = scenario {
        for ov in &sc.overrides {
            apply_var_target_mutation(
                &mut inp,
                &ov.target,
                ov.value,
                &format!("scenario `{}`", sc.name),
            )?;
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
    let assembly = AdmittedAssembly {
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
        joint_substitutes: base.joint_substitutes.clone(),
        resolved_options: base.resolved_options.clone(),
    };
    super::spec::check_trial_grid(study, &assembly)?;
    Ok(assembly)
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
    asm: &AdmittedAssembly,
    outcome: &StudyEvalOutcome,
    probe_name: &str,
    stat: ProbeStatistic,
) -> Result<(f64, String)> {
    let p = outcome
        .probes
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
            let input = asm.draft.input();
            let decl = input
                .probes
                .iter()
                .find(|d| d.name == probe_name)
                .ok_or_else(|| {
                    Failure::refused("cli-assembly-study-probe", "missing transient probe clock")
                })?;
            let steps = outcome.trace.times_s.as_slice();
            // Field and temperature probes keep a subset of the accepted
            // steps. Select their timestamps by the same rule as the values.
            let selected;
            let times_s = if p.kind == "microphone" {
                // The microphone emits after each complete decimation block,
                // with no t=0 reading or sample on a shortened final step.
                let rate_hz = decl.sample_rate.value.round();
                selected = (1..=p.values.len())
                    .map(|i| i as f64 / rate_hz)
                    .collect::<Vec<_>>();
                selected.as_slice()
            } else if p.values.len() == steps.len() {
                steps
            } else {
                selected = at_declared_rate(decl, steps, plan_step_s(&input.time_plan), steps)
                    .map_err(|e| Failure::refused(e.code, e.what))?;
                selected.as_slice()
            };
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
pub(super) fn estimate_zero_crossing_frequency(times_s: &[f64], values: &[f64]) -> Result<f64> {
    let n = values.len();
    if n < 3 || times_s.len() != n {
        return Err(Failure::refused(
            "cli-assembly-study-probe",
            "beat-frequency requires at least 3 samples with matching timestamps",
        ));
    }
    let mut crossings = Vec::new();
    for i in 0..(n - 1) {
        let (y0, y1) = (values[i], values[i + 1]);
        let (t0, t1) = (times_s[i], times_s[i + 1]);
        if !y0.is_finite() || !y1.is_finite() || !t0.is_finite() || !t1.is_finite() || t1 <= t0 {
            return Err(Failure::refused(
                "cli-assembly-study-probe",
                "beat-frequency requires finite samples and strictly increasing times",
            ));
        }
        if y0 == 0.0 {
            continue;
        }
        if y1 == 0.0 {
            // Count a zero plateau once, and only if the signal crosses
            // through it. A touch or an unbracketed endpoint is not a beat.
            if let Some(j) = (i + 2..n).find(|&j| values[j] != 0.0)
                && y0.is_sign_negative() != values[j].is_sign_negative()
            {
                crossings.push(t1.midpoint(times_s[j - 1]));
            }
        } else if y0.is_sign_negative() != y1.is_sign_negative() {
            let scale = y0.abs().max(y1.abs());
            let frac = (y0 / scale) / (y0 / scale - y1 / scale);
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
    let hz = 0.5 * half_cycles / span;
    if !(hz > 0.0 && hz.is_finite()) {
        return Err(Failure::refused(
            "cli-assembly-study-probe",
            "beat-frequency needs a positive finite rate between crossings",
        ));
    }
    Ok(hz)
}

#[test]
fn beat_frequency_requires_bracketed_crossings_and_matching_times() {
    let hz = estimate_zero_crossing_frequency;
    let t = [0.0, 0.125, 0.375, 0.5, 0.75, 0.875];
    assert_eq!(hz(&t, &[1., 0., 0., -1., 0., 1.]).unwrap(), 1.0);
    assert!(hz(&t, &[1., 0., 1., 0., 1., 0.]).is_err());
    assert!(hz(&t[..3], &[-1., 1., -1., 1.]).is_err());
    assert!(hz(&[0., 0., 1.], &[-1., 1., -1.]).is_err());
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

// A study constraint is a separate question even if its name or its probe
// matches a requirement on the base assembly. Use a disjoint id per slot.
pub(super) fn constraint_id(study: &AdmittedStudy, i: usize) -> String {
    let mut id = format!("study.{i}.{}", study.spec.constraints[i].name);
    while study.base_assembly.requirements.iter().any(|r| r.id == id) {
        id.push('_');
    }
    id
}

/// Evaluate one realized assembly (nominal or one operating scenario) and
/// extract objective + constraint values/residuals.
fn evaluate_single_design_realization(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    scenario: Option<&OperatingScenarioSpec>,
    gate: &std::sync::Arc<fs_exec::CancelGate>,
) -> Result<(DesignEvalPoint, AdmittedAssembly, StudyEvalOutcome)> {
    let mut asm = materialize_assembly_for_scenario(study, x, discrete, &BTreeMap::new(), scenario)?;
    let outcome = evaluate_admitted_assembly(&asm, study.spec.analysis, gate)
        .map_err(|e| Failure::refused(e.code, e.what))?;
    let obj = study.spec.objective.as_ref().ok_or_else(|| {
        Failure::refused("cli-assembly-study-eval", "design study missing objective")
    })?;
    let (raw_qoi, obj_unit) = extract_probe_qoi(&asm, &outcome, &obj.probe, obj.stat)?;
    verify_runtime_unit_matches(
        "objective",
        &obj.probe,
        obj.stat,
        &obj.resolved_unit,
        obj.resolved_dims,
        &obj_unit,
    )?;
    let (scalar_objective, _) = scalarize_objective(obj, raw_qoi);
    if !scalar_objective.is_finite() {
        return Err(Failure::refused(
            "cli-assembly-study-eval",
            format!(
                "objective on `{}` is outside the finite numeric range",
                obj.probe
            ),
        ));
    }

    let mut c_vals = Vec::with_capacity(study.spec.constraints.len());
    let mut c_units = Vec::with_capacity(study.spec.constraints.len());
    let mut c_viols = Vec::with_capacity(study.spec.constraints.len());
    let mut max_viol = 0.0_f64;
    for c in &study.spec.constraints {
        let (v, u) = extract_probe_qoi(&asm, &outcome, &c.probe, c.stat)?;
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
        if !g.is_finite() {
            return Err(Failure::refused(
                "cli-assembly-study-eval",
                format!("{role} residual is outside the finite numeric range"),
            ));
        }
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
        // KKT stopping tolerances cannot relax a physical requirement.
        feasible: max_viol == 0.0,
        energy_residual_j: outcome.energy_residual_j,
        steps: outcome.steps,
        plan_hash: outcome.plan_hash.clone(),
        worst_scenario: scenario.map(|s| s.name.clone()),
        scenario_results: Vec::new(),
    };
    // The winner's artifacts feed the same eight-term evaluator as "run".
    // Attach the questions after the solve, so no new physical trials are
    // introduced during search. Unsupported reductions stay unassessed.
    for (i, c) in study.spec.constraints.iter().enumerate() {
        let stat = match c.stat {
            ProbeStatistic::Final => ProbeStat::Final,
            ProbeStatistic::Min => ProbeStat::Min,
            ProbeStatistic::Max => ProbeStat::Max,
            ProbeStatistic::PeakToPeak | ProbeStatistic::BeatFrequency => continue,
        };
        asm.requirements.push(AssemblyRequirement {
            id: constraint_id(study, i),
            analysis: Some(study.spec.analysis),
            probe: c.probe.clone(),
            stat,
            relation: c.relation,
            limit: c.limit,
        });
    }
    Ok((pt, asm, outcome))
}

/// Run the full assembly at `(x, discrete)` across either the single nominal
/// operating point or all declared operating-envelope `(scenario ...)` points,
/// aggregating worst-case robust objective and constraint margins and returning
/// the binding worst-case scenario's assembly + outcome for downstream 8-term
/// `DecisionAssessment` and `GoodhartGuard` auditing (`f85xj.6.14.2`).
pub(super) fn evaluate_design_point(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    gate: &std::sync::Arc<fs_exec::CancelGate>,
) -> Result<(DesignEvalPoint, AdmittedAssembly, StudyEvalOutcome)> {
    if study.spec.scenarios.is_empty() {
        return evaluate_single_design_realization(study, x, discrete, None, gate);
    }

    let m = study.spec.constraints.len();
    let mut worst_c_vals = vec![0.0_f64; m];
    let mut worst_c_units = Vec::with_capacity(m);
    let mut worst_c_viols = vec![f64::NEG_INFINITY; m];
    let mut worst_scalar_obj = f64::NEG_INFINITY;
    let mut worst_raw_qoi = 0.0_f64;
    let mut worst_max_viol = 0.0_f64;
    let mut worst_energy: Option<f64> = None;
    let mut total_steps = 0usize;
    let mut summaries = Vec::with_capacity(study.spec.scenarios.len());
    let mut binding: Option<(String, f64, f64, AdmittedAssembly, StudyEvalOutcome, String)> = None;
    let mut obj_unit = String::new();

    for sc in &study.spec.scenarios {
        let (pt, asm, outcome) =
            evaluate_single_design_realization(study, x, discrete, Some(sc), gate)?;
        if obj_unit.is_empty() {
            obj_unit.clone_from(&pt.objective_unit);
        }
        if worst_c_units.is_empty() {
            worst_c_units.clone_from(&pt.constraint_units);
        }
        for k in 0..m {
            if pt.constraint_violations[k] > worst_c_viols[k] {
                worst_c_viols[k] = pt.constraint_violations[k];
                worst_c_vals[k] = pt.constraint_values[k];
            }
        }
        if pt.scalar_objective > worst_scalar_obj {
            worst_scalar_obj = pt.scalar_objective;
            worst_raw_qoi = pt.raw_objective_qoi;
        }
        worst_max_viol = worst_max_viol.max(pt.max_violation);
        if let Some(e) = pt.energy_residual_j {
            worst_energy = Some(worst_energy.map_or(e, |prev| prev.max(e)));
        }
        total_steps = total_steps.saturating_add(pt.steps);
        summaries.push(ScenarioEvalSummary {
            name: sc.name.clone(),
            steps: pt.steps,
            unknowns: outcome.unknowns,
            raw_objective_qoi: pt.raw_objective_qoi,
            scalar_objective: pt.scalar_objective,
            max_violation: pt.max_violation,
            feasible: pt.feasible,
        });

        let replace_binding = match &binding {
            None => true,
            Some((_, prev_viol, prev_obj, _, _, _)) => {
                pt.max_violation > *prev_viol
                    || (pt.max_violation == *prev_viol && pt.scalar_objective > *prev_obj)
            }
        };
        if replace_binding {
            binding = Some((
                sc.name.clone(),
                pt.max_violation,
                pt.scalar_objective,
                asm,
                outcome,
                pt.plan_hash,
            ));
        }
    }

    let (worst_name, _, _, binding_asm, binding_outcome, binding_plan_hash) =
        binding.expect("non-empty scenarios produced at least one realization");
    let agg = DesignEvalPoint {
        x: x.to_vec(),
        discrete: discrete.to_vec(),
        raw_objective_qoi: worst_raw_qoi,
        objective_unit: obj_unit,
        scalar_objective: worst_scalar_obj,
        constraint_values: worst_c_vals,
        constraint_units: worst_c_units,
        constraint_violations: worst_c_viols,
        max_violation: worst_max_viol,
        feasible: worst_max_viol == 0.0,
        energy_residual_j: worst_energy,
        steps: total_steps,
        plan_hash: binding_plan_hash,
        worst_scenario: Some(worst_name),
        scenario_results: summaries,
    };
    Ok((agg, binding_asm, binding_outcome))
}

/// Resolution override applied on top of a materialized assembly for
/// multifidelity coarse-to-fine candidate racing (`3gc12.29.13`).
#[derive(Debug, Clone, PartialEq)]
pub(super) enum ResolutionOverride {
    /// Use the study's declared fine resolution verbatim.
    DeclaredFine,
    /// Coarsen/override voxel CHT grid counts `(nx, ny-fluid, ny-solid, nz)` and optional `dt_s`.
    VoxelGrid {
        nx: usize,
        ny_fluid: usize,
        ny_solid: usize,
        nz: usize,
        dt_s: Option<f64>,
    },
    /// Coarsen/override fixed transient time step `dt_s` (scaling probe sample rates to stay <= 1/dt).
    TimeStep { dt_s: f64 },
}

/// Outcome of evaluating one candidate at a chosen resolution rung with live
/// mid-solve `Cx` cancellation support.
pub(super) enum ResolutionEvalOutcome {
    /// Rung evaluation finished cleanly.
    Completed {
        point: DesignEvalPoint,
        artifacts: Option<(AdmittedAssembly, StudyEvalOutcome)>,
        unknowns: usize,
    },
    /// Evaluation was cancelled through `Cx` before or during stepping.
    Cancelled {
        steps: usize,
        unknowns: usize,
        unknown_steps: u64,
        detail: String,
    },
}

/// Clone an [`AdmittedAssembly`] replacing only its admitted `DraftAssembly`.
pub(super) fn clone_admitted_with_draft(
    asm: &AdmittedAssembly,
    draft: DraftAssembly,
) -> AdmittedAssembly {
    AdmittedAssembly {
        canonical_source: asm.canonical_source.clone(),
        source_hash: asm.source_hash,
        name: asm.name.clone(),
        seed: asm.seed,
        constellation: asm.constellation.clone(),
        workspace: asm.workspace.clone(),
        wall_budget_s: asm.wall_budget_s,
        mem_budget_bytes: asm.mem_budget_bytes,
        cores: asm.cores,
        granted_ops: asm.granted_ops.clone(),
        draft,
        card_store: asm.card_store.clone(),
        entity_names: asm.entity_names.clone(),
        harmonic_frequencies_hz: asm.harmonic_frequencies_hz.clone(),
        modal_max_modes: asm.modal_max_modes,
        requirements: asm.requirements.clone(),
        envelopes: asm.envelopes.clone(),
        precision: asm.precision,
        literal_warnings: asm.literal_warnings.clone(),
        joint_substitutes: asm.joint_substitutes.clone(),
        resolved_options: asm.resolved_options.clone(),
    }
}

/// Apply a [`ResolutionOverride`] cleanly onto an already-materialized assembly,
/// re-admitting the mutated `DraftAssembly` so every physics invariant holds.
pub(super) fn apply_resolution_override(
    asm: &AdmittedAssembly,
    override_spec: &ResolutionOverride,
) -> Result<AdmittedAssembly> {
    let mut inp = asm.draft.input().clone();
    let set_dt = |inp: &mut fs_scenario::assembly::draft::DraftAssemblyInput, dt_s: f64| {
        if let fs_scenario::assembly::draft::StepPolicy::Fixed { dt } = &mut inp.time_plan.step_policy
        {
            dt.value = dt_s;
        }
        let max_rate = 1.0 / dt_s;
        if inp.time_plan.default_sample_rate.value > max_rate * (1.0 + 1e-9) {
            inp.time_plan.default_sample_rate.value = max_rate;
        }
        for p in &mut inp.probes {
            if p.sample_rate.value > max_rate * (1.0 + 1e-9) {
                p.sample_rate.value = max_rate;
            }
        }
    };
    match override_spec {
        ResolutionOverride::DeclaredFine => {}
        ResolutionOverride::VoxelGrid {
            nx,
            ny_fluid,
            ny_solid,
            nz,
            dt_s,
        } => {
            for src in &mut inp.sources {
                let port_name = match &src.target {
                    fs_scenario::assembly::draft::SourceTarget::Port { port, .. } => port.as_str(),
                    _ => "",
                };
                let target_val = match port_name {
                    "nx" => Some(*nx as f64),
                    "ny-fluid" => Some(*ny_fluid as f64),
                    "ny-solid" => Some(*ny_solid as f64),
                    "nz" => Some(*nz as f64),
                    _ => None,
                };
                if let Some(v) = target_val
                    && let TimeHistory::Constant(q) = &mut src.history
                {
                    q.value = v;
                }
            }
            if let Some(dt_val) = dt_s {
                set_dt(&mut inp, *dt_val);
            }
        }
        ResolutionOverride::TimeStep { dt_s } => {
            set_dt(&mut inp, *dt_s);
        }
    }
    let scen = Scenario::new(&asm.name, asm.seed, inp.environment.base.clone());
    let draft = DraftAssembly::admit(inp, &scen).map_err(|e| {
        Failure::refused(
            "cli-assembly-study-eval",
            format!("resolution override failed admission: {e}"),
        )
    })?;
    Ok(clone_admitted_with_draft(asm, draft))
}

/// Evaluate one design point `(x, discrete)` at the specified [`ResolutionOverride`]
/// with optional per-step mid-solve `Cx` cancellation observer.
pub(super) fn evaluate_design_at_resolution(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    override_spec: &ResolutionOverride,
    gate: &std::sync::Arc<fs_exec::CancelGate>,
    mut step_observer: Option<
        &mut dyn FnMut(&[f64], &BTreeMap<String, Vec<EntitySample>>, &fs_exec::CancelGate),
    >,
) -> Result<ResolutionEvalOutcome> {
    if study.spec.scenarios.is_empty() {
        let base_asm =
            materialize_assembly_for_scenario(study, x, discrete, &BTreeMap::new(), None)?;
        let mut asm = apply_resolution_override(&base_asm, override_spec)?;
        let outcome = match evaluate_admitted_assembly_interruptible(
            &asm,
            study.spec.analysis,
            gate,
            step_observer,
        )
        .map_err(|e| Failure::refused(e.code, e.what))?
        {
            MidSolveEvalResult::Completed(out) => out,
            MidSolveEvalResult::Cancelled {
                steps,
                unknowns,
                detail,
            } => {
                return Ok(ResolutionEvalOutcome::Cancelled {
                    steps,
                    unknowns,
                    unknown_steps: (steps as u64).saturating_mul(unknowns as u64),
                    detail,
                });
            }
        };
        let unknowns = outcome.unknowns;
        let pt = build_design_point_from_outcome(study, &mut asm, &outcome, x, discrete, None)?;
        return Ok(ResolutionEvalOutcome::Completed {
            point: pt,
            artifacts: Some((asm, outcome)),
            unknowns,
        });
    }

    let m = study.spec.constraints.len();
    let mut worst_c_vals = vec![0.0_f64; m];
    let mut worst_c_units = Vec::with_capacity(m);
    let mut worst_c_viols = vec![f64::NEG_INFINITY; m];
    let mut worst_scalar_obj = f64::NEG_INFINITY;
    let mut worst_raw_qoi = 0.0_f64;
    let mut worst_max_viol = 0.0_f64;
    let mut worst_energy: Option<f64> = None;
    let mut total_steps = 0usize;
    let mut max_unknowns = 1usize;
    let mut total_unknown_steps = 0_u64;
    let mut summaries = Vec::with_capacity(study.spec.scenarios.len());
    let mut binding: Option<(String, f64, f64, AdmittedAssembly, StudyEvalOutcome, String)> = None;
    let mut obj_unit = String::new();

    for sc in &study.spec.scenarios {
        let base_asm =
            materialize_assembly_for_scenario(study, x, discrete, &BTreeMap::new(), Some(sc))?;
        let mut asm = apply_resolution_override(&base_asm, override_spec)?;
        let obs_opt: Option<
            &mut dyn FnMut(&[f64], &BTreeMap<String, Vec<EntitySample>>, &fs_exec::CancelGate),
        > = match step_observer {
            Some(ref mut f) => Some(&mut **f),
            None => None,
        };
        let outcome = match evaluate_admitted_assembly_interruptible(
            &asm,
            study.spec.analysis,
            gate,
            obs_opt,
        )
        .map_err(|e| Failure::refused(e.code, e.what))?
        {
            MidSolveEvalResult::Completed(out) => out,
            MidSolveEvalResult::Cancelled {
                steps,
                unknowns,
                detail,
            } => {
                return Ok(ResolutionEvalOutcome::Cancelled {
                    steps: total_steps.saturating_add(steps),
                    unknowns: max_unknowns.max(unknowns),
                    unknown_steps: total_unknown_steps
                        .saturating_add((steps as u64).saturating_mul(unknowns as u64)),
                    detail,
                });
            }
        };
        max_unknowns = max_unknowns.max(outcome.unknowns);
        let pt =
            build_design_point_from_outcome(study, &mut asm, &outcome, x, discrete, Some(sc))?;
        if obj_unit.is_empty() {
            obj_unit.clone_from(&pt.objective_unit);
        }
        if worst_c_units.is_empty() {
            worst_c_units.clone_from(&pt.constraint_units);
        }
        for k in 0..m {
            if pt.constraint_violations[k] > worst_c_viols[k] {
                worst_c_viols[k] = pt.constraint_violations[k];
                worst_c_vals[k] = pt.constraint_values[k];
            }
        }
        if pt.scalar_objective > worst_scalar_obj {
            worst_scalar_obj = pt.scalar_objective;
            worst_raw_qoi = pt.raw_objective_qoi;
        }
        worst_max_viol = worst_max_viol.max(pt.max_violation);
        if let Some(e) = pt.energy_residual_j {
            worst_energy = Some(worst_energy.map_or(e, |prev| prev.max(e)));
        }
        total_steps = total_steps.saturating_add(pt.steps);
        total_unknown_steps = total_unknown_steps.saturating_add(pt.unknown_steps(outcome.unknowns));
        summaries.push(ScenarioEvalSummary {
            name: sc.name.clone(),
            steps: pt.steps,
            unknowns: outcome.unknowns,
            raw_objective_qoi: pt.raw_objective_qoi,
            scalar_objective: pt.scalar_objective,
            max_violation: pt.max_violation,
            feasible: pt.feasible,
        });
        let replace_binding = match &binding {
            None => true,
            Some((_, prev_viol, prev_obj, _, _, _)) => {
                pt.max_violation > *prev_viol
                    || (pt.max_violation == *prev_viol && pt.scalar_objective > *prev_obj)
            }
        };
        if replace_binding {
            binding = Some((
                sc.name.clone(),
                pt.max_violation,
                pt.scalar_objective,
                asm,
                outcome,
                pt.plan_hash,
            ));
        }
    }
    let (worst_name, _, _, binding_asm, binding_outcome, binding_plan_hash) =
        binding.expect("non-empty scenarios produced at least one realization");
    let agg = DesignEvalPoint {
        x: x.to_vec(),
        discrete: discrete.to_vec(),
        raw_objective_qoi: worst_raw_qoi,
        objective_unit: obj_unit,
        scalar_objective: worst_scalar_obj,
        constraint_values: worst_c_vals,
        constraint_units: worst_c_units,
        constraint_violations: worst_c_viols,
        max_violation: worst_max_viol,
        feasible: worst_max_viol == 0.0,
        energy_residual_j: worst_energy,
        steps: total_steps,
        plan_hash: binding_plan_hash,
        worst_scenario: Some(worst_name),
        scenario_results: summaries,
    };
    Ok(ResolutionEvalOutcome::Completed {
        point: agg,
        artifacts: Some((binding_asm, binding_outcome)),
        unknowns: max_unknowns,
    })
}

fn build_design_point_from_outcome(
    study: &AdmittedStudy,
    asm: &mut AdmittedAssembly,
    outcome: &StudyEvalOutcome,
    x: &[f64],
    discrete: &[usize],
    scenario: Option<&OperatingScenarioSpec>,
) -> Result<DesignEvalPoint> {
    let obj = study.spec.objective.as_ref().ok_or_else(|| {
        Failure::refused("cli-assembly-study-eval", "design study missing objective")
    })?;
    let (raw_qoi, obj_unit) = extract_probe_qoi(asm, outcome, &obj.probe, obj.stat)?;
    verify_runtime_unit_matches(
        "objective",
        &obj.probe,
        obj.stat,
        &obj.resolved_unit,
        obj.resolved_dims,
        &obj_unit,
    )?;
    let (scalar_objective, _) = scalarize_objective(obj, raw_qoi);
    if !scalar_objective.is_finite() {
        return Err(Failure::refused(
            "cli-assembly-study-eval",
            format!(
                "objective on `{}` is outside the finite numeric range",
                obj.probe
            ),
        ));
    }

    let mut c_vals = Vec::with_capacity(study.spec.constraints.len());
    let mut c_units = Vec::with_capacity(study.spec.constraints.len());
    let mut c_viols = Vec::with_capacity(study.spec.constraints.len());
    let mut max_viol = 0.0_f64;
    for c in &study.spec.constraints {
        let (v, u) = extract_probe_qoi(asm, outcome, &c.probe, c.stat)?;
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
        if !g.is_finite() {
            return Err(Failure::refused(
                "cli-assembly-study-eval",
                format!("{role} residual is outside the finite numeric range"),
            ));
        }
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
        feasible: max_viol == 0.0,
        energy_residual_j: outcome.energy_residual_j,
        steps: outcome.steps,
        plan_hash: outcome.plan_hash.clone(),
        worst_scenario: scenario.map(|s| s.name.clone()),
        scenario_results: Vec::new(),
    };
    for (i, c) in study.spec.constraints.iter().enumerate() {
        let stat = match c.stat {
            ProbeStatistic::Final => ProbeStat::Final,
            ProbeStatistic::Min => ProbeStat::Min,
            ProbeStatistic::Max => ProbeStat::Max,
            ProbeStatistic::PeakToPeak | ProbeStatistic::BeatFrequency => continue,
        };
        asm.requirements.push(AssemblyRequirement {
            id: constraint_id(study, i),
            analysis: Some(study.spec.analysis),
            probe: c.probe.clone(),
            stat,
            relation: c.relation,
            limit: c.limit,
        });
    }
    Ok(pt)
}

/// Evaluate the full eight-term QoI uncertainty budget at an accepted design.
///
/// `asm` and `eval` are the solve that the search kept: with several operating cases, the one that is
/// worst for the goal. Another case can be worse for a limit, so every case is solved and assessed
/// with its own errors, and each limit is answered by the case that is worst for it. `None` when the
/// time of the study ends first: a table that lacks a case would read as one of all of them.
pub(super) fn evaluate_optimum_verdict_table(
    study: &AdmittedStudy,
    best: &DesignEvalPoint,
    asm: &AdmittedAssembly,
    eval: &StudyEvalOutcome,
    gate: &std::sync::Arc<fs_exec::CancelGate>,
    consumed_wall_s: f64,
) -> Result<Option<BudgetEvalOut>> {
    let start = Instant::now();
    let assess = |asm: &AdmittedAssembly, eval: &StudyEvalOutcome, spent: f64| {
        assess_admitted_optimum_budget(asm, study.spec.analysis, eval, spent)
    };
    if study.spec.scenarios.is_empty() {
        return assess(asm, eval, consumed_wall_s).map_err(|e| Failure::refused(e.code, e.what));
    }
    let mut tables = Vec::with_capacity(study.spec.scenarios.len());
    for case in &study.spec.scenarios {
        let solved = if best.worst_scenario.as_ref() == Some(&case.name) {
            None
        } else {
            let (_, asm, eval) = evaluate_single_design_realization(
                study,
                &best.x,
                &best.discrete,
                Some(case),
                gate,
            )?;
            Some((asm, eval))
        };
        let (asm, eval) = solved.as_ref().map_or((asm, eval), |(a, e)| (a, e));
        let spent = consumed_wall_s + start.elapsed().as_secs_f64();
        if spent >= study.effective_wall_budget_s {
            return Ok(None);
        }
        let table = assess(asm, eval, spent).map_err(|e| {
            Failure::refused(e.code, format!("in the case `{}`: {}", case.name, e.what))
        })?;
        let Some(table) = table else {
            return Ok(None);
        };
        tables.push((case.name.as_str(), table));
    }
    worst_of_cases(&tables)
        .map(Some)
        .map_err(|e| Failure::refused(e.code, e.what))
}

/// Discover the nominal lowering's uncertain material-card claims once at admission.
pub(super) fn discover_card_uncertainties_from_assembly(
    base: &AdmittedAssembly,
    components: &[fs_system::ComponentLoweringReceipt],
) -> Result<Vec<CardUncertaintyParam>> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for comp in components {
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
            let Some(hw) = claim.uncertainty.half_width_at(nom) else {
                continue;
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
    gate: &std::sync::Arc<fs_exec::CancelGate>,
) -> Result<(f64, String, Option<f64>)> {
    let asm = materialize_assembly(study, x_cont, &[], card_edits)?;
    let outcome = evaluate_admitted_assembly(&asm, study.spec.analysis, gate)
        .map_err(|e| Failure::refused(e.code, e.what))?;
    let (val, unit) = extract_probe_qoi(&asm, &outcome, probe, stat)?;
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
