//! Exact reverse-mode discrete adjoint sensitivities and mandatory
//! `fs_adjoint::verify::verify_gradient` verification gate (`3gc12.11.12`).

use std::collections::{BTreeMap, BTreeSet};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::codec::{AdmittedAssembly, AssemblyAnalysisMode};
use fs_gas::component::ClosedGasParcel;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, PrimitiveShape, ProbeKind, SourceTarget, StepPolicy,
};
use fs_system::elements::Motion;
use fs_system::{
    AnalysisError, AnalysisKind, LoweredSystem, NodeId, SensitivityConfig, StateMap, StepObjective,
    System,
};

use super::eval::{CardUncertaintyParam, materialize_assembly};
use super::spec::{AdmittedStudy, ProbeStatistic, StudySpec, VarTarget};
use crate::assembly_run::lowering_registry_with_boundary_sources;

/// Retained `fs_adjoint::verify::verify_gradient` telemetry.
#[derive(Debug, Clone)]
pub(super) struct VerifiedGradientRecord {
    pub(super) gradient: Vec<f64>,
    pub(super) max_rel_err: f64,
    pub(super) informative_directions: usize,
    pub(super) pairs: Vec<(f64, f64)>,
    pub(super) pass: bool,
    pub(super) tolerance: f64,
    pub(super) fd_eps: f64,
}

/// Per-probe derivative verification record (objective or signed inequality constraint),
/// retaining the probe role, applied sign, axis direction scaling, and `verify_gradient` verdict.
#[derive(Debug, Clone)]
pub(super) struct ProbeGradientVerification {
    pub(super) role: String,
    pub(super) probe: String,
    pub(super) stat: String,
    pub(super) sign: f64,
    pub(super) direction_scales: Vec<f64>,
    pub(super) record: VerifiedGradientRecord,
}

/// Full transient state map exposing BOTH `Motion::position_m` and
/// `Motion::velocity_m_s`, scalar `f64` states, and `ClosedGasParcel` states
/// for checkpointed reverse-mode `System::trajectory_adjoint`.
struct FullTransientStateMap {
    entries: Vec<FullStateEntry>,
}

enum FullStateEntry {
    Motion { node: NodeId, part: String },
    Scalar { node: NodeId, part: String },
    Gas { node: NodeId, part: String },
}

impl FullTransientStateMap {
    fn from_lowered(lowered: &LoweredSystem) -> Self {
        let mut entries = Vec::new();
        for (name, &node) in &lowered.node_map {
            if lowered.system.state::<Motion>(node).is_some() {
                entries.push(FullStateEntry::Motion {
                    node,
                    part: name.clone(),
                });
            } else if lowered.system.state::<f64>(node).is_some() {
                entries.push(FullStateEntry::Scalar {
                    node,
                    part: name.clone(),
                });
            } else if lowered.system.state::<ClosedGasParcel>(node).is_some() {
                entries.push(FullStateEntry::Gas {
                    node,
                    part: name.clone(),
                });
            }
        }
        Self { entries }
    }

    fn slot_of_motion(&self, node: NodeId, velocity: bool) -> Option<usize> {
        let mut off = 0usize;
        for e in &self.entries {
            match e {
                FullStateEntry::Motion { node: n, .. } => {
                    if *n == node {
                        return Some(off + usize::from(velocity));
                    }
                    off += 2;
                }
                FullStateEntry::Scalar { .. } => off += 1,
                FullStateEntry::Gas { .. } => off += 2,
            }
        }
        None
    }

    fn slot_of_scalar(&self, node: NodeId) -> Option<usize> {
        let mut off = 0usize;
        for e in &self.entries {
            match e {
                FullStateEntry::Motion { .. } | FullStateEntry::Gas { .. } => off += 2,
                FullStateEntry::Scalar { node: n, .. } => {
                    if *n == node {
                        return Some(off);
                    }
                    off += 1;
                }
            }
        }
        None
    }
}

impl StateMap for FullTransientStateMap {
    fn dim(&self) -> usize {
        self.entries
            .iter()
            .map(|e| match e {
                FullStateEntry::Scalar { .. } => 1,
                FullStateEntry::Motion { .. } | FullStateEntry::Gas { .. } => 2,
            })
            .sum()
    }

    fn read(&self, system: &System, out: &mut [f64]) -> std::result::Result<(), AnalysisError> {
        let inv = |what| AnalysisError::Invalid { what };
        if out.len() != self.dim() {
            return Err(inv("state length mismatch"));
        }
        let mut i = 0;
        for e in &self.entries {
            match e {
                FullStateEntry::Motion { node, .. } => {
                    let m = system.state::<Motion>(*node).ok_or(inv("missing Motion"))?;
                    out[i] = m.position_m;
                    out[i + 1] = m.velocity_m_s;
                    i += 2;
                }
                FullStateEntry::Scalar { node, .. } => {
                    out[i] = *system.state::<f64>(*node).ok_or(inv("missing f64"))?;
                    i += 1;
                }
                FullStateEntry::Gas { node, .. } => {
                    let g = system
                        .state::<ClosedGasParcel>(*node)
                        .ok_or(inv("missing gas"))?;
                    out[i] = g.volume_m3();
                    out[i + 1] = g.state().state().temperature;
                    i += 2;
                }
            }
        }
        Ok(())
    }

    fn write(&self, system: &mut System, state: &[f64]) -> std::result::Result<(), AnalysisError> {
        let inv = |what| AnalysisError::Invalid { what };
        if state.len() != self.dim() {
            return Err(inv("state length mismatch"));
        }
        let mut i = 0;
        for e in &self.entries {
            match e {
                FullStateEntry::Motion { node, .. } => {
                    let m = Motion {
                        position_m: state[i],
                        velocity_m_s: state[i + 1],
                    };
                    system.set_accepted_state(*node, m)?;
                    i += 2;
                }
                FullStateEntry::Scalar { node, .. } => {
                    system.set_accepted_state(*node, state[i])?;
                    i += 1;
                }
                FullStateEntry::Gas { node, .. } => {
                    let g = system
                        .state::<ClosedGasParcel>(*node)
                        .ok_or(inv("missing gas"))?;
                    let next = g
                        .at_volume_temperature(state[i], state[i + 1])
                        .map_err(|_| inv("gas"))?;
                    system.set_accepted_state(*node, next)?;
                    i += 2;
                }
            }
        }
        Ok(())
    }

    fn labels(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.dim());
        for e in &self.entries {
            match e {
                FullStateEntry::Motion { part, .. } => {
                    out.push(format!("{part}.position_m"));
                    out.push(format!("{part}.velocity_m_s"));
                }
                FullStateEntry::Scalar { part, .. } => out.push(format!("{part}.state")),
                FullStateEntry::Gas { part, .. } => {
                    out.push(format!("{part}.volume_m3"));
                    out.push(format!("{part}.temperature_k"));
                }
            }
        }
        out
    }
}

/// Structural and kernel-capability precheck for adjoint differentiation
/// WITHOUT stepping any trajectory or consuming an evaluation budget slot.
pub(super) fn check_probe_adjoint_eligibility(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    probe_name: &str,
    stat: ProbeStatistic,
) -> std::result::Result<(), String> {
    if !study.spec.discrete_vars.is_empty() {
        return Err("discrete card variables require derivative-free outer search".to_owned());
    }
    if stat != ProbeStatistic::Final {
        return Err(format!(
            "probe stat `{}` is non-smooth; discrete adjoint covers smooth `final` probes",
            stat.as_str()
        ));
    }
    if !matches!(
        study.spec.analysis,
        AssemblyAnalysisMode::Transient | AssemblyAnalysisMode::Stationary
    ) {
        return Err(format!(
            "analysis `{}` has no reverse-mode trajectory/stationary adjoint driver",
            study.spec.analysis.as_str()
        ));
    }
    let asm = materialize_assembly(study, x, discrete, &BTreeMap::new()).map_err(|e| e.message)?;
    let boundary_sources: BTreeSet<String> = study
        .spec
        .continuous_vars
        .iter()
        .filter_map(|v| match &v.target {
            VarTarget::Source { name } => Some(name.clone()),
            _ => None,
        })
        .collect();
    let lowered = lowering_registry_with_boundary_sources(boundary_sources)
        .lower(&asm.draft, &asm.card_store)
        .map_err(|e| format!("lowering for adjoint failed: {e}"))?;

    if let Err(err) = lowered
        .system
        .check_analysis_capabilities(AnalysisKind::AdjointSensitivity)
    {
        return Err(format!("kernel adjoint capability refused: {err}"));
    }

    match study.spec.analysis {
        AssemblyAnalysisMode::Transient => {
            for v in &study.spec.continuous_vars {
                match &v.target {
                    VarTarget::Source { .. } | VarTarget::Initial { .. } => {}
                    VarTarget::Geometry { part, field } => {
                        return Err(format!(
                            "transient variable `{}` targets geometry `{part}.{field}` without symbolic lowering pullback",
                            v.name
                        ));
                    }
                    VarTarget::Joint { name, field } => {
                        return Err(format!(
                            "transient variable `{}` targets joint `{name}.{field}` without symbolic lowering pullback",
                            v.name
                        ));
                    }
                    VarTarget::Card { part } => {
                        return Err(format!(
                            "variable `{}` targets discrete card on `{part}`",
                            v.name
                        ));
                    }
                }
            }
            let tp = &asm.draft.input().time_plan;
            let StepPolicy::Fixed { dt } = tp.step_policy else {
                return Err("trajectory adjoint requires fixed step policy".to_owned());
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let steps = (tp.horizon.value / dt.value).round() as usize;
            if steps == 0
                || ((steps as f64) * dt.value - tp.horizon.value).abs()
                    > 1.0e-9 * tp.horizon.value.max(1.0)
            {
                return Err(
                    "trajectory adjoint requires horizon to be a positive integer multiple of dt"
                        .to_owned(),
                );
            }
            let smap = FullTransientStateMap::from_lowered(&lowered);
            if smap.dim() == 0 {
                return Err(
                    "transient assembly has zero differentiable state coordinates".to_owned(),
                );
            }
            let probe_decl = asm
                .draft
                .input()
                .probes
                .iter()
                .find(|p| p.name == probe_name)
                .ok_or_else(|| format!("unknown probe `{probe_name}`"))?;
            let slot = match &probe_decl.kind {
                ProbeKind::FieldQuantity { target, quantity, .. } => {
                    let node = *lowered
                        .entity_nodes
                        .get(target)
                        .and_then(|ns| ns.first())
                        .ok_or_else(|| {
                            format!("probe `{probe_name}` target entity has no kernel node")
                        })?;
                    match quantity.name.as_str() {
                        "position" | "angle" => smap.slot_of_motion(node, false),
                        "velocity" => smap.slot_of_motion(node, true),
                        "temperature" => smap.slot_of_scalar(node),
                        other => {
                            return Err(format!(
                                "transient adjoint does not cover probe quantity `{other}` on `{probe_name}`"
                            ));
                        }
                    }
                }
                ProbeKind::Thermocouple { location, .. } => {
                    let node = *lowered
                        .entity_nodes
                        .get(location)
                        .and_then(|ns| ns.first())
                        .ok_or_else(|| format!("thermocouple `{probe_name}` target has no node"))?;
                    smap.slot_of_scalar(node)
                }
                _ => {
                    return Err(format!(
                        "probe `{probe_name}` kind is not differentiable via trajectory_adjoint"
                    ));
                }
            };
            if slot.is_none() {
                return Err(format!(
                    "probe `{probe_name}` does not map to a differentiable state slot"
                ));
            }
        }
        AssemblyAnalysisMode::Stationary => {
            let probe_decl = asm
                .draft
                .input()
                .probes
                .iter()
                .find(|p| p.name == probe_name)
                .ok_or_else(|| format!("unknown probe `{probe_name}`"))?;
            let ProbeKind::FieldQuantity {
                target, quantity, ..
            } = &probe_decl.kind
            else {
                return Err(format!(
                    "stationary adjoint covers field-quantity heat_rate probes (got `{probe_name}`)"
                ));
            };
            if quantity.name != "heat_rate" {
                return Err(format!(
                    "stationary adjoint covers `heat_rate` probes (got `{}`)",
                    quantity.name
                ));
            }
            for var in &study.spec.continuous_vars {
                match &var.target {
                    VarTarget::Source { .. } => {}
                    VarTarget::Geometry { part, field } => {
                        let p = asm
                            .draft
                            .input()
                            .parts
                            .iter()
                            .find(|p| p.name == *part && p.entity == *target)
                            .ok_or_else(|| {
                                format!(
                                    "stationary geometry variable `{}` on `{part}` does not match conductance part",
                                    var.name
                                )
                            })?;
                        if !matches!(
                            &p.geometry,
                            DraftGeometrySource::Primitive(PrimitiveShape::Box { .. })
                        ) {
                            return Err(format!(
                                "geometry variable `{}` requires Box conductance geometry",
                                var.name
                            ));
                        }
                        if !matches!(field.as_str(), "lx" | "ly" | "lz") {
                            return Err(format!(
                                "unknown box axis `{field}` for stationary adjoint"
                            ));
                        }
                    }
                    other => {
                        return Err(format!(
                            "stationary adjoint does not support target `{other:?}` on `{}`",
                            var.name
                        ));
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// Check whether every requested material-card uncertainty parameter has an exact
/// tangent pullback under the study's analysis mode and target probe.
/// Returns `Err(reason)` rather than silently dropping unsupported card coordinates.
pub(super) fn check_tangent_card_support_for(
    spec: &StudySpec,
    base_assembly: &AdmittedAssembly,
    card_params: &[CardUncertaintyParam],
) -> std::result::Result<(), String> {
    if card_params.is_empty() {
        return Ok(());
    }
    let uq = spec
        .uncertainty
        .as_ref()
        .ok_or_else(|| "missing uncertainty specification".to_owned())?;
    if spec.analysis != AssemblyAnalysisMode::Stationary {
        return Err(format!(
            "tangent UQ cannot propagate material-card uncertainty `{}` under `{}` analysis; use `lhs`, `qmc`, or `anytime-pass-prob`, or set `:propagate-cards false`",
            card_params[0].name,
            spec.analysis.as_str()
        ));
    }
    if uq.stat != ProbeStatistic::Final {
        return Err(format!(
            "tangent UQ with card uncertainties requires smooth `final` stat (got `{}`)",
            uq.stat.as_str()
        ));
    }
    let probe_decl = base_assembly
        .draft
        .input()
        .probes
        .iter()
        .find(|p| p.name == uq.probe)
        .ok_or_else(|| format!("unknown probe `{}`", uq.probe))?;
    let ProbeKind::FieldQuantity {
        target, quantity, ..
    } = &probe_decl.kind
    else {
        return Err(format!(
            "stationary tangent card pullback requires a field-quantity `heat_rate` probe (got `{}`)",
            uq.probe
        ));
    };
    if quantity.name != "heat_rate" {
        return Err(format!(
            "stationary tangent card pullback requires `heat_rate` probe (got `{}`)",
            quantity.name
        ));
    }
    for cp in card_params {
        let Some(rest) = cp.name.strip_prefix("card.") else {
            return Err(format!(
                "tangent UQ does not support card uncertainty `{}`; use `lhs`, `qmc`, or `anytime-pass-prob`",
                cp.name
            ));
        };
        let Some((part_name, prop_name)) = rest.rsplit_once('.') else {
            return Err(format!(
                "tangent UQ does not support malformed card parameter `{}`",
                cp.name
            ));
        };
        let matching_box = base_assembly.draft.input().parts.iter().any(|p| {
            p.name == part_name
                && p.entity == *target
                && matches!(
                    &p.geometry,
                    DraftGeometrySource::Primitive(PrimitiveShape::Box { .. })
                )
        });
        if !matches!(prop_name, "thermal-conductivity" | "thermal_conductivity")
            || !matching_box
            || !(cp.nominal > 0.0)
        {
            return Err(format!(
                "tangent UQ does not support card uncertainty `{}` (only positive Box `thermal-conductivity` on stationary `heat_rate` conductance has exact pullback); use `lhs`, `qmc`, or `anytime-pass-prob`, or set `:propagate-cards false`",
                cp.name
            ));
        }
    }
    Ok(())
}

/// Compute the joint tangent gradient `[dq/dx_cont..., dq/dcard...]` at `(x_cont, nominal cards)`
/// without silently dropping any requested material-card uncertainty coordinate.
pub(super) fn compute_uq_tangent_gradient(
    study: &AdmittedStudy,
    x_cont: &[f64],
    card_params: &[CardUncertaintyParam],
    probe_name: &str,
    stat: ProbeStatistic,
) -> std::result::Result<(f64, Vec<f64>), String> {
    if card_params.is_empty() {
        return compute_probe_adjoint_gradient(study, x_cont, &[], probe_name, stat);
    }
    check_tangent_card_support_for(&study.spec, &study.base_assembly, card_params)?;
    let asm = materialize_assembly(study, x_cont, &[], &BTreeMap::new()).map_err(|e| e.message)?;
    let boundary_sources: BTreeSet<String> = study
        .spec
        .continuous_vars
        .iter()
        .filter_map(|v| match &v.target {
            VarTarget::Source { name } => Some(name.clone()),
            _ => None,
        })
        .collect();
    let mut lowered = lowering_registry_with_boundary_sources(boundary_sources)
        .lower(&asm.draft, &asm.card_store)
        .map_err(|e| format!("lowering for adjoint failed: {e}"))?;
    if let Err(err) = lowered
        .system
        .check_analysis_capabilities(AnalysisKind::AdjointSensitivity)
    {
        return Err(format!("kernel adjoint capability refused: {err}"));
    }
    compute_stationary_probe_adjoint_with_cards(study, &asm, &mut lowered, probe_name, card_params)
}

/// Compute the exact reverse-mode discrete adjoint gradient of a single probe
/// QoI `q(x)` with respect to all continuous study variables `x`, returning
/// `Ok(grad)` or `Err(reason)` naming why the adjoint tier cannot cover `(probe, stat, vars)`.
#[allow(clippy::too_many_lines)]
pub(super) fn compute_probe_adjoint_gradient(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    probe_name: &str,
    stat: ProbeStatistic,
) -> std::result::Result<(f64, Vec<f64>), String> {
    if !study.spec.discrete_vars.is_empty() {
        return Err("discrete card variables require derivative-free outer search".to_owned());
    }
    if stat != ProbeStatistic::Final {
        return Err(format!(
            "probe stat `{}` is non-smooth; discrete adjoint covers smooth `final` probes",
            stat.as_str()
        ));
    }
    let asm = materialize_assembly(study, x, discrete, &BTreeMap::new()).map_err(|e| e.message)?;
    let boundary_sources: BTreeSet<String> = study
        .spec
        .continuous_vars
        .iter()
        .filter_map(|v| match &v.target {
            VarTarget::Source { name } => Some(name.clone()),
            _ => None,
        })
        .collect();
    let mut lowered = lowering_registry_with_boundary_sources(boundary_sources)
        .lower(&asm.draft, &asm.card_store)
        .map_err(|e| format!("lowering for adjoint failed: {e}"))?;

    // Check kernel PortTangent capability explicitly.
    if let Err(err) = lowered
        .system
        .check_analysis_capabilities(AnalysisKind::AdjointSensitivity)
    {
        return Err(format!("kernel adjoint capability refused: {err}"));
    }

    match study.spec.analysis {
        AssemblyAnalysisMode::Transient => {
            compute_transient_probe_adjoint(study, &asm, &mut lowered, probe_name)
        }
        AssemblyAnalysisMode::Stationary => {
            compute_stationary_probe_adjoint(study, &asm, &mut lowered, probe_name)
        }
        other => Err(format!(
            "analysis `{}` has no reverse-mode trajectory/stationary adjoint driver",
            other.as_str()
        )),
    }
}

#[allow(clippy::too_many_lines)]
fn compute_transient_probe_adjoint(
    study: &AdmittedStudy,
    asm: &AdmittedAssembly,
    lowered: &mut LoweredSystem,
    probe_name: &str,
) -> std::result::Result<(f64, Vec<f64>), String> {
    // Verify all continuous variables are supported by transient trajectory_adjoint.
    for v in &study.spec.continuous_vars {
        match &v.target {
            VarTarget::Source { .. } | VarTarget::Initial { .. } => {}
            VarTarget::Geometry { part, field } => {
                return Err(format!(
                    "transient variable `{}` targets geometry `{part}.{field}` without symbolic lowering pullback",
                    v.name
                ));
            }
            VarTarget::Joint { name, field } => {
                return Err(format!(
                    "transient variable `{}` targets joint `{name}.{field}` without symbolic lowering pullback",
                    v.name
                ));
            }
            VarTarget::Card { part } => {
                return Err(format!(
                    "variable `{}` targets discrete card on `{part}`",
                    v.name
                ));
            }
        }
    }

    let tp = &asm.draft.input().time_plan;
    let StepPolicy::Fixed { dt } = tp.step_policy else {
        return Err("trajectory adjoint requires fixed step policy".to_owned());
    };
    let dt_s = dt.value;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (tp.horizon.value / dt_s).round() as usize;
    if steps == 0
        || ((steps as f64) * dt_s - tp.horizon.value).abs() > 1.0e-9 * tp.horizon.value.max(1.0)
    {
        return Err(
            "trajectory adjoint requires horizon to be a positive integer multiple of dt"
                .to_owned(),
        );
    }

    let smap = FullTransientStateMap::from_lowered(lowered);
    if smap.dim() == 0 {
        return Err("transient assembly has zero differentiable state coordinates".to_owned());
    }
    let probe_decl = asm
        .draft
        .input()
        .probes
        .iter()
        .find(|p| p.name == probe_name)
        .ok_or_else(|| format!("unknown probe `{probe_name}`"))?;
    let target_slot = match &probe_decl.kind {
        ProbeKind::FieldQuantity { target, quantity, .. } => {
            let node = *lowered
                .entity_nodes
                .get(target)
                .and_then(|ns| ns.first())
                .ok_or_else(|| format!("probe `{probe_name}` target entity has no kernel node"))?;
            match quantity.name.as_str() {
                "position" | "angle" => smap.slot_of_motion(node, false),
                "velocity" => smap.slot_of_motion(node, true),
                "temperature" => smap.slot_of_scalar(node),
                other => {
                    return Err(format!(
                        "transient adjoint does not cover probe quantity `{other}` on `{probe_name}`"
                    ));
                }
            }
        }
        ProbeKind::Thermocouple { location, .. } => {
            let node = *lowered
                .entity_nodes
                .get(location)
                .and_then(|ns| ns.first())
                .ok_or_else(|| format!("thermocouple `{probe_name}` target has no node"))?;
            smap.slot_of_scalar(node)
        }
        _ => {
            return Err(format!(
                "probe `{probe_name}` kind is not differentiable via trajectory_adjoint"
            ));
        }
    }
    .ok_or_else(|| format!("probe `{probe_name}` does not map to a differentiable state slot"))?;

    let mut terminal_dj_ds = vec![0.0_f64; smap.dim()];
    terminal_dj_ds[target_slot] = 1.0;

    let gate = CancelGate::new_clock_free();
    let res = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: asm.seed,
                kernel_id: 1112,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        lowered.system.trajectory_adjoint(
            &smap,
            dt_s,
            steps,
            &terminal_dj_ds,
            &[],
            SensitivityConfig::default(),
            &cx,
        )
    });
    let adj = res.map_err(|e| format!("System::trajectory_adjoint failed: {e}"))?;
    let q_final = adj.final_state[target_slot];

    // Map each continuous study variable onto its boundary channel or initial state slot.
    let channels = lowered.system.boundary_channels();
    let mut grad = Vec::with_capacity(study.spec.continuous_vars.len());
    for var in &study.spec.continuous_vars {
        let g = match &var.target {
            VarTarget::Source { name } => {
                let b_idx = find_source_boundary_index(asm, lowered, &channels, name)?;
                adj.grad_boundary_total[b_idx]
            }
            VarTarget::Initial { part, field } => {
                let node = *lowered.node_map.get(part).ok_or_else(|| {
                    format!(
                        "initial-state variable `{}` part `{part}` not in node_map",
                        var.name
                    )
                })?;
                let slot = match field.as_str() {
                    "position-x" | "position_x" => smap.slot_of_motion(node, false),
                    "velocity-x" | "velocity_x" | "angular-velocity-z" | "angular_velocity_z" => {
                        smap.slot_of_motion(node, true)
                    }
                    "temperature" => smap.slot_of_scalar(node),
                    other => {
                        return Err(format!(
                            "initial-state field `{other}` unsupported by adjoint"
                        ));
                    }
                }
                .ok_or_else(|| format!("initial-state `{part}.{field}` has no state slot"))?;
                adj.grad_initial_state[slot]
            }
            _ => unreachable!(),
        };
        grad.push(g);
    }
    Ok((q_final, grad))
}

/// Stationary adjoint for smooth 1-D steady conductance (`dim() == 0`, e.g.,
/// `srm1453_slab.fsim`) using `System::step_sensitivity_adjoint` (real IFT
/// transpose solve via `fs_adjoint::ift_gradient_matfree`!) + exact geometric
/// conductance pullback `dQ/dlx = -Q/lx`, `dQ/dly = Q/ly`, `dQ/dlz = Q/lz`.
#[allow(clippy::too_many_lines)]
fn compute_stationary_probe_adjoint(
    study: &AdmittedStudy,
    asm: &AdmittedAssembly,
    lowered: &mut LoweredSystem,
    probe_name: &str,
) -> std::result::Result<(f64, Vec<f64>), String> {
    compute_stationary_probe_adjoint_with_cards(study, asm, lowered, probe_name, &[])
}

#[allow(clippy::too_many_lines)]
fn compute_stationary_probe_adjoint_with_cards(
    study: &AdmittedStudy,
    asm: &AdmittedAssembly,
    lowered: &mut LoweredSystem,
    probe_name: &str,
    card_params: &[CardUncertaintyParam],
) -> std::result::Result<(f64, Vec<f64>), String> {
    let probe_decl = asm
        .draft
        .input()
        .probes
        .iter()
        .find(|p| p.name == probe_name)
        .ok_or_else(|| format!("unknown probe `{probe_name}`"))?;
    let ProbeKind::FieldQuantity {
        target, quantity, ..
    } = &probe_decl.kind
    else {
        return Err(format!(
            "stationary adjoint covers field-quantity heat_rate probes (got `{probe_name}`)"
        ));
    };
    if quantity.name != "heat_rate" {
        return Err(format!(
            "stationary adjoint covers `heat_rate` probes (got `{}`)",
            quantity.name
        ));
    }
    let node = *lowered
        .entity_nodes
        .get(target)
        .and_then(|ns| ns.first())
        .ok_or_else(|| format!("probe `{probe_name}` target entity has no kernel node"))?;
    let port_a = lowered
        .system
        .port(node, "a")
        .ok_or_else(|| format!("probe `{probe_name}` target node has no conductance port `a`"))?;
    let out_idx = lowered
        .system
        .output_index(port_a, 0)
        .ok_or_else(|| format!("probe `{probe_name}` port `a` has no scalar output"))?;
    let out_idx_b = lowered
        .system
        .port(node, "b")
        .and_then(|pb| lowered.system.output_index(pb, 0));

    let dt_s = match asm.draft.input().time_plan.step_policy {
        StepPolicy::Fixed { dt } => dt.value,
        StepPolicy::Adaptive { dt_initial, .. } => dt_initial.value,
    };
    let mut dj_dy = vec![0.0_f64; lowered.system.output_len()];
    dj_dy[out_idx] = 1.0;
    let obj = StepObjective {
        dj_du: Vec::new(),
        dj_dy,
        dj_db: Vec::new(),
    };
    let gate = CancelGate::new_clock_free();
    let step_adj = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: asm.seed,
                kernel_id: 1112,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let cfg = SensitivityConfig {
            commit_step: true,
            ..SensitivityConfig::default()
        };
        lowered
            .system
            .step_sensitivity_adjoint(dt_s, &obj, cfg, &cx)
    });
    let adj = step_adj.map_err(|e| format!("stationary step_sensitivity_adjoint failed: {e}"))?;
    let q_val = lowered.system.last_output(port_a)[0];
    let channels = lowered.system.boundary_channels();

    let bar_y_a = adj.adjoint_outputs[out_idx];
    let bar_y_b = out_idx_b.map_or(0.0, |idx| adj.adjoint_outputs[idx]);
    let bar_y = bar_y_a - bar_y_b;

    let mut grad = Vec::with_capacity(study.spec.continuous_vars.len() + card_params.len());
    for var in &study.spec.continuous_vars {
        let g = match &var.target {
            VarTarget::Source { name } => {
                let b_idx = find_source_boundary_index(asm, lowered, &channels, name)?;
                adj.boundary_gradient[b_idx]
            }
            VarTarget::Geometry { part, field } => {
                let p = asm
                    .draft
                    .input()
                    .parts
                    .iter()
                    .find(|p| p.name == *part && p.entity == *target)
                    .ok_or_else(|| {
                        format!(
                            "stationary geometry variable `{}` on `{part}` does not match conductance part",
                            var.name
                        )
                    })?;
                let DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) =
                    &p.geometry
                else {
                    return Err(format!(
                        "geometry variable `{}` requires Box conductance geometry",
                        var.name
                    ));
                };
                // Conductance G = k * (ly * lz) / lx => y_a = +Q = G*(Ta - Tb), y_b = -Q,
                // so (dy/dp)^T bar_y = (bar_y_a - bar_y_b) * dQ/dp where
                // dQ/dlx = -Q/lx, dQ/dly = +Q/ly, dQ/dlz = +Q/lz.
                match field.as_str() {
                    "lx" => bar_y * (-q_val / lx.value),
                    "ly" => bar_y * (q_val / ly.value),
                    "lz" => bar_y * (q_val / lz.value),
                    other => {
                        return Err(format!("unknown box axis `{other}` for stationary adjoint"));
                    }
                }
            }
            other => {
                return Err(format!(
                    "stationary adjoint does not support target `{other:?}` on `{}`",
                    var.name
                ));
            }
        };
        grad.push(g);
    }
    // Exact thermal-conductivity pullback for linear 1-D Box conductance G = k * (ly * lz) / lx:
    // dQ/dk = Q / k, so (dy/dk)^T bar_y = bar_y * (Q / k).
    for cp in card_params {
        if !(cp.nominal > 0.0 && cp.nominal.is_finite()) {
            return Err(format!(
                "stationary card pullback `{}` requires positive finite nominal conductivity",
                cp.name
            ));
        }
        grad.push(bar_y * (q_val / cp.nominal));
    }
    Ok((q_val, grad))
}

fn find_source_boundary_index(
    asm: &AdmittedAssembly,
    lowered: &LoweredSystem,
    channels: &[fs_system::BoundaryChannel],
    source_name: &str,
) -> std::result::Result<usize, String> {
    // 1. Check boundary-backed ControlledSource / Heater::commanded node `source.<name>`.
    let node_name = format!("source.{source_name}");
    if let Some(&node) = lowered.node_map.get(&node_name)
        && let Some(cmd_port) = lowered.system.port(node, "command")
        && let Some(idx) = channels
            .iter()
            .position(|ch| ch.port == cmd_port && ch.component == 0)
    {
        return Ok(idx);
    }
    // 2. Check direct scheduled_boundary on target (entity, port).
    let src = asm
        .draft
        .input()
        .sources
        .iter()
        .find(|s| s.name == source_name)
        .ok_or_else(|| format!("unknown source `{source_name}`"))?;
    let SourceTarget::Port { entity, port } = &src.target else {
        return Err(format!("source `{source_name}` is not port-targeted"));
    };
    let node = *lowered
        .entity_nodes
        .get(entity)
        .and_then(|ns| ns.first())
        .ok_or_else(|| format!("source `{source_name}` target entity has no kernel node"))?;
    let pref = lowered
        .system
        .port(node, port)
        .ok_or_else(|| format!("source `{source_name}` target port `{port}` missing"))?;
    channels
        .iter()
        .position(|ch| ch.port == pref && ch.component == 0)
        .ok_or_else(|| format!("source `{source_name}` has no kernel boundary channel"))
}

/// Build deterministic coordinate + diagonal verification directions AND their
/// per-axis scaling factors for `fs_adjoint::verify::verify_gradient`.
pub(super) fn objective_verification_directions_with_scales(
    study: &AdmittedStudy,
    x0: &[f64],
    eps: f64,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = x0.len();
    let scales: Vec<f64> = (0..n)
        .map(|i| {
            let mut s = (study.spec.continuous_vars[i].upper.value
                - study.spec.continuous_vars[i].lower.value)
                .abs()
                .max(x0[i].abs())
                .max(1.0e-6);
            if matches!(
                study.spec.continuous_vars[i].target,
                VarTarget::Geometry { .. }
            ) && x0[i] > 0.0
                && eps * s >= 0.25 * x0[i]
            {
                s = (0.25 * x0[i]) / eps;
            }
            s
        })
        .collect();

    let mut dirs = Vec::with_capacity(n + usize::from(n > 1));
    for i in 0..n {
        let mut d = vec![0.0_f64; n];
        d[i] = scales[i];
        dirs.push(d);
    }
    if n > 1 {
        let diag: Vec<f64> = (0..n)
            .map(|i| {
                let sign = if i % 2 == 0 { 0.6 } else { -0.8 };
                sign * scales[i]
            })
            .collect();
        dirs.push(diag);
    }
    (dirs, scales)
}
