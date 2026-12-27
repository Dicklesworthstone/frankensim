//! Reverse-mode discrete adjoint sensitivities and mandatory
//! `fs_adjoint::verify::verify_gradient` verification gate (`3gc12.11.12`).

use std::collections::{BTreeMap, BTreeSet};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::codec::{AdmittedAssembly, AssemblyAnalysisMode};
use fs_gas::component::ClosedGasParcel;
use fs_scenario::assembly::draft::{
    DraftGeometrySource, DraftPartDecl, DraftPartKind, PhysicsDomain, PrimitiveShape, ProbeDecl,
    ProbeKind, SourceTarget, StepPolicy,
};
use fs_system::elements::Motion;
use fs_system::{
    AnalysisError, AnalysisKind, LoweredSystem, NodeId, SensitivityConfig, StateMap, StepObjective,
    System, TrajectoryObservation,
};

use super::eval::{CardUncertaintyParam, materialize_assembly};
use super::spec::{AdmittedStudy, ProbeStatistic, StudySpec, VarTarget};
use crate::assembly_run::report::{fixed_probe_stride, fixed_sample_tolerance};
use crate::assembly_run::{lowering_registry_with_boundary_sources, turns};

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
/// for checkpointed reverse-mode `System::trajectory_adjoint_to`.
struct FullTransientStateMap {
    entries: Vec<FullStateEntry>,
}

enum FullStateEntry {
    Motion {
        node: NodeId,
        part: String,
    },
    Scalar {
        node: NodeId,
        part: String,
    },
    Gas {
        node: NodeId,
        part: String,
        reference_m3: f64,
    },
}

enum InputAxis {
    Boundary(usize),
    Initial(usize),
}

#[derive(Clone, Copy)]
enum Reading {
    State(usize),
    Gas {
        node: NodeId,
        volume: usize,
        reference_m3: f64,
        quantity: GasQuantity,
    },
}

#[derive(Clone, Copy)]
enum GasQuantity {
    Volume,
    Pressure,
    InternalEnergy,
}

impl Reading {
    fn gas_value(self, system: &System, seed: &mut [f64]) -> Result<f64, AnalysisError> {
        let Self::Gas {
            node,
            volume: i,
            reference_m3,
            quantity,
        } = self
        else {
            return Err(AnalysisError::Invalid {
                what: "expected gas reading",
            });
        };
        let parcel = system
            .state::<ClosedGasParcel>(node)
            .ok_or(AnalysisError::Invalid {
                what: "missing terminal gas parcel",
            })?;
        let gas = parcel.gas_state();
        // Closed ideal gas, fixed mass and composition. State order is (V/V0,T).
        // p = m R T / V and dU = m (cp(T) - R) dT, including variable cp.
        match quantity {
            GasQuantity::Volume => {
                seed[i] = reference_m3;
                Ok(parcel.volume_m3())
            }
            GasQuantity::Pressure => {
                seed[i] = -gas.pressure * (reference_m3 / parcel.volume_m3());
                seed[i + 1] = gas.pressure / gas.temperature;
                Ok(gas.pressure)
            }
            GasQuantity::InternalEnergy => {
                seed[i + 1] = parcel.mass_kg() * (gas.specific_heat_cp - gas.specific_gas_constant);
                Ok(parcel.mass_kg() * parcel.specific_internal_energy_j_kg())
            }
        }
    }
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
            } else if let Some(parcel) = lowered.system.state::<ClosedGasParcel>(node) {
                // The default centered difference has a unit-scale floor.
                // In m³ that would cross zero for volumes below 10 mL.
                entries.push(FullStateEntry::Gas {
                    node,
                    part: name.clone(),
                    reference_m3: parcel.volume_m3(),
                });
            }
        }
        Self { entries }
    }

    // A thermo-mechanical part owns separate motion and heat storage.
    // Resolve the unique matching state independently of node order.
    fn reading(
        &self,
        lowered: &LoweredSystem,
        part: &DraftPartDecl,
        quantity: &str,
    ) -> Option<Reading> {
        let nodes = lowered.entity_nodes.get(&part.entity)?;
        let mut off = 0usize;
        let mut found = None;
        for e in &self.entries {
            let candidate = match e {
                FullStateEntry::Motion { node, .. } if nodes.contains(node) => {
                    match (turns(&lowered.system, *node), quantity) {
                        (false, "position" | "displacement") | (true, "angle") => {
                            Some(Reading::State(off))
                        }
                        (false, "velocity") | (true, "angular-velocity") => {
                            Some(Reading::State(off + 1))
                        }
                        _ => None,
                    }
                }
                FullStateEntry::Scalar { node, .. }
                    if quantity == "temperature"
                        && part.physics.contains(&PhysicsDomain::Thermal)
                        && nodes.contains(node) =>
                {
                    Some(Reading::State(off))
                }
                FullStateEntry::Gas {
                    node, reference_m3, ..
                } if part.kind == DraftPartKind::Cavity && nodes.contains(node) => {
                    let gas = |quantity| {
                        Some(Reading::Gas {
                            node: *node,
                            volume: off,
                            reference_m3: *reference_m3,
                            quantity,
                        })
                    };
                    match quantity {
                        "volume" => gas(GasQuantity::Volume),
                        "temperature" => Some(Reading::State(off + 1)),
                        "pressure" => gas(GasQuantity::Pressure),
                        "internal-energy" => gas(GasQuantity::InternalEnergy),
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some(slot) = candidate
                && found.replace(slot).is_some()
            {
                return None;
            }
            off += if matches!(e, FullStateEntry::Scalar { .. }) {
                1
            } else {
                2
            };
        }
        found
    }

    fn probe(
        &self,
        asm: &AdmittedAssembly,
        lowered: &LoweredSystem,
        probe: &ProbeDecl,
    ) -> Result<Reading, String> {
        let (entity, quantity) = match &probe.kind {
            ProbeKind::FieldQuantity {
                target, quantity, ..
            } => (target, quantity.name.as_str()),
            ProbeKind::Thermocouple { location, .. } => (location, "temperature"),
            _ => {
                return Err(format!(
                    "probe `{}` has no differentiable state",
                    probe.name
                ));
            }
        };
        asm.draft
            .input()
            .parts
            .iter()
            .find(|p| p.entity == *entity)
            .and_then(|p| self.reading(lowered, p, quantity))
            .ok_or_else(|| {
                format!(
                    "probe `{}` has no unique state for `{quantity}`",
                    probe.name
                )
            })
    }

    // Resolve inputs before taking a step, both for automatic solver
    // selection and direct tangent calls. The reverse sweep uses this order.
    fn inputs(
        &self,
        study: &AdmittedStudy,
        asm: &AdmittedAssembly,
        lowered: &LoweredSystem,
    ) -> Result<Vec<InputAxis>, String> {
        let channels = lowered.system.boundary_channels();
        let mut axes = Vec::with_capacity(study.spec.continuous_vars.len());
        for v in &study.spec.continuous_vars {
            let axis = match &v.target {
                VarTarget::Source { name } => {
                    InputAxis::Boundary(find_source_boundary_index(asm, lowered, &channels, name)?)
                }
                VarTarget::Initial { part, field } => {
                    let target = asm
                        .draft
                        .input()
                        .parts
                        .iter()
                        .find(|p| p.name == *part)
                        .ok_or_else(|| format!("unknown initial-state part `{part}`"))?;
                    // Axis suffixes refer to initial conditions here. On
                    // probes they are reserved for network body components.
                    let quantity = match field.as_str() {
                        "position-x" => "position",
                        "velocity-x" => "velocity",
                        "angular-velocity-z" => "angular-velocity",
                        "temperature"
                            if target.kind == DraftPartKind::Cavity
                                && target.physics.contains(&PhysicsDomain::Fluid) =>
                        {
                            return Err(format!(
                                "initial temperature of `{part}` changes the gas mass at prescribed pressure"
                            ));
                        }
                        other => other,
                    };
                    let Some(Reading::State(slot)) = self.reading(lowered, target, quantity) else {
                        return Err(format!(
                            "initial-state `{part}.{field}` has no unique matching coordinate"
                        ));
                    };
                    InputAxis::Initial(slot)
                }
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
            };
            axes.push(axis);
        }
        Ok(axes)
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
                FullStateEntry::Gas {
                    node, reference_m3, ..
                } => {
                    let g = system
                        .state::<ClosedGasParcel>(*node)
                        .ok_or(inv("missing gas"))?;
                    out[i] = g.volume_m3() / reference_m3;
                    out[i + 1] = g.gas_state().temperature;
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
                FullStateEntry::Gas {
                    node, reference_m3, ..
                } => {
                    let g = system
                        .state::<ClosedGasParcel>(*node)
                        .ok_or(inv("missing gas"))?;
                    // Preserve an untouched coordinate bit-for-bit during
                    // a perturbation of a different state.
                    let volume = if state[i] == g.volume_m3() / reference_m3 {
                        g.volume_m3()
                    } else {
                        state[i] * reference_m3
                    };
                    if volume != g.volume_m3() || state[i + 1] != g.gas_state().temperature {
                        let next = g
                            .at_volume_temperature(volume, state[i + 1])
                            .map_err(|_| inv("gas"))?;
                        system.set_accepted_state(*node, next)?;
                    }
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
                    out.push(format!("{part}.volume_ratio"));
                    out.push(format!("{part}.temperature_k"));
                }
            }
        }
        out
    }
}

/// A final-value adjoint terminates at the last observation, which can
/// precede the horizon. Both eligibility and execution use this same grid.
fn final_sample<'a>(
    asm: &'a AdmittedAssembly,
    probe_name: &str,
) -> std::result::Result<(&'a ProbeDecl, f64, Option<f64>), String> {
    let input = asm.draft.input();
    let tp = &input.time_plan;
    let StepPolicy::Fixed { dt } = tp.step_policy else {
        return Err("trajectory adjoint requires fixed step policy".to_owned());
    };
    let dt_s = dt.value;
    let horizon = tp.horizon.value;
    let limit = crate::assembly_run::MAX_TRANSIENT_STEPS;
    if (horizon / dt_s).ceil() > (limit + 1) as f64 {
        return Err(format!(
            "trajectory exceeds the {limit} accepted-step limit"
        ));
    }
    let probe = input
        .probes
        .iter()
        .find(|p| p.name == probe_name)
        .ok_or_else(|| format!("unknown probe `{probe_name}`"))?;
    let stride = fixed_probe_stride(probe, dt_s).map_err(|e| e.what)?;
    // Full-rate probes keep a horizon-capped last step. Slower probes
    // retain complete ticks, including a final tick within the forward
    // sampler's tolerance of an endpoint just short of it.
    if stride <= 1.0 {
        return Ok((probe, dt_s, None));
    }
    let period = stride * dt_s;
    let ticks = (horizon / period).floor();
    let next = (ticks + 1.0) * period;
    let last = if (horizon - next).abs() <= fixed_sample_tolerance(dt_s) {
        next
    } else {
        ticks * period
    };
    if !(last > 0.0 && last.is_finite()) {
        return Err(format!("probe `{probe_name}` has only its initial sample"));
    }
    Ok((probe, dt_s, Some(last)))
}

/// Structural and kernel-capability precheck for adjoint differentiation
/// WITHOUT stepping any trajectory or consuming an evaluation budget slot.
pub(super) fn check_probe_adjoint_eligibility(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    probe_name: &str,
    stat: ProbeStatistic,
    gate: &CancelGate,
) -> std::result::Result<(), String> {
    if study.voxel_bytes > 0 {
        return Err("voxel temperatures have no trajectory-adjoint state map".to_owned());
    }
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
        .lower_scoped(&asm.draft, &asm.card_store, gate)
        .map_err(|e| format!("lowering for adjoint failed: {e}"))?;

    if let Err(err) = lowered
        .system
        .check_analysis_capabilities(AnalysisKind::AdjointSensitivity)
    {
        return Err(format!("kernel adjoint capability refused: {err}"));
    }

    match study.spec.analysis {
        AssemblyAnalysisMode::Transient => {
            let (probe_decl, _, _) = final_sample(&asm, probe_name)?;
            let smap = FullTransientStateMap::from_lowered(&lowered);
            smap.inputs(study, &asm, &lowered)?;
            smap.probe(&asm, &lowered, probe_decl)?;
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
    gate: &CancelGate,
) -> std::result::Result<(f64, Vec<f64>), String> {
    if card_params.is_empty() {
        return compute_probe_adjoint_gradient(study, x_cont, &[], probe_name, stat, gate);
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
        .lower_scoped(&asm.draft, &asm.card_store, gate)
        .map_err(|e| format!("lowering for adjoint failed: {e}"))?;
    if let Err(err) = lowered
        .system
        .check_analysis_capabilities(AnalysisKind::AdjointSensitivity)
    {
        return Err(format!("kernel adjoint capability refused: {err}"));
    }
    compute_stationary_probe_adjoint(study, &asm, &mut lowered, probe_name, card_params, gate)
}

/// Return the reading and its gradient in continuous variable order.
/// The transient driver uses centered differences for state transitions.
#[allow(clippy::too_many_lines)]
pub(super) fn compute_probe_adjoint_gradient(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    probe_name: &str,
    stat: ProbeStatistic,
    gate: &CancelGate,
) -> std::result::Result<(f64, Vec<f64>), String> {
    if study.voxel_bytes > 0 {
        return Err("voxel temperatures have no trajectory-adjoint state map".to_owned());
    }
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
        .lower_scoped(&asm.draft, &asm.card_store, gate)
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
            compute_transient_probe_adjoint(study, &asm, &mut lowered, probe_name, gate)
        }
        AssemblyAnalysisMode::Stationary => {
            compute_stationary_probe_adjoint(study, &asm, &mut lowered, probe_name, &[], gate)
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
    gate: &CancelGate,
) -> std::result::Result<(f64, Vec<f64>), String> {
    let (probe_decl, dt_s, elapsed_s) = final_sample(asm, probe_name)?;

    let smap = FullTransientStateMap::from_lowered(lowered);
    let axes = smap.inputs(study, asm, lowered)?;
    let reading = smap.probe(asm, lowered, probe_decl)?;
    let derived = |sys: &System, seed: &mut [f64]| reading.gas_value(sys, seed);
    let mut seed;
    let observation = match (reading, &probe_decl.kind) {
        (
            Reading::State(slot),
            ProbeKind::Thermocouple {
                time_constant: Some(tau),
                ..
            },
        ) => TrajectoryObservation::FirstOrder {
            slot,
            tau_s: tau.value,
        },
        (Reading::State(slot), _) => {
            seed = vec![0.0; smap.dim()];
            seed[slot] = 1.0;
            TrajectoryObservation::Terminal(&seed)
        }
        _ => TrajectoryObservation::Derived(&derived),
    };

    let res = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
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
        let origin = lowered.system.time_s();
        let end_s = origin + asm.draft.input().time_plan.horizon.value;
        let sample = elapsed_s.map(|t| (origin + t, fixed_sample_tolerance(dt_s)));
        lowered.system.trajectory_adjoint_to(
            &smap,
            end_s,
            sample,
            dt_s,
            crate::assembly_run::MAX_TRANSIENT_STEPS,
            observation,
            SensitivityConfig::default().with_checkpoint_budget(128),
            &cx,
        )
    });
    let adj = res.map_err(|e| format!("System::trajectory_adjoint_to failed: {e}"))?;
    let q_final = match (adj.observed_value, reading) {
        (Some(value), _) => value,
        (None, Reading::State(slot)) => adj.final_state[slot],
        _ => return Err("missing derived terminal value".to_owned()),
    };
    let grad = axes
        .into_iter()
        .map(|axis| match axis {
            InputAxis::Boundary(i) => adj.grad_boundary_total[i],
            InputAxis::Initial(i) => adj.grad_initial_state[i],
        })
        .collect();
    Ok((q_final, grad))
}

/// Stationary adjoint for smooth 1-D steady conductance (`dim() == 0`, e.g.,
/// `srm1453_slab.fsim`) using `System::step_sensitivity_adjoint` (real IFT
/// transpose solve via `fs_adjoint::ift_gradient_matfree`!) + exact geometric
/// conductance pullback `dQ/dlx = -Q/lx`, `dQ/dly = Q/ly`, `dQ/dlz = Q/lz`, which
/// holds for any conductivity that depends on the two face temperatures alone.
#[allow(clippy::too_many_lines)]
fn compute_stationary_probe_adjoint(
    study: &AdmittedStudy,
    asm: &AdmittedAssembly,
    lowered: &mut LoweredSystem,
    probe_name: &str,
    card_params: &[CardUncertaintyParam],
    gate: &CancelGate,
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
    let step_adj = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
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
    if card_params.is_empty() {
        return Ok((q_val, grad));
    }
    // A card's uncertainty shifts all its values by one amount. Heat changes with that amount by
    // (ly * lz / lx) * (Ta - Tb), whether the conductivity follows the two faces or is one number.
    let mut parts = asm.draft.input().parts.iter();
    let part = parts.find(|p| p.entity == *target);
    let Some(DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz })) =
        part.map(|p| &p.geometry)
    else {
        return Err("stationary card pullback requires Box conductance geometry".into());
    };
    let port_b = lowered
        .system
        .port(node, "b")
        .ok_or_else(|| format!("probe `{probe_name}` target node has no conductance port `b`"))?;
    let across = lowered.system.last_input(port_a)[0] - lowered.system.last_input(port_b)[0];
    for cp in card_params {
        if !(cp.nominal > 0.0 && cp.nominal.is_finite()) {
            return Err(format!(
                "stationary card pullback `{}` requires positive finite nominal conductivity",
                cp.name
            ));
        }
        grad.push(bar_y * (ly.value * lz.value / lx.value) * across);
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

/// Artifact M4 hybrid adjoint physics diagnostics re-exported into L6 `fs-cli`,
/// paired with [`LedgerSnapshotStore`] implementing L1
/// `fs_ad::revolve::SnapshotStore<Vec<f64>>` directly atop `fs_ledger::Ledger`
/// for byte-exact Revolve checkpoint spilling across long commercial-kitchen
/// ASTM cycles.
#[allow(unused_imports)]
pub(crate) use fs_voi::hybrid_diagnostics::{
    AdjointPhysicsDiagnostics, CandidateMechanism, CanonicalByteSnapshotStore, FimDiagnosticReport,
    HybridDiagnosticError, HybridSwitchAdjointReport, HybridThermostatParams,
    IftThermalEquilibriumReport, RankedMechanism, RevolveCycleAdjointReport, ThermalCycleParams,
    evaluate_hybrid_thermostat_primal, run_hybrid_thermostat_saltation_adjoint,
    run_ift_convective_radiative_adjoint, run_revolve_thermal_cycle_adjoint,
};

/// L6 implementation of L1 [`fs_ad::revolve::SnapshotStore`] that spills
/// Revolve adjoint checkpoints byte-identically into an [`fs_ledger::Ledger`]
/// content-addressed artifact store.
#[allow(dead_code)]
pub(crate) struct LedgerSnapshotStore<'a> {
    ledger: &'a mut fs_ledger::Ledger,
    keys: BTreeMap<u64, fs_blake3::ContentHash>,
    /// Total canonical bytes spilled into `fs-ledger`.
    pub bytes_spilled: u64,
    /// Total canonical bytes restored from `fs-ledger`.
    pub bytes_restored: u64,
}

#[allow(dead_code)]
impl<'a> LedgerSnapshotStore<'a> {
    /// Wrap an open `fs-ledger` instance as a byte-exact Revolve snapshot spill store.
    pub(crate) fn new(ledger: &'a mut fs_ledger::Ledger) -> Self {
        Self {
            ledger,
            keys: BTreeMap::new(),
            bytes_spilled: 0,
            bytes_restored: 0,
        }
    }
}

impl fs_ad::revolve::SnapshotStore<Vec<f64>> for LedgerSnapshotStore<'_> {
    fn write(&mut self, key: u64, state: &Vec<f64>) {
        let bytes = CanonicalByteSnapshotStore::encode_state(state);
        self.bytes_spilled += bytes.len() as u64;
        let receipt = self
            .ledger
            .put_artifact("revolve-snapshot-v1", &bytes, None)
            .expect("ledger spill put_artifact succeeded");
        self.keys.insert(key, receipt.hash);
    }

    fn read(&mut self, key: u64) -> Vec<f64> {
        let hash = self.keys.get(&key).expect("ledger snapshot key present");
        let bytes = self
            .ledger
            .get_artifact(hash)
            .expect("ledger spill get_artifact succeeded")
            .expect("ledger snapshot artifact present");
        self.bytes_restored += bytes.len() as u64;
        CanonicalByteSnapshotStore::decode_state(&bytes)
    }

    fn evict(&mut self, key: u64) {
        self.keys.remove(&key);
    }
}

#[cfg(test)]
mod hybrid_m4_ledger_spill_tests {
    use super::*;

    #[test]
    fn revolve_3600s_ledger_spill_matches_in_ram_binomial_adjoint() {
        let mut ledger = fs_ledger::Ledger::open(":memory:").expect("in-memory ledger");
        let mut spill = LedgerSnapshotStore::new(&mut ledger);
        let params = ThermalCycleParams {
            t_init_k: 295.0,
            t_amb_k: 295.0,
            heat_capacity_j_k: 52_000.0,
            heater_power_w: 16_500.0,
            loss_conductance_w_k: 14.5,
            rad_coeff_w_k4: 1.8e-8,
            dt_s: 1.0,
            steps: 3_600,
        };
        let rep = run_revolve_thermal_cycle_adjoint(&params, 12, Some((&mut spill, 4)))
            .expect("ledger-spilled 3600s revolve adjoint");
        let stats = rep.spill_stats.expect("spill stats");
        assert!(stats.spills > 0 && stats.restores > 0);
        assert!(spill.bytes_spilled > 0 && spill.bytes_restored > 0);
        assert!(rep.first_law_energy_defect_rel <= 1e-12);
        assert!(rep.second_law_entropy_gen_j_k > 0.0);
    }
}
