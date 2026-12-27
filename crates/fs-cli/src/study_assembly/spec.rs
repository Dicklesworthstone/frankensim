//! Parser, Five-Explicits admission, and self-contained snapshot loader for
//! `(assembly-study "<name>" ...)` specifications (`3gc12.11.12`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_evidence::uncertainty::RequirementRelation;
use fs_fsim::ast::{Node, NodeKind};
use fs_fsim::codec::{AdmittedAssembly, AssemblyAnalysisMode, PackCatalog, admit_assembly_source};
use fs_fsim::sexpr;
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{ProbeKind, StepPolicy};

use super::adjoint::check_tangent_card_support_for;
use super::eval::{CardUncertaintyParam, discover_card_uncertainties_from_assembly};
use crate::assembly_run::{probe_label_dims, resolve_admitted_probe_metadata};
use crate::study::read_input_snapshot;
use crate::{MAX_PROJECT_BYTES, exit};

pub(super) const STUDY_SCHEMA_VERSION: i64 = 1;
pub(super) const MAX_STUDY_ARTIFACT_BYTES: u64 = 16 * 1024 * 1024;
const STUDY_IDENTITY_DOMAIN: &str = "org.frankensim.fs-cli.assembly-study-identity.v1";
const MAX_PACK_BYTES: u64 = 4 * 1024 * 1024;
const MAX_DISCRETE_OPTIONS: usize = 16;
const MAX_LHS_DESIGN_CELLS: usize = 4_000_000;
const MAX_QMC_SOBOL_DIM: usize = 10;

#[derive(Debug)]
pub(super) struct Failure {
    pub(super) code: &'static str,
    pub(super) message: String,
    pub(super) exit: u8,
}

impl Failure {
    pub(super) fn refused(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit: exit::REFUSED,
        }
    }

    pub(super) fn input(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit: exit::INPUT,
        }
    }

    pub(super) fn budget(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit: exit::BUDGET,
        }
    }
}

pub(super) type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StudyKind {
    Design,
    Uncertainty,
}

impl StudyKind {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Design => "design",
            Self::Uncertainty => "uncertainty",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProbeStatistic {
    Final,
    Max,
    Min,
    BeatFrequency,
    PeakToPeak,
}

impl ProbeStatistic {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Final => "final",
            Self::Max => "max",
            Self::Min => "min",
            Self::BeatFrequency => "beat-frequency",
            Self::PeakToPeak => "peak-to-peak",
        }
    }

    fn parse(s: &str) -> Result<Self> {
        match s {
            "final" => Ok(Self::Final),
            "max" => Ok(Self::Max),
            "min" => Ok(Self::Min),
            "beat-frequency" => Ok(Self::BeatFrequency),
            "peak-to-peak" => Ok(Self::PeakToPeak),
            other => Err(Failure::refused(
                "cli-assembly-study-admit",
                format!(
                    "unsupported probe stat `{other}`; expected final, max, min, beat-frequency, or peak-to-peak"
                ),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ObjectiveSense {
    Minimize,
    Maximize,
    Target,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OptimizerMethod {
    Auto,
    Adjoint,
    Dfo,
    Doe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UqMethod {
    Lhs,
    Qmc,
    AnytimePassProb,
    Tangent,
}

impl UqMethod {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Lhs => "lhs",
            Self::Qmc => "qmc",
            Self::AnytimePassProb => "anytime-pass-prob",
            Self::Tangent => "tangent",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum VarTarget {
    Source { name: String },
    Geometry { part: String, field: String },
    Joint { name: String, field: String },
    Initial { part: String, field: String },
    Card { part: String },
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ContinuousVarSpec {
    pub(super) name: String,
    pub(super) target: VarTarget,
    pub(super) initial: QtyAny,
    pub(super) lower: QtyAny,
    pub(super) upper: QtyAny,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct DiscreteCardVarSpec {
    pub(super) name: String,
    pub(super) part: String,
    pub(super) initial_index: usize,
    pub(super) option_paths: Vec<String>,
    pub(super) option_bytes: Vec<Vec<u8>>,
    pub(super) option_hashes: Vec<ContentHash>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ObjectiveSpec {
    pub(super) probe: String,
    pub(super) stat: ProbeStatistic,
    pub(super) sense: ObjectiveSense,
    pub(super) target: Option<QtyAny>,
    pub(super) target_text: Option<String>,
    pub(super) resolved_unit: String,
    pub(super) resolved_dims: Option<Dims>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ConstraintSpec {
    pub(super) name: String,
    pub(super) probe: String,
    pub(super) stat: ProbeStatistic,
    pub(super) relation: RequirementRelation,
    pub(super) limit: QtyAny,
    pub(super) limit_text: Option<String>,
    pub(super) resolved_unit: String,
    pub(super) resolved_dims: Option<Dims>,
}

/// One parameter override applied inside an operating-envelope scenario.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ScenarioOverrideSpec {
    pub(super) target: VarTarget,
    pub(super) value: QtyAny,
}

/// One declared operating-envelope scenario evaluated for every candidate
/// design in a robust design sweep / optimization (`f85xj.6.14.2`).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct OperatingScenarioSpec {
    pub(super) name: String,
    pub(super) overrides: Vec<ScenarioOverrideSpec>,
}

#[derive(Debug, Clone)]
pub(super) struct OptimizerSpec {
    pub(super) method: OptimizerMethod,
    pub(super) gradient_tol: f64,
    pub(super) kkt_tol: f64,
    pub(super) max_iters: usize,
}

impl Default for OptimizerSpec {
    fn default() -> Self {
        Self {
            method: OptimizerMethod::Auto,
            gradient_tol: 1.0e-4,
            kkt_tol: 1.0e-6,
            max_iters: 25,
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct UqRequirementSpec {
    pub(super) id: String,
    pub(super) probe: String,
    pub(super) stat: ProbeStatistic,
    pub(super) relation: RequirementRelation,
    pub(super) limit: QtyAny,
    pub(super) limit_text: Option<String>,
    pub(super) resolved_unit: String,
    pub(super) resolved_dims: Option<Dims>,
}

#[derive(Debug, Clone)]
pub(super) struct UncertaintySpec {
    pub(super) method: UqMethod,
    pub(super) probe: String,
    pub(super) stat: ProbeStatistic,
    pub(super) resolved_unit: String,
    pub(super) resolved_dims: Option<Dims>,
    pub(super) samples: usize,
    pub(super) replicates: usize,
    pub(super) alpha: f64,
    pub(super) half_width: f64,
    pub(super) dro_radius: f64,
    pub(super) propagate_cards: bool,
    pub(super) requirement: Option<UqRequirementSpec>,
}

#[derive(Debug, Clone)]
pub(super) struct StudySpec {
    pub(super) name: String,
    pub(super) seed: u64,
    pub(super) wall_budget_s: f64,
    pub(super) mem_budget_bytes: u64,
    pub(super) max_evals: usize,
    pub(super) granted_ops: Vec<String>,
    pub(super) kind: StudyKind,
    pub(super) assembly_rel_path: String,
    pub(super) material_rel_paths: Vec<String>,
    pub(super) interface_rel_paths: Vec<String>,
    pub(super) analysis: AssemblyAnalysisMode,
    pub(super) continuous_vars: Vec<ContinuousVarSpec>,
    pub(super) discrete_vars: Vec<DiscreteCardVarSpec>,
    pub(super) scenarios: Vec<OperatingScenarioSpec>,
    pub(super) objective: Option<ObjectiveSpec>,
    pub(super) constraints: Vec<ConstraintSpec>,
    pub(super) optimizer: OptimizerSpec,
    pub(super) uncertainty: Option<UncertaintySpec>,
}

/// Self-contained admitted assembly study retaining all referenced assembly and
/// card-pack bytes so execution and `--resume` never re-read external paths.
pub(super) struct AdmittedStudy {
    pub(super) spec: StudySpec,
    pub(super) study_source: String,
    pub(super) study_id: ContentHash,
    pub(super) assembly_bytes: Vec<u8>,
    pub(super) base_pack_bytes: Vec<Vec<u8>>,
    pub(super) base_assembly: AdmittedAssembly,
    /// Selected claims in their admitted order for checkpoint validation and execution.
    pub(super) card_params: Vec<CardUncertaintyParam>,
    /// Nominal grid workspace. Check it again when a trial changes the grid.
    pub(super) voxel_bytes: u64,
    /// Only admission work, excluding any wait between preparing and executing a study.
    pub(super) setup_wall_s: f64,
    /// Intersected wall-time ceiling `min(study.wall_budget_s, base_assembly.wall_budget_s)`.
    pub(super) effective_wall_budget_s: f64,
    /// Intersected memory ceiling `min(study.mem_budget_bytes, base_assembly.mem_budget_bytes)`.
    pub(super) effective_mem_budget_bytes: u64,
    /// Preflight-verified total memory estimate (retained inputs + workspace + output).
    pub(super) estimated_mem_bytes: u64,
    /// Narrowed assembly ops propagated into materialized assemblies.
    pub(super) effective_assembly_ops: Vec<String>,
    /// Canonical intersected grant list recorded in the ledger capability explicit.
    pub(super) effective_study_grants: Vec<String>,
    pub(super) adjoint_granted: bool,
    pub(super) dfo_granted: bool,
    pub(super) uq_granted: bool,
    /// Size of the checked Cartesian product, including the single empty tuple.
    pub(super) discrete_combos: usize,
    pub(super) uq_dim: usize,
    pub(super) uq_planned_samples: usize,
    pub(super) uq_replicates: usize,
    pub(super) uq_samples_per_replicate: usize,
    pub(super) tangent_required_evals: usize,
}

/// Quick head-form check used by `study.rs` routing before full admission.
pub(super) fn looks_like_source(source: &str) -> bool {
    let mut rest = source;
    loop {
        rest = rest.trim_start();
        if let Some(after_semi) = rest.strip_prefix(';') {
            rest = match after_semi.find('\n') {
                Some(idx) => &after_semi[idx + 1..],
                None => "",
            };
        } else {
            break;
        }
    }
    rest.starts_with("(assembly-study")
        && rest[15..]
            .chars()
            .next()
            .is_none_or(|c| c.is_whitespace() || c == '(' || c == ')' || c == ';')
}

pub(super) fn looks_like_path(path: &Path) -> bool {
    let Ok(bytes) = read_input_snapshot(path, MAX_PROJECT_BYTES) else {
        return false;
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return false;
    };
    looks_like_source(text)
}

pub(super) fn load_study_from_path(path: &Path, input_limit: u64) -> Result<AdmittedStudy> {
    let bytes = read_input_snapshot(path, input_limit.min(MAX_PROJECT_BYTES))
        .map_err(|e| Failure::input("cli-assembly-study-read", e))?;
    let source = std::str::from_utf8(&bytes).map_err(|e| {
        Failure::refused(
            "cli-assembly-study-utf8",
            format!("study source is not valid UTF-8: {e}"),
        )
    })?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    admit_study_source(source, base_dir, input_limit)
}

#[allow(clippy::too_many_lines)]
pub(super) fn admit_study_source(
    source: &str,
    base_dir: &Path,
    input_limit: u64,
) -> Result<AdmittedStudy> {
    let mut remaining = input_limit
        .checked_sub(source.len() as u64)
        .ok_or_else(|| {
            Failure::budget(
                "cli-assembly-study-input-budget",
                "study source exceeds its input-storage allowance",
            )
        })?;
    // Assets coexist in the prepared model. Bound every allocation by the
    // shared remainder, including discrete alternatives, rather than checking
    // the total only after all files have been retained.
    let mut read = |path: &Path, file_limit: u64| -> std::result::Result<Vec<u8>, String> {
        let bytes = read_input_snapshot(path, file_limit.min(remaining))?;
        remaining = remaining
            .checked_sub(bytes.len() as u64)
            .ok_or("assembly study exceeded its input-storage allowance")?;
        Ok(bytes)
    };
    let mut spec = parse_study_spec_only(source)?;
    // Load discrete card option bytes from disk relative to base_dir.
    for dv in &mut spec.discrete_vars {
        let mut option_bytes = Vec::with_capacity(dv.option_paths.len());
        let mut option_hashes = Vec::with_capacity(dv.option_paths.len());
        for rel in &dv.option_paths {
            let p = resolve_rel(base_dir, rel);
            let b = read(&p, MAX_PACK_BYTES).map_err(|e| {
                Failure::input(
                    "cli-assembly-study-pack",
                    format!("cannot read option card pack `{rel}`: {e}"),
                )
            })?;
            option_hashes.push(hash_bytes(&b));
            option_bytes.push(b);
        }
        dv.option_bytes = option_bytes;
        dv.option_hashes = option_hashes;
    }

    // Load referenced assembly + card packs relative to study directory.
    let asm_path = resolve_rel(base_dir, &spec.assembly_rel_path);
    let assembly_bytes = read(&asm_path, MAX_PROJECT_BYTES).map_err(|e| {
        Failure::input(
            "cli-assembly-study-model",
            format!("cannot read assembly `{}`: {e}", spec.assembly_rel_path),
        )
    })?;
    let mut base_pack_bytes = Vec::new();
    let mut base_pack_hashes = Vec::new();
    for rel in spec
        .material_rel_paths
        .iter()
        .chain(&spec.interface_rel_paths)
    {
        let p = resolve_rel(base_dir, rel);
        let b = read(&p, MAX_PACK_BYTES).map_err(|e| {
            Failure::input(
                "cli-assembly-study-pack",
                format!("cannot read card pack `{rel}`: {e}"),
            )
        })?;
        base_pack_hashes.push(hash_bytes(&b));
        base_pack_bytes.push(b);
    }
    let pack_refs: Vec<&[u8]> = base_pack_bytes.iter().map(Vec::as_slice).collect();
    let catalog =
        PackCatalog::from_raw_bytes(&pack_refs).map_err(|e| Failure::refused(e.code, e.what))?;
    let base_assembly = admit_assembly_source(&assembly_bytes, &catalog)
        .map_err(|e| Failure::refused(e.code, e.what))?;

    finish_admitted_study(
        spec,
        source,
        assembly_bytes,
        base_pack_bytes,
        &base_pack_hashes,
        base_assembly,
    )
}

/// Source-free in-memory admission used during `frankensim study --resume`
/// from retained ledger bytes without touching the filesystem.
pub(super) fn admit_study_source_in_memory(
    source: &str,
    assembly_bytes: Vec<u8>,
    base_pack_bytes: Vec<Vec<u8>>,
    base_pack_hashes: &[ContentHash],
    discrete_option_groups: Vec<Vec<Vec<u8>>>,
    base_assembly: AdmittedAssembly,
) -> Result<AdmittedStudy> {
    let mut spec = parse_study_spec_only(source)?;
    if discrete_option_groups.len() != spec.discrete_vars.len() {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            "retained discrete option pack count does not match study declaration",
        ));
    }
    for (dv, grp) in spec.discrete_vars.iter_mut().zip(discrete_option_groups) {
        if grp.len() != dv.option_paths.len() {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "retained option count mismatch for discrete variable `{}`",
                    dv.name
                ),
            ));
        }
        dv.option_hashes = grp.iter().map(|b| hash_bytes(b)).collect();
        dv.option_bytes = grp;
    }
    finish_admitted_study(
        spec,
        source,
        assembly_bytes,
        base_pack_bytes,
        base_pack_hashes,
        base_assembly,
    )
}

fn voxel_workspace(components: &[fs_system::ComponentLoweringReceipt]) -> u64 {
    // Estimate 4 KiB per voxel for staggered face fields, pressure/momentum
    // stencils and solver scratch, temperature and the transient cache.
    components
        .iter()
        .filter(|c| {
            matches!(
                c.chosen_fidelity,
                fs_scenario::assembly::draft::FidelityRung::LatticeBoltzmann { .. }
            )
        })
        .flat_map(|c| &c.parameter_sources)
        .filter(|p| p.parameter == "voxel_count")
        .fold(0_u64, |bytes, p| {
            bytes.saturating_add((p.value as u64).saturating_mul(4096))
        })
}

fn check_voxel_memory(base: u64, grid: u64, limit: u64) -> Result<u64> {
    base.checked_add(grid).filter(|&n| n <= limit).ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-memory-budget",
            format!("estimated study footprint {base} B plus voxel workspace {grid} B exceeds effective memory ceiling {limit} B"),
        )
    })
}

pub(super) fn inspect_parts(
    base: &AdmittedAssembly,
) -> Result<Vec<fs_system::ComponentLoweringReceipt>> {
    crate::assembly_run::lowering_registry_for(
        base.precision,
        fs_system::FidelitySelectionPolicy::FirstRegistered,
    )
    .inspect_components(&base.draft, &base.card_store)
    .map_err(|e| {
        Failure::refused(
            "cli-assembly-study-lower",
            format!("component inspection failed: {e}"),
        )
    })
}

pub(super) fn check_trial_grid(study: &AdmittedStudy, asm: &AdmittedAssembly) -> Result<()> {
    if study.voxel_bytes > 0 {
        check_voxel_memory(
            study.estimated_mem_bytes - study.voxel_bytes,
            voxel_workspace(&inspect_parts(asm)?),
            study.effective_mem_budget_bytes,
        )?;
    }
    Ok(())
}

fn finish_admitted_study(
    mut spec: StudySpec,
    source: &str,
    assembly_bytes: Vec<u8>,
    base_pack_bytes: Vec<Vec<u8>>,
    base_pack_hashes: &[ContentHash],
    base_assembly: AdmittedAssembly,
) -> Result<AdmittedStudy> {
    let caps = intersect_limits_and_grants(&spec, &base_assembly)?;
    let started = Instant::now();
    let memory = |study: &StudySpec, plan: &PreflightPlan| {
        estimate_and_check_memory_budget(
            study,
            source,
            &assembly_bytes,
            &base_pack_bytes,
            &base_assembly,
            plan,
            caps.effective_mem_budget_bytes,
        )
    };
    // Reject impossible sample shapes, trial counts and memory requests
    // before querying card properties. A card-only study needs
    // at least one eligible claim. Never assume one in the actual plan.
    let discover = spec.kind == StudyKind::Uncertainty
        && spec
            .uncertainty
            .as_ref()
            .is_some_and(|uq| uq.propagate_cards);
    let min_cards = usize::from(discover && spec.continuous_vars.is_empty());
    let mut plan = preflight_study_plan(&spec, min_cards)?;
    let mut estimated_mem_bytes = memory(&spec, &plan)?;
    let voxel = crate::assembly_run::has_voxel_flow(&base_assembly);
    if voxel && spec.analysis != AssemblyAnalysisMode::Transient {
        return Err(Failure::refused(
            "cli-assembly-study-analysis",
            "voxel CHT studies require transient analysis",
        ));
    }
    let receipt = validate_and_resolve_study_probe_units(&mut spec, &base_assembly)?;
    super::eval::validate_scenario_overrides(&base_assembly, &spec.scenarios)?;
    let components = match receipt {
        Some(r) => r.components,
        None if discover || voxel => inspect_parts(&base_assembly)?,
        None => Vec::new(),
    };
    let voxel_bytes = voxel_workspace(&components);
    let card_params = if discover {
        let params = discover_card_uncertainties_from_assembly(&base_assembly, &components)?;
        plan = preflight_study_plan(&spec, params.len())?;
        estimated_mem_bytes = memory(&spec, &plan)?;
        if !params.is_empty()
            && spec
                .uncertainty
                .as_ref()
                .is_some_and(|uq| uq.method == UqMethod::Tangent)
        {
            check_tangent_card_support_for(&spec, &base_assembly, &params)
                .map_err(|reason| Failure::refused("cli-assembly-study-uq", reason))?;
        }
        params
    } else {
        Vec::new()
    };
    let estimated_mem_bytes = check_voxel_memory(
        estimated_mem_bytes,
        voxel_bytes,
        caps.effective_mem_budget_bytes,
    )?;
    let setup_wall_s = started.elapsed().as_secs_f64();

    let assembly_hash = hash_bytes(&assembly_bytes);
    let study_source_hash = hash_bytes(source.as_bytes());
    let mut preimage = Vec::new();
    preimage.extend_from_slice(study_source_hash.as_bytes());
    preimage.extend_from_slice(assembly_hash.as_bytes());
    for h in base_pack_hashes {
        preimage.extend_from_slice(h.as_bytes());
    }
    for dv in &spec.discrete_vars {
        for h in &dv.option_hashes {
            preimage.extend_from_slice(h.as_bytes());
        }
    }
    let study_id = hash_domain(STUDY_IDENTITY_DOMAIN, &preimage);
    Ok(AdmittedStudy {
        voxel_bytes,
        spec,
        study_source: source.to_owned(),
        study_id,
        assembly_bytes,
        base_pack_bytes,
        base_assembly,
        card_params,
        setup_wall_s,
        effective_wall_budget_s: caps.effective_wall_budget_s,
        effective_mem_budget_bytes: caps.effective_mem_budget_bytes,
        estimated_mem_bytes,
        effective_assembly_ops: caps.effective_assembly_ops,
        effective_study_grants: caps.effective_study_grants,
        adjoint_granted: caps.adjoint_granted,
        dfo_granted: caps.dfo_granted,
        uq_granted: caps.uq_granted,
        discrete_combos: plan.discrete_combos,
        uq_dim: plan.uq_dim,
        uq_planned_samples: plan.uq_planned_samples,
        uq_replicates: plan.uq_replicates,
        uq_samples_per_replicate: plan.uq_samples_per_replicate,
        tangent_required_evals: plan.tangent_required_evals,
    })
}

struct EffectiveCapabilities {
    effective_wall_budget_s: f64,
    effective_mem_budget_bytes: u64,
    effective_assembly_ops: Vec<String>,
    effective_study_grants: Vec<String>,
    adjoint_granted: bool,
    dfo_granted: bool,
    uq_granted: bool,
}

#[derive(Default)]
struct PreflightPlan {
    discrete_combos: usize,
    uq_dim: usize,
    uq_planned_samples: usize,
    uq_replicates: usize,
    uq_samples_per_replicate: usize,
    tangent_required_evals: usize,
}

pub(super) fn op_granted(grants: &[String], required: &str) -> bool {
    grants.iter().any(|g| {
        g == required
            || g == "*"
            || g.strip_suffix(".*").is_some_and(|prefix| {
                required == prefix
                    || required
                        .strip_prefix(prefix)
                        .is_some_and(|tail| tail.starts_with('.'))
            })
    })
}

fn intersect_limits_and_grants(
    spec: &StudySpec,
    base_assembly: &AdmittedAssembly,
) -> Result<EffectiveCapabilities> {
    let effective_wall_budget_s = spec.wall_budget_s.min(base_assembly.wall_budget_s);
    if !(effective_wall_budget_s.is_finite() && effective_wall_budget_s > 0.0) {
        return Err(Failure::refused(
            "cli-assembly-study-budget",
            format!(
                "intersected wall-time budget must be positive finite (study={}s, model={}s)",
                spec.wall_budget_s, base_assembly.wall_budget_s
            ),
        ));
    }
    let effective_mem_budget_bytes = spec.mem_budget_bytes.min(base_assembly.mem_budget_bytes);
    if effective_mem_budget_bytes == 0 {
        return Err(Failure::refused(
            "cli-assembly-study-memory-budget",
            format!(
                "intersected memory budget is zero (study={} B, model={} B)",
                spec.mem_budget_bytes, base_assembly.mem_budget_bytes
            ),
        ));
    }

    if spec.granted_ops.iter().any(|g| g.trim().is_empty()) {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            "capability `(allow ...)` entries must be non-empty",
        ));
    }

    if !op_granted(&spec.granted_ops, "fs-system") {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            format!(
                "study `{}` requires capability `fs-system` (granted: {:?})",
                spec.name, spec.granted_ops
            ),
        ));
    }

    let req_asm_op = format!("assembly.{}", spec.analysis.as_str());
    if !op_granted(&base_assembly.granted_ops, &req_asm_op) {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            format!(
                "base assembly `{}` does not grant required operation `{req_asm_op}` (model ops: {:?})",
                base_assembly.name, base_assembly.granted_ops
            ),
        ));
    }
    let study_declares_asm_ops = spec
        .granted_ops
        .iter()
        .any(|g| g == "assembly" || g.starts_with("assembly."));
    if study_declares_asm_ops && !op_granted(&spec.granted_ops, &req_asm_op) {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            format!(
                "study `{}` assembly op restriction excludes required `{req_asm_op}` (granted: {:?})",
                spec.name, spec.granted_ops
            ),
        ));
    }

    let study_adjoint = op_granted(&spec.granted_ops, "fs-adjoint");
    let model_adjoint = op_granted(&base_assembly.granted_ops, "assembly.adjoint");
    let study_asm_adjoint =
        !study_declares_asm_ops || op_granted(&spec.granted_ops, "assembly.adjoint");
    let adjoint_granted = study_adjoint && model_adjoint && study_asm_adjoint;
    let dfo_granted = op_granted(&spec.granted_ops, "fs-dfo");
    let uq_granted = op_granted(&spec.granted_ops, "fs-uq");

    let missing_adjoint_detail = || -> String {
        if !study_adjoint {
            format!(
                "study `{}` omits required capability `fs-adjoint` (granted: {:?})",
                spec.name, spec.granted_ops
            )
        } else if !model_adjoint {
            format!(
                "base assembly `{}` omits required operation `assembly.adjoint` (model ops: {:?})",
                base_assembly.name, base_assembly.granted_ops
            )
        } else {
            format!(
                "study `{}` assembly op restriction excludes `assembly.adjoint` (granted: {:?})",
                spec.name, spec.granted_ops
            )
        }
    };

    match spec.kind {
        StudyKind::Design => match spec.optimizer.method {
            OptimizerMethod::Adjoint => {
                if !spec.scenarios.is_empty() {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        "design `:method adjoint` cannot optimize multi-scenario minimax operating envelopes; use `:method doe`, `:method dfo`, or `:method auto`",
                    ));
                }
                if !adjoint_granted {
                    return Err(Failure::refused(
                        "cli-assembly-study-capability",
                        format!(
                            "design `:method adjoint` refused: {}",
                            missing_adjoint_detail()
                        ),
                    ));
                }
            }
            OptimizerMethod::Dfo => {
                if !dfo_granted {
                    return Err(Failure::refused(
                        "cli-assembly-study-capability",
                        format!(
                            "design `:method dfo` refused: study `{}` omits required capability `fs-dfo` (granted: {:?})",
                            spec.name, spec.granted_ops
                        ),
                    ));
                }
            }
            OptimizerMethod::Doe => {
                if !uq_granted {
                    return Err(Failure::refused(
                        "cli-assembly-study-capability",
                        format!(
                            "design `:method doe` refused: study `{}` omits required capability `fs-uq` (granted: {:?})",
                            spec.name, spec.granted_ops
                        ),
                    ));
                }
            }
            OptimizerMethod::Auto => {
                if !spec.scenarios.is_empty() && !dfo_granted {
                    return Err(Failure::refused(
                        "cli-assembly-study-capability",
                        format!(
                            "multi-scenario design `:method auto` requires `fs-dfo` because minimax operating-envelope objectives are nonsmooth (granted: {:?})",
                            spec.granted_ops
                        ),
                    ));
                }
                if !adjoint_granted && !dfo_granted {
                    return Err(Failure::refused(
                        "cli-assembly-study-capability",
                        format!(
                            "design `:method auto` requires at least one authorized solver (`fs-adjoint`+model `assembly.adjoint`, or `fs-dfo`): {}; and `fs-dfo` is not granted",
                            missing_adjoint_detail()
                        ),
                    ));
                }
            }
        },
        StudyKind::Uncertainty => {
            if !uq_granted {
                return Err(Failure::refused(
                    "cli-assembly-study-capability",
                    format!(
                        "uncertainty study `{}` omits required capability `fs-uq` (granted: {:?})",
                        spec.name, spec.granted_ops
                    ),
                ));
            }
            if let Some(uq) = &spec.uncertainty
                && uq.method == UqMethod::Tangent
                && !adjoint_granted
            {
                return Err(Failure::refused(
                    "cli-assembly-study-capability",
                    format!(
                        "uncertainty `:method tangent` refused: {}",
                        missing_adjoint_detail()
                    ),
                ));
            }
        }
    }

    let mut effective_assembly_ops = vec![req_asm_op.clone()];
    if adjoint_granted {
        effective_assembly_ops.push("assembly.adjoint".to_owned());
    }
    let mut effective_study_grants = vec!["fs-system".to_owned()];
    if adjoint_granted {
        effective_study_grants.push("fs-adjoint".to_owned());
    }
    if dfo_granted {
        effective_study_grants.push("fs-dfo".to_owned());
    }
    if uq_granted {
        effective_study_grants.push("fs-uq".to_owned());
    }
    effective_study_grants.extend(effective_assembly_ops.iter().cloned());

    Ok(EffectiveCapabilities {
        effective_wall_budget_s,
        effective_mem_budget_bytes,
        effective_assembly_ops,
        effective_study_grants,
        adjoint_granted,
        dfo_granted,
        uq_granted,
    })
}

#[allow(clippy::too_many_lines)]
fn preflight_study_plan(spec: &StudySpec, card_count: usize) -> Result<PreflightPlan> {
    match spec.kind {
        StudyKind::Design => {
            let mut discrete_combos = 1usize;
            for dv in &spec.discrete_vars {
                discrete_combos = discrete_combos
                    .checked_mul(dv.option_paths.len())
                    .ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-budget",
                            "discrete variable combination product overflowed usize",
                        )
                    })?;
            }
            Ok(PreflightPlan {
                discrete_combos,
                uq_dim: 0,
                uq_planned_samples: 0,
                uq_replicates: 0,
                uq_samples_per_replicate: 0,
                tangent_required_evals: 0,
            })
        }
        StudyKind::Uncertainty => {
            let uq = spec.uncertainty.as_ref().ok_or_else(|| {
                Failure::refused(
                    "cli-assembly-study-admit",
                    "uncertainty study missing `(uncertainty ...)`",
                )
            })?;
            let n_cont = spec.continuous_vars.len();
            let uq_dim = n_cont.checked_add(card_count).ok_or_else(|| {
                Failure::refused(
                    "cli-assembly-study-budget",
                    "uncertain parameter dimension overflow",
                )
            })?;
            if uq_dim == 0 {
                return Err(Failure::refused(
                    "cli-assembly-study-uq",
                    "uncertainty study found zero uncertain variables or uncertain material-card claims",
                ));
            }
            match uq.method {
                UqMethod::Lhs => {
                    if !(2..=256).contains(&uq.replicates) {
                        return Err(Failure::refused(
                            "cli-assembly-study-budget",
                            format!(
                                "LHS requires replicates in 2..=256 (got {}; do not clamp silently)",
                                uq.replicates
                            ),
                        ));
                    }
                    if !(1..=256).contains(&uq_dim) {
                        return Err(Failure::refused(
                            "cli-assembly-study-budget",
                            format!("LHS supports 1..=256 uncertain parameters (got {uq_dim})"),
                        ));
                    }
                    let min_samples = uq.replicates.checked_mul(2).ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-budget",
                            "LHS replicate * 2 product overflow",
                        )
                    })?;
                    if uq.samples < min_samples || !uq.samples.is_multiple_of(uq.replicates) {
                        return Err(Failure::refused(
                            "cli-assembly-study-budget",
                            format!(
                                "LHS requires samples >= 2 * replicates and divisible by replicates without exceeding ceiling: got samples={}, replicates={} (minimum balanced total={min_samples})",
                                uq.samples, uq.replicates
                            ),
                        ));
                    }
                    let spr = uq.samples / uq.replicates;
                    let planned = uq.replicates.checked_mul(spr).ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-budget",
                            "LHS replicates * samples_per_replicate overflow",
                        )
                    })?;
                    let cells = uq_dim.checked_mul(spr).ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-budget",
                            "LHS design allocation dim * samples_per_replicate overflow",
                        )
                    })?;
                    if cells > MAX_LHS_DESIGN_CELLS {
                        return Err(Failure::refused(
                            "cli-assembly-study-budget",
                            format!(
                                "LHS design requires {cells} cells (dim={uq_dim}, spr={spr}), exceeding maximum {MAX_LHS_DESIGN_CELLS}"
                            ),
                        ));
                    }
                    Ok(PreflightPlan {
                        discrete_combos: 1,
                        uq_dim,
                        uq_planned_samples: planned,
                        uq_replicates: uq.replicates,
                        uq_samples_per_replicate: spr,
                        tangent_required_evals: 0,
                    })
                }
                UqMethod::Qmc => {
                    if !(2..=256).contains(&uq.replicates) {
                        return Err(Failure::refused(
                            "cli-assembly-study-budget",
                            format!(
                                "QMC requires replicates in 2..=256 (got {}; do not clamp silently)",
                                uq.replicates
                            ),
                        ));
                    }
                    if !(1..=MAX_QMC_SOBOL_DIM).contains(&uq_dim) {
                        return Err(Failure::refused(
                            "cli-assembly-study-budget",
                            format!(
                                "QMC supports 1..={MAX_QMC_SOBOL_DIM} uncertain parameters (got {uq_dim}); no MC tail fallback"
                            ),
                        ));
                    }
                    let min_samples = uq.replicates.checked_mul(2).ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-budget",
                            "QMC replicate * 2 product overflow",
                        )
                    })?;
                    if uq.samples < min_samples || !uq.samples.is_multiple_of(uq.replicates) {
                        return Err(Failure::refused(
                            "cli-assembly-study-budget",
                            format!(
                                "QMC requires samples = replicates * 2^k (2^k >= 2) within author ceiling: got samples={}, replicates={}, max_evals={}",
                                uq.samples, uq.replicates, spec.max_evals
                            ),
                        ));
                    }
                    let spr = uq.samples / uq.replicates;
                    if !spr.is_power_of_two() {
                        let next_pow2 = spr.checked_next_power_of_two();
                        let rounded_total = next_pow2.and_then(|p| uq.replicates.checked_mul(p));
                        return Err(Failure::refused(
                            "cli-assembly-study-budget",
                            format!(
                                "QMC requires power-of-two points per replicate >= 2 without rounding past ceiling: samples={}, replicates={} implies spr={spr} (rounding up to {:?} would schedule {:?} > ceiling min(samples={}, max_evals={}))",
                                uq.samples,
                                uq.replicates,
                                next_pow2,
                                rounded_total,
                                uq.samples,
                                spec.max_evals
                            ),
                        ));
                    }
                    let planned = uq.replicates.checked_mul(spr).ok_or_else(|| {
                        Failure::refused(
                            "cli-assembly-study-budget",
                            "QMC replicates * samples_per_replicate overflow",
                        )
                    })?;
                    Ok(PreflightPlan {
                        discrete_combos: 1,
                        uq_dim,
                        uq_planned_samples: planned,
                        uq_replicates: uq.replicates,
                        uq_samples_per_replicate: spr,
                        tangent_required_evals: 0,
                    })
                }
                UqMethod::AnytimePassProb => Ok(PreflightPlan {
                    discrete_combos: 1,
                    uq_dim,
                    uq_planned_samples: uq.samples,
                    uq_replicates: 0,
                    uq_samples_per_replicate: 0,
                    tangent_required_evals: 0,
                }),
                UqMethod::Tangent => {
                    let is_asymmetric = spec
                        .continuous_vars
                        .iter()
                        .any(|v| v.initial.value != v.lower.value.midpoint(v.upper.value));
                    let required = uq_dim
                        .checked_mul(2)
                        .and_then(|v| v.checked_add(2 + usize::from(is_asymmetric)))
                        .ok_or_else(|| {
                            Failure::refused(
                                "cli-assembly-study-budget",
                                "tangent UQ evaluation count overflow",
                            )
                        })?;
                    if spec.max_evals < required {
                        return Err(Failure::refused(
                            "cli-assembly-study-budget",
                            format!(
                                "tangent UQ requires at least {required} evaluations (1 adjoint + 2*{uq_dim} gradient-verification + 1 mean{}), exceeding budget max-evals={}",
                                if is_asymmetric { " + 1 nominal" } else { "" },
                                spec.max_evals
                            ),
                        ));
                    }
                    Ok(PreflightPlan {
                        discrete_combos: 1,
                        uq_dim,
                        uq_planned_samples: 1,
                        uq_replicates: 0,
                        uq_samples_per_replicate: 0,
                        tangent_required_evals: required,
                    })
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn estimate_and_check_memory_budget(
    spec: &StudySpec,
    source: &str,
    assembly_bytes: &[u8],
    base_pack_bytes: &[Vec<u8>],
    base_assembly: &AdmittedAssembly,
    plan: &PreflightPlan,
    effective_mem_budget_bytes: u64,
) -> Result<u64> {
    let overflow = || {
        Failure::refused(
            "cli-assembly-study-memory-budget",
            format!(
                "study `{}` workspace/output memory estimate overflowed u64 (effective limit {} B)",
                spec.name, effective_mem_budget_bytes
            ),
        )
    };
    let to_u64 = |v: usize| u64::try_from(v).map_err(|_| overflow());

    // 1. Exact retained input bytes held in memory and persisted to the ledger.
    let mut retained_input_bytes = to_u64(source.len())?
        .checked_add(to_u64(assembly_bytes.len())?)
        .ok_or_else(overflow)?;
    for b in base_pack_bytes {
        retained_input_bytes = retained_input_bytes
            .checked_add(to_u64(b.len())?)
            .ok_or_else(overflow)?;
    }
    for dv in &spec.discrete_vars {
        for b in &dv.option_bytes {
            retained_input_bytes = retained_input_bytes
                .checked_add(to_u64(b.len())?)
                .ok_or_else(overflow)?;
        }
    }

    // 2. Single-evaluation lowered system & trace footprint.
    let inp = base_assembly.draft.input();
    let entity_count = inp
        .parts
        .len()
        .saturating_add(inp.joints.len())
        .saturating_add(inp.interfaces.len())
        .saturating_add(inp.probes.len())
        .max(1);
    let structural_bytes = to_u64(entity_count)?
        .checked_mul(512)
        .ok_or_else(overflow)?;
    let trace_bytes = match spec.analysis {
        AssemblyAnalysisMode::Transient => {
            let dt = match inp.time_plan.step_policy {
                StepPolicy::Fixed { dt } => dt.value,
                StepPolicy::Adaptive { dt_initial, .. } => dt_initial.value,
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let steps: u64 = if dt > 0.0 && inp.time_plan.horizon.value > 0.0 {
                ((inp.time_plan.horizon.value / dt).ceil() as u64)
                    .saturating_add(1)
                    .min(10_000_000)
            } else {
                1
            };
            let part_floats = to_u64(inp.parts.len().max(1))?
                .checked_mul(4)
                .ok_or_else(overflow)?;
            let per_step_floats = 1u64
                .checked_add(to_u64(inp.probes.len())?)
                .and_then(|v| v.checked_add(part_floats))
                .ok_or_else(overflow)?;
            let per_step_bytes = per_step_floats.checked_mul(8).ok_or_else(overflow)?;
            let multiplier = if spec.kind == StudyKind::Design
                && !matches!(
                    spec.optimizer.method,
                    OptimizerMethod::Dfo | OptimizerMethod::Doe
                )
            {
                2u64
            } else {
                1u64
            };
            steps
                .checked_mul(per_step_bytes)
                .and_then(|v| v.checked_mul(multiplier))
                .ok_or_else(overflow)?
        }
        AssemblyAnalysisMode::Stationary => to_u64(inp.probes.len().max(1))?
            .checked_mul(64)
            .ok_or_else(overflow)?,
        AssemblyAnalysisMode::Modal => to_u64(base_assembly.modal_max_modes.max(1))?
            .checked_mul(128)
            .ok_or_else(overflow)?,
        AssemblyAnalysisMode::Harmonic => {
            to_u64(base_assembly.harmonic_frequencies_hz.len().max(1))?
                .checked_mul(128)
                .ok_or_else(overflow)?
        }
    };
    let eval_workspace_bytes = structural_bytes
        .checked_add(trace_bytes)
        .ok_or_else(overflow)?;

    // 3. Solver / sampler workspace + 4. Retained output artifact size estimate.
    let (solver_workspace_bytes, estimated_output_bytes) = match spec.kind {
        StudyKind::Design => {
            let n = to_u64(spec.continuous_vars.len())?;
            let nd = to_u64(spec.discrete_vars.len())?;
            let evals = to_u64(spec.max_evals)?;
            let nd_bytes = nd.checked_mul(8).ok_or_else(overflow)?;
            let iter_rec = 128u64
                .checked_add(n.checked_mul(16).ok_or_else(overflow)?)
                .and_then(|v| v.checked_add(nd_bytes))
                .ok_or_else(overflow)?;
            let iter_buf = evals.checked_mul(iter_rec).ok_or_else(overflow)?;
            let simplex = n
                .checked_add(1)
                .and_then(|v| v.checked_mul(n.checked_add(1)?))
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(overflow)?;
            // The sweep decodes one tuple at a time. The trace is in iter_buf.
            let solver = iter_buf
                .checked_add(simplex)
                .and_then(|v| v.checked_add(nd_bytes))
                .ok_or_else(overflow)?;
            let out_per_iter = 256u64
                .checked_add(n.checked_mul(32).ok_or_else(overflow)?)
                .ok_or_else(overflow)?;
            let output = evals
                .checked_mul(out_per_iter)
                .and_then(|v| v.checked_add(16_384))
                .ok_or_else(overflow)?;
            (solver, output)
        }
        StudyKind::Uncertainty => {
            let uq = spec.uncertainty.as_ref().expect("validated uq");
            let effective_samples = to_u64(plan.uq_planned_samples.min(spec.max_evals))?;
            let dim = to_u64(plan.uq_dim)?;
            let solver = match uq.method {
                UqMethod::Lhs => {
                    let perms = dim
                        .checked_mul(to_u64(plan.uq_samples_per_replicate)?)
                        .and_then(|v| v.checked_mul(4))
                        .ok_or_else(overflow)?;
                    let obs = effective_samples.checked_mul(8).ok_or_else(overflow)?;
                    let reps = to_u64(plan.uq_replicates)?
                        .checked_mul(16)
                        .ok_or_else(overflow)?;
                    perms
                        .checked_add(obs)
                        .and_then(|v| v.checked_add(reps))
                        .ok_or_else(overflow)?
                }
                UqMethod::Qmc => {
                    let sobol = dim.checked_mul(512).ok_or_else(overflow)?;
                    let obs = effective_samples.checked_mul(8).ok_or_else(overflow)?;
                    let reps = to_u64(plan.uq_replicates)?
                        .checked_mul(16)
                        .ok_or_else(overflow)?;
                    sobol
                        .checked_add(obs)
                        .and_then(|v| v.checked_add(reps))
                        .ok_or_else(overflow)?
                }
                UqMethod::AnytimePassProb => {
                    effective_samples.checked_mul(16).ok_or_else(overflow)?
                }
                UqMethod::Tangent => dim
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(64))
                    .ok_or_else(overflow)?,
            };
            let output = effective_samples
                .checked_mul(32)
                .and_then(|v| v.checked_add(8_192))
                .ok_or_else(overflow)?;
            (solver, output)
        }
    };

    if estimated_output_bytes > MAX_STUDY_ARTIFACT_BYTES {
        return Err(Failure::refused(
            "cli-assembly-study-memory-budget",
            format!(
                "study `{}` planned output artifact estimate {} B exceeds single-artifact ceiling {} B",
                spec.name, estimated_output_bytes, MAX_STUDY_ARTIFACT_BYTES
            ),
        ));
    }

    let total_estimated = retained_input_bytes
        .checked_add(eval_workspace_bytes)
        .and_then(|v| v.checked_add(solver_workspace_bytes))
        .and_then(|v| v.checked_add(estimated_output_bytes))
        .ok_or_else(overflow)?;

    if total_estimated > effective_mem_budget_bytes {
        return Err(Failure::refused(
            "cli-assembly-study-memory-budget",
            format!(
                "study `{}` estimated footprint {} B (inputs={} B, eval_workspace={} B, solver_workspace={} B, output={} B) exceeds effective memory ceiling {} B (study={} B, model={} B)",
                spec.name,
                total_estimated,
                retained_input_bytes,
                eval_workspace_bytes,
                solver_workspace_bytes,
                estimated_output_bytes,
                effective_mem_budget_bytes,
                spec.mem_budget_bytes,
                base_assembly.mem_budget_bytes,
            ),
        ));
    }

    Ok(total_estimated)
}

/// Parse and preflight-validate `--budget <N>` against the admitted study BEFORE
/// opening or mutating any ledger.
pub(super) fn validate_step_override(
    study: &AdmittedStudy,
    raw: Option<&str>,
) -> Result<Option<usize>> {
    let Some(text) = raw else {
        return Ok(None);
    };
    let trimmed = text.trim();
    let n = trimmed
        .parse::<usize>()
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-budget",
                format!(
                    "unsupported study override `{trimmed}`; expected positive integer step/eval limit"
                ),
            )
        })?;
    if study.spec.kind == StudyKind::Uncertainty
        && let Some(uq) = &study.spec.uncertainty
        && uq.method == UqMethod::Tangent
        && n < study.tangent_required_evals
    {
        return Err(Failure::refused(
            "cli-assembly-study-budget",
            format!(
                "tangent UQ requires at least {} atomic evaluations (for {} uncertain parameter(s)); cannot honor partial --budget {n}",
                study.tangent_required_evals, study.uq_dim
            ),
        ));
    }
    Ok(Some(n))
}

pub(super) fn fmt_dims(d: Dims) -> String {
    format!(
        "[L={}, M={}, T={}, Theta={}, I={}, N={}]",
        d.0[0], d.0[1], d.0[2], d.0[3], d.0[4], d.0[5]
    )
}

const FREQ_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);

fn resolve_probe_stat_unit(
    probe_meta: &BTreeMap<String, crate::assembly_run::ResolvedProbeMeta>,
    assembly: &AdmittedAssembly,
    analysis: AssemblyAnalysisMode,
    probe: &str,
    stat: ProbeStatistic,
) -> Result<(String, Option<Dims>)> {
    let meta = probe_meta.get(probe).ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-probe-unknown",
            format!(
                "probe `{probe}` (stat `{}`) is not produced by assembly `{}` under `{}` analysis",
                stat.as_str(),
                assembly.name,
                analysis.as_str()
            ),
        )
    })?;
    match stat {
        ProbeStatistic::Final
        | ProbeStatistic::Max
        | ProbeStatistic::Min
        | ProbeStatistic::PeakToPeak => Ok((meta.unit.clone(), meta.dims)),
        ProbeStatistic::BeatFrequency => {
            if analysis != AssemblyAnalysisMode::Transient
                || assembly
                    .draft
                    .input()
                    .probes
                    .iter()
                    .any(|p| p.name == probe && matches!(p.kind, ProbeKind::Timing { .. }))
            {
                return Err(Failure::refused(
                    "cli-assembly-study-probe",
                    format!("beat-frequency needs a sampled transient signal from `{probe}`"),
                ));
            }
            Ok(("Hz".to_owned(), Some(FREQ_DIMS)))
        }
    }
}

fn check_qty_against_probe(
    role: &str,
    probe: &str,
    stat: ProbeStatistic,
    expected_unit: &str,
    expected_dims: Option<Dims>,
    qty: QtyAny,
    raw_text: Option<&str>,
) -> Result<()> {
    let actual_desc = raw_text.map_or_else(
        || "missing unit (dimensionless)".to_owned(),
        |t| format!("`{t}`"),
    );
    match expected_dims {
        Some(exp_d) => {
            if qty.dims != exp_d {
                return Err(Failure::refused(
                    "cli-assembly-study-unit-mismatch",
                    format!(
                        "incompatible unit for {role} (probe=`{probe}`, stat=`{}`): expected unit `{expected_unit}` dims {}, got {actual_desc} dims {}",
                        stat.as_str(),
                        fmt_dims(exp_d),
                        fmt_dims(qty.dims)
                    ),
                ));
            }
            if stat == ProbeStatistic::PeakToPeak
                && exp_d == Dims([0, 0, 0, 1, 0, 0])
                && raw_text.is_some_and(|t| t.contains("degC"))
            {
                return Err(Failure::refused(
                    "cli-assembly-study-unit-mismatch",
                    format!(
                        "incompatible affine unit for {role} (probe=`{probe}`, stat=`{}`): expected temperature range in `K` dims {}, got affine {actual_desc} dims {} (`degC` adds +273.15 K offset)",
                        stat.as_str(),
                        fmt_dims(exp_d),
                        fmt_dims(qty.dims)
                    ),
                ));
            }
            if exp_d == FREQ_DIMS {
                if expected_unit == "Hz"
                    && raw_text.is_some_and(|t| t.contains("rad") || t.contains("deg"))
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-unit-mismatch",
                        format!(
                            "incompatible unit for {role} (probe=`{probe}`, stat=`{}`): expected cyclic frequency unit `Hz` dims {}, got angular frequency {actual_desc} dims {} (1 Hz = 2*pi rad/s)",
                            stat.as_str(),
                            fmt_dims(exp_d),
                            fmt_dims(qty.dims)
                        ),
                    ));
                }
                if expected_unit == "rad/s" && raw_text.is_some_and(|t| t.contains("Hz")) {
                    return Err(Failure::refused(
                        "cli-assembly-study-unit-mismatch",
                        format!(
                            "incompatible unit for {role} (probe=`{probe}`, stat=`{}`): expected angular frequency unit `rad/s` dims {}, got cyclic frequency {actual_desc} dims {} (1 Hz = 2*pi rad/s)",
                            stat.as_str(),
                            fmt_dims(exp_d),
                            fmt_dims(qty.dims)
                        ),
                    ));
                }
            }
            Ok(())
        }
        None => {
            if qty.dims != Dims::NONE {
                return Err(Failure::refused(
                    "cli-assembly-study-unit-mismatch",
                    format!(
                        "incompatible unit for {role} (probe=`{probe}`, stat=`{}`): expected untyped/dimensionless `{expected_unit}` dims {}, got {actual_desc} dims {}",
                        stat.as_str(),
                        fmt_dims(Dims::NONE),
                        fmt_dims(qty.dims)
                    ),
                ));
            }
            Ok(())
        }
    }
}

/// Defense-in-depth check that a runtime evaluated probe unit matches the
/// unit/dimensions resolved during study admission.
pub(super) fn verify_runtime_unit_matches(
    role: &str,
    probe: &str,
    stat: ProbeStatistic,
    expected_unit: &str,
    expected_dims: Option<Dims>,
    runtime_unit: &str,
) -> Result<()> {
    if expected_unit == "SI" && runtime_unit == "SI" {
        return Ok(());
    }
    let actual_dims = probe_label_dims(runtime_unit);
    if expected_dims != actual_dims
        || (expected_unit == "Hz" && runtime_unit == "rad/s")
        || (expected_unit == "rad/s" && runtime_unit == "Hz")
    {
        let exp_str = expected_dims.map_or_else(|| "untyped".to_owned(), fmt_dims);
        let act_str = actual_dims.map_or_else(|| "untyped".to_owned(), fmt_dims);
        return Err(Failure::refused(
            "cli-assembly-study-unit-mismatch",
            format!(
                "runtime probe unit drift on {role} (probe=`{probe}`, stat=`{}`): expected `{expected_unit}` dims {exp_str}, evaluated `{runtime_unit}` dims {act_str}",
                stat.as_str()
            ),
        ));
    }
    Ok(())
}

fn validate_and_resolve_study_probe_units(
    spec: &mut StudySpec,
    base_assembly: &AdmittedAssembly,
) -> Result<Option<fs_system::LoweringReceipt>> {
    let (probe_meta, receipt) = resolve_admitted_probe_metadata(base_assembly, spec.analysis)
        .map_err(|e| Failure::refused(e.code, e.what))?;

    if let Some(obj) = spec.objective.as_mut() {
        let (unit, dims) = resolve_probe_stat_unit(
            &probe_meta,
            base_assembly,
            spec.analysis,
            &obj.probe,
            obj.stat,
        )?;
        obj.resolved_unit = unit;
        obj.resolved_dims = dims;
        if let Some(target) = obj.target {
            check_qty_against_probe(
                "objective :target",
                &obj.probe,
                obj.stat,
                &obj.resolved_unit,
                obj.resolved_dims,
                target,
                obj.target_text.as_deref(),
            )?;
        }
    }

    for c in &mut spec.constraints {
        let (unit, dims) =
            resolve_probe_stat_unit(&probe_meta, base_assembly, spec.analysis, &c.probe, c.stat)?;
        c.resolved_unit = unit;
        c.resolved_dims = dims;
        let role = format!("constraint `{}` :limit", c.name);
        check_qty_against_probe(
            &role,
            &c.probe,
            c.stat,
            &c.resolved_unit,
            c.resolved_dims,
            c.limit,
            c.limit_text.as_deref(),
        )?;
    }

    if let Some(uq) = spec.uncertainty.as_mut() {
        let (unit, dims) = resolve_probe_stat_unit(
            &probe_meta,
            base_assembly,
            spec.analysis,
            &uq.probe,
            uq.stat,
        )?;
        uq.resolved_unit = unit;
        uq.resolved_dims = dims;
        if let Some(req) = uq.requirement.as_mut() {
            let (runit, rdims) = resolve_probe_stat_unit(
                &probe_meta,
                base_assembly,
                spec.analysis,
                &req.probe,
                req.stat,
            )?;
            req.resolved_unit = runit;
            req.resolved_dims = rdims;
            let role = format!("uncertainty requirement `{}` :limit", req.id);
            check_qty_against_probe(
                &role,
                &req.probe,
                req.stat,
                &req.resolved_unit,
                req.resolved_dims,
                req.limit,
                req.limit_text.as_deref(),
            )?;
        }
    }

    Ok(receipt)
}

#[allow(clippy::too_many_lines)]
fn parse_study_spec_only(source: &str) -> Result<StudySpec> {
    let root = sexpr::parse(source).map_err(|e| {
        Failure::refused(
            "cli-assembly-study-parse",
            format!("s-expression parse error: {e}"),
        )
    })?;
    let NodeKind::List(items) = &root.kind else {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "expected top-level list `(assembly-study \"<name>\" ...)`",
        ));
    };
    if items.len() < 2 || !matches!(&items[0].kind, NodeKind::Symbol(s) if s == "assembly-study") {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "expected top-level `(assembly-study \"<name>\" ...)`",
        ));
    }
    let name = as_str(&items[1], "assembly-study name")?.to_owned();
    if name.trim().is_empty() {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "assembly-study name must be non-empty",
        ));
    }

    let mut units_ok = false;
    let mut seed: Option<u64> = None;
    let mut schema_ver: Option<i64> = None;
    let mut wall_budget_s: Option<f64> = None;
    let mut mem_budget_bytes: Option<u64> = None;
    let mut max_evals: usize = 60;
    let mut granted_ops: Vec<String> = Vec::new();
    let mut kind: Option<StudyKind> = None;
    let mut model_tuple: Option<(String, Vec<String>, Vec<String>, AssemblyAnalysisMode)> = None;
    let mut continuous_vars: Vec<ContinuousVarSpec> = Vec::new();
    let mut discrete_vars: Vec<DiscreteCardVarSpec> = Vec::new();
    let mut scenarios: Vec<OperatingScenarioSpec> = Vec::new();
    let mut seen_scenario_names: BTreeSet<String> = BTreeSet::new();
    let mut seen_var_names: BTreeSet<String> = BTreeSet::new();
    let mut writers = BTreeMap::new();
    let mut objective: Option<ObjectiveSpec> = None;
    let mut constraints: Vec<ConstraintSpec> = Vec::new();
    let mut optimizer = OptimizerSpec::default();
    let mut uncertainty: Option<UncertaintySpec> = None;

    for form in &items[2..] {
        let NodeKind::List(list) = &form.kind else {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                "top-level assembly-study clauses must be lists",
            ));
        };
        let Some(head) = list.first().and_then(sym_opt) else {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                "clause must begin with a symbol",
            ));
        };
        match head {
            "units" if list.len() == 2 => {
                let u = sym_or_str(&list[1], "units")?;
                if !u.eq_ignore_ascii_case("si") {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        format!("unsupported units `{u}`; expected si"),
                    ));
                }
                units_ok = true;
            }
            "seed" if list.len() == 2 => {
                seed = Some(as_seed(&list[1])?);
            }
            "versions" => {
                for sub in &list[1..] {
                    let NodeKind::List(sl) = &sub.kind else {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            "versions entries must be lists like `(schema 1)`",
                        ));
                    };
                    if sl.len() == 2 && sym_opt(&sl[0]) == Some("schema") {
                        schema_ver = Some(as_int(&sl[1], "versions.schema")?);
                    }
                }
            }
            "budget" => {
                for sub in &list[1..] {
                    let NodeKind::List(sl) = &sub.kind else {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            "budget entries must be lists like `(wall-time 60s)`",
                        ));
                    };
                    if sl.len() != 2 {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            "each budget entry requires one key and one value",
                        ));
                    }
                    match sym_opt(&sl[0]) {
                        Some("wall-time" | "wall") => {
                            let q = as_qty(&sl[1], "budget.wall-time")?;
                            if q.dims != Dims([0, 0, 1, 0, 0, 0])
                                || !(q.value > 0.0 && q.value.is_finite())
                            {
                                return Err(Failure::refused(
                                    "cli-assembly-study-admit",
                                    "budget wall-time must be positive seconds [s]",
                                ));
                            }
                            wall_budget_s = Some(q.value);
                        }
                        Some("memory" | "mem") => {
                            mem_budget_bytes = Some(as_bytes(&sl[1], "budget.memory")?);
                        }
                        Some("max-evals") => {
                            let n = as_pos_usize(&sl[1], "budget.max-evals")?;
                            max_evals = n;
                        }
                        other => {
                            return Err(Failure::refused(
                                "cli-assembly-study-admit",
                                format!(
                                    "unknown budget entry `{}`",
                                    other.unwrap_or("<non-symbol>")
                                ),
                            ));
                        }
                    }
                }
            }
            "capability" => {
                for sub in &list[1..] {
                    if let NodeKind::List(sl) = &sub.kind
                        && sl.len() == 2
                        && sym_opt(&sl[0]) == Some("allow")
                    {
                        granted_ops.push(as_str(&sl[1], "capability.allow")?.to_owned());
                    } else {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            "capability entries must have form `(allow \"<cap>\")`",
                        ));
                    }
                }
            }
            "kind" if list.len() == 2 => {
                kind = Some(match as_sym(&list[1], "kind")? {
                    "design" => StudyKind::Design,
                    "uncertainty" => StudyKind::Uncertainty,
                    other => {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            format!("unknown study kind `{other}`; expected design or uncertainty"),
                        ));
                    }
                });
            }
            "model" => {
                let kw = kwargs(
                    &list[1..],
                    &["assembly", "materials", "interfaces", "analysis"],
                    "model",
                )?;
                let asm = as_str(req(&kw, "assembly", "model")?, "model :assembly")?.to_owned();
                let mats = match kw.get("materials") {
                    Some(n) => as_str_list(n, "model :materials")?,
                    None => Vec::new(),
                };
                let ifaces = match kw.get("interfaces") {
                    Some(n) => as_str_list(n, "model :interfaces")?,
                    None => Vec::new(),
                };
                let analysis = match kw.get("analysis") {
                    Some(n) => parse_analysis_mode(sym_or_str(n, "model :analysis")?)?,
                    None => AssemblyAnalysisMode::Transient,
                };
                model_tuple = Some((asm, mats, ifaces, analysis));
            }
            "variables" => {
                for sub in &list[1..] {
                    parse_var(
                        sub,
                        &mut seen_var_names,
                        &mut writers,
                        &mut continuous_vars,
                        &mut discrete_vars,
                    )?;
                }
            }
            "objective" => {
                if objective.is_some() {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        "duplicate `(objective ...)` clause",
                    ));
                }
                let kw = kwargs(
                    &list[1..],
                    &["probe", "stat", "sense", "target"],
                    "objective",
                )?;
                let probe = as_str(req(&kw, "probe", "objective")?, "objective :probe")?.to_owned();
                let stat = ProbeStatistic::parse(sym_or_str(
                    req(&kw, "stat", "objective")?,
                    "objective :stat",
                )?)?;
                let sense = match sym_or_str(req(&kw, "sense", "objective")?, "objective :sense")? {
                    "minimize" => ObjectiveSense::Minimize,
                    "maximize" => ObjectiveSense::Maximize,
                    "target" => ObjectiveSense::Target,
                    other => {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            format!(
                                "unsupported objective :sense `{other}`; expected minimize, maximize, or target"
                            ),
                        ));
                    }
                };
                let (target, target_text) = match kw.get("target") {
                    Some(n) => {
                        let (q, txt) = as_qty_or_dimless_with_text(n, "objective :target")?;
                        (Some(q), txt)
                    }
                    None => (None, None),
                };
                if sense == ObjectiveSense::Target && target.is_none() {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        "objective `:sense target` requires `:target <qty>`",
                    ));
                }
                objective = Some(ObjectiveSpec {
                    probe,
                    stat,
                    sense,
                    target,
                    target_text,
                    resolved_unit: String::new(),
                    resolved_dims: None,
                });
            }
            "scenario" => {
                scenarios.push(parse_operating_scenario(list, &mut seen_scenario_names)?);
            }
            "constraint" => {
                if list.len() < 2 {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        "constraint requires a name",
                    ));
                }
                let cname = as_str(&list[1], "constraint name")?.to_owned();
                let kw = kwargs(
                    &list[2..],
                    &["probe", "stat", "relation", "limit"],
                    &format!("constraint:{cname}"),
                )?;
                let probe = as_str(req(&kw, "probe", &cname)?, "constraint :probe")?.to_owned();
                let stat = ProbeStatistic::parse(sym_or_str(
                    req(&kw, "stat", &cname)?,
                    "constraint :stat",
                )?)?;
                let relation = parse_relation(sym_or_str(
                    req(&kw, "relation", &cname)?,
                    "constraint :relation",
                )?)?;
                let (limit, limit_text) =
                    as_qty_or_dimless_with_text(req(&kw, "limit", &cname)?, "constraint :limit")?;
                constraints.push(ConstraintSpec {
                    name: cname,
                    probe,
                    stat,
                    relation,
                    limit,
                    limit_text,
                    resolved_unit: String::new(),
                    resolved_dims: None,
                });
            }
            "optimizer" => {
                let kw = kwargs(
                    &list[1..],
                    &["method", "gradient-tol", "kkt-tol", "max-iters"],
                    "optimizer",
                )?;
                if let Some(m) = kw.get("method") {
                    optimizer.method = match sym_or_str(m, "optimizer :method")? {
                        "auto" => OptimizerMethod::Auto,
                        "adjoint" => OptimizerMethod::Adjoint,
                        "dfo" => OptimizerMethod::Dfo,
                        "doe" => OptimizerMethod::Doe,
                        other => {
                            return Err(Failure::refused(
                                "cli-assembly-study-admit",
                                format!(
                                    "unsupported optimizer :method `{other}`; expected auto, adjoint, dfo, or doe"
                                ),
                            ));
                        }
                    };
                }
                if let Some(v) = kw.get("gradient-tol") {
                    let t = as_f64(v, "optimizer :gradient-tol")?;
                    if !(t.is_finite() && t > 0.0) {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            "optimizer :gradient-tol must be positive finite",
                        ));
                    }
                    optimizer.gradient_tol = t;
                }
                if let Some(v) = kw.get("kkt-tol") {
                    let t = as_f64(v, "optimizer :kkt-tol")?;
                    if !(t.is_finite() && t > 0.0) {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            "optimizer :kkt-tol must be positive finite",
                        ));
                    }
                    optimizer.kkt_tol = t;
                }
                if let Some(v) = kw.get("max-iters") {
                    optimizer.max_iters = as_pos_usize(v, "optimizer :max-iters")?;
                }
            }
            "uncertainty" => {
                if uncertainty.is_some() {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        "duplicate `(uncertainty ...)` clause",
                    ));
                }
                let kw = kwargs(
                    &list[1..],
                    &[
                        "method",
                        "probe",
                        "stat",
                        "samples",
                        "replicates",
                        "alpha",
                        "half-width",
                        "dro-radius",
                        "propagate-cards",
                        "requirement",
                    ],
                    "uncertainty",
                )?;
                let method = match sym_or_str(
                    req(&kw, "method", "uncertainty")?,
                    "uncertainty :method",
                )? {
                    "lhs" => UqMethod::Lhs,
                    "qmc" => UqMethod::Qmc,
                    "anytime-pass-prob" => UqMethod::AnytimePassProb,
                    "tangent" => UqMethod::Tangent,
                    other => {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            format!(
                                "unsupported uncertainty :method `{other}`; expected lhs, qmc, anytime-pass-prob, or tangent"
                            ),
                        ));
                    }
                };
                let probe =
                    as_str(req(&kw, "probe", "uncertainty")?, "uncertainty :probe")?.to_owned();
                let stat = ProbeStatistic::parse(sym_or_str(
                    req(&kw, "stat", "uncertainty")?,
                    "uncertainty :stat",
                )?)?;
                let samples = match kw.get("samples") {
                    Some(n) => as_pos_usize(n, "uncertainty :samples")?,
                    None => 16,
                };
                let replicates = match kw.get("replicates") {
                    Some(n) => as_pos_usize(n, "uncertainty :replicates")?,
                    None => 2,
                };
                let alpha = match kw.get("alpha") {
                    Some(n) => as_f64(n, "uncertainty :alpha")?,
                    None => 0.05,
                };
                if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        "uncertainty :alpha must lie in (0, 1)",
                    ));
                }
                let half_width = match kw.get("half-width") {
                    Some(n) => as_f64(n, "uncertainty :half-width")?,
                    None => 0.15,
                };
                if !(half_width.is_finite() && half_width > 0.0 && half_width < 0.5) {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        "uncertainty :half-width must lie in (0, 0.5)",
                    ));
                }
                let dro_radius = match kw.get("dro-radius") {
                    Some(n) => as_f64(n, "uncertainty :dro-radius")?,
                    None => 0.0,
                };
                if !(dro_radius.is_finite() && dro_radius >= 0.0) {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        "uncertainty :dro-radius must be finite and >= 0",
                    ));
                }
                let propagate_cards = match kw.get("propagate-cards") {
                    Some(n) => as_bool(n, "uncertainty :propagate-cards")?,
                    None => true,
                };
                let requirement = match kw.get("requirement") {
                    Some(n) => Some(parse_uq_requirement(n)?),
                    None => None,
                };
                if method == UqMethod::AnytimePassProb && requirement.is_none() {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        "uncertainty `:method anytime-pass-prob` requires `:requirement (requirement ...)`",
                    ));
                }
                if let Some(ref req) = requirement
                    && (req.probe != probe || req.stat != stat)
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-admit",
                        format!(
                            "uncertainty requirement `{}` targets `{}.{}` but uncertainty block targets `{}.{}`",
                            req.id,
                            req.probe,
                            req.stat.as_str(),
                            probe,
                            stat.as_str()
                        ),
                    ));
                }
                uncertainty = Some(UncertaintySpec {
                    method,
                    probe,
                    stat,
                    resolved_unit: String::new(),
                    resolved_dims: None,
                    samples,
                    replicates,
                    alpha,
                    half_width,
                    dro_radius,
                    propagate_cards,
                    requirement,
                });
            }
            other => {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    format!("unknown assembly-study clause `{other}`"),
                ));
            }
        }
    }

    if !units_ok {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "missing required `(units si)` pillar",
        ));
    }
    let seed = seed.ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-admit",
            "missing required `(seed 0x...)` pillar",
        )
    })?;
    if schema_ver != Some(STUDY_SCHEMA_VERSION) {
        return Err(Failure::refused(
            "cli-assembly-study-version",
            format!("versions.schema must equal {STUDY_SCHEMA_VERSION}"),
        ));
    }
    let wall_budget_s = wall_budget_s.ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-admit",
            "missing required `(budget (wall-time ...))` pillar",
        )
    })?;
    let mem_budget_bytes = mem_budget_bytes.ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-admit",
            "missing required `(budget (memory ...))` pillar",
        )
    })?;
    if granted_ops.is_empty() {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "missing required `(capability (allow ...))` pillar",
        ));
    }
    let kind = kind.ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-admit",
            "missing required `(kind design|uncertainty)` clause",
        )
    })?;
    let (assembly_rel_path, material_rel_paths, interface_rel_paths, analysis) = model_tuple
        .ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-admit",
                "missing required `(model :assembly ...)` clause",
            )
        })?;
    match kind {
        StudyKind::Design => {
            if objective.is_none() {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    "design study requires `(objective ...)`",
                ));
            }
            if continuous_vars.is_empty() && discrete_vars.is_empty() {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    "design study requires at least one variable in `(variables ...)`",
                ));
            }
            for sc in &scenarios {
                for ov in &sc.overrides {
                    if let Some(var_name) = writers.get(&ov.target) {
                        return Err(Failure::refused(
                            "cli-assembly-study-admit",
                            format!(
                                "operating scenario `{}` overrides target already controlled by design variable `{var_name}`; design variables and operating scenarios must target disjoint parameters",
                                sc.name
                            ),
                        ));
                    }
                }
            }
        }
        StudyKind::Uncertainty => {
            if uncertainty.is_none() {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    "uncertainty study requires `(uncertainty ...)`",
                ));
            }
            if !discrete_vars.is_empty() {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    "uncertainty studies support continuous variables and card uncertainties, not discrete card swaps",
                ));
            }
            if !scenarios.is_empty() {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    "operating `(scenario ...)` clauses are supported on `(kind design)` studies only",
                ));
            }
        }
    }

    Ok(StudySpec {
        name,
        seed,
        wall_budget_s,
        mem_budget_bytes,
        max_evals,
        granted_ops,
        kind,
        assembly_rel_path,
        material_rel_paths,
        interface_rel_paths,
        analysis,
        continuous_vars,
        discrete_vars,
        scenarios,
        objective,
        constraints,
        optimizer,
        uncertainty,
    })
}

fn resolve_rel(base_dir: &Path, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

#[allow(clippy::too_many_lines)]
fn parse_var(
    node: &Node,
    seen: &mut BTreeSet<String>,
    writers: &mut BTreeMap<VarTarget, String>,
    cont: &mut Vec<ContinuousVarSpec>,
    disc: &mut Vec<DiscreteCardVarSpec>,
) -> Result<()> {
    let NodeKind::List(list) = &node.kind else {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "variable entries must be `(var \"<name>\" ...)`",
        ));
    };
    if list.len() < 2 || sym_opt(&list[0]) != Some("var") {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "variable entries must start with `(var \"<name>\" ...)`",
        ));
    }
    let name = as_str(&list[1], "var name")?.to_owned();
    if name.trim().is_empty() || !seen.insert(name.clone()) {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("duplicate or empty variable name `{name}`"),
        ));
    }
    let kw = kwargs(
        &list[2..],
        &["target", "initial", "bounds", "options"],
        &format!("var:{name}"),
    )?;
    let mut target = parse_var_target(req(&kw, "target", &name)?, &name)?;
    // These aliases address the same slots in apply_geometry_field and
    // apply_initial_field. Part, joint and source identifiers stay literal.
    match &mut target {
        VarTarget::Geometry { field, .. }
            if matches!(
                field.as_str(),
                "inner_radius" | "outer_radius" | "blade_thickness" | "blade_height"
            ) =>
        {
            *field = field.replace('_', "-");
        }
        VarTarget::Initial { field, .. }
            if matches!(
                field.as_str(),
                "position_x" | "velocity_x" | "angular_velocity_z"
            ) =>
        {
            *field = field.replace('_', "-");
        }
        _ => {}
    }
    if let Some(first) = writers.insert(target.clone(), name.clone()) {
        return Err(Failure::refused(
            "cli-assembly-study-duplicate-target",
            format!(
                "variables `{first}` and `{name}` both write {target:?}. Declare one variable per physical input."
            ),
        ));
    }
    match target {
        VarTarget::Card { part } => {
            if kw.contains_key("bounds") {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    format!("card variable `{name}` uses `:options (...)`, not `:bounds`"),
                ));
            }
            let opt_paths = as_str_list(req(&kw, "options", &name)?, "var :options")?;
            if opt_paths.is_empty() || opt_paths.len() > MAX_DISCRETE_OPTIONS {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    format!("card variable `{name}` requires 1..={MAX_DISCRETE_OPTIONS} options"),
                ));
            }
            let init_idx = match kw.get("initial") {
                Some(n) => {
                    let i = as_int(n, "var :initial")?;
                    usize::try_from(i).map_err(|_| {
                        Failure::refused(
                            "cli-assembly-study-admit",
                            format!("card variable `{name}` :initial must be non-negative index"),
                        )
                    })?
                }
                None => 0,
            };
            if init_idx >= opt_paths.len() {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    format!("card variable `{name}` :initial {init_idx} out of range"),
                ));
            }
            disc.push(DiscreteCardVarSpec {
                name,
                part,
                initial_index: init_idx,
                option_paths: opt_paths,
                option_bytes: Vec::new(),
                option_hashes: Vec::new(),
            });
        }
        other_target => {
            if kw.contains_key("options") {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    format!("continuous variable `{name}` uses `:bounds (lo hi)`, not `:options`"),
                ));
            }
            let initial = as_qty_or_dimless(req(&kw, "initial", &name)?, "var :initial")?;
            let NodeKind::List(bl) = &req(&kw, "bounds", &name)?.kind else {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    format!("variable `{name}` `:bounds` must be a two-element list `(lo hi)`"),
                ));
            };
            if bl.len() != 2 {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    format!("variable `{name}` `:bounds` requires exactly `(lo hi)`"),
                ));
            }
            let lower = as_qty_or_dimless(&bl[0], "var :bounds lo")?;
            let upper = as_qty_or_dimless(&bl[1], "var :bounds hi")?;
            if lower.dims != initial.dims || upper.dims != initial.dims {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    format!("variable `{name}` initial and bounds dimensions must match"),
                ));
            }
            if !(lower.value.is_finite()
                && upper.value.is_finite()
                && initial.value.is_finite()
                && lower.value < upper.value
                && initial.value >= lower.value
                && initial.value <= upper.value)
            {
                return Err(Failure::refused(
                    "cli-assembly-study-admit",
                    format!("variable `{name}` requires finite lo <= initial <= hi with lo < hi"),
                ));
            }
            cont.push(ContinuousVarSpec {
                name,
                target: other_target,
                initial,
                lower,
                upper,
            });
        }
    }
    Ok(())
}

fn normalize_var_target_aliases(target: &mut VarTarget) {
    match target {
        VarTarget::Geometry { field, .. }
            if matches!(
                field.as_str(),
                "inner_radius" | "outer_radius" | "blade_thickness" | "blade_height"
            ) =>
        {
            *field = field.replace('_', "-");
        }
        VarTarget::Initial { field, .. }
            if matches!(
                field.as_str(),
                "position_x" | "velocity_x" | "angular_velocity_z"
            ) =>
        {
            *field = field.replace('_', "-");
        }
        _ => {}
    }
}

fn parse_operating_scenario(
    list: &[Node],
    seen_names: &mut BTreeSet<String>,
) -> Result<OperatingScenarioSpec> {
    if list.len() < 3 {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "scenario requires a name and at least one `(set :target (...) :value <qty>)` override",
        ));
    }
    let name = as_str(&list[1], "scenario name")?.to_owned();
    if name.trim().is_empty() || !seen_names.insert(name.clone()) {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("duplicate or empty operating scenario name `{name}`"),
        ));
    }
    let mut overrides = Vec::with_capacity(list.len() - 2);
    let mut seen_targets = BTreeSet::new();
    for entry in &list[2..] {
        let NodeKind::List(sub) = &entry.kind else {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                format!("scenario `{name}` entries must be `(set :target (...) :value <qty>)`"),
            ));
        };
        if sub.len() < 2 || sym_opt(&sub[0]) != Some("set") {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                format!("scenario `{name}` entries must start with `set`"),
            ));
        }
        let kw = kwargs(&sub[1..], &["target", "value"], &format!("scenario:{name}"))?;
        let mut target = parse_var_target(req(&kw, "target", &name)?, &name)?;
        if matches!(target, VarTarget::Card { .. }) {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                format!("scenario `{name}` cannot override discrete `(card ...)` target"),
            ));
        }
        normalize_var_target_aliases(&mut target);
        if !seen_targets.insert(target.clone()) {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                format!("scenario `{name}` sets the same target more than once"),
            ));
        }
        let value = as_qty_or_dimless(req(&kw, "value", &name)?, &format!("scenario:{name} :value"))?;
        if !value.value.is_finite() {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                format!("scenario `{name}` override value must be finite"),
            ));
        }
        overrides.push(ScenarioOverrideSpec { target, value });
    }
    Ok(OperatingScenarioSpec { name, overrides })
}

fn parse_var_target(node: &Node, var_name: &str) -> Result<VarTarget> {
    let NodeKind::List(list) = &node.kind else {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("variable `{var_name}` `:target` must be a list"),
        ));
    };
    let head = list.first().and_then(sym_opt).ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-admit",
            format!("variable `{var_name}` `:target` must start with a kind symbol"),
        )
    })?;
    match head {
        "source" if list.len() == 2 => Ok(VarTarget::Source {
            name: as_str(&list[1], "target source name")?.to_owned(),
        }),
        "geometry" if list.len() == 3 => Ok(VarTarget::Geometry {
            part: as_str(&list[1], "target geometry part")?.to_owned(),
            field: as_str(&list[2], "target geometry field")?.to_owned(),
        }),
        "joint" if list.len() == 3 => Ok(VarTarget::Joint {
            name: as_str(&list[1], "target joint name")?.to_owned(),
            field: as_str(&list[2], "target joint field")?.to_owned(),
        }),
        "initial" if list.len() == 3 => Ok(VarTarget::Initial {
            part: as_str(&list[1], "target initial part")?.to_owned(),
            field: as_str(&list[2], "target initial field")?.to_owned(),
        }),
        "card" if list.len() == 2 => Ok(VarTarget::Card {
            part: as_str(&list[1], "target card part")?.to_owned(),
        }),
        other => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!(
                "unsupported variable target `{other}` on `{var_name}`; expected (source \"...\"), (geometry \"<part>\" \"<field>\"), (joint \"<joint>\" \"<field>\"), (initial \"<part>\" \"<field>\"), or (card \"<part>\")"
            ),
        )),
    }
}

fn parse_uq_requirement(node: &Node) -> Result<UqRequirementSpec> {
    let NodeKind::List(list) = &node.kind else {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "uncertainty `:requirement` must be `(requirement \"<id>\" ...)`",
        ));
    };
    if list.len() < 2 || sym_opt(&list[0]) != Some("requirement") {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            "uncertainty `:requirement` must start with `requirement`",
        ));
    }
    let id = as_str(&list[1], "requirement id")?.to_owned();
    let kw = kwargs(
        &list[2..],
        &["probe", "stat", "relation", "limit"],
        &format!("requirement:{id}"),
    )?;
    let probe = as_str(req(&kw, "probe", &id)?, "requirement :probe")?.to_owned();
    let stat = ProbeStatistic::parse(sym_or_str(req(&kw, "stat", &id)?, "requirement :stat")?)?;
    let relation = parse_relation(sym_or_str(
        req(&kw, "relation", &id)?,
        "requirement :relation",
    )?)?;
    let (limit, limit_text) =
        as_qty_or_dimless_with_text(req(&kw, "limit", &id)?, "requirement :limit")?;
    Ok(UqRequirementSpec {
        id,
        probe,
        stat,
        relation,
        limit,
        limit_text,
        resolved_unit: String::new(),
        resolved_dims: None,
    })
}

fn parse_analysis_mode(s: &str) -> Result<AssemblyAnalysisMode> {
    match s {
        "transient" => Ok(AssemblyAnalysisMode::Transient),
        "stationary" => Ok(AssemblyAnalysisMode::Stationary),
        "modal" => Ok(AssemblyAnalysisMode::Modal),
        "harmonic" => Ok(AssemblyAnalysisMode::Harmonic),
        other => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!(
                "unsupported analysis `{other}`; expected transient, stationary, modal, or harmonic"
            ),
        )),
    }
}

fn parse_relation(s: &str) -> Result<RequirementRelation> {
    match s {
        "at-most" | "<=" => Ok(RequirementRelation::AtMost),
        "at-least" | ">=" => Ok(RequirementRelation::AtLeast),
        other => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("unsupported relation `{other}`; expected at-most or at-least"),
        )),
    }
}

fn kwargs<'a>(
    nodes: &'a [Node],
    allowed: &[&str],
    scope: &str,
) -> Result<BTreeMap<String, &'a Node>> {
    if !nodes.len().is_multiple_of(2) {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{scope}: keyword arguments must come in `:key value` pairs"),
        ));
    }
    let mut map = BTreeMap::new();
    let (pairs, _) = nodes.as_chunks::<2>();
    for [k_node, v_node] in pairs {
        let NodeKind::Keyword(k) = &k_node.kind else {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                format!("{scope}: expected keyword `:name`"),
            ));
        };
        if !allowed.contains(&k.as_str()) {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                format!("{scope}: unknown keyword `:{k}`"),
            ));
        }
        if map.insert(k.clone(), v_node).is_some() {
            return Err(Failure::refused(
                "cli-assembly-study-admit",
                format!("{scope}: duplicate keyword `:{k}`"),
            ));
        }
    }
    Ok(map)
}

fn req<'a>(map: &BTreeMap<String, &'a Node>, key: &str, scope: &str) -> Result<&'a Node> {
    map.get(key).copied().ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-admit",
            format!("{scope}: missing required keyword `:{key}`"),
        )
    })
}

fn sym_opt(n: &Node) -> Option<&str> {
    match &n.kind {
        NodeKind::Symbol(s) => Some(s.as_str()),
        _ => None,
    }
}

fn as_sym<'a>(n: &'a Node, ctx: &str) -> Result<&'a str> {
    sym_opt(n).ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected symbol"),
        )
    })
}

fn as_str<'a>(n: &'a Node, ctx: &str) -> Result<&'a str> {
    match &n.kind {
        NodeKind::Str(s) => Ok(s.as_str()),
        _ => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected string literal"),
        )),
    }
}

fn sym_or_str<'a>(n: &'a Node, ctx: &str) -> Result<&'a str> {
    match &n.kind {
        NodeKind::Symbol(s) | NodeKind::Str(s) => Ok(s.as_str()),
        _ => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected symbol or string"),
        )),
    }
}

fn as_str_list(n: &Node, ctx: &str) -> Result<Vec<String>> {
    let NodeKind::List(v) = &n.kind else {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected list of strings"),
        ));
    };
    let mut out = Vec::with_capacity(v.len());
    for item in v {
        out.push(as_str(item, ctx)?.to_owned());
    }
    Ok(out)
}

fn as_int(n: &Node, ctx: &str) -> Result<i64> {
    match n.kind {
        NodeKind::Int(i) => Ok(i),
        _ => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected integer"),
        )),
    }
}

fn as_pos_usize(n: &Node, ctx: &str) -> Result<usize> {
    let i = as_int(n, ctx)?;
    if i <= 0 {
        return Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: must be positive integer"),
        ));
    }
    usize::try_from(i).map_err(|_| {
        Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: integer out of range"),
        )
    })
}

fn as_f64(n: &Node, ctx: &str) -> Result<f64> {
    match n.kind {
        NodeKind::Float(f) if f.is_finite() => Ok(f),
        #[allow(clippy::cast_precision_loss)]
        NodeKind::Int(i) => Ok(i as f64),
        _ => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected finite number"),
        )),
    }
}

fn as_bool(n: &Node, ctx: &str) -> Result<bool> {
    match &n.kind {
        NodeKind::Symbol(s) if s == "true" => Ok(true),
        NodeKind::Symbol(s) if s == "false" => Ok(false),
        _ => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected true or false"),
        )),
    }
}

fn as_seed(n: &Node) -> Result<u64> {
    match n.kind {
        NodeKind::Seed(s) => Ok(s),
        NodeKind::Int(i) if i >= 0 => Ok(u64::try_from(i).unwrap_or(0)),
        _ => Err(Failure::refused(
            "cli-assembly-study-admit",
            "seed must be a hex literal `0x...` or non-negative integer",
        )),
    }
}

fn as_qty(n: &Node, ctx: &str) -> Result<QtyAny> {
    match n.kind {
        NodeKind::Qty { value, dims, .. } if value.is_finite() => Ok(QtyAny::new(value, dims)),
        _ => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected dimensioned quantity"),
        )),
    }
}

fn as_qty_or_dimless(n: &Node, ctx: &str) -> Result<QtyAny> {
    Ok(as_qty_or_dimless_with_text(n, ctx)?.0)
}

fn as_qty_or_dimless_with_text(n: &Node, ctx: &str) -> Result<(QtyAny, Option<String>)> {
    match &n.kind {
        NodeKind::Qty { value, dims, text } if value.is_finite() => {
            Ok((QtyAny::new(*value, *dims), Some(text.clone())))
        }
        NodeKind::Float(f) if f.is_finite() => Ok((QtyAny::dimensionless(*f), None)),
        #[allow(clippy::cast_precision_loss)]
        NodeKind::Int(i) => Ok((QtyAny::dimensionless(*i as f64), None)),
        _ => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected quantity or number"),
        )),
    }
}

fn as_bytes(n: &Node, ctx: &str) -> Result<u64> {
    match n.kind {
        NodeKind::Count { value, unit } => match value.integral_bytes(unit) {
            Some(bytes) if bytes > 0 => Ok(bytes),
            _ => Err(Failure::refused(
                "cli-assembly-study-admit",
                format!("{ctx}: expected positive byte memory count (B/KiB/MiB/GiB)"),
            )),
        },
        _ => Err(Failure::refused(
            "cli-assembly-study-admit",
            format!("{ctx}: expected memory count like `512MiB`"),
        )),
    }
}

#[cfg(test)]
mod unit_admission_tests {
    use super::*;

    #[test]
    fn assembly_snapshot_reads_share_one_remaining_input_allowance() {
        let source = include_str!("../../../../examples/studies/srm1453_slab_uq.fsim");
        let assembly = include_bytes!("../../../../examples/assemblies/srm1453_slab.fsim");
        let pack =
            include_bytes!("../../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/studies");
        let exact = (source.len() + assembly.len() + pack.len()) as u64;
        admit_study_source(source, &base, exact)
            .unwrap_or_else(|error| panic!("exact input allowance refused: {error:?}"));
        let error = match admit_study_source(source, &base, exact - 1) {
            Err(error) => error,
            Ok(_) => panic!("one byte below aggregate inputs must refuse during the pack read"),
        };
        assert_eq!(error.code, "cli-assembly-study-pack");
        let error = match admit_study_source(source, &base, source.len() as u64 - 1) {
            Err(error) => error,
            Ok(_) => panic!("the retained source itself consumes input allowance"),
        };
        assert_eq!(error.code, "cli-assembly-study-input-budget");
    }

    #[test]
    fn one_writer_per_slot_including_aliases() {
        let base = include_str!("../../../../examples/studies/forced_oscillator_adjoint.fsim");
        for (a, b) in [
            (r#"source "load""#, r#"source "load""#),
            (r#"geometry "mass" "lx""#, r#"geometry "mass" "lx""#),
            (
                r#"geometry "s" "inner-radius""#,
                r#"geometry "s" "inner_radius""#,
            ),
            (r#"joint "j" "damping""#, r#"joint "j" "damping""#),
            (
                r#"initial "mass" "velocity-x""#,
                r#"initial "mass" "velocity_x""#,
            ),
            (r#"card "mass""#, r#"card "mass""#),
        ] {
            for (lhs, rhs) in [(a, b), (b, a)] {
                let var = |name: &str, field: &str| {
                    let args = if field.starts_with("card") {
                        r#":options ("a.pack" "b.pack")"#
                    } else {
                        ":initial 1 :bounds (0 2)"
                    };
                    format!(r#"(var "{name}" :target ({field}) {args})"#)
                };
                let src = base.replace(
                    "(variables",
                    &format!("(variables {} {}", var("alpha", lhs), var("beta", rhs)),
                );
                let err = parse_study_spec_only(&src).unwrap_err();
                assert_eq!(err.code, "cli-assembly-study-duplicate-target", "{src}");
                assert!(err.message.contains("alpha") && err.message.contains("beta"));
            }
        }
        let src = base.replace(
            "(variables",
            r#"(variables
               (var "a" :target (geometry "m_1" "lx") :initial 1m :bounds (1m 2m))
               (var "b" :target (geometry "m-1" "lx") :initial 1m :bounds (1m 2m))
               (var "c" :target (geometry "m_1" "ly") :initial 1m :bounds (1m 2m))"#,
        );
        assert_eq!(
            parse_study_spec_only(&src).unwrap().continuous_vars.len(),
            4
        );
    }

    #[test]
    fn transient_fin_admission_reads_units_without_building_the_flow_grid() {
        use fs_lbm::conjugate::FLOW_SWEEP;
        FLOW_SWEEP.set(Some(|_, _| {
            panic!("flow entered before admitted execution")
        }));
        let source = include_str!("../../../../examples/studies/heatsink_fin_spacing_study.fsim");
        let pack = include_bytes!(
            "../../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"
        );
        let original =
            include_str!("../../../../examples/assemblies/pires_fonseca_laminar_fin_cht.fsim");
        let model = original
            .replace("(constant 12)", "(constant 128)")
            .replace("(constant 8)", "(constant 64)");
        let prepare = |src: &str, model: &str| {
            let catalog = PackCatalog::from_raw_bytes(&[pack.as_slice()]).unwrap();
            let base = admit_assembly_source(model.as_bytes(), &catalog).unwrap();
            admit_study_source_in_memory(
                src,
                model.as_bytes().to_vec(),
                vec![pack.to_vec()],
                &[hash_bytes(pack)],
                Vec::new(),
                base,
            )
        };
        let admit = |src: &str| prepare(src, &model);
        let wrong = source.replace(":sense minimize", ":sense target :target 3m");
        let denied = wrong.replace("(allow \"fs-dfo\")", "");
        assert_eq!(
            admit(&denied).err().unwrap().code,
            "cli-assembly-study-capability"
        );
        assert_eq!(
            admit(&wrong).err().unwrap().code,
            "cli-assembly-study-unit-mismatch"
        );
        let tiny = source.replace("(memory 256MiB)", "(memory 8KiB)");
        assert_eq!(
            admit(&tiny).err().unwrap().code,
            "cli-assembly-study-memory-budget"
        );
        let prefix = source
            .split_once("(objective")
            .unwrap()
            .0
            .replace("(kind design)", "(kind uncertainty)")
            .replace("fs-dfo", "fs-uq");
        let bad_qmc = format!(
            r#"{prefix}(uncertainty :method qmc :probe "fin_peak_temp" :stat final
                :samples 10 :replicates 2 :propagate-cards true))"#
        );
        let err = admit(&bad_qmc).err().unwrap();
        assert_eq!(err.code, "cli-assembly-study-budget", "{}", err.message);
        assert!(err.message.contains("power-of-two"), "{}", err.message);
        let oversized = admit(source).err().unwrap();
        assert!(oversized.message.contains("32768"), "{}", oversized.message);
        let tight = original.replace("256MiB", "1MiB");
        let err = prepare(source, &tight).err().unwrap();
        assert_eq!(err.code, "cli-assembly-study-memory-budget");
        assert!(err.message.contains("voxel workspace"), "{}", err.message);
        let ok = prepare(source, original).unwrap();
        assert_eq!(ok.voxel_bytes, 12 * 6 * 8 * 4096);
        assert_eq!(ok.spec.objective.as_ref().unwrap().resolved_unit, "K");
        let parts = inspect_parts(&ok.base_assembly).unwrap();
        assert!(parts[0].created_nodes.is_empty());
        let bulk = original
            .lines()
            .filter(|line| !line.contains("fin_alloy_k"))
            .collect::<Vec<_>>()
            .join("\n");
        let fallback = prepare(source, &bulk).unwrap();
        let bulk_parts = inspect_parts(&fallback.base_assembly).unwrap();
        for (part, expected) in [(&parts[0], false), (&bulk_parts[0], true)] {
            assert_eq!(
                part.parameter_sources
                    .iter()
                    .any(|p| p.parameter == "solid.thermal_conductivity"),
                expected
            );
        }
        let gate = std::sync::Arc::new(fs_exec::CancelGate::new_clock_free());
        let refusal =
            crate::assembly_run::run_before_deadline(&ok.base_assembly, &gate, 0.0, || {
                crate::assembly_run::evaluate_admitted_assembly(
                    &ok.base_assembly,
                    ok.spec.analysis,
                    &gate,
                )
            })
            .err()
            .unwrap();
        assert!(
            refusal.what.contains("cancelled before laminar flow setup"),
            "{}",
            refusal.what
        );
        let valid = bad_qmc.replace(":samples 10", ":samples 4");
        let uq = prepare(&valid, original).unwrap();
        assert_eq!(uq.voxel_bytes, ok.voxel_bytes);
        assert!(
            !uq.card_params
                .iter()
                .any(|p| p.name.ends_with("thermal_conductivity"))
        );

        // G4. Interrupt after exactly one real sweep. A private gate would
        // stop the solver without propagating the request to its caller.
        FLOW_SWEEP.set(Some(|completed, gate| {
            if completed == 1 {
                gate.request();
            }
        }));
        let gate = std::sync::Arc::new(fs_exec::CancelGate::new_clock_free());
        let stopped = crate::assembly_run::evaluate_admitted_assembly(
            &ok.base_assembly,
            ok.spec.analysis,
            &gate,
        );
        FLOW_SWEEP.set(None);
        assert!(gate.is_requested());
        let stopped = stopped.err().expect("cancelled flow continued");
        assert!(
            stopped.what.to_ascii_lowercase().contains("cancel"),
            "{}",
            stopped.what
        );
    }

    #[test]
    fn admit_study_source_in_memory_enforces_units_and_rescales_si() {
        let asm_bytes =
            include_bytes!("../../../../examples/assemblies/srm1453_slab.fsim").to_vec();
        let pack_bytes =
            include_bytes!("../../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk")
                .to_vec();
        let pack_hash = hash_bytes(&pack_bytes);
        let base_src = include_str!("../../../../examples/studies/srm1453_slab_uq.fsim");

        let admit_with = |src: &str| {
            let catalog = PackCatalog::from_raw_bytes(&[pack_bytes.as_slice()]).unwrap();
            let base_asm = admit_assembly_source(&asm_bytes, &catalog).unwrap();
            admit_study_source_in_memory(
                src,
                asm_bytes.clone(),
                vec![pack_bytes.clone()],
                &[pack_hash],
                Vec::new(),
                base_asm,
            )
        };

        // Valid W and convertible mW admit cleanly and produce identical canonical SI limit.
        let ok_w = admit_with(base_src).expect("3.35W must admit");
        let ok_mw = admit_with(&base_src.replace(":limit 3.35W", ":limit 3350mW"))
            .expect("3350mW must admit");
        let req_w = ok_w
            .spec
            .uncertainty
            .as_ref()
            .unwrap()
            .requirement
            .as_ref()
            .unwrap();
        let req_mw = ok_mw
            .spec
            .uncertainty
            .as_ref()
            .unwrap()
            .requirement
            .as_ref()
            .unwrap();
        assert_eq!(req_w.resolved_unit, "W");
        assert_eq!(req_mw.resolved_unit, "W");
        assert!((req_w.limit.value - req_mw.limit.value).abs() < 1.0e-12);

        // Wrong unit (3.35K) and missing unit (bare 3.35) refuse with named diagnostic and dims.
        let err_k = admit_with(&base_src.replace(":limit 3.35W", ":limit 3.35K"))
            .err()
            .expect("3.35K must refuse");
        assert_eq!(err_k.code, "cli-assembly-study-unit-mismatch");
        assert!(
            err_k.message.contains("slab_heat_rate"),
            "{}",
            err_k.message
        );
        assert!(err_k.message.contains("final"), "{}", err_k.message);
        assert!(
            err_k
                .message
                .contains("[L=2, M=1, T=-3, Theta=0, I=0, N=0]"),
            "{}",
            err_k.message
        );
        assert!(
            err_k.message.contains("[L=0, M=0, T=0, Theta=1, I=0, N=0]"),
            "{}",
            err_k.message
        );

        let err_missing = admit_with(&base_src.replace(":limit 3.35W", ":limit 3.35"))
            .err()
            .expect("missing unit must refuse");
        assert_eq!(err_missing.code, "cli-assembly-study-unit-mismatch");
        assert!(
            err_missing.message.contains("missing unit"),
            "{}",
            err_missing.message
        );

        // Unknown probe refuses before solve.
        let err_unknown =
            admit_with(&base_src.replace("\"slab_heat_rate\"", "\"nonexistent_probe\""))
                .err()
                .expect("unknown probe must refuse");
        assert_eq!(err_unknown.code, "cli-assembly-study-probe-unknown");

        // Affine degC is valid for absolute temperature (`final`), refused for temperature difference (`peak-to-peak`).
        let temp_dims = Some(Dims([0, 0, 0, 1, 0, 0]));
        let deg_c = QtyAny::new(283.15, Dims([0, 0, 0, 1, 0, 0]));
        check_qty_against_probe(
            "objective :target",
            "t_probe",
            ProbeStatistic::Final,
            "K",
            temp_dims,
            deg_c,
            Some("10degC"),
        )
        .expect("10degC is valid absolute temperature");
        let err_deg_c = check_qty_against_probe(
            "constraint :limit",
            "t_probe",
            ProbeStatistic::PeakToPeak,
            "K",
            temp_dims,
            deg_c,
            Some("10degC"),
        )
        .unwrap_err();
        assert_eq!(err_deg_c.code, "cli-assembly-study-unit-mismatch");
    }
}
