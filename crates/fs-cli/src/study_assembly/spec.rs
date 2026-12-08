//! Parser, Five-Explicits admission, and self-contained snapshot loader for
//! `(assembly-study "<name>" ...)` specifications (`3gc12.11.12`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_evidence::uncertainty::RequirementRelation;
use fs_fsim::ast::{Node, NodeKind};
use fs_fsim::codec::{AdmittedAssembly, AssemblyAnalysisMode, PackCatalog, admit_assembly_source};
use fs_fsim::sexpr;
use fs_qty::{Dims, QtyAny};

use crate::study::read_input_snapshot;
use crate::{MAX_PROJECT_BYTES, exit};

pub(super) const STUDY_SCHEMA_VERSION: i64 = 1;
const STUDY_IDENTITY_DOMAIN: &str = "org.frankensim.fs-cli.assembly-study-identity.v1";
const MAX_PACK_BYTES: u64 = 4 * 1024 * 1024;
const MAX_DISCRETE_OPTIONS: usize = 16;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum VarTarget {
    Source { name: String },
    Geometry { part: String, field: String },
    Joint { name: String, field: String },
    Initial { part: String, field: String },
    Card { part: String },
}

#[derive(Debug, Clone)]
pub(super) struct ContinuousVarSpec {
    pub(super) name: String,
    pub(super) target: VarTarget,
    pub(super) initial: QtyAny,
    pub(super) lower: QtyAny,
    pub(super) upper: QtyAny,
}

#[derive(Debug, Clone)]
pub(super) struct DiscreteCardVarSpec {
    pub(super) name: String,
    pub(super) part: String,
    pub(super) initial_index: usize,
    pub(super) option_paths: Vec<String>,
    pub(super) option_bytes: Vec<Vec<u8>>,
    pub(super) option_hashes: Vec<ContentHash>,
}

#[derive(Debug, Clone)]
pub(super) struct ObjectiveSpec {
    pub(super) probe: String,
    pub(super) stat: ProbeStatistic,
    pub(super) sense: ObjectiveSense,
    pub(super) target: Option<QtyAny>,
}

#[derive(Debug, Clone)]
pub(super) struct ConstraintSpec {
    pub(super) name: String,
    pub(super) probe: String,
    pub(super) stat: ProbeStatistic,
    pub(super) relation: RequirementRelation,
    pub(super) limit: QtyAny,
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
}

#[derive(Debug, Clone)]
pub(super) struct UncertaintySpec {
    pub(super) method: UqMethod,
    pub(super) probe: String,
    pub(super) stat: ProbeStatistic,
    pub(super) samples: usize,
    pub(super) replicates: usize,
    pub(super) alpha: f64,
    pub(super) half_width: f64,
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
    let mut spec = parse_study_spec_only(source)?;
    // Load discrete card option bytes from disk relative to base_dir.
    for dv in &mut spec.discrete_vars {
        let mut option_bytes = Vec::with_capacity(dv.option_paths.len());
        let mut option_hashes = Vec::with_capacity(dv.option_paths.len());
        for rel in &dv.option_paths {
            let p = resolve_rel(base_dir, rel);
            let b = read_input_snapshot(&p, MAX_PACK_BYTES).map_err(|e| {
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
    let assembly_bytes = read_input_snapshot(&asm_path, input_limit.min(MAX_PROJECT_BYTES))
        .map_err(|e| {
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
        let b = read_input_snapshot(&p, MAX_PACK_BYTES).map_err(|e| {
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

    Ok(finish_admitted_study(
        spec,
        source,
        assembly_bytes,
        base_pack_bytes,
        &base_pack_hashes,
        base_assembly,
    ))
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
    Ok(finish_admitted_study(
        spec,
        source,
        assembly_bytes,
        base_pack_bytes,
        base_pack_hashes,
        base_assembly,
    ))
}

fn finish_admitted_study(
    spec: StudySpec,
    source: &str,
    assembly_bytes: Vec<u8>,
    base_pack_bytes: Vec<Vec<u8>>,
    base_pack_hashes: &[ContentHash],
    base_assembly: AdmittedAssembly,
) -> AdmittedStudy {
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
    AdmittedStudy {
        spec,
        study_source: source.to_owned(),
        study_id,
        assembly_bytes,
        base_pack_bytes,
        base_assembly,
    }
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
    let mut seen_var_names: BTreeSet<String> = BTreeSet::new();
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
                let target = match kw.get("target") {
                    Some(n) => Some(as_qty_or_dimless(n, "objective :target")?),
                    None => None,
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
                });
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
                let limit = as_qty_or_dimless(req(&kw, "limit", &cname)?, "constraint :limit")?;
                constraints.push(ConstraintSpec {
                    name: cname,
                    probe,
                    stat,
                    relation,
                    limit,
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
                        other => {
                            return Err(Failure::refused(
                                "cli-assembly-study-admit",
                                format!(
                                    "unsupported optimizer :method `{other}`; expected auto, adjoint, or dfo"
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
                    samples,
                    replicates,
                    alpha,
                    half_width,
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
    let target = parse_var_target(req(&kw, "target", &name)?, &name)?;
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
    let limit = as_qty_or_dimless(req(&kw, "limit", &id)?, "requirement :limit")?;
    Ok(UqRequirementSpec {
        id,
        probe,
        stat,
        relation,
        limit,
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
    match n.kind {
        NodeKind::Qty { value, dims, .. } if value.is_finite() => Ok(QtyAny::new(value, dims)),
        NodeKind::Float(f) if f.is_finite() => Ok(QtyAny::dimensionless(f)),
        #[allow(clippy::cast_precision_loss)]
        NodeKind::Int(i) => Ok(QtyAny::dimensionless(i as f64)),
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
