//! Assembly `.fsim` (s-expression & isomorphic JSON) parser, Five Explicits
//! admission, and `PackCatalog -> fs_system::CardStore` bridge.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::{ContentHash, hash_bytes};
use fs_evidence::uncertainty::RequirementRelation;
use fs_matdb::{
    MaterialStateId, NormalizedInterfacePack, NormalizedMaterialCardPack, PackError, same_material,
};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::draft::{
    ControllerDecl, ControllerLaw, DraftAssembly, DraftAssemblyInput, DraftEnvironment,
    DraftGeometrySource, DraftInitialState, DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl,
    DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung, Frame2dGenerator,
    Frame2dKinematics, Frame2dLoadDecl, Frame2dMemberDecl, Frame2dModeDecl, Frame2dNodalMassDecl,
    Frame2dSupportDecl, GearGenerator, GearMeshDecl,
    JointDecl, JointKind, JointLimits, MicrophonePattern, PhysicsDomain, PrimitiveShape, ProbeDecl,
    ProbeKind, SourceDecl, SourceTarget, SpiralSpringGenerator, StepPolicy, TensionedDiskGenerator,
    ThirdBodyDecl, TimeHistory, TimePlan, TimeScheme, TimingEdge,
};
use fs_scenario::assembly::{DimensionBound, MaterialRef, ParameterKey, ReferenceState};
use fs_scenario::entity::ToleranceSource;
use fs_scenario::{EntityCatalog, EntityDeclaration, EntityId, FrameId, InterfacePair, Scenario};
use fs_system::{BlockPrecision, CardStore};

use crate::ast::{CountUnit, Node, NodeKind};

/// Selectable analysis mode for `--analysis transient|stationary|harmonic|modal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssemblyAnalysisMode {
    /// Coupled transient stepping via `System::step`.
    Transient,
    /// Stationary equilibrium via `System::run_analysis(Stationary)`.
    Stationary,
    /// Linearised frequency response via `System::run_analysis(Harmonic)`.
    Harmonic,
    /// Linearised eigenmodes via `System::run_analysis(Modal)`.
    Modal,
}

impl AssemblyAnalysisMode {
    /// Canonical lowercase mode identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Transient => "transient",
            Self::Stationary => "stationary",
            Self::Harmonic => "harmonic",
            Self::Modal => "modal",
        }
    }

    /// Parse a canonical lowercase analysis mode label.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "transient" => Some(Self::Transient),
            "stationary" => Some(Self::Stationary),
            "harmonic" => Some(Self::Harmonic),
            "modal" => Some(Self::Modal),
            _ => None,
        }
    }
}

/// Which normalized `fs-matdb` pack envelope a card belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackKind {
    /// `FSMCDPK\0` material card pack.
    Material,
    /// `FSINTPK\0` interface card pack.
    Interface,
}

impl PackKind {
    /// Lowercase diagnostic label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Material => "material",
            Self::Interface => "interface",
        }
    }

    /// CLI flag supplying this pack kind.
    #[must_use]
    pub const fn flag(self) -> &'static str {
        match self {
            Self::Material => "--materials",
            Self::Interface => "--interfaces",
        }
    }
}

/// One admitted normalized card pack entry.
#[derive(Debug, Clone)]
pub struct PackEntry {
    /// Content hash of the reconstructed card.
    pub card: ContentHash,
    /// Human-readable card identity selector.
    pub identity: String,
    /// Exact canonical pack bytes.
    pub bytes: Vec<u8>,
}

impl PackEntry {
    /// Whether an assembly's `selector` names this card: its hash in hex, its whole identity, or the first parts of
    /// its identity up to a `/`.
    #[must_use]
    pub fn answers_to(&self, selector: &str) -> bool {
        self.identity == selector
            || self
                .identity
                .strip_prefix(selector)
                .is_some_and(|rest| rest.starts_with('/'))
            || self.card.to_hex() == selector
    }
}

/// Maximum distinct card packs admitted by [`PackCatalog::from_raw_bytes`]
/// (matches `fs-cli::cards::MAX_CARD_PACKS`).
pub const MAX_PACKS: usize = 128;

/// Maximum byte length of a single card pack accepted by [`PackCatalog::from_raw_bytes`]
/// (matches `fs-cli::cards::MAX_CARD_PACK_BYTES`, 4 MiB).
pub const MAX_PACK_BYTES: usize = 4 * 1024 * 1024;

/// Admitted material and interface card packs passed to [`admit_assembly_source`].
#[derive(Debug, Clone, Default)]
pub struct PackCatalog {
    materials: Vec<PackEntry>,
    interfaces: Vec<PackEntry>,
}

fn pack_refusal(code: &'static str, what: impl Into<String>, fix: &'static str) -> CodecRefusal {
    CodecRefusal {
        code,
        what: what.into(),
        fix: fix.to_owned(),
    }
}

fn map_pack_err(kind: &str, e: &PackError) -> CodecRefusal {
    let (code, fix) = match e {
        PackError::IdentityMismatch { .. } => (
            "cli-solve-card-pack-identity",
            "re-export the card pack from its canonical source",
        ),
        PackError::ResourceLimit { .. } => (
            "cli-solve-card-pack-size",
            "supply a normalized card pack within the 4 MiB ceiling",
        ),
        _ => (
            "cli-solve-card-pack-decode",
            "supply a valid canonical FSMCDPK\0 or FSINTPK\0 pack",
        ),
    };
    pack_refusal(code, format!("{kind} pack decode failed: {e}"), fix)
}

fn push_unique(
    out: &mut Vec<(ContentHash, PackEntry)>,
    total_distinct: usize,
    kind: &str,
    root: ContentHash,
    entry: PackEntry,
) -> Result<(), CodecRefusal> {
    if out.iter().any(|(r, _)| *r == root) {
        return Ok(());
    }
    if out.iter().any(|(_, e)| e.card == entry.card) {
        return Err(pack_refusal(
            "cli-solve-card-pack-conflict",
            format!("conflicting {kind} packs for card {}", entry.card.to_hex()),
            "supply only one pack per material or interface card",
        ));
    }
    if total_distinct >= MAX_PACKS {
        return Err(pack_refusal(
            "cli-solve-card-pack-count",
            format!("distinct card pack count exceeds limit {MAX_PACKS}"),
            "supply at most 128 distinct card packs",
        ));
    }
    out.push((root, entry));
    Ok(())
}

impl PackCatalog {
    /// Build a catalog from already-admitted material and interface entries.
    #[must_use]
    pub fn from_parts(materials: Vec<PackEntry>, interfaces: Vec<PackEntry>) -> Self {
        Self {
            materials,
            interfaces,
        }
    }

    /// Decode canonical `FSMCDPK\0` and `FSINTPK\0` byte buffers into a catalog.
    ///
    /// Matches `fs-cli::cards::CardPackSetBuilder`: enforces `MAX_PACK_BYTES` (4 MiB)
    /// per pack before decoding, collapses byte-identical repeats before enforcing
    /// `MAX_PACKS` (128) distinct packs, and returns `cli-solve-card-pack-*` codes.
    pub fn from_raw_bytes(packs: &[&[u8]]) -> Result<Self, CodecRefusal> {
        let (mut mats, mut ints, mut seen_bytes) = (Vec::new(), Vec::new(), BTreeSet::new());
        for &raw in packs {
            if raw.len() > MAX_PACK_BYTES {
                return Err(pack_refusal(
                    "cli-solve-card-pack-size",
                    format!(
                        "card pack is {} bytes, above the {MAX_PACK_BYTES}-byte ceiling",
                        raw.len()
                    ),
                    "supply a normalized card pack within the 4 MiB ceiling",
                ));
            }
            if !seen_bytes.insert(hash_bytes(raw)) {
                continue;
            }
            let total = mats.len() + ints.len();
            match raw.get(..8) {
                Some(b"FSMCDPK\0") => {
                    let dec = NormalizedMaterialCardPack::from_bytes(raw)
                        .map_err(|e| map_pack_err("material", &e))?;
                    let e = PackEntry {
                        card: dec.card().content_hash(),
                        identity: dec.card().id().to_string(),
                        bytes: raw.to_vec(),
                    };
                    push_unique(&mut mats, total, "material", dec.content_hash(), e)?;
                }
                Some(b"FSINTPK\0") => {
                    let dec = NormalizedInterfacePack::from_bytes(raw)
                        .map_err(|e| map_pack_err("interface", &e))?;
                    let id = format!(
                        "{} | {} | {}",
                        dec.card().surface_a().material,
                        dec.card().surface_b().material,
                        dec.card().medium()
                    );
                    let e = PackEntry {
                        card: dec.card().content_hash(),
                        identity: id,
                        bytes: raw.to_vec(),
                    };
                    push_unique(&mut ints, total, "interface", dec.content_hash(), e)?;
                }
                _ => {
                    return Err(pack_refusal(
                        "cli-solve-card-pack-decode",
                        "unknown card pack magic (expected FSMCDPK\0 or FSINTPK\0)",
                        "supply a valid canonical FSMCDPK\0 or FSINTPK\0 pack",
                    ));
                }
            }
        }
        mats.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        ints.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        Ok(Self {
            materials: mats.into_iter().map(|(_, e)| e).collect(),
            interfaces: ints.into_iter().map(|(_, e)| e).collect(),
        })
    }

    /// Admitted material packs.
    #[must_use]
    pub fn materials(&self) -> &[PackEntry] {
        &self.materials
    }

    /// Admitted interface packs.
    #[must_use]
    pub fn interfaces(&self) -> &[PackEntry] {
        &self.interfaces
    }
}

/// Structured refusal surfaced by `.fsim` assembly admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecRefusal {
    /// Stable machine refusal code.
    pub code: &'static str,
    /// Human-readable description of what failed.
    pub what: String,
    /// Actionable fix hint.
    pub fix: String,
}

impl fmt::Display for CodecRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}; fix: {}", self.code, self.what, self.fix)
    }
}

impl std::error::Error for CodecRefusal {}

type SolveRefusal = CodecRefusal;
type CardPackSet = PackCatalog;
type CardPackKind = PackKind;

const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const FREQUENCY: Dims = Dims([0, 0, -1, 0, 0, 0]);
const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const AREA: Dims = Dims([2, 0, 0, 0, 0, 0]);
const FORCE: Dims = Dims([1, 1, -2, 0, 0, 0]);
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);
const SURFACE_TENSION: Dims = Dims([0, 1, -2, 0, 0, 0]);

/// Scalar summary statistic applied to a probe series by a requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeStat {
    /// Maximum finite value.
    Max,
    /// Minimum finite value.
    Min,
    /// Final sample.
    Final,
}

impl ProbeStat {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Max => "max",
            Self::Min => "min",
            Self::Final => "final",
        }
    }
}

/// Declared requirement linking a probe summary to a threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct AssemblyRequirement {
    /// Unique requirement id.
    pub id: String,
    /// Optional analysis mode override.
    pub analysis: Option<AssemblyAnalysisMode>,
    /// Target probe name.
    pub probe: String,
    /// Reduction statistic.
    pub stat: ProbeStat,
    /// Bound direction.
    pub relation: RequirementRelation,
    /// Dimensioned limit.
    pub limit: QtyAny,
}

/// Canonical box dimension axis labels.
pub const BOX_AXES: [&str; 3] = ["lx", "ly", "lz"];
/// Canonical geometry tolerance axis labels (`0..3` box `lx/ly/lz`, `3..5` cylinder `radius/height`).
pub const GEOM_AXES: [&str; 5] = ["lx", "ly", "lz", "radius", "height"];

/// Declared geometric tolerance envelope on one box (`0..3`) or cylinder (`3..5`) axis.
#[derive(Debug, Clone, PartialEq)]
pub struct GeomEnvelope {
    /// Part name.
    pub part: String,
    /// Axis index into [`GEOM_AXES`] (`0..3` box, `3..5` cylinder).
    pub axis: usize,
    /// Positive half-width [m].
    pub half_width_m: f64,
    /// Cited tolerance source.
    pub source: String,
}

/// Declared uncertainty envelope on a boundary condition or probe.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetEnvelope {
    /// Target source or probe name.
    pub target: String,
    /// Optional half-width (`None` when covered-by-source).
    pub half_width: Option<QtyAny>,
    /// Cited source string.
    pub source: String,
}

/// Uncertainty envelopes declared in an assembly document.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeclaredEnvelopes {
    /// Consumed properties whose supplier tolerances enter the parameter budget.
    pub product_tolerances: BTreeSet<String>,
    /// Geometry tolerance envelopes.
    pub geometry: Vec<GeomEnvelope>,
    /// Boundary-condition envelopes.
    pub boundary_conditions: Vec<TargetEnvelope>,
    /// Measurement envelopes.
    pub measurement: Vec<TargetEnvelope>,
    /// Model-form envelopes.
    pub model_form: Vec<TargetEnvelope>,
}

/// Enforcement tier for unsourced dimensional literals in `.fsim` assemblies
/// (`frankensim-rc-1109-root-3gc12.13.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LiteralAdmissionPolicy {
    /// First-month grace tier: admit and record findings on [`AdmittedAssembly::literal_warnings`].
    #[default]
    Warn,
    /// Strict tier: refuse admission with `cli-assembly-unsourced-literal`.
    Refuse,
}

/// Classification of an unsourced dimensional literal in an assembly declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsourcedLiteralKind {
    /// Non-geometry physical constant written as a bare literal instead of a card reference.
    BarePhysicalLiteral,
    /// Geometry dimension declared without a `:source` citation or geometry envelope.
    GeometryWithoutSource,
}

/// One dimensional literal that is neither a card reference nor a sourced geometry dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct UnsourcedLiteral {
    /// Enclosing declaration scope (for example ``part `balance` `` or ``source `beat` ``).
    pub clause: String,
    /// Parameter path within the clause (for example `geometry.tension` or `history.frequency`).
    pub parameter: String,
    /// Declared dimensional quantity.
    pub value: QtyAny,
    /// Classification of the unsourced literal.
    pub kind: UnsourcedLiteralKind,
}

/// Admitted assembly document, Five Explicits, and resolved card store.
pub struct AdmittedAssembly {
    /// Canonical s-expression bytes.
    pub canonical_source: Vec<u8>,
    /// BLAKE3 hash of `canonical_source`.
    pub source_hash: ContentHash,
    /// Assembly name.
    pub name: String,
    /// Deterministic seed.
    pub seed: u64,
    /// Constellation version.
    pub constellation: String,
    /// Workspace version.
    pub workspace: String,
    /// Wall-clock budget [s].
    pub wall_budget_s: f64,
    /// Memory budget [bytes].
    pub mem_budget_bytes: u64,
    /// Granted core count.
    pub cores: u64,
    /// Granted operation patterns.
    pub granted_ops: Vec<String>,
    /// Admitted structural draft assembly.
    pub draft: DraftAssembly,
    /// Resolved material and interface card store.
    pub card_store: CardStore,
    /// Entity id to declared name map.
    pub entity_names: BTreeMap<EntityId, String>,
    /// Harmonic sweep frequencies [Hz].
    pub harmonic_frequencies_hz: Vec<f64>,
    /// Maximum modal count requested.
    pub modal_max_modes: usize,
    /// Declared requirements.
    pub requirements: Vec<AssemblyRequirement>,
    /// Declared uncertainty envelopes.
    pub envelopes: DeclaredEnvelopes,
    /// Declared block arithmetic precision (`f64`, `f32`, or `mixed`; defaults to `f64`).
    pub precision: BlockPrecision,
    /// Unsourced dimensional literals found under [`LiteralAdmissionPolicy::Warn`].
    pub literal_warnings: Vec<UnsourcedLiteral>,
    /// Joints that use a card measured between other materials, by interface name: which pair
    /// the card measured, which pair it joins here and the author's reason (`:accept-substitute`).
    pub joint_substitutes: BTreeMap<String, String>,
    /// Transactionally resolved L4 solver/physics `(option ...)` settings from
    /// authoring expansion (defaults with `authored_mask() == 0` for canonical v2 sources).
    pub resolved_options: crate::resolver::AttachOptionSet,
}

fn err(what: impl Into<String>) -> CodecRefusal {
    CodecRefusal {
        code: "cli-assembly-admit",
        what: what.into(),
        fix: "fix the assembly declaration".into(),
    }
}

fn as_list<'a>(n: &'a Node, w: &str) -> Result<&'a [Node], SolveRefusal> {
    match &n.kind {
        NodeKind::List(v) if !v.is_empty() => Ok(v),
        _ => Err(err(format!("expected non-empty list for {w}"))),
    }
}
fn as_sym<'a>(n: &'a Node, w: &str) -> Result<&'a str, SolveRefusal> {
    match &n.kind {
        NodeKind::Symbol(s) => Ok(s.as_str()),
        _ => Err(err(format!("expected symbol for {w}"))),
    }
}
fn as_str<'a>(n: &'a Node, w: &str) -> Result<&'a str, SolveRefusal> {
    match &n.kind {
        NodeKind::Str(s) => Ok(s.as_str()),
        _ => Err(err(format!("expected string for {w}"))),
    }
}
fn as_f64(n: &Node, w: &str) -> Result<f64, SolveRefusal> {
    match &n.kind {
        NodeKind::Float(v) if v.is_finite() => Ok(*v),
        #[allow(clippy::cast_precision_loss)]
        NodeKind::Int(v) => Ok(*v as f64),
        _ => Err(err(format!("expected finite number for {w}"))),
    }
}
fn as_qty(n: &Node, w: &str) -> Result<QtyAny, SolveRefusal> {
    match &n.kind {
        NodeKind::Qty { value, dims, .. } if value.is_finite() => Ok(QtyAny::new(*value, *dims)),
        _ => Err(err(format!("expected dimensioned quantity for {w}"))),
    }
}
fn as_qty_d(n: &Node, d: Dims, w: &str) -> Result<QtyAny, SolveRefusal> {
    let q = as_qty(n, w)?;
    if q.dims != d {
        return Err(err(format!("{w} has wrong SI dimensions")));
    }
    Ok(q)
}
fn as_dimless_qty(n: &Node, w: &str) -> Result<QtyAny, SolveRefusal> {
    match &n.kind {
        NodeKind::Qty { .. } => as_qty_d(n, Dims::NONE, w),
        NodeKind::Float(_) | NodeKind::Int(_) => Ok(QtyAny::dimensionless(as_f64(n, w)?)),
        _ => Err(err(format!(
            "expected dimensionless quantity or number for {w}"
        ))),
    }
}
fn as_bytes(n: &Node, w: &str) -> Result<u64, SolveRefusal> {
    match &n.kind {
        NodeKind::Count { value, unit } => value
            .integral_bytes(*unit)
            .filter(|&b| b > 0)
            .ok_or_else(|| err(format!("{w} must be a positive byte count"))),
        _ => Err(err(format!("expected byte count for {w}"))),
    }
}
fn as_vec3(n: &Node, w: &str) -> Result<[f64; 3], SolveRefusal> {
    let v = as_list(n, w)?;
    if v.len() != 3 {
        return Err(err(format!("{w} must have 3 elements")));
    }
    Ok([as_f64(&v[0], w)?, as_f64(&v[1], w)?, as_f64(&v[2], w)?])
}
fn as_qty3(n: &Node, w: &str) -> Result<[QtyAny; 3], SolveRefusal> {
    let v = as_list(n, w)?;
    if v.len() != 3 {
        return Err(err(format!("{w} must have 3 elements")));
    }
    Ok([as_qty(&v[0], w)?, as_qty(&v[1], w)?, as_qty(&v[2], w)?])
}
fn as_quat4(n: &Node, w: &str) -> Result<[f64; 4], SolveRefusal> {
    let v = as_list(n, w)?;
    if v.len() != 4 {
        return Err(err(format!("{w} must have 4 elements")));
    }
    Ok([
        as_f64(&v[0], w)?,
        as_f64(&v[1], w)?,
        as_f64(&v[2], w)?,
        as_f64(&v[3], w)?,
    ])
}
fn parse_initial(n: &Node, part_scope: &str) -> Result<DraftInitialState, SolveRefusal> {
    let scope = format!("{part_scope} :initial");
    let kw = kwargs(
        as_list(n, &scope)?,
        &[
            "position",
            "orientation",
            "linear-velocity",
            "angular-velocity",
            "temperature",
            "fission-power",
        ],
        &scope,
    )?;
    Ok(DraftInitialState {
        position: as_qty3(req(&kw, "position", &scope)?, "initial.position")?,
        orientation: as_quat4(req(&kw, "orientation", &scope)?, "initial.orientation")?,
        linear_velocity: as_qty3(
            req(&kw, "linear-velocity", &scope)?,
            "initial.linear-velocity",
        )?,
        angular_velocity: as_qty3(
            req(&kw, "angular-velocity", &scope)?,
            "initial.angular-velocity",
        )?,
        temperature: kw
            .get("temperature")
            .map(|t| as_qty(t, "initial.temperature"))
            .transpose()?,
        fission_power: kw
            .get("fission-power")
            .map(|p| as_qty_d(p, POWER, "initial.fission-power"))
            .transpose()?,
    })
}

fn kwargs<'a>(
    nodes: &'a [Node],
    ok: &[&str],
    scope: &str,
) -> Result<BTreeMap<&'a str, &'a Node>, SolveRefusal> {
    if !nodes.len().is_multiple_of(2) {
        return Err(err(format!("{scope} has unpaired keyword")));
    }
    let mut map = BTreeMap::new();
    let (pairs, _) = nodes.as_chunks::<2>();
    for pair in pairs {
        let NodeKind::Keyword(k) = &pair[0].kind else {
            return Err(err(format!("{scope} expected :keyword")));
        };
        if !ok.contains(&k.as_str()) {
            return Err(err(format!("{scope} rejects unknown keyword `:{k}`")));
        }
        if map.insert(k.as_str(), &pair[1]).is_some() {
            return Err(err(format!("{scope} repeats `:{k}`")));
        }
    }
    Ok(map)
}
fn req<'a>(kw: &BTreeMap<&str, &'a Node>, k: &str, scope: &str) -> Result<&'a Node, SolveRefusal> {
    kw.get(k)
        .copied()
        .ok_or_else(|| err(format!("{scope} missing `:{k}`")))
}

fn parse_query_pairs(
    n: &Node,
    scope: &str,
    flag: &str,
) -> Result<Vec<(ParameterKey, QtyAny)>, SolveRefusal> {
    let at = as_list(n, flag)?;
    if !at.len().is_multiple_of(2) {
        return Err(err(format!("{scope}: :{flag} pairs keys with values")));
    }
    at.as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let key = as_sym(&pair[0], &format!("{flag} key"))?;
            let q = as_qty(&pair[1], key)
                .or_else(|_| as_f64(&pair[1], key).map(QtyAny::dimensionless))?;
            Ok((ParameterKey::new(key, q.dims), q))
        })
        .collect()
}

/// A relaxation bushing's branch memory, `:memory (displacement-<k>-<axis> value ...)`: each
/// pair is the state key `displacement_<k>_<axis>`, in m on x, y and z and in rad on rx, ry and rz,
/// `<k>` a branch's number or `eq`, the equilibrium spring.
fn parse_memory(n: &Node, scope: &str) -> Result<Vec<(ParameterKey, QtyAny)>, SolveRefusal> {
    let pairs = as_list(n, "memory")?;
    if !pairs.len().is_multiple_of(2) {
        return Err(err(format!("{scope}: :memory pairs keys with values")));
    }
    let mut state: Vec<(ParameterKey, QtyAny)> = Vec::new();
    for pair in pairs.as_chunks::<2>().0 {
        let key = as_sym(&pair[0], "memory key")?;
        let rest = key.strip_prefix("displacement-");
        let split = rest.and_then(|rest| rest.split_once('-'));
        let branch = |k: &str| k == "eq" || k.parse::<usize>().is_ok_and(|n| n.to_string() == k);
        let dims = match split {
            Some((k, "x" | "y" | "z")) if branch(k) => LENGTH,
            Some((k, "rx" | "ry" | "rz")) if branch(k) => Dims::NONE,
            _ => return Err(err(format!("{scope}: no :memory key `{key}`"))),
        };
        let name = key.replace('-', "_");
        if state.iter().any(|(have, _)| have.name == name) {
            return Err(err(format!("{scope} repeats `{key}` in :memory")));
        }
        let value = as_qty_d(&pair[1], dims, key)?;
        state.push((ParameterKey::new(name, dims), value));
    }
    Ok(state)
}

fn parse_fidelity_rungs(n: &Node, scope: &str) -> Result<Vec<FidelityRung>, SolveRefusal> {
    if let NodeKind::List(v) = &n.kind
        && let Some(head) = v.first()
        && matches!(&head.kind, NodeKind::Symbol(s) if s == "ladder")
    {
        if v.len() < 2 {
            return Err(err(format!(
                "{scope}: :fidelity (ladder ...) requires at least one rung"
            )));
        }
        let mut rungs = Vec::with_capacity(v.len() - 1);
        for item in &v[1..] {
            rungs.push(parse_fidelity(item, scope)?);
        }
        return Ok(rungs);
    }
    Ok(vec![parse_fidelity(n, scope)?])
}

fn parse_fidelity(n: &Node, scope: &str) -> Result<FidelityRung, SolveRefusal> {
    match &n.kind {
        NodeKind::Symbol(s) if s == "lumped" => Ok(FidelityRung::Lumped),
        NodeKind::List(v) if !v.is_empty() => match as_sym(&v[0], "fidelity")? {
            "one-d-field" if v.len() == 2 => match v[1].kind {
                NodeKind::Int(n) if n > 0 => u32::try_from(n)
                    .map(|cells| FidelityRung::OneDField { cells })
                    .map_err(|_| err(format!("{scope}: :fidelity (one-d-field {n}) exceeds u32"))),
                NodeKind::Int(n) => Err(err(format!(
                    "{scope}: :fidelity (one-d-field {n}) requires positive cells"
                ))),
                _ => Err(err(format!(
                    "{scope}: :fidelity (one-d-field ...) needs integer cells"
                ))),
            },
            "modal" if v.len() == 2 => match v[1].kind {
                NodeKind::Int(n) if n > 0 => u32::try_from(n)
                    .map(|mode_count| FidelityRung::Modal { mode_count })
                    .map_err(|_| err(format!("{scope}: :fidelity (modal {n}) exceeds u32"))),
                NodeKind::Int(n) => Err(err(format!(
                    "{scope}: :fidelity (modal {n}) requires positive mode_count"
                ))),
                _ => Err(err(format!(
                    "{scope}: :fidelity (modal ...) requires integer mode_count"
                ))),
            },
            "modal" => Err(err(format!(
                "{scope}: :fidelity (modal <mode_count>) requires exactly one mode_count"
            ))),
            "reduced-order" if v.len() == 2 => match v[1].kind {
                NodeKind::Int(n) if n > 0 => u32::try_from(n)
                    .map(|basis_dim| FidelityRung::ReducedOrder { basis_dim })
                    .map_err(|_| {
                        err(format!(
                            "{scope}: :fidelity (reduced-order {n}) exceeds u32"
                        ))
                    }),
                NodeKind::Int(n) => Err(err(format!(
                    "{scope}: :fidelity (reduced-order {n}) requires positive basis_dim"
                ))),
                _ => Err(err(format!(
                    "{scope}: :fidelity (reduced-order ...) requires integer basis_dim"
                ))),
            },
            "reduced-order" => Err(err(format!(
                "{scope}: :fidelity (reduced-order <basis_dim>) requires exactly one basis_dim"
            ))),
            "finite-element" => {
                let kw = kwargs(&v[1..], &["order", "h-target"], scope)?;
                let order = match req(&kw, "order", scope)?.kind {
                    NodeKind::Int(n) if (1..=6).contains(&n) => u8::try_from(n)
                        .map_err(|_| err(format!("{scope}: :order `{n}` out of range")))?,
                    _ => {
                        return Err(err(format!(
                            "{scope}: :fidelity (finite-element ...) requires :order in 1..=6"
                        )));
                    }
                };
                let h_target = as_qty_d(
                    req(&kw, "h-target", scope)?,
                    LENGTH,
                    "finite-element.h-target",
                )?;
                Ok(FidelityRung::FiniteElement { order, h_target })
            }
            "lattice-boltzmann" => {
                let kw = kwargs(&v[1..], &["dx"], scope)?;
                let dx = as_qty_d(req(&kw, "dx", scope)?, LENGTH, "lattice-boltzmann.dx")?;
                if !dx.value.is_finite() || dx.value <= 0.0 {
                    return Err(err(format!(
                        "{scope}: :fidelity (lattice-boltzmann ...) requires finite positive :dx"
                    )));
                }
                Ok(FidelityRung::LatticeBoltzmann { dx })
            }
            "boundary-element" if v.len() == 2 => match v[1].kind {
                NodeKind::Int(n) if n > 0 => u32::try_from(n)
                    .map(|panels| FidelityRung::BoundaryElement { panels })
                    .map_err(|_| {
                        err(format!(
                            "{scope}: :fidelity (boundary-element {n}) exceeds u32"
                        ))
                    }),
                NodeKind::Int(n) => Err(err(format!(
                    "{scope}: :fidelity (boundary-element {n}) requires positive panels"
                ))),
                _ => Err(err(format!(
                    "{scope}: :fidelity (boundary-element ...) requires integer panels"
                ))),
            },
            "boundary-element" => Err(err(format!(
                "{scope}: :fidelity (boundary-element <panels>) requires exactly one panel count"
            ))),
            _ => Err(err(format!("{scope}: unsupported :fidelity"))),
        },
        NodeKind::Symbol(s) => Err(err(format!("{scope}: unsupported :fidelity `{s}`"))),
        _ => Err(err(format!("{scope}: unsupported :fidelity"))),
    }
}

/// The card family of every gear mesh: the one gear-mesh lowering the kernel registers.
const GEAR_MESH_FAMILY: &str = "involute-gear-mesh";

/// `(gear :teeth <int> :module <m> :face-width <m> :pressure-angle <rad> [:profile-shift <x>]
/// [:tip-relief <m>] [:tip-relief-start <frac>] [:profile-crowning <m>] :bore-radius <m>)`:
/// an involute gear, its profile shift 0 unless declared. Draft admission checks the ranges.
fn parse_gear(v: &[Node]) -> Result<DraftGeometrySource, SolveRefusal> {
    let scope = "geometry gear";
    let keys = [
        "teeth",
        "module",
        "face-width",
        "pressure-angle",
        "profile-shift",
        "bore-radius",
        "tip-relief",
        "tip-relief-start",
        "profile-crowning",
    ];
    let kw = kwargs(v, &keys, scope)?;
    let teeth = match req(&kw, "teeth", scope)?.kind {
        NodeKind::Int(i) if i > 0 => {
            u32::try_from(i).map_err(|_| err(format!("{scope}: :teeth `{i}` exceeds u32")))?
        }
        _ => return Err(err(format!("{scope}: :teeth requires a positive integer"))),
    };
    let length = |k: &str| as_qty_d(req(&kw, k, scope)?, LENGTH, &format!("gear.{k}"));
    let profile_shift = kw.get("profile-shift");
    let tip_relief = kw
        .get("tip-relief")
        .map(|n| as_qty_d(n, LENGTH, "gear.tip-relief"))
        .transpose()?;
    let tip_relief_start = kw
        .get("tip-relief-start")
        .map(|n| as_f64(n, "gear.tip-relief-start"))
        .transpose()?;
    let profile_crowning = kw
        .get("profile-crowning")
        .map(|n| as_qty_d(n, LENGTH, "gear.profile-crowning"))
        .transpose()?;
    Ok(DraftGeometrySource::Gear(GearGenerator {
        teeth,
        module: length("module")?,
        face_width: length("face-width")?,
        pressure_angle: as_qty_d(
            req(&kw, "pressure-angle", scope)?,
            Dims::NONE,
            "gear.pressure-angle",
        )?,
        profile_shift: profile_shift.map_or(Ok(0.0), |n| as_f64(n, "gear.profile-shift"))?,
        bore_radius: length("bore-radius")?,
        tip_relief,
        tip_relief_start,
        profile_crowning,
    }))
}

/// `(gear-mesh "name" :driver "<part>" :driven "<part>" :pressure-angle <rad>
/// :center-distance <m> [:backlash <m>] (:card "<interface card>" | :stiffness-model tooth))`:
/// an involute mesh between two gear parts declared above it. When `:stiffness-model tooth`
/// is given, stiffness is computed directly from the tooth geometry and part materials
/// instead of an interface card.
fn parse_gear_mesh(
    items: &[Node],
    parts: &[DraftPartDecl],
    packs: &CardPackSet,
    families: &mut BTreeMap<ContentHash, String>,
) -> Result<GearMeshDecl, SolveRefusal> {
    let name = as_str(
        items.get(1).ok_or_else(|| err("gear-mesh missing name"))?,
        "gear-mesh.name",
    )?
    .to_string();
    let scope = format!("gear-mesh `{name}`");
    let keys = [
        "driver",
        "driven",
        "pressure-angle",
        "center-distance",
        "backlash",
        "card",
        "stiffness-model",
    ];
    let kw = kwargs(&items[2..], &keys, &scope)?;
    let gear = |k: &str| -> Result<(EntityId, u32), SolveRefusal> {
        let p = as_str(req(&kw, k, &scope)?, k)?;
        let part = parts
            .iter()
            .find(|d| d.name == p)
            .ok_or_else(|| err(format!("{scope}: unknown {k} `{p}`")))?;
        match &part.geometry {
            DraftGeometrySource::Gear(g) => Ok((part.entity, g.teeth)),
            _ => Err(err(format!("{scope}: {k} `{p}` has no gear geometry"))),
        }
    };
    let ((driver, teeth_driver), (driven, teeth_driven)) = (gear("driver")?, gear("driven")?);
    let mesh_card = match (kw.get("card"), kw.get("stiffness-model")) {
        (Some(_), Some(_)) => {
            return Err(err(format!(
                "{scope}: specify either :card or :stiffness-model tooth, not both"
            )));
        }
        (None, Some(model_node)) => {
            let model = match &model_node.kind {
                NodeKind::Symbol(s) | NodeKind::Str(s) => s.as_str(),
                _ => {
                    return Err(err(format!(
                        "{scope}: :stiffness-model requires `tooth` or `\"tooth\"`"
                    )));
                }
            };
            if model != "tooth" {
                return Err(err(format!(
                    "{scope}: unsupported :stiffness-model `{model}` (expected `tooth`)"
                )));
            }
            None
        }
        _ => {
            let sel = as_str(req(&kw, "card", &scope)?, "card")?;
            let mc = resolve_card(packs, CardPackKind::Interface, sel, &scope)?;
            families.insert(mc, GEAR_MESH_FAMILY.to_owned());
            Some(mc)
        }
    };
    Ok(GearMeshDecl {
        name,
        driver,
        driven,
        teeth_driver,
        teeth_driven,
        pressure_angle: as_qty_d(
            req(&kw, "pressure-angle", &scope)?,
            Dims::NONE,
            "gear-mesh.pressure-angle",
        )?,
        center_distance: as_qty_d(
            req(&kw, "center-distance", &scope)?,
            LENGTH,
            "gear-mesh.center-distance",
        )?,
        backlash: kw
            .get("backlash")
            .map(|n| as_qty_d(n, LENGTH, "gear-mesh.backlash"))
            .transpose()?,
        mesh_card,
    })
}

/// `(spiral-spring :inner-radius <m> :outer-radius <m> :turns <x> :blade-thickness <m>
/// :blade-height <m>)`: an Archimedean spiral spring, a hairspring or a mainspring. Draft
/// admission checks the ranges.
fn parse_spiral_spring(v: &[Node]) -> Result<DraftGeometrySource, SolveRefusal> {
    let scope = "geometry spiral-spring";
    let keys = [
        "inner-radius",
        "outer-radius",
        "turns",
        "blade-thickness",
        "blade-height",
    ];
    let kw = kwargs(v, &keys, scope)?;
    let length = |k: &str| as_qty_d(req(&kw, k, scope)?, LENGTH, &format!("spiral-spring.{k}"));
    Ok(DraftGeometrySource::SpiralSpring(SpiralSpringGenerator {
        inner_radius: length("inner-radius")?,
        outer_radius: length("outer-radius")?,
        turns: as_f64(req(&kw, "turns", scope)?, "spiral-spring.turns")?,
        blade_thickness: length("blade-thickness")?,
        blade_height: length("blade-height")?,
    }))
}

/// `(planform :span <m> :root-chord <m> :tip-chord <m> :sweep <rad|deg> :dihedral <rad|deg>
/// :twist <rad|deg> :camber <1|%> :section "<card>")`: trapezoidal lifting surface bound to an
/// airfoil section card pack. Draft admission checks ranges.
fn parse_planform(
    v: &[Node],
    packs: &CardPackSet,
    part_scope: &str,
) -> Result<DraftGeometrySource, SolveRefusal> {
    let scope = format!("{part_scope} geometry planform");
    let keys = [
        "span",
        "root-chord",
        "tip-chord",
        "sweep",
        "dihedral",
        "twist",
        "camber",
        "section",
    ];
    let kw = kwargs(v, &keys, &scope)?;
    let length = |k: &str| as_qty_d(req(&kw, k, &scope)?, LENGTH, &format!("planform.{k}"));
    let angle = |k: &str| as_qty_d(req(&kw, k, &scope)?, Dims::NONE, &format!("planform.{k}"));
    let section_sel = as_str(req(&kw, "section", &scope)?, "planform.section")?;
    let card = resolve_card(packs, CardPackKind::Material, section_sel, &scope)?;
    Ok(DraftGeometrySource::Primitive(PrimitiveShape::Planform {
        span: length("span")?,
        root_chord: length("root-chord")?,
        tip_chord: length("tip-chord")?,
        sweep: angle("sweep")?,
        dihedral: angle("dihedral")?,
        twist: angle("twist")?,
        camber: as_dimless_qty(req(&kw, "camber", &scope)?, "planform.camber")?,
        section: MaterialRef {
            card,
            query_point: Vec::new(),
            frame: FrameId(0),
            layer: None,
            unknown: Vec::new(),
        },
    }))
}

/// `(rotor :radius <m> :hub-radius <m> :blades <int> :chord ((r c) ...) :twist ((r theta) ...)
/// :section "<card>")`: multi-blade rotor bound to an airfoil section card pack. Radial station
/// coordinates `r` are dimensionless `r/R` in `[hub_radius/radius, 1]`. Draft admission checks
/// ordering and ranges.
fn parse_rotor(
    v: &[Node],
    packs: &CardPackSet,
    part_scope: &str,
) -> Result<DraftGeometrySource, SolveRefusal> {
    let scope = format!("{part_scope} geometry rotor");
    let keys = [
        "radius",
        "hub-radius",
        "blades",
        "chord",
        "twist",
        "section",
    ];
    let kw = kwargs(v, &keys, &scope)?;
    let radius = as_qty_d(req(&kw, "radius", &scope)?, LENGTH, "rotor.radius")?;
    let hub_radius = as_qty_d(req(&kw, "hub-radius", &scope)?, LENGTH, "rotor.hub-radius")?;
    let blades = match req(&kw, "blades", &scope)?.kind {
        NodeKind::Int(i) if i > 0 => {
            u32::try_from(i).map_err(|_| err(format!("{scope}: :blades `{i}` exceeds u32")))?
        }
        _ => return Err(err(format!("{scope}: :blades requires a positive integer"))),
    };
    let parse_station_table = |key: &str, val_dims: Dims| -> Result<Vec<(QtyAny, QtyAny)>, SolveRefusal> {
        let rows = as_list(req(&kw, key, &scope)?, &format!("rotor.{key}"))?;
        let mut out = Vec::with_capacity(rows.len());
        for (idx, row) in rows.iter().enumerate() {
            let pair = as_list(row, &format!("rotor.{key}[{idx}]"))?;
            if pair.len() != 2 {
                return Err(err(format!(
                    "{scope}: :{key}[{idx}] must be a 2-element (r value) station"
                )));
            }
            let r = as_dimless_qty(&pair[0], &format!("rotor.{key}[{idx}].r"))?;
            let val = as_qty_d(&pair[1], val_dims, &format!("rotor.{key}[{idx}].value"))?;
            out.push((r, val));
        }
        Ok(out)
    };
    let chord = parse_station_table("chord", LENGTH)?;
    let twist = parse_station_table("twist", Dims::NONE)?;
    let section_sel = as_str(req(&kw, "section", &scope)?, "rotor.section")?;
    let card = resolve_card(packs, CardPackKind::Material, section_sel, &scope)?;
    Ok(DraftGeometrySource::Primitive(PrimitiveShape::Rotor {
        radius,
        hub_radius,
        blades,
        chord,
        twist,
        section: MaterialRef {
            card,
            query_point: Vec::new(),
            frame: FrameId(0),
            layer: None,
            unknown: Vec::new(),
        },
    }))
}

fn parse_frame2d(items: &[Node]) -> Result<DraftGeometrySource, SolveRefusal> {
    let scope = "geometry frame-2d";
    let kw = kwargs(
        items,
        &[
            "nodes",
            "members",
            "supports",
            "loads",
            "masses",
            "allowable-stress",
            "kinematics",
            "mode",
        ],
        scope,
    )?;
    let parse_u32 = |n: &Node, what: &str| -> Result<u32, SolveRefusal> {
        match n.kind {
            NodeKind::Int(i) if i >= 0 => {
                u32::try_from(i).map_err(|_| err(format!("{scope}: {what} `{i}` exceeds u32")))
            }
            _ => Err(err(format!("{scope}: {what} requires a non-negative integer"))),
        }
    };
    let parse_bool = |n: &Node, what: &str| -> Result<bool, SolveRefusal> {
        match as_sym(n, what)? {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(err(format!("{scope}: {what} expects true or false, got `{other}`"))),
        }
    };
    const INERTIA_L4: Dims = Dims([4, 0, 0, 0, 0, 0]);
    const TORQUE: Dims = Dims([2, 1, -2, 0, 0, 0]);
    const MASS_D: Dims = Dims([0, 1, 0, 0, 0, 0]);

    let node_list = as_list(req(&kw, "nodes", scope)?, "frame-2d.nodes")?;
    let mut nodes = Vec::with_capacity(node_list.len());
    for (idx, item) in node_list.iter().enumerate() {
        let xy = as_list(item, "frame-2d.node")?;
        if xy.len() != 2 {
            return Err(err(format!("{scope}: nodes[{idx}] must have 2 coordinates (x y)")));
        }
        nodes.push([
            as_qty_d(&xy[0], LENGTH, "frame-2d.node.x")?,
            as_qty_d(&xy[1], LENGTH, "frame-2d.node.y")?,
        ]);
    }

    let member_list = as_list(req(&kw, "members", scope)?, "frame-2d.members")?;
    let mut members = Vec::with_capacity(member_list.len());
    for (idx, item) in member_list.iter().enumerate() {
        let entry = as_list(item, "frame-2d.member")?;
        if entry.len() < 4 {
            return Err(err(format!(
                "{scope}: members[{idx}] must be (i j :area ... :inertia ... [:outer-fiber ...])"
            )));
        }
        let mscope = format!("{scope} members[{idx}]");
        let node_i = parse_u32(&entry[0], "member.i")?;
        let node_j = parse_u32(&entry[1], "member.j")?;
        let mkw = kwargs(&entry[2..], &["area", "inertia", "outer-fiber"], &mscope)?;
        let area = as_qty_d(req(&mkw, "area", &mscope)?, AREA, "frame-2d.member.area")?;
        let inertia = as_qty_d(req(&mkw, "inertia", &mscope)?, INERTIA_L4, "frame-2d.member.inertia")?;
        let outer_fiber = match mkw.get("outer-fiber") {
            Some(n) => as_qty_d(n, LENGTH, "frame-2d.member.outer-fiber")?,
            None => QtyAny::new(0.0, LENGTH),
        };
        members.push(Frame2dMemberDecl {
            node_i,
            node_j,
            area,
            inertia,
            outer_fiber,
        });
    }

    let mut supports = Vec::new();
    if let Some(snodes) = kw.get("supports") {
        for (idx, item) in as_list(snodes, "frame-2d.supports")?.iter().enumerate() {
            let entry = as_list(item, "frame-2d.support")?;
            if entry.is_empty() {
                return Err(err(format!("{scope}: supports[{idx}] is empty")));
            }
            let sscope = format!("{scope} supports[{idx}]");
            let node = parse_u32(&entry[0], "support.node")?;
            let skw = kwargs(&entry[1..], &["fix-x", "fix-y", "fix-theta"], &sscope)?;
            let fix_x = skw.get("fix-x").map_or(Ok(false), |n| parse_bool(n, "fix-x"))?;
            let fix_y = skw.get("fix-y").map_or(Ok(false), |n| parse_bool(n, "fix-y"))?;
            let fix_theta = skw
                .get("fix-theta")
                .map_or(Ok(false), |n| parse_bool(n, "fix-theta"))?;
            supports.push(Frame2dSupportDecl {
                node,
                fixed: [fix_x, fix_y, fix_theta],
            });
        }
    }

    let mut loads = Vec::new();
    if let Some(lnodes) = kw.get("loads") {
        for (idx, item) in as_list(lnodes, "frame-2d.loads")?.iter().enumerate() {
            let entry = as_list(item, "frame-2d.load")?;
            if entry.is_empty() {
                return Err(err(format!("{scope}: loads[{idx}] is empty")));
            }
            let lscope = format!("{scope} loads[{idx}]");
            let node = parse_u32(&entry[0], "load.node")?;
            let lkw = kwargs(&entry[1..], &["fx", "fy", "mz"], &lscope)?;
            let fx = lkw.get("fx").map_or(Ok(QtyAny::new(0.0, FORCE)), |n| {
                as_qty_d(n, FORCE, "frame-2d.load.fx")
            })?;
            let fy = lkw.get("fy").map_or(Ok(QtyAny::new(0.0, FORCE)), |n| {
                as_qty_d(n, FORCE, "frame-2d.load.fy")
            })?;
            let mz = lkw.get("mz").map_or(Ok(QtyAny::new(0.0, TORQUE)), |n| {
                as_qty_d(n, TORQUE, "frame-2d.load.mz")
            })?;
            loads.push(Frame2dLoadDecl { node, fx, fy, mz });
        }
    }

    let mut nodal_masses = Vec::new();
    if let Some(mnodes) = kw.get("masses") {
        for (idx, item) in as_list(mnodes, "frame-2d.masses")?.iter().enumerate() {
            let entry = as_list(item, "frame-2d.mass")?;
            if entry.len() != 2 {
                return Err(err(format!(
                    "{scope}: masses[{idx}] must be (<node> <mass>)"
                )));
            }
            nodal_masses.push(Frame2dNodalMassDecl {
                node: parse_u32(&entry[0], "mass.node")?,
                mass: as_qty_d(&entry[1], MASS_D, "frame-2d.mass")?,
            });
        }
    }

    let allowable_stress = kw
        .get("allowable-stress")
        .map(|n| as_qty_d(n, PRESSURE, "frame-2d.allowable-stress"))
        .transpose()?;

    let kinematics = match kw.get("kinematics") {
        None => Frame2dKinematics::Linear,
        Some(n) => match as_sym(n, "frame-2d.kinematics")? {
            "linear" => Frame2dKinematics::Linear,
            "corotational" => Frame2dKinematics::Corotational,
            other => {
                return Err(err(format!(
                    "{scope}: unsupported :kinematics `{other}`; use linear or corotational"
                )));
            }
        },
    };

    let mode = match kw.get("mode") {
        None => Frame2dModeDecl::Static { load_steps: 1 },
        Some(n) => match &n.kind {
            NodeKind::Symbol(s) if s == "static" => Frame2dModeDecl::Static { load_steps: 1 },
            NodeKind::List(v) if !v.is_empty() => match as_sym(&v[0], "frame-2d.mode")? {
                "static" => {
                    let mkw = kwargs(&v[1..], &["load-steps"], "frame-2d.mode.static")?;
                    let load_steps = mkw
                        .get("load-steps")
                        .map_or(Ok(1), |s| parse_u32(s, "load-steps"))?;
                    Frame2dModeDecl::Static { load_steps }
                }
                "dynamic" => {
                    let mkw = kwargs(
                        &v[1..],
                        &["rayleigh-a0", "rayleigh-a1", "ground-dir"],
                        "frame-2d.mode.dynamic",
                    )?;
                    let rayleigh_a0 = mkw
                        .get("rayleigh-a0")
                        .map_or(Ok(QtyAny::new(0.0, FREQUENCY)), |q| {
                            as_qty_d(q, FREQUENCY, "rayleigh-a0")
                        })?;
                    let rayleigh_a1 = mkw
                        .get("rayleigh-a1")
                        .map_or(Ok(QtyAny::new(0.0, TIME)), |q| {
                            as_qty_d(q, TIME, "rayleigh-a1")
                        })?;
                    let ground_dir = match mkw.get("ground-dir") {
                        None => [1.0, 0.0],
                        Some(g) => {
                            let gl = as_list(g, "ground-dir")?;
                            if gl.len() != 2 {
                                return Err(err(format!(
                                    "{scope}: :ground-dir must have 2 elements (dx dy)"
                                )));
                            }
                            [as_f64(&gl[0], "ground-dir.x")?, as_f64(&gl[1], "ground-dir.y")?]
                        }
                    };
                    Frame2dModeDecl::Dynamic {
                        rayleigh_a0,
                        rayleigh_a1,
                        ground_dir,
                    }
                }
                other => {
                    return Err(err(format!(
                        "{scope}: unsupported :mode `{other}`; use static or dynamic"
                    )));
                }
            },
            _ => {
                return Err(err(format!(
                    "{scope}: :mode expects static, (static ...), or (dynamic ...)"
                )));
            }
        },
    };

    Ok(DraftGeometrySource::Frame2d(Frame2dGenerator {
        nodes,
        members,
        supports,
        loads,
        nodal_masses,
        allowable_stress,
        kinematics,
        mode,
    }))
}

fn parse_geom(
    n: &Node,
    packs: &CardPackSet,
    part_scope: &str,
) -> Result<DraftGeometrySource, SolveRefusal> {
    let v = as_list(n, "geometry")?;
    let head = v.first().ok_or_else(|| err("empty geometry"))?;
    let head_sym = as_sym(head, "geometry")?;
    if head_sym == "gear" {
        return parse_gear(&v[1..]);
    }
    if head_sym == "spiral-spring" {
        return parse_spiral_spring(&v[1..]);
    }
    if head_sym == "planform" {
        return parse_planform(&v[1..], packs, part_scope);
    }
    if head_sym == "rotor" {
        return parse_rotor(&v[1..], packs, part_scope);
    }
    if head_sym == "frame-2d" {
        return parse_frame2d(&v[1..]);
    }
    if head_sym == "tensioned-disk" {
        let scope = "geometry tensioned-disk";
        let kw = kwargs(
            &v[1..],
            &[
                "radius",
                "thickness",
                "tension",
                "radial-intervals",
                "azimuths",
            ],
            scope,
        )?;
        let pos_u32 = |k: &str| -> Result<u32, SolveRefusal> {
            match req(&kw, k, scope)?.kind {
                NodeKind::Int(i) if i > 0 => {
                    u32::try_from(i).map_err(|_| err(format!("{scope}: :{k} `{i}` exceeds u32")))
                }
                _ => Err(err(format!("{scope}: :{k} requires a positive integer"))),
            }
        };
        return Ok(DraftGeometrySource::TensionedDisk(TensionedDiskGenerator {
            radius: as_qty_d(req(&kw, "radius", scope)?, LENGTH, "tensioned-disk.radius")?,
            thickness: as_qty_d(
                req(&kw, "thickness", scope)?,
                LENGTH,
                "tensioned-disk.thickness",
            )?,
            tension: as_qty_d(
                req(&kw, "tension", scope)?,
                SURFACE_TENSION,
                "tensioned-disk.tension",
            )?,
            radial_intervals: pos_u32("radial-intervals")?,
            azimuths: pos_u32("azimuths")?,
        }));
    }
    Ok(DraftGeometrySource::Primitive(
        match (as_sym(head, "geometry")?, v.len()) {
            ("box", 4) => PrimitiveShape::Box {
                lx: as_qty(&v[1], "lx")?,
                ly: as_qty(&v[2], "ly")?,
                lz: as_qty(&v[3], "lz")?,
            },
            ("cylinder", 3) => PrimitiveShape::Cylinder {
                radius: as_qty(&v[1], "r")?,
                height: as_qty(&v[2], "h")?,
            },
            ("sphere", 2) => PrimitiveShape::Sphere {
                radius: as_qty(&v[1], "r")?,
            },
            ("tube", 4) => PrimitiveShape::Tube {
                inner_radius: as_qty(&v[1], "ri")?,
                outer_radius: as_qty(&v[2], "ro")?,
                length: as_qty(&v[3], "l")?,
            },
            (o, _) => return Err(err(format!("unsupported geometry `{o}`"))),
        },
    ))
}

fn as_history_qty(n: &Node, w: &str) -> Result<QtyAny, SolveRefusal> {
    match &n.kind {
        NodeKind::Qty { .. } => as_qty(n, w),
        NodeKind::Float(_) | NodeKind::Int(_) => Ok(QtyAny::dimensionless(as_f64(n, w)?)),
        _ => Err(err(format!("expected dimensioned quantity or number for {w}"))),
    }
}

fn parse_history(n: &Node) -> Result<TimeHistory, SolveRefusal> {
    let v = as_list(n, "history")?;
    match as_sym(&v[0], "history")? {
        "constant" if v.len() == 2 => Ok(TimeHistory::Constant(as_history_qty(&v[1], "constant")?)),
        "harmonic" => {
            let kw = kwargs(
                &v[1..],
                &["amplitude", "frequency", "phase", "offset"],
                "harmonic",
            )?;
            let phase = kw.get("phase").map_or(Ok(0.0), |x| as_f64(x, "phase"))?;
            Ok(TimeHistory::Harmonic {
                amplitude: as_qty(req(&kw, "amplitude", "harmonic")?, "amplitude")?,
                frequency: as_qty_d(req(&kw, "frequency", "harmonic")?, FREQUENCY, "frequency")?,
                phase: QtyAny::dimensionless(phase),
                offset: as_qty(req(&kw, "offset", "harmonic")?, "offset")?,
            })
        }
        "step" => {
            let kw = kwargs(&v[1..], &["t", "before", "after"], "step")?;
            Ok(TimeHistory::Step {
                t_switch: as_qty_d(req(&kw, "t", "step")?, TIME, "t")?,
                before: as_history_qty(req(&kw, "before", "step")?, "before")?,
                after: as_history_qty(req(&kw, "after", "step")?, "after")?,
            })
        }
        "table" if v.len() >= 3 => {
            let mut knots = Vec::with_capacity(v.len() - 1);
            for row in &v[1..] {
                let pair = as_list(row, "table knot")?;
                if pair.len() != 2 {
                    return Err(err("table knot must be (time value)"));
                }
                knots.push((
                    as_qty_d(&pair[0], TIME, "table.time")?,
                    as_history_qty(&pair[1], "table.value")?,
                ));
            }
            Ok(TimeHistory::PiecewiseLinear { knots })
        }
        "table" => Err(err(
            "table history requires at least two (time value) knots",
        )),
        o => Err(err(format!("unsupported history `{o}`"))),
    }
}

fn resolve_card(
    packs: &CardPackSet,
    kind: CardPackKind,
    sel: &str,
    scope: &str,
) -> Result<ContentHash, SolveRefusal> {
    let slice = match kind {
        CardPackKind::Material => packs.materials(),
        CardPackKind::Interface => packs.interfaces(),
    };
    let hits: Vec<ContentHash> = slice
        .iter()
        .filter(|p| p.answers_to(sel))
        .map(|p| p.card)
        .collect();
    match hits.as_slice() {
        [only] => Ok(*only),
        [] => Err(CodecRefusal {
            code: "cli-assembly-card-missing",
            what: format!("{scope} missing {} card `{sel}`", kind.label()),
            fix: format!("supply the card pack via {}", kind.flag()),
        }),
        _ => Err(CodecRefusal {
            code: "cli-assembly-card-missing",
            what: format!("{scope} card selector `{sel}` is ambiguous"),
            fix: "specify full identity or 64-hex hash".into(),
        }),
    }
}

fn build_card_store(
    packs: &CardPackSet,
    families: &BTreeMap<ContentHash, String>,
) -> Result<CardStore, SolveRefusal> {
    let mut store = CardStore::new();
    for p in packs.materials() {
        let dec = NormalizedMaterialCardPack::from_bytes(&p.bytes)
            .map_err(|e| err(format!("material pack decode failed: {e}")))?;
        store.insert_material(dec.card().clone());
    }
    for p in packs.interfaces() {
        let dec = NormalizedInterfacePack::from_bytes(&p.bytes)
            .map_err(|e| err(format!("interface pack decode failed: {e}")))?;
        let fam = families
            .get(&p.card)
            .cloned()
            .unwrap_or_else(|| "thermal-conductance".into());
        store
            .insert_interface(fam, dec.card().clone())
            .map_err(|e| err(format!("interface store error: {e}")))?;
    }
    Ok(store)
}

/// A joint card holds for the two surfaces it was measured between. Every
/// interface with such a card has to join those two materials, `:a` to the
/// card's first surface and `:b` to its second (a law need not be the same in
/// both directions, so a swapped pair is not the measured one), or say why
/// another pair may stand in. Returns the stand-ins, by interface name.
fn check_joints(
    draft: &DraftAssembly,
    cards: &CardStore,
    mut joints: BTreeMap<String, ([EntityId; 2], Option<String>)>,
) -> Result<BTreeMap<String, String>, SolveRefusal> {
    let refusal = |what: String, fix: &str| CodecRefusal {
        code: "cli-assembly-joint-material",
        what,
        fix: fix.to_owned(),
    };
    let input = draft.input();
    let mut substitutes = BTreeMap::new();
    for interface in &input.interfaces {
        let Some((sides, substitute)) = joints.remove(&interface.name) else {
            continue;
        };
        let scope = format!("interface `{}`", interface.name);
        let entry = match &interface.kind {
            DraftInterfaceKind::MechanicalContact { law_card, .. }
            | DraftInterfaceKind::ThermalContact { law_card, .. }
            | DraftInterfaceKind::ElectricalContact { law_card, .. }
            | DraftInterfaceKind::Glue { law_card } => cards.interface(law_card),
            _ => None,
        };
        let Some(entry) = entry else {
            if substitute.is_some() {
                return Err(refusal(
                    format!("{scope} has no joint card"),
                    "remove :accept-substitute",
                ));
            }
            continue;
        };
        let measured = [entry.card.surface_a(), entry.card.surface_b()]
            .map(|surface| surface.material.chemistry.as_str());
        let bodies = sides.map(|side| -> Vec<&MaterialStateId> {
            input
                .parts
                .iter()
                .filter(|part| part.entity == side)
                .flat_map(|part| &part.materials)
                .filter_map(|material| cards.material(&material.card))
                .map(|card| card.id())
                .collect()
        });
        // Some cards keep form and temper beside the name: `Aluminum 6061`, `wrought`, `T6`.
        let state = |id: &MaterialStateId| format!("{}/{}/{}", id.chemistry, id.phase, id.process);
        let fits = bodies.iter().zip(measured).all(|(body, surface)| {
            !body.is_empty()
                && body.iter().all(|id| {
                    same_material(&id.chemistry, surface) || same_material(&state(id), surface)
                })
        });
        let [a, b] = bodies.map(|body| match body.as_slice() {
            [] => "no stated material".to_owned(),
            ids => {
                let names: Vec<_> = ids.iter().map(|id| id.chemistry.as_str()).collect();
                format!("`{}`", names.join("` + `"))
            }
        });
        let [first, second] = measured;
        match (fits, substitute) {
            (true, None) => {}
            (true, Some(_)) => {
                return Err(refusal(
                    format!("{scope} joins the materials its card was measured between"),
                    "remove :accept-substitute",
                ));
            }
            (false, Some(reason)) => {
                let note = format!(
                    "measured between `{first}` and `{second}`, used between {a} and {b}: {reason}"
                );
                substitutes.insert(interface.name.clone(), note);
            }
            (false, None) => {
                return Err(refusal(
                    format!(
                        "{scope}: its card was measured between `{first}` and `{second}`, but \
                         :a is {a} and :b is {b}"
                    ),
                    "use the measured materials in that order, or another card; if this card may \
                     stand in, say why with :accept-substitute \"reason\"",
                ));
            }
        }
    }
    Ok(substitutes)
}

/// `(controller "name" :sensor ("part" "signal") :actuator ("part" "port")
/// :sample-rate <Hz> :law (pid :kp .. :ki .. :kd .. :setpoint ..))` or a
/// `(lookup-table (<input> <output>) ...)` law. The law's units are checked
/// against the sensor and actuator when the assembly lowers.
fn parse_controller(
    items: &[Node],
    parts: &BTreeMap<String, EntityId>,
) -> Result<ControllerDecl, SolveRefusal> {
    let name = as_str(
        items.get(1).ok_or_else(|| err("controller missing name"))?,
        "controller.name",
    )?
    .to_string();
    let scope = format!("controller `{name}`");
    let kw = kwargs(
        &items[2..],
        &["sensor", "actuator", "sample-rate", "law", "source"],
        &scope,
    )?;
    let _ = parse_optional_source(&kw, &scope)?;
    let port = |key: &str| -> Result<(EntityId, String), SolveRefusal> {
        let [part, signal] = as_list(req(&kw, key, &scope)?, key)? else {
            return Err(err(format!("{scope} :{key} is (\"part\" \"port\")")));
        };
        let part = as_str(part, key)?;
        let entity = parts.get(part).copied();
        let entity = entity.ok_or_else(|| err(format!("{scope} unknown part `{part}`")))?;
        Ok((entity, as_str(signal, key)?.to_string()))
    };
    let law = as_list(req(&kw, "law", &scope)?, "law")?;
    let law = match as_sym(&law[0], "law")? {
        "pid" => {
            let gains = kwargs(&law[1..], &["kp", "ki", "kd", "setpoint"], &scope)?;
            let q = |k: &str| as_qty(req(&gains, k, &scope)?, k);
            let (kp, ki, kd, setpoint) = (q("kp")?, q("ki")?, q("kd")?, q("setpoint")?);
            ControllerLaw::Pid {
                kp,
                ki,
                kd,
                setpoint,
            }
        }
        "lookup-table" => {
            let breakpoints = law[1..]
                .iter()
                .enumerate()
                .map(|(i, node)| {
                    let point = format!("{scope} lookup-table breakpoint {i}");
                    let [input, output] = as_list(node, &point)? else {
                        return Err(err(format!("{point} must pair an input and an output")));
                    };
                    Ok((
                        as_qty(input, &format!("{point} input"))?,
                        as_qty(output, &format!("{point} output"))?,
                    ))
                })
                .collect::<Result<Vec<_>, SolveRefusal>>()?;
            ControllerLaw::LookupTable { breakpoints }
        }
        o => {
            return Err(err(format!(
                "{scope} law `{o}` does not parse; declare (pid ...) or (lookup-table ...)"
            )));
        }
    };
    Ok(ControllerDecl {
        name,
        sensor_ports: vec![port("sensor")?],
        actuator_port: port("actuator")?,
        sample_rate: as_qty_d(req(&kw, "sample-rate", &scope)?, FREQUENCY, "sample-rate")?,
        law,
    })
}

fn parse_probe(
    items: &[Node],
    parts: &BTreeMap<String, EntityId>,
    interfaces: &[DraftInterfaceDecl],
) -> Result<ProbeDecl, SolveRefusal> {
    let name = as_str(
        items.get(1).ok_or_else(|| err("probe missing name"))?,
        "probe.name",
    )?
    .to_string();
    let scope = format!("probe `{name}`");
    let kw = kwargs(
        &items[2..],
        &[
            "kind",
            "target",
            "interface",
            "sample-rate",
            "time-constant",
            "threshold",
            "edge",
            "quantity",
            "dims",
            "direction",
            "position",
            "pattern",
        ],
        &scope,
    )?;
    let sample_rate = as_qty_d(req(&kw, "sample-rate", &scope)?, FREQUENCY, "sample-rate")?;
    let zero = [QtyAny::new(0.0, Dims([1, 0, 0, 0, 0, 0])); 3];
    let pos = kw
        .get("position")
        .map(|n| as_qty3(n, "position"))
        .transpose()?
        .unwrap_or(zero);
    let target = || -> Result<EntityId, SolveRefusal> {
        let tn = as_str(req(&kw, "target", &scope)?, "target")?;
        parts
            .get(tn)
            .copied()
            .ok_or_else(|| err(format!("{scope} unknown target `{tn}`")))
    };
    let kind_sym = as_sym(req(&kw, "kind", &scope)?, "probe.kind")?;
    if kw.contains_key("interface") && (kind_sym != "field-quantity" || kw.contains_key("target")) {
        return Err(err(format!(
            "{scope} :interface requires :kind field-quantity and excludes :target"
        )));
    }
    if kind_sym != "microphone" && kw.contains_key("pattern") {
        return Err(err(format!("{scope} :pattern requires :kind microphone")));
    }
    let kind = match kind_sym {
        "thermocouple" => ProbeKind::Thermocouple {
            location: target()?,
            position: pos,
            time_constant: kw
                .get("time-constant")
                .map(|n| as_qty_d(n, TIME, "time-constant"))
                .transpose()?,
        },
        "timing" => ProbeKind::Timing {
            target: target()?,
            threshold: as_qty(req(&kw, "threshold", &scope)?, "threshold")?,
            edge: match kw.get("edge").map(|n| as_sym(n, "edge")).transpose()? {
                None | Some("rising") => TimingEdge::Rising,
                Some("falling") => TimingEdge::Falling,
                Some("both") => TimingEdge::Both,
                Some(o) => return Err(err(format!("unknown timing edge `{o}`"))),
            },
        },
        "field-quantity" => {
            let quantity = as_str(req(&kw, "quantity", &scope)?, "quantity")?;
            let dims = parse_dims(req(&kw, "dims", &scope)?)?;
            let entity = if quantity == "reaction" {
                let name = as_str(req(&kw, "interface", &scope)?, "interface")?;
                let interface = interfaces
                    .iter()
                    .find(|i| i.name == name)
                    .ok_or_else(|| err(format!("{scope} unknown interface `{name}`")))?;
                if dims != FORCE
                    || !matches!(
                        interface.kind,
                        DraftInterfaceKind::HertzContact { .. } | DraftInterfaceKind::Rope { .. }
                    )
                {
                    return Err(err(format!(
                        "{scope} reaction requires a hertz-contact or rope interface and force dimensions (1 1 -2 0 0 0)"
                    )));
                }
                interface.entity
            } else {
                if kw.contains_key("interface") {
                    return Err(err(format!(
                        "{scope} :interface requires quantity reaction"
                    )));
                }
                target()?
            };
            ProbeKind::FieldQuantity {
                target: entity,
                position: zero,
                quantity: ParameterKey::new(quantity.to_string(), dims),
            }
        }
        "strain-gauge" => ProbeKind::StrainGauge {
            target: target()?,
            position: zero,
            gauge_direction: kw
                .get("direction")
                .map_or(Ok([1.0, 0.0, 0.0]), |n| as_vec3(n, "direction"))?,
        },
        "microphone" => ProbeKind::Microphone {
            target: target()?,
            position: pos,
            aim_direction: kw
                .get("direction")
                .map_or(Ok([0.0, 0.0, -1.0]), |n| as_vec3(n, "direction"))?,
            pattern: parse_mic_pattern(kw.get("pattern").copied())?,
        },
        o => return Err(err(format!("unsupported probe kind `{o}`"))),
    };
    Ok(ProbeDecl {
        name,
        frame: FrameId(0),
        sample_rate,
        kind,
    })
}

fn parse_dims(node: &Node) -> Result<Dims, SolveRefusal> {
    let dn = as_list(node, "dims")?;
    if dn.len() != 6 {
        return Err(err("probe :dims requires 6 integers"));
    }
    let mut exps = [0i8; 6];
    for (slot, n) in exps.iter_mut().zip(dn) {
        let NodeKind::Int(i) = n.kind else {
            return Err(err("dims must be ints"));
        };
        *slot = i8::try_from(i).map_err(|_| err("dims exponent out of i8 range"))?;
    }
    Ok(Dims(exps))
}

fn parse_mic_pattern(node: Option<&Node>) -> Result<MicrophonePattern, SolveRefusal> {
    match node.map(|n| as_sym(n, "pattern")).transpose()? {
        None | Some("omnidirectional") => Ok(MicrophonePattern::Omnidirectional),
        Some("cardioid") => Ok(MicrophonePattern::Cardioid),
        Some("figure-eight") => Ok(MicrophonePattern::FigureEight),
        Some("supercardioid") => Ok(MicrophonePattern::Supercardioid),
        Some(o) => Err(err(format!("unknown microphone pattern `{o}`"))),
    }
}

fn parse_envelope(items: &[Node], out: &mut DeclaredEnvelopes) -> Result<(), SolveRefusal> {
    let k = as_sym(
        items.get(1).ok_or_else(|| err("envelope missing kind"))?,
        "envelope.kind",
    )?;
    let sc = format!("envelope `{k}`");
    if k == "product-tolerance" {
        let kw = kwargs(&items[2..], &["property"], &sc)?;
        let name = as_str(req(&kw, "property", &sc)?, "property")?.trim();
        let canonical = fs_matdb::canonical_property_name(name);
        if name.is_empty()
            || name.chars().any(char::is_control)
            || !out.product_tolerances.insert(canonical.into_owned())
        {
            return Err(err(format!("{sc} invalid or duplicate property `{name}`")));
        }
        return Ok(());
    }
    let src = |kw: &BTreeMap<&str, &Node>| {
        let s = as_str(req(kw, "source", &sc)?, "source")?.trim();
        (!s.is_empty())
            .then(|| s.to_string())
            .ok_or_else(|| err(format!("{sc} requires non-empty :source")))
    };
    if k == "geometry" {
        let kw = kwargs(&items[2..], &["part", "axis", "half-width", "source"], &sc)?;
        let part = as_str(req(&kw, "part", &sc)?, "part")?.to_string();
        let ax_s = as_sym(req(&kw, "axis", &sc)?, "axis")?;
        let axis = GEOM_AXES
            .iter()
            .position(|&a| a == ax_s)
            .ok_or_else(|| err(format!("{sc} unsupported geometry axis `{ax_s}`")))?;
        let hw = as_qty_d(req(&kw, "half-width", &sc)?, LENGTH, "half-width")?.value;
        if hw <= 0.0
            || out
                .geometry
                .iter()
                .any(|g| g.part == part && g.axis == axis)
        {
            return Err(err(format!("{sc} invalid or duplicate ({part}, {ax_s})")));
        }
        out.geometry.push(GeomEnvelope {
            part,
            axis,
            half_width_m: hw,
            source: src(&kw)?,
        });
        return Ok(());
    }
    let (key, list, zero_ok, cov_ok) = match k {
        "boundary-conditions" => ("target", &mut out.boundary_conditions, false, false),
        "measurement" => ("probe", &mut out.measurement, true, false),
        "model-form" => ("probe", &mut out.model_form, false, true),
        o => return Err(err(format!("unsupported envelope kind `{o}`"))),
    };
    let ok_kw: &[&str] = if cov_ok {
        &[key, "half-width", "source", "covered-by-source"]
    } else {
        &[key, "half-width", "source"]
    };
    let kw = kwargs(&items[2..], ok_kw, &sc)?;
    let target = as_str(req(&kw, key, &sc)?, key)?.to_string();
    if list.iter().any(|d| d.target == target) {
        return Err(err(format!("{sc} duplicate `{target}`")));
    }
    if let Some(cov) = kw.get("covered-by-source") {
        if kw.contains_key("half-width") || kw.contains_key("source") {
            return Err(err(format!(
                "{sc}: :covered-by-source cannot be combined with :half-width or :source"
            )));
        }
        let cite = as_str(cov, "covered-by-source")?.trim();
        if cite.is_empty() {
            return Err(err(format!("{sc} requires non-empty :covered-by-source")));
        }
        list.push(TargetEnvelope {
            target,
            half_width: None,
            source: cite.to_string(),
        });
        return Ok(());
    }
    let hw = as_qty(req(&kw, "half-width", &sc)?, "half-width")?;
    if hw.value < 0.0 || (!zero_ok && hw.value == 0.0) {
        return Err(err(format!("{sc} invalid :half-width for `{target}`")));
    }
    list.push(TargetEnvelope {
        target,
        half_width: Some(hw),
        source: src(&kw)?,
    });
    Ok(())
}

fn is_builtin_analysis_probe(name: &str) -> bool {
    matches!(
        name,
        "modal.frequency_hz"
            | "modal.natural_rad_s"
            | "modal.damping_ratio"
            | "harmonic.transfer_magnitude"
    ) || name
        .strip_prefix("stationary.state.")
        .is_some_and(|rest| !rest.is_empty())
}

fn shape_label(geometry: &DraftGeometrySource) -> &'static str {
    match geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { .. }) => "box",
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { .. }) => "cylinder",
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { .. }) => "sphere",
        DraftGeometrySource::Primitive(PrimitiveShape::Tube { .. }) => "tube",
        DraftGeometrySource::Primitive(PrimitiveShape::Planform { .. }) => "planform",
        DraftGeometrySource::Primitive(PrimitiveShape::Rotor { .. }) => "rotor",
        DraftGeometrySource::TensionedDisk(_) => "tensioned-disk",
        DraftGeometrySource::Frame2d(_) => "frame-2d",
        _ => "non-primitive",
    }
}

fn bind_envelopes(
    envelopes: &DeclaredEnvelopes,
    environment: &DraftEnvironment,
    parts: &mut [DraftPartDecl],
    sources: &[SourceDecl],
    probes: &[ProbeDecl],
) -> Result<(), SolveRefusal> {
    for g in &envelopes.geometry {
        let p = parts
            .iter_mut()
            .find(|p| p.name == g.part)
            .ok_or_else(|| err(format!("geometry envelope unknown part `{}`", g.part)))?;
        let ax = GEOM_AXES[g.axis];
        let dim = match (&p.geometry, g.axis) {
            (DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }), 0..=2) => {
                [lx, ly, lz][g.axis].value
            }
            (
                DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }),
                3..=4,
            ) => [radius, height][g.axis - 3].value,
            (other, 0..=2) => {
                return Err(err(format!(
                    "geometry envelope `{}`: axis `{ax}` requires box, not `{}`",
                    g.part,
                    shape_label(other)
                )));
            }
            (other, _) => {
                return Err(err(format!(
                    "geometry envelope `{}`: axis `{ax}` requires cylinder, not `{}`",
                    g.part,
                    shape_label(other)
                )));
            }
        };
        if g.half_width_m >= dim {
            return Err(err(format!(
                "geometry envelope `{}` {ax} half-width must be < nominal",
                g.part
            )));
        }
        p.uncertainty.push(DimensionBound {
            property: ParameterKey::new(ax, LENGTH),
            lower: QtyAny::new(dim - g.half_width_m, LENGTH),
            upper: QtyAny::new(dim + g.half_width_m, LENGTH),
            source: ToleranceSource::Standard {
                clause: g.source.clone(),
            },
        });
    }
    for b in &envelopes.boundary_conditions {
        if b.target == "environment.ambient-pressure" {
            let nom = environment.base.ambient_pressure.value;
            let hw = b.half_width.filter(|q| q.dims == PRESSURE).ok_or_else(|| {
                err("bc envelope `environment.ambient-pressure` dims do not match pressure [Pa]")
            })?;
            if hw.value >= nom {
                return Err(err(
                    "bc envelope `environment.ambient-pressure` half-width must be < nominal",
                ));
            }
            continue;
        }
        if b.target == "environment.ambient-temp" {
            let nom = environment.base.ambient_temperature.value;
            let hw = b
                .half_width
                .filter(|q| q.dims == TEMPERATURE)
                .ok_or_else(|| {
                    err("bc envelope `environment.ambient-temp` dims do not match temperature [K]")
                })?;
            if hw.value >= nom {
                return Err(err(
                    "bc envelope `environment.ambient-temp` half-width must be < nominal",
                ));
            }
            continue;
        }
        let s = sources
            .iter()
            .find(|s| s.name == b.target)
            .ok_or_else(|| err(format!("bc envelope unknown source `{}`", b.target)))?;
        let (TimeHistory::Constant(q) | TimeHistory::Harmonic { offset: q, .. }) = &s.history
        else {
            return Err(err(format!(
                "bc envelope `{}`: constant/harmonic sources only",
                b.target
            )));
        };
        if b.half_width.is_none_or(|hw| hw.dims != q.dims) {
            return Err(err(format!(
                "bc envelope `{}` dims do not match source",
                b.target
            )));
        }
    }
    for d in envelopes.measurement.iter().chain(&envelopes.model_form) {
        if !probes.iter().any(|p| p.name == d.target) && !is_builtin_analysis_probe(&d.target) {
            return Err(err(format!("envelope unknown probe `{}`", d.target)));
        }
    }
    Ok(())
}

fn parse_optional_source(
    kw: &BTreeMap<&str, &Node>,
    scope: &str,
) -> Result<Option<String>, SolveRefusal> {
    parse_optional_note(kw, "source", scope)
}

/// An author's note under `key`: absent, or text that is not blank.
fn parse_optional_note(
    kw: &BTreeMap<&str, &Node>,
    key: &str,
    scope: &str,
) -> Result<Option<String>, SolveRefusal> {
    let Some(node) = kw.get(key) else {
        return Ok(None);
    };
    let s = as_str(node, key)?.trim();
    if s.is_empty() {
        return Err(err(format!("{scope} requires non-empty :{key}")));
    }
    Ok(Some(s.to_owned()))
}

fn push_unsourced(
    out: &mut Vec<UnsourcedLiteral>,
    clause: &str,
    parameter: &str,
    value: QtyAny,
    kind: UnsourcedLiteralKind,
) {
    if value.dims != Dims::NONE {
        out.push(UnsourcedLiteral {
            clause: clause.to_owned(),
            parameter: parameter.to_owned(),
            value,
            kind,
        });
    }
}

fn audit_part_literals(
    part: &DraftPartDecl,
    sourced_parts: &BTreeSet<String>,
    out: &mut Vec<UnsourcedLiteral>,
) {
    let clause = format!("part `{}`", part.name);
    let geom_sourced = sourced_parts.contains(&part.name);
    let mut geom = |param: &str, q: QtyAny| {
        if !geom_sourced {
            push_unsourced(
                out,
                &clause,
                param,
                q,
                UnsourcedLiteralKind::GeometryWithoutSource,
            );
        }
    };
    match &part.geometry {
        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz }) => {
            geom("geometry.lx", *lx);
            geom("geometry.ly", *ly);
            geom("geometry.lz", *lz);
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Cylinder { radius, height }) => {
            geom("geometry.radius", *radius);
            geom("geometry.height", *height);
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Sphere { radius }) => {
            geom("geometry.radius", *radius);
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Tube {
            inner_radius,
            outer_radius,
            length,
        }) => {
            geom("geometry.inner_radius", *inner_radius);
            geom("geometry.outer_radius", *outer_radius);
            geom("geometry.length", *length);
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Planform {
            span,
            root_chord,
            tip_chord,
            ..
        }) => {
            geom("geometry.span", *span);
            geom("geometry.root_chord", *root_chord);
            geom("geometry.tip_chord", *tip_chord);
        }
        DraftGeometrySource::Primitive(PrimitiveShape::Rotor {
            radius,
            hub_radius,
            chord,
            ..
        }) => {
            geom("geometry.radius", *radius);
            geom("geometry.hub_radius", *hub_radius);
            for (idx, (_, c)) in chord.iter().enumerate() {
                geom(&format!("geometry.chord[{idx}]"), *c);
            }
        }
        DraftGeometrySource::TensionedDisk(disk) => {
            geom("geometry.radius", disk.radius);
            geom("geometry.thickness", disk.thickness);
            push_unsourced(
                out,
                &clause,
                "geometry.tension",
                disk.tension,
                UnsourcedLiteralKind::BarePhysicalLiteral,
            );
        }
        DraftGeometrySource::Gear(gear) => {
            geom("geometry.module", gear.module);
            geom("geometry.face_width", gear.face_width);
            geom("geometry.bore_radius", gear.bore_radius);
        }
        DraftGeometrySource::SpiralSpring(spring) => {
            geom("geometry.inner_radius", spring.inner_radius);
            geom("geometry.outer_radius", spring.outer_radius);
            geom("geometry.blade_thickness", spring.blade_thickness);
            geom("geometry.blade_height", spring.blade_height);
        }
        _ => {}
    }
}

fn audit_interface_literals(
    iface: &DraftInterfaceDecl,
    sourced_interfaces: &BTreeSet<String>,
    out: &mut Vec<UnsourcedLiteral>,
) {
    let clause = format!("interface `{}`", iface.name);
    let geom_sourced = sourced_interfaces.contains(&iface.name);
    let state = match &iface.kind {
        DraftInterfaceKind::ThermalContact { state, .. }
        | DraftInterfaceKind::MechanicalContact { state, .. }
        | DraftInterfaceKind::HeatRoute { state }
        | DraftInterfaceKind::PistonFace { state }
        | DraftInterfaceKind::HertzContact { state }
        | DraftInterfaceKind::Rope { state, .. } => state.as_slice(),
        DraftInterfaceKind::ShearFilm { third_body, state } => {
            if !geom_sourced {
                push_unsourced(
                    out,
                    &clause,
                    "gap",
                    third_body.film_thickness,
                    UnsourcedLiteralKind::GeometryWithoutSource,
                );
            }
            state.as_slice()
        }
        _ => &[],
    };
    for (k, q) in state {
        match k.name.as_str() {
            "area"
            | "thickness"
            | "gap"
            | "station_x"
            | "station_y"
            | "initial_closure"
            | "maximum_penetration"
            | "tip_radius"
            | "diameter"
            | "length"
            | "point_x"
            | "point_y"
            | "point_z" => {
                if !geom_sourced {
                    push_unsourced(
                        out,
                        &clause,
                        &k.name,
                        *q,
                        UnsourcedLiteralKind::GeometryWithoutSource,
                    );
                }
            }
            "maximum_force" | "approach_speed" => {
                push_unsourced(
                    out,
                    &clause,
                    &k.name,
                    *q,
                    UnsourcedLiteralKind::BarePhysicalLiteral,
                );
            }
            _ => {}
        }
    }
}

fn audit_source_literals(src: &SourceDecl, out: &mut Vec<UnsourcedLiteral>) {
    let clause = format!("source `{}`", src.name);
    match &src.history {
        TimeHistory::Harmonic { frequency, .. } => {
            push_unsourced(
                out,
                &clause,
                "history.frequency",
                *frequency,
                UnsourcedLiteralKind::BarePhysicalLiteral,
            );
        }
        TimeHistory::Constant(q) if q.dims == FREQUENCY => {
            push_unsourced(
                out,
                &clause,
                "history.constant",
                *q,
                UnsourcedLiteralKind::BarePhysicalLiteral,
            );
        }
        TimeHistory::Step { before, after, .. } => {
            if before.dims == FREQUENCY {
                push_unsourced(
                    out,
                    &clause,
                    "history.before",
                    *before,
                    UnsourcedLiteralKind::BarePhysicalLiteral,
                );
            }
            if after.dims == FREQUENCY {
                push_unsourced(
                    out,
                    &clause,
                    "history.after",
                    *after,
                    UnsourcedLiteralKind::BarePhysicalLiteral,
                );
            }
        }
        _ => {}
    }
}

fn audit_dimensional_literals(
    draft: &DraftAssembly,
    sourced_parts: &BTreeSet<String>,
    sourced_interfaces: &BTreeSet<String>,
) -> Vec<UnsourcedLiteral> {
    let input = draft.input();
    let mut out = Vec::new();
    for part in &input.parts {
        audit_part_literals(part, sourced_parts, &mut out);
    }
    for joint in &input.joints {
        let clause = format!("joint `{}`", joint.name);
        if let Some(q) = joint.stiffness {
            push_unsourced(
                &mut out,
                &clause,
                "stiffness",
                q,
                UnsourcedLiteralKind::BarePhysicalLiteral,
            );
        }
        if let Some(q) = joint.damping {
            push_unsourced(
                &mut out,
                &clause,
                "damping",
                q,
                UnsourcedLiteralKind::BarePhysicalLiteral,
            );
        }
    }
    for iface in &input.interfaces {
        audit_interface_literals(iface, sourced_interfaces, &mut out);
    }
    for src in &input.sources {
        audit_source_literals(src, &mut out);
    }
    for ctrl in &input.controllers {
        let clause = format!("controller `{}`", ctrl.name);
        push_unsourced(
            &mut out,
            &clause,
            "sample_rate",
            ctrl.sample_rate,
            UnsourcedLiteralKind::BarePhysicalLiteral,
        );
        let ControllerLaw::Pid { kp, ki, kd, .. } = &ctrl.law else {
            continue;
        };
        push_unsourced(
            &mut out,
            &clause,
            "law.kp",
            *kp,
            UnsourcedLiteralKind::BarePhysicalLiteral,
        );
        push_unsourced(
            &mut out,
            &clause,
            "law.ki",
            *ki,
            UnsourcedLiteralKind::BarePhysicalLiteral,
        );
        push_unsourced(
            &mut out,
            &clause,
            "law.kd",
            *kd,
            UnsourcedLiteralKind::BarePhysicalLiteral,
        );
    }
    out
}

/// Parse, admit, and resolve card packs for a `.fsim` s-expression or JSON source
/// using the first-month [`LiteralAdmissionPolicy::Warn`] tier.
pub fn admit_assembly_source(
    source: &[u8],
    packs: &CardPackSet,
) -> Result<AdmittedAssembly, SolveRefusal> {
    admit_assembly_source_with_policy(source, packs, LiteralAdmissionPolicy::Warn)
}

/// Parse, expand authoring sugar if present (with an explicit
/// [`crate::authoring::SubAssemblyRegistry`]), admit, and resolve card packs for
/// a `.fsim` s-expression or JSON source.
pub fn admit_assembly_in_registry(
    source: &[u8],
    registry: &crate::authoring::SubAssemblyRegistry,
    packs: &CardPackSet,
    literal_policy: LiteralAdmissionPolicy,
) -> Result<AdmittedAssembly, SolveRefusal> {
    let text = std::str::from_utf8(source).map_err(|e| err(format!("non-UTF-8 source: {e}")))?;
    let ast = if text.trim_start().starts_with(['{', '[']) {
        crate::json::parse(text)
    } else {
        crate::sexpr::parse(text)
    }
    .map_err(|e| err(format!("assembly parse failed: {e}")))?;
    if crate::authoring::ast_has_authoring_sugar(&ast) {
        let expanded = crate::authoring::expand_assembly_source(text, registry)
            .map_err(|e| err(format!("authoring expansion failed: {e}")))?;
        let mut admitted = admit_canonical_ast(&expanded.canonical_ast, packs, literal_policy)?;
        admitted.resolved_options = expanded.options;
        return Ok(admitted);
    }
    admit_canonical_ast(&ast, packs, literal_policy)
}

/// Parse, admit, and resolve card packs for a `.fsim` source with an explicit
/// dimensional-literal admission tier (`frankensim-rc-1109-root-3gc12.13.5`).
///
/// If the document uses `.fsim` authoring sugar (`default`, `frame`,
/// `replicate`, `keyframe`, `site`, `:class`, `:childclass`, `:mocap`, or
/// `attach`), it is automatically desugared with an empty
/// [`crate::authoring::SubAssemblyRegistry`] before canonical admission.
/// Call [`admit_assembly_in_registry`] to supply external sub-assemblies for
/// `(attach ...)`.
pub fn admit_assembly_source_with_policy(
    source: &[u8],
    packs: &CardPackSet,
    literal_policy: LiteralAdmissionPolicy,
) -> Result<AdmittedAssembly, SolveRefusal> {
    let empty = crate::authoring::SubAssemblyRegistry::new();
    admit_assembly_in_registry(source, &empty, packs, literal_policy)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn admit_canonical_ast(
    ast: &Node,
    packs: &CardPackSet,
    literal_policy: LiteralAdmissionPolicy,
) -> Result<AdmittedAssembly, SolveRefusal> {
    let canonical_source = crate::sexpr::print_checked(ast)
        .map_err(|e| err(format!("canonicalization failed: {e}")))?
        .into_bytes();
    let source_hash = hash_bytes(&canonical_source);

    let root_items = as_list(ast, "assembly")?;
    if as_sym(&root_items[0], "root")? != "assembly" || root_items.len() < 3 {
        return Err(err("top-level form must be (assembly \"name\" ...)"));
    }
    let name = as_str(&root_items[1], "assembly.name")?.to_string();
    let (mut version, mut units_ok, mut seed, mut versions, mut budget, mut capability) =
        (None, false, None, None, None, None);
    let (mut ref_state, mut env, mut time_plan) = (None, None, None);
    let (mut harm_hz, mut modal_max) = (Vec::new(), 8usize);
    let mut precision: Option<BlockPrecision> = None;

    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly(&name))
        .map_err(|e| err(format!("catalog error: {e}")))?;
    let mut entity_names = BTreeMap::from([(root, name.clone())]);
    let (mut by_name, mut families) = (BTreeMap::new(), BTreeMap::new());
    let mut by_interface = BTreeMap::new();
    let (mut controllers, mut gear_meshes) = (Vec::new(), Vec::new());
    let (mut parts, mut joints, mut interfaces, mut sources, mut probes, mut requirements) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let mut req_ids = BTreeSet::new();
    let mut envelopes = DeclaredEnvelopes::default();
    let (mut sourced_parts, mut sourced_interfaces) = (BTreeSet::new(), BTreeSet::new());
    let mut interface_sides = BTreeMap::new();

    for clause in &root_items[2..] {
        let items = as_list(clause, "clause")?;
        match as_sym(&items[0], "clause")? {
            "version" if items.len() == 2 => match items[1].kind {
                NodeKind::Int(v) => version = Some(v),
                _ => return Err(err("version must be integer 1")),
            },
            "units" if items.len() == 2 => {
                if as_str(&items[1], "units")? != "SI" {
                    return Err(err("only SI units are admitted"));
                }
                units_ok = true;
            }
            "seed" if items.len() == 2 => match items[1].kind {
                NodeKind::Seed(s) => seed = Some(s),
                _ => return Err(err("seed must be hex literal 0x...")),
            },
            "versions" => {
                let (mut c, mut w) = (None, None);
                for sub in &items[1..] {
                    let s = as_list(sub, "versions")?;
                    match (as_sym(&s[0], "versions")?, s.len()) {
                        ("constellation", 2) => {
                            c = Some(as_str(&s[1], "constellation")?.to_string());
                        }
                        ("workspace", 2) => {
                            w = Some(as_str(&s[1], "workspace")?.to_string());
                        }
                        (o, _) => return Err(err(format!("unknown versions field `{o}`"))),
                    }
                }
                versions = Some((
                    c.ok_or_else(|| err("missing constellation"))?,
                    w.ok_or_else(|| err("missing workspace"))?,
                ));
            }
            "budget" => {
                let (mut w, mut m) = (None, None);
                for sub in &items[1..] {
                    let s = as_list(sub, "budget")?;
                    match (as_sym(&s[0], "budget")?, s.len()) {
                        ("wall", 2) => w = Some(as_qty_d(&s[1], TIME, "budget.wall")?.value),
                        ("mem", 2) => m = Some(as_bytes(&s[1], "budget.mem")?),
                        (o, _) => return Err(err(format!("unknown budget field `{o}`"))),
                    }
                }
                budget = Some((
                    w.filter(|&v| v > 0.0)
                        .ok_or_else(|| err("positive budget wall required"))?,
                    m.ok_or_else(|| err("budget mem required"))?,
                ));
            }
            "capability" => {
                let kw = kwargs(&items[1..], &["cores", "mem", "wall", "ops"], "capability")?;
                let cores = match &req(&kw, "cores", "capability")?.kind {
                    NodeKind::Count {
                        value,
                        unit: CountUnit::Cores,
                    } => value
                        .integral_count()
                        .filter(|&c| c > 0)
                        .ok_or_else(|| err("positive cores required"))?,
                    NodeKind::Int(v) if *v > 0 => u64::try_from(*v).unwrap_or(1),
                    _ => return Err(err("capability :cores must be positive")),
                };
                let ops = as_list(req(&kw, "ops", "capability")?, "ops")?
                    .iter()
                    .map(|n| as_sym(n, "op").map(str::to_string))
                    .collect::<Result<Vec<_>, _>>()?;
                capability = Some((
                    cores,
                    as_qty_d(req(&kw, "wall", "capability")?, TIME, "capability.wall")?.value,
                    as_bytes(req(&kw, "mem", "capability")?, "capability.mem")?,
                    ops,
                ));
            }
            "reference-state" if items.len() == 2 => {
                ref_state = Some(match as_sym(&items[1], "reference-state")? {
                    "unloaded" => ReferenceState::Unloaded,
                    "strung" => ReferenceState::Strung,
                    "assembled" => ReferenceState::Assembled,
                    "played" => ReferenceState::Played,
                    o => return Err(err(format!("unknown reference-state `{o}`"))),
                });
            }
            "environment" => {
                let mut e = DraftEnvironment::earth_lab_air();
                let is_earth_base = items
                    .get(1)
                    .is_some_and(|n| matches!(&n.kind, NodeKind::Symbol(s) if s == "earth-lab-air"));
                if !(items.len() == 2 && is_earth_base) {
                    let kw_start = if is_earth_base { 2 } else { 1 };
                    let kw = kwargs(
                        &items[kw_start..],
                        &[
                            "ambient-temp",
                            "ambient-pressure",
                            "relative-humidity",
                            "wind",
                            "gravity",
                        ],
                        "environment",
                    )?;
                    if let Some(t) = kw.get("ambient-temp") {
                        e.base.ambient_temperature = as_qty_d(t, TEMPERATURE, "ambient-temp")?;
                    }
                    if let Some(p) = kw.get("ambient-pressure") {
                        e.base.ambient_pressure = as_qty_d(p, PRESSURE, "ambient-pressure")?;
                    }
                    if let Some(rh) = kw.get("relative-humidity") {
                        e.relative_humidity = as_f64(rh, "relative-humidity")?;
                    }
                    if let Some(g) = kw.get("gravity") {
                        // DraftAssembly checks the acceleration dimensions of each component.
                        e.base.gravity = as_qty3(g, "environment.gravity")?;
                    }
                    if let Some(w) = kw.get("wind") {
                        let [u, v, vz] = as_qty3(w, "environment.wind")?;
                        for (axis, q) in [("u", u), ("v", v), ("w", vz)] {
                            if q.dims != VELOCITY {
                                return Err(err(format!(
                                    "environment.wind.{axis} has wrong SI dimensions"
                                )));
                            }
                        }
                        e.wind = Some([u, v, vz]);
                    }
                }
                env = Some(e);
            }
            "time-plan" => {
                let keys = [
                    "horizon",
                    "dt",
                    "dt-initial",
                    "dt-min",
                    "dt-max",
                    "relative-tol",
                    "order",
                    "sample-rate",
                    "scheme",
                ];
                let kw = kwargs(&items[1..], &keys, "time-plan")?;
                let adaptive_keys = ["dt-initial", "dt-min", "dt-max", "relative-tol", "order"];
                let step_policy = if adaptive_keys.iter().any(|key| kw.contains_key(key)) {
                    if kw.contains_key("dt") {
                        return Err(err("time-plan cannot combine :dt with adaptive controls"));
                    }
                    let order = match req(&kw, "order", "time-plan")?.kind {
                        NodeKind::Int(value @ 1..=32) => value as u8,
                        _ => return Err(err("time-plan :order must be an integer in 1..=32")),
                    };
                    StepPolicy::Adaptive {
                        dt_initial: as_qty_d(
                            req(&kw, "dt-initial", "time-plan")?,
                            TIME,
                            "dt-initial",
                        )?,
                        dt_min: as_qty_d(req(&kw, "dt-min", "time-plan")?, TIME, "dt-min")?,
                        dt_max: as_qty_d(req(&kw, "dt-max", "time-plan")?, TIME, "dt-max")?,
                        relative_tol: as_f64(
                            req(&kw, "relative-tol", "time-plan")?,
                            "relative-tol",
                        )?,
                        order,
                    }
                } else {
                    StepPolicy::Fixed {
                        dt: as_qty_d(req(&kw, "dt", "time-plan")?, TIME, "dt")?,
                    }
                };
                let scheme = kw.get("scheme").map(|s| as_sym(s, "scheme")).transpose()?;
                let scheme = match scheme {
                    None | Some("explicit") => TimeScheme::Explicit,
                    Some("backward-euler") => TimeScheme::BackwardEuler,
                    Some("sdirk2") => TimeScheme::Sdirk2,
                    Some(o) => return Err(err(format!("unknown scheme `{o}`"))),
                };
                time_plan = Some(TimePlan {
                    horizon: as_qty_d(req(&kw, "horizon", "time-plan")?, TIME, "horizon")?,
                    step_policy,
                    default_sample_rate: as_qty_d(
                        req(&kw, "sample-rate", "time-plan")?,
                        FREQUENCY,
                        "sample-rate",
                    )?,
                    scheme,
                });
            }
            "part" => {
                let pname = as_str(
                    items.get(1).ok_or_else(|| err("part missing name"))?,
                    "part.name",
                )?
                .to_string();
                let scope = format!("part `{pname}`");
                let kw = kwargs(
                    &items[2..],
                    &[
                        "kind",
                        "geometry",
                        "material",
                        "materials",
                        "query-temp",
                        "query-at",
                        "expansion-material",
                        "expansion-query-temp",
                        "expansion-query-at",
                        "nuclear-data",
                        "gravcomp",
                        "physics",
                        "fidelity",
                        "relative-tol",
                        "initial",
                        "max-work-units",
                        "source",
                    ],
                    &scope,
                )?;
                if parse_optional_source(&kw, &scope)?.is_some() {
                    sourced_parts.insert(pname.clone());
                }
                if kw.contains_key("query-at") {
                    if kw.contains_key("query-temp") {
                        return Err(err(format!(
                            "{scope}: use :query-at or :query-temp, not both"
                        )));
                    }
                    if !kw.contains_key("material") {
                        return Err(err(format!("{scope}: :query-at requires :material")));
                    }
                }
                let has_exp_q = kw.contains_key("expansion-query-at")
                    || kw.contains_key("expansion-query-temp");
                if kw.contains_key("expansion-query-at") && kw.contains_key("expansion-query-temp")
                {
                    return Err(err(format!(
                        "{scope}: use :expansion-query-at or :expansion-query-temp, not both"
                    )));
                }
                if has_exp_q && !kw.contains_key("expansion-material") {
                    return Err(err(format!(
                        "{scope}: :expansion-query-at and :expansion-query-temp require \
                         :expansion-material"
                    )));
                }
                let entity = catalog
                    .declare(EntityDeclaration::part(root, &pname))
                    .map_err(|e| err(format!("{scope}: {e}")))?;
                by_name.insert(pname.clone(), entity);
                entity_names.insert(entity, pname.clone());
                let kind = match as_sym(req(&kw, "kind", &scope)?, "part.kind")? {
                    "rigid-body" => DraftPartKind::RigidBody,
                    "solid" => DraftPartKind::Solid,
                    "spring-beam" => DraftPartKind::SpringBeam,
                    "driven-body" => DraftPartKind::DrivenBody,
                    "cavity" => DraftPartKind::Cavity,
                    "shell" => DraftPartKind::Shell,
                    "frame-2d" => DraftPartKind::Frame2d,
                    o => return Err(err(format!("{scope} unsupported kind `{o}`"))),
                };
                let parse_mat_query = |map: &BTreeMap<&str, &Node>, sc: &str| {
                    if let Some(at) = map.get("query-at") {
                        parse_query_pairs(at, sc, "query-at")
                    } else {
                        let qt = map
                            .get("query-temp")
                            .map_or(Ok(QtyAny::new(293.15, TEMPERATURE)), |n| {
                                as_qty_d(n, TEMPERATURE, "query-temp")
                            })?;
                        Ok(vec![(ParameterKey::new("T", TEMPERATURE), qt)])
                    }
                };
                let mut materials = Vec::new();
                if let Some(mn) = kw.get("material") {
                    if kw.contains_key("materials") {
                        return Err(err(format!(
                            "{scope}: use :material or :materials, not both"
                        )));
                    }
                    let card = resolve_card(
                        packs,
                        CardPackKind::Material,
                        as_str(mn, "material")?,
                        &scope,
                    )?;
                    let query_point = parse_mat_query(&kw, &scope)?;
                    materials.push(MaterialRef {
                        card,
                        query_point,
                        frame: FrameId(0),
                        layer: None,
                        unknown: Vec::new(),
                    });
                } else if let Some(ms) = kw.get("materials") {
                    if kw.contains_key("query-temp") {
                        return Err(err(format!(
                            "{scope}: attach :query-temp or :query-at to each entry inside :materials"
                        )));
                    }
                    if kw.contains_key("expansion-material") {
                        return Err(err(format!(
                            "{scope}: :expansion-material cannot be combined with :materials"
                        )));
                    }
                    let entries = as_list(ms, "materials")?;
                    if entries.is_empty() {
                        return Err(err(format!("{scope}: :materials must not be empty")));
                    }
                    for (idx, entry) in entries.iter().enumerate() {
                        let entry_scope = format!("{scope} materials[{idx}]");
                        let (name, query_point) = if let Ok(s) = as_str(entry, &entry_scope) {
                            (s, vec![(ParameterKey::new("T", TEMPERATURE), QtyAny::new(293.15, TEMPERATURE))])
                        } else {
                            let parts = as_list(entry, &entry_scope)?;
                            let Some(first) = parts.first() else {
                                return Err(err(format!("{entry_scope} must name a material card")));
                            };
                            let s = as_str(first, &entry_scope)?;
                            let ekw = kwargs(&parts[1..], &["query-at", "query-temp"], &entry_scope)?;
                            if ekw.contains_key("query-at") && ekw.contains_key("query-temp") {
                                return Err(err(format!(
                                    "{entry_scope}: use :query-at or :query-temp, not both"
                                )));
                            }
                            (s, parse_mat_query(&ekw, &entry_scope)?)
                        };
                        let card = resolve_card(packs, CardPackKind::Material, name, &entry_scope)?;
                        materials.push(MaterialRef {
                            card,
                            query_point,
                            frame: FrameId(0),
                            layer: None,
                            unknown: Vec::new(),
                        });
                    }
                }
                if let Some(en) = kw.get("expansion-material") {
                    if materials.is_empty() {
                        return Err(err(format!(
                            "{scope}: :expansion-material requires :material"
                        )));
                    }
                    if !matches!(kind, DraftPartKind::RigidBody | DraftPartKind::SpringBeam) {
                        return Err(err(format!(
                            "{scope}: :expansion-material is supported on rigid-body and \
                             spring-beam parts only"
                        )));
                    }
                    let exp_card = resolve_card(
                        packs,
                        CardPackKind::Material,
                        as_str(en, "expansion-material")?,
                        &scope,
                    )?;
                    let exp_query = if let Some(at) = kw.get("expansion-query-at") {
                        parse_query_pairs(at, &scope, "expansion-query-at")?
                    } else if let Some(qt) = kw.get("expansion-query-temp") {
                        vec![(
                            ParameterKey::new("T", TEMPERATURE),
                            as_qty_d(qt, TEMPERATURE, "expansion-query-temp")?,
                        )]
                    } else {
                        return Err(err(format!(
                            "{scope}: :expansion-material requires :expansion-query-at or \
                             :expansion-query-temp"
                        )));
                    };
                    materials.push(MaterialRef {
                        card: exp_card,
                        query_point: exp_query,
                        frame: FrameId(0),
                        layer: Some(1),
                        unknown: Vec::new(),
                    });
                }
                let mut physics = BTreeSet::new();
                for d in as_list(req(&kw, "physics", &scope)?, "physics")? {
                    physics.insert(match as_sym(d, "domain")? {
                        "mechanics" => PhysicsDomain::Mechanics,
                        "thermal" => PhysicsDomain::Thermal,
                        "electromagnetics" => PhysicsDomain::Electromagnetics,
                        "fluid" => PhysicsDomain::Fluid,
                        "acoustics" => PhysicsDomain::Acoustics,
                        "tribology" => PhysicsDomain::Tribology,
                        "chemistry" => PhysicsDomain::Chemistry,
                        "nuclear" => PhysicsDomain::Nuclear,
                        "aerodynamics" => PhysicsDomain::Aerodynamics,
                        o => return Err(err(format!("unknown domain `{o}`"))),
                    });
                }
                let has_nuclear = physics.contains(&PhysicsDomain::Nuclear);
                let nuclear_data = match (has_nuclear, kw.get("nuclear-data")) {
                    (true, None) => {
                        return Err(err(format!(
                            "{scope}: `nuclear` physics requires :nuclear-data"
                        )));
                    }
                    (false, Some(_)) => {
                        return Err(err(format!(
                            "{scope}: :nuclear-data requires `nuclear` in :physics"
                        )));
                    }
                    (false, None) => None,
                    (true, Some(nd)) => {
                        let card = resolve_card(
                            packs,
                            CardPackKind::Material,
                            as_str(nd, "nuclear-data")?,
                            &scope,
                        )?;
                        Some(MaterialRef {
                            card,
                            query_point: Vec::new(),
                            frame: FrameId(0),
                            layer: None,
                            unknown: Vec::new(),
                        })
                    }
                };
                let fidelity_rungs = parse_fidelity_rungs(req(&kw, "fidelity", &scope)?, &scope)?;
                let relative_tol = match kw.get("relative-tol") {
                    None => 1.0e-5,
                    Some(node) => {
                        let tol = as_f64(node, "relative-tol")?;
                        if !(tol.is_finite() && tol > 0.0) {
                            return Err(err(format!(
                                "{scope}: :relative-tol must be positive and finite"
                            )));
                        }
                        tol
                    }
                };
                // The work a part's owner may do in a step: a network's dense preparation.
                let positive = ":max-work-units is a positive integer";
                let work = match kw.get("max-work-units").map(|n| &n.kind) {
                    None => 1_000_000,
                    Some(NodeKind::Int(n)) if *n > 0 => n.unsigned_abs(),
                    Some(_) => return Err(err(format!("{scope}: {positive}"))),
                };
                let gravcomp = match kw.get("gravcomp") {
                    None => None,
                    Some(node) => {
                        let gc = as_f64(node, "gravcomp")?;
                        if !gc.is_finite() {
                            return Err(err(format!("{scope}: :gravcomp must be finite")));
                        }
                        Some(gc)
                    }
                };
                let initial = kw
                    .get("initial")
                    .map(|n| parse_initial(n, &scope))
                    .transpose()?;
                parts.push(DraftPartDecl {
                    name: pname,
                    entity,
                    kind,
                    geometry: parse_geom(req(&kw, "geometry", &scope)?, packs, &scope)?,
                    materials,
                    physics,
                    fidelity: FidelityPolicy {
                        rungs: fidelity_rungs,
                        error_budget: FidelityErrorBudget {
                            relative_tol,
                            absolute_tol: QtyAny::dimensionless(1.0e-12),
                            max_work_units: Some(work),
                        },
                    },
                    uncertainty: Vec::new(),
                    initial,
                    nuclear_data,
                    gravcomp,
                });
            }
            "joint" => {
                let jname = as_str(
                    items.get(1).ok_or_else(|| err("joint missing name"))?,
                    "joint.name",
                )?
                .to_string();
                let scope = format!("joint `{jname}`");
                let kw = kwargs(
                    &items[2..],
                    &[
                        "kind",
                        "parent",
                        "child",
                        "axis",
                        "limits",
                        "damping",
                        "stiffness",
                        "spring",
                        "rest",
                        "armature",
                        "frictionloss",
                        "source",
                    ],
                    &scope,
                )?;
                let _ = parse_optional_source(&kw, &scope)?;
                let kind = match as_sym(req(&kw, "kind", &scope)?, "joint.kind")? {
                    "fixed" => JointKind::Fixed,
                    "revolute" => JointKind::Revolute,
                    "prismatic" => JointKind::Prismatic,
                    "ball" => JointKind::Ball,
                    "free" => JointKind::Free,
                    o => return Err(err(format!("{scope} unsupported kind `{o}`"))),
                };
                if kind == JointKind::Free {
                    for field in [
                        "limits",
                        "damping",
                        "stiffness",
                        "spring",
                        "rest",
                        "armature",
                        "frictionloss",
                    ] {
                        if kw.contains_key(field) {
                            return Err(err(format!(
                                "{scope}: free joint cannot declare :{field}"
                            )));
                        }
                    }
                }
                if kind == JointKind::Ball {
                    for field in ["spring", "rest"] {
                        if kw.contains_key(field) {
                            return Err(err(format!(
                                "{scope}: ball joint cannot declare :{field}"
                            )));
                        }
                    }
                }
                if kind == JointKind::Fixed {
                    for field in ["armature", "frictionloss"] {
                        if kw.contains_key(field) {
                            return Err(err(format!(
                                "{scope}: fixed joint cannot declare :{field}"
                            )));
                        }
                    }
                }
                let parent = match &req(&kw, "parent", &scope)?.kind {
                    NodeKind::Symbol(s) if s == "root" => root,
                    NodeKind::Str(s) => *by_name
                        .get(s)
                        .ok_or_else(|| err(format!("{scope} unknown parent `{s}`")))?,
                    _ => return Err(err(format!("{scope} invalid parent"))),
                };
                let cn = as_str(req(&kw, "child", &scope)?, "child")?;
                let child = *by_name
                    .get(cn)
                    .ok_or_else(|| err(format!("{scope} unknown child `{cn}`")))?;
                joints.push(JointDecl {
                    name: jname,
                    parent,
                    child,
                    frame: FrameId(0),
                    kind,
                    axis: if matches!(kind, JointKind::Free | JointKind::Ball) {
                        kw.get("axis")
                            .map(|n| as_vec3(n, "axis"))
                            .transpose()?
                            .unwrap_or([0.0; 3])
                    } else {
                        as_vec3(req(&kw, "axis", &scope)?, "axis")?
                    },
                    pitch: None,
                    limits: kw
                        .get("limits")
                        .map(|n| {
                            let pair = as_list(n, "limits")?;
                            if pair.len() != 2 {
                                return Err(err(format!(
                                    "{scope} limits must be a 2-element list (lower upper)"
                                )));
                            }
                            Ok(JointLimits {
                                lower: as_qty(&pair[0], "limits.lower")?,
                                upper: as_qty(&pair[1], "limits.upper")?,
                            })
                        })
                        .transpose()?,
                    damping: kw
                        .get("damping")
                        .map(|n| as_qty(n, "damping"))
                        .transpose()?,
                    stiffness: kw
                        .get("stiffness")
                        .map(|n| as_qty(n, "stiffness"))
                        .transpose()?,
                    spring: kw
                        .get("spring")
                        .map(|n| {
                            let s = as_str(n, "spring")?;
                            by_name
                                .get(s)
                                .copied()
                                .ok_or_else(|| err(format!("{scope} unknown spring `{s}`")))
                        })
                        .transpose()?,
                    rest: kw.get("rest").map(|n| as_qty(n, "rest")).transpose()?,
                    armature: kw
                        .get("armature")
                        .map(|n| as_qty(n, "armature"))
                        .transpose()?,
                    frictionloss: kw
                        .get("frictionloss")
                        .map(|n| as_qty(n, "frictionloss"))
                        .transpose()?,
                });
            }
            "interface" => {
                let iname = as_str(
                    items.get(1).ok_or_else(|| err("interface missing name"))?,
                    "interface.name",
                )?
                .to_string();
                let scope = format!("interface `{iname}`");
                let kw = kwargs(
                    &items[2..],
                    &[
                        "kind",
                        "a",
                        "b",
                        "card",
                        "family",
                        "area",
                        "normal-pressure",
                        "thickness",
                        "fraction",
                        "fluid",
                        "gap",
                        "fluid-at",
                        "memory",
                        "sign",
                        "normal-force",
                        "reference-normal-force",
                        "heat-partition-a",
                        "heat-partition-effusivity",
                        "initial-slip",
                        "query-at",
                        "maximum-force",
                        "maximum-penetration",
                        "force-tolerance",
                        "initial-closure",
                        "approach-speed",
                        "restitution",
                        "station-x",
                        "station-y",
                        "point",
                        "normal",
                        "tip-radius",
                        "diameter",
                        "length",
                        "material",
                        "query-temp",
                        "unlock-start",
                        "unlock-end",
                        "impulse-start",
                        "impulse-end",
                        "pallet-lift-angle",
                        "draw-angle",
                        "gear-ratio",
                        "face-a",
                        "face-b",
                        "source",
                        "accept-substitute",
                    ],
                    &scope,
                )?;
                if parse_optional_source(&kw, &scope)?.is_some() {
                    sourced_interfaces.insert(iname.clone());
                }
                let substitute = parse_optional_note(&kw, "accept-substitute", &scope)?;
                let ea = *by_name
                    .get(as_str(req(&kw, "a", &scope)?, "a")?)
                    .ok_or_else(|| err(format!("{scope} unknown part a")))?;
                let eb = *by_name
                    .get(as_str(req(&kw, "b", &scope)?, "b")?)
                    .ok_or_else(|| err(format!("{scope} unknown part b")))?;
                interface_sides.insert(iname.clone(), ([ea, eb], substitute));
                let face_a = kw
                    .get("face-a")
                    .map(|n| as_str(n, "face-a"))
                    .transpose()?;
                let face_b = kw
                    .get("face-b")
                    .map(|n| as_str(n, "face-b"))
                    .transpose()?;
                let sa_name = face_a
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("{iname}_a"));
                let sb_name = face_b
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("{iname}_b"));
                let sa = if let Some(existing) = catalog.entities().iter().find(|e| {
                    e.kind() == fs_scenario::entity::EntityKind::Surface
                        && e.parent() == Some(ea)
                        && e.declared_name() == sa_name
                }) {
                    existing.id()
                } else {
                    catalog
                        .declare(EntityDeclaration::surface(ea, &sa_name))
                        .map_err(|e| err(format!("{scope}: {e}")))?
                };
                let sb = if let Some(existing) = catalog.entities().iter().find(|e| {
                    e.kind() == fs_scenario::entity::EntityKind::Surface
                        && e.parent() == Some(eb)
                        && e.declared_name() == sb_name
                }) {
                    existing.id()
                } else {
                    catalog
                        .declare(EntityDeclaration::surface(eb, &sb_name))
                        .map_err(|e| err(format!("{scope}: {e}")))?
                };
                let entity = catalog
                    .declare(EntityDeclaration::interface(
                        root,
                        &iname,
                        InterfacePair::unordered(sa, sb),
                    ))
                    .map_err(|e| err(format!("{scope}: {e}")))?;
                entity_names.insert(entity, iname.clone());
                by_interface.insert(iname.clone(), entity);
                let mut card = || -> Result<ContentHash, SolveRefusal> {
                    let card = resolve_card(
                        packs,
                        CardPackKind::Interface,
                        as_str(req(&kw, "card", &scope)?, "card")?,
                        &scope,
                    )?;
                    let family = as_str(req(&kw, "family", &scope)?, "family")?;
                    families.insert(card, family.to_string());
                    Ok(card)
                };
                // A shear film's fluid, its gap `h` and the whole point `mu` is read at.
                let film = || -> Result<ThirdBodyDecl, SolveRefusal> {
                    let (fluid, gap) = (req(&kw, "fluid", &scope)?, req(&kw, "gap", &scope)?);
                    let query_point =
                        parse_query_pairs(req(&kw, "fluid-at", &scope)?, &scope, "fluid-at")?;
                    let fluid = as_str(fluid, "fluid")?;
                    Ok(ThirdBodyDecl {
                        material_card: resolve_card(packs, CardPackKind::Material, fluid, &scope)?,
                        film_thickness: as_qty_d(gap, LENGTH, "gap")?,
                        query_point,
                    })
                };
                let mut state = Vec::new();
                for (flag, key, dims) in [
                    ("area", "area", AREA),
                    ("normal-pressure", "normal_pressure", PRESSURE),
                    ("thickness", "thickness", LENGTH),
                    ("normal-force", "normal_force", FORCE),
                    ("reference-normal-force", "reference_normal_force", FORCE),
                    ("initial-slip", "initial_slip", VELOCITY),
                ] {
                    if let Some(n) = kw.get(flag) {
                        state.push((ParameterKey::new(key, dims), as_qty_d(n, dims, flag)?));
                    }
                }
                for (flag, key) in [
                    ("fraction", "fraction"),
                    ("sign", "sign"),
                    ("heat-partition-a", "heat_partition_a"),
                    ("heat-partition-effusivity", "heat_partition_effusivity"),
                    ("gear-ratio", "gear_ratio"),
                ] {
                    if let Some(n) = kw.get(flag) {
                        let val = QtyAny::dimensionless(as_f64(n, flag)?);
                        state.push((ParameterKey::new(key, Dims::NONE), val));
                    }
                }
                for (flag, key) in [
                    ("unlock-start", "unlock_start"),
                    ("unlock-end", "unlock_end"),
                    ("impulse-start", "impulse_start"),
                    ("impulse-end", "impulse_end"),
                    ("pallet-lift-angle", "pallet_lift_angle"),
                    ("draw-angle", "draw_angle"),
                ] {
                    if let Some(n) = kw.get(flag) {
                        state.push((
                            ParameterKey::new(key, Dims::NONE),
                            as_qty_d(n, Dims::NONE, flag)?,
                        ));
                    }
                }
                if let Some(n) = kw.get("memory") {
                    state.extend(parse_memory(n, &scope)?);
                }
                if let Some(n) = kw.get("query-at") {
                    for (k, q) in parse_query_pairs(n, &scope, "query-at")? {
                        if state.iter().any(|(have, _)| have.name == k.name) {
                            return Err(err(format!("{scope} repeats `{}` in :query-at", k.name)));
                        }
                        state.push((k, q));
                    }
                }
                // A Hertz contact's ceilings, gap, initial closure and Hunt-Crossley loss; on
                // every other kind these are refused by name, but `:gap` is a shear film's own
                // and `:maximum-force` a rope's breaking force.
                let kind_sym = as_sym(req(&kw, "kind", &scope)?, "interface.kind")?;
                let (hertz, rope) = (kind_sym == "hertz-contact", kind_sym == "rope");
                for flag in ["diameter", "length", "material", "query-temp"] {
                    if kw.contains_key(flag) && !rope {
                        return Err(err(format!("{scope}: :{flag} needs a rope")));
                    }
                }
                for (flag, key, dims) in [
                    ("maximum-force", "maximum_force", FORCE),
                    ("maximum-penetration", "maximum_penetration", LENGTH),
                    ("force-tolerance", "force_tolerance", FORCE),
                    ("gap", "gap", LENGTH),
                    ("initial-closure", "initial_closure", LENGTH),
                    ("approach-speed", "approach_speed", VELOCITY),
                    ("restitution", "restitution", Dims::NONE),
                    ("station-x", "station_x", LENGTH),
                    ("station-y", "station_y", LENGTH),
                    ("tip-radius", "tip_radius", LENGTH),
                ] {
                    let Some(n) = kw.get(flag) else {
                        continue;
                    };
                    let roped = rope && flag == "maximum-force";
                    if !hertz && !roped && flag != "gap" {
                        return Err(err(format!("{scope}: :{flag} needs a hertz contact")));
                    }
                    if hertz || roped {
                        let q = if dims == Dims::NONE {
                            QtyAny::dimensionless(as_f64(n, flag)?)
                        } else {
                            as_qty_d(n, dims, flag)?
                        };
                        state.push((ParameterKey::new(key, dims), q));
                    }
                }
                // A Hertz contact on a turning part: its tip in the part's frame and the outward
                // normal of the face it strikes, by component; a rope's tie and its direction.
                for (flag, dims) in [("point", LENGTH), ("normal", Dims::NONE)] {
                    let Some(n) = kw.get(flag) else { continue };
                    if !hertz && !rope {
                        return Err(err(format!("{scope}: :{flag} needs a hertz contact")));
                    }
                    let v = if dims == Dims::NONE {
                        as_vec3(n, flag)?.map(QtyAny::dimensionless)
                    } else {
                        as_qty3(n, flag)?
                    };
                    for (axis, q) in ["x", "y", "z"].into_iter().zip(v) {
                        state.push((ParameterKey::new(format!("{flag}_{axis}"), dims), q));
                    }
                }
                let bare = "a temperature source takes no card or state";
                let kind = match as_sym(req(&kw, "kind", &scope)?, "interface.kind")? {
                    // A heat route is bookkeeping, not a material interface: no card.
                    "heat-route" if kw.contains_key("card") || kw.contains_key("family") => {
                        return Err(err(format!("{scope}: a heat route takes no card")));
                    }
                    "heat-route" => DraftInterfaceKind::HeatRoute { state },
                    "piston-face" if kw.contains_key("card") || kw.contains_key("family") => {
                        return Err(err(format!("{scope}: a piston face takes no card")));
                    }
                    "piston-face" => DraftInterfaceKind::PistonFace { state },
                    "shear-film" if kw.contains_key("card") || kw.contains_key("family") => {
                        return Err(err(format!("{scope}: a film's one card is its fluid")));
                    }
                    "shear-film" => DraftInterfaceKind::ShearFilm {
                        third_body: film()?,
                        state,
                    },
                    "thermal-contact" => DraftInterfaceKind::ThermalContact {
                        law_card: card()?,
                        third_body: None,
                        state,
                    },
                    "mechanical-contact" => DraftInterfaceKind::MechanicalContact {
                        law_card: card()?,
                        third_body: None,
                        state,
                    },
                    "electrical-contact" => DraftInterfaceKind::ElectricalContact {
                        law_card: card()?,
                        third_body: None,
                        state,
                    },
                    "hertz-contact" if kw.contains_key("card") || kw.contains_key("family") => {
                        return Err(err(format!("{scope}: a Hertz contact takes no card")));
                    }
                    "hertz-contact" => DraftInterfaceKind::HertzContact { state },
                    // A rope's one card is its :material, read at :query-temp (293.15 K unless
                    // declared); every key it does not use is refused by name.
                    "rope" => {
                        let own = "kind a b material query-temp diameter length maximum-force \
                                   point normal source";
                        let other = kw
                            .keys()
                            .find(|k| !own.split_whitespace().any(|o| o == **k));
                        if let Some(k) = other {
                            return Err(err(format!("{scope}: a rope takes no :{k}")));
                        }
                        for flag in ["diameter", "length"] {
                            let q = as_qty_d(req(&kw, flag, &scope)?, LENGTH, flag)?;
                            state.push((ParameterKey::new(flag, LENGTH), q));
                        }
                        let name = as_str(req(&kw, "material", &scope)?, "material")?;
                        let temp = kw
                            .get("query-temp")
                            .map_or(Ok(QtyAny::new(293.15, TEMPERATURE)), |n| {
                                as_qty_d(n, TEMPERATURE, "query-temp")
                            })?;
                        let rope = MaterialRef {
                            card: resolve_card(packs, CardPackKind::Material, name, &scope)?,
                            query_point: vec![(ParameterKey::new("T", TEMPERATURE), temp)],
                            frame: FrameId(0),
                            layer: None,
                            unknown: Vec::new(),
                        };
                        DraftInterfaceKind::Rope { rope, state }
                    }
                    "glue" => DraftInterfaceKind::Glue { law_card: card()? },
                    // Its bushing joins the body `:a`; it reads the cell `:b`.
                    "temperature-source" if kw.len() > 3 => {
                        return Err(err(format!("{scope}: {bare}")));
                    }
                    "temperature-source" => DraftInterfaceKind::TemperatureSource,
                    // A latch holds `:a` to the ground part `:b`; a source on its port `closed`
                    // cuts it.
                    "latch" if kw.len() > 3 => {
                        return Err(err(format!("{scope}: a latch takes no card or state")));
                    }
                    "latch" => DraftInterfaceKind::Latch,
                    // A normal load carries the one Hertz contact's reaction on part `:b` into
                    // the one dry friction on part `:a`, as that friction's normal force.
                    "normal-load" if kw.len() > 3 => {
                        let what = "a normal load takes no card or state";
                        return Err(err(format!("{scope}: {what}")));
                    }
                    "normal-load" => DraftInterfaceKind::NormalLoad,
                    o => return Err(err(format!("{scope} unsupported kind `{o}`"))),
                };
                let contact = matches!(kind, DraftInterfaceKind::MechanicalContact { .. });
                let shear_film = matches!(kind, DraftInterfaceKind::ShearFilm { .. });
                for flag in [
                    "memory",
                    "normal-force",
                    "reference-normal-force",
                    "heat-partition-a",
                    "heat-partition-effusivity",
                    "initial-slip",
                    "query-at",
                    "unlock-start",
                    "unlock-end",
                    "impulse-start",
                    "impulse-end",
                    "pallet-lift-angle",
                    "draw-angle",
                    "gear-ratio",
                ] {
                    let ok = contact || (shear_film && flag == "query-at");
                    if kw.contains_key(flag) && !ok {
                        return Err(err(format!("{scope}: :{flag} needs a mechanical contact")));
                    }
                }
                interfaces.push(DraftInterfaceDecl {
                    name: iname,
                    entity,
                    feature_a: sa,
                    feature_b: sb,
                    kind,
                });
            }
            "source" => {
                let sname = as_str(
                    items.get(1).ok_or_else(|| err("source missing name"))?,
                    "source.name",
                )?
                .to_string();
                let scope = format!("source `{sname}`");
                let ok = ["part", "interface", "port", "history", "source"];
                let kw = kwargs(&items[2..], &ok, &scope)?;
                let _ = parse_optional_source(&kw, &scope)?;
                // A part's port, or an interface's, named earlier in the file.
                let (names, what, named) = match (kw.get("part"), kw.get("interface")) {
                    (Some(named), None) => (&by_name, "part", named),
                    (None, Some(named)) => (&by_interface, "interface", named),
                    _ => return Err(err(format!("{scope} names one :part or one :interface"))),
                };
                let entity = names.get(as_str(named, what)?);
                let entity = *entity.ok_or_else(|| err(format!("{scope} unknown {what}")))?;
                sources.push(SourceDecl {
                    name: sname,
                    target: SourceTarget::Port {
                        entity,
                        port: as_str(req(&kw, "port", &scope)?, "port")?.to_string(),
                    },
                    history: parse_history(req(&kw, "history", &scope)?)?,
                });
            }
            "probe" => probes.push(parse_probe(items, &by_name, &interfaces)?),
            "controller" => controllers.push(parse_controller(items, &by_name)?),
            "gear-mesh" => gear_meshes.push(parse_gear_mesh(items, &parts, packs, &mut families)?),
            "requirement" => {
                let id = as_str(
                    items.get(1).ok_or_else(|| err("requirement missing id"))?,
                    "requirement.id",
                )?
                .to_string();
                if id.trim().is_empty() || !req_ids.insert(id.clone()) {
                    return Err(err(format!("duplicate or empty requirement `{id}`")));
                }
                let sc = format!("requirement `{id}`");
                let kw = kwargs(
                    &items[2..],
                    &["analysis", "probe", "stat", "relation", "limit"],
                    &sc,
                )?;
                let analysis = kw
                    .get("analysis")
                    .map(|n| {
                        let s = as_sym(n, "analysis")?;
                        AssemblyAnalysisMode::parse(s)
                            .ok_or_else(|| err(format!("{sc} unsupported analysis `{s}`")))
                    })
                    .transpose()?;
                let probe = as_str(req(&kw, "probe", &sc)?, "probe")?.to_string();
                let stat = match as_sym(req(&kw, "stat", &sc)?, "stat")? {
                    "max" => ProbeStat::Max,
                    "min" => ProbeStat::Min,
                    "final" => ProbeStat::Final,
                    o => return Err(err(format!("{sc} unsupported stat `{o}`"))),
                };
                let relation = match as_sym(req(&kw, "relation", &sc)?, "relation")? {
                    "at-most" => RequirementRelation::AtMost,
                    "at-least" => RequirementRelation::AtLeast,
                    o => return Err(err(format!("{sc} unsupported relation `{o}`"))),
                };
                let lim_n = req(&kw, "limit", &sc)?;
                let limit = as_qty(lim_n, "limit")
                    .or_else(|_| as_f64(lim_n, "limit").map(QtyAny::dimensionless))?;
                requirements.push(AssemblyRequirement {
                    id,
                    analysis,
                    probe,
                    stat,
                    relation,
                    limit,
                });
            }
            "envelope" => parse_envelope(items, &mut envelopes)?,
            "precision" if items.len() == 2 => {
                if precision.is_some() {
                    return Err(err("duplicate (precision ...) clause"));
                }
                let sym = as_sym(&items[1], "precision")?;
                precision = Some(BlockPrecision::parse(sym).ok_or_else(|| {
                    err(format!(
                        "unsupported precision `{sym}`; expected f64, f32, or mixed"
                    ))
                })?);
            }
            "precision" => {
                return Err(err(
                    "(precision ...) takes exactly one symbol: f64, f32, or mixed",
                ));
            }
            "analysis-options" => {
                let kw = kwargs(
                    &items[1..],
                    &["harmonic-frequencies", "modal-max"],
                    "analysis-options",
                )?;
                if let Some(fs) = kw.get("harmonic-frequencies") {
                    for f in as_list(fs, "harmonic-frequencies")? {
                        let hz = as_f64(f, "freq")?;
                        if hz <= 0.0 {
                            return Err(err("harmonic frequencies must be positive"));
                        }
                        harm_hz.push(hz);
                    }
                }
                if let Some(NodeKind::Int(v)) = kw.get("modal-max").map(|n| &n.kind)
                    && *v > 0
                {
                    modal_max = usize::try_from(*v).unwrap_or(8);
                }
            }
            o => return Err(err(format!("unknown assembly clause `{o}`"))),
        }
    }

    if version != Some(1) || !units_ok {
        return Err(err("assembly requires (version 1) and (units \"SI\")"));
    }
    let seed = seed.ok_or_else(|| err("missing required (seed 0x...)"))?;
    let (constellation, workspace) =
        versions.ok_or_else(|| err("missing required (versions ...)"))?;
    let (wall_budget_s, mem_budget_bytes) =
        budget.ok_or_else(|| err("missing required (budget ...)"))?;
    let (cores, cap_w, cap_m, granted_ops) =
        capability.ok_or_else(|| err("missing required (capability ...)"))?;
    if cap_w < wall_budget_s || cap_m < mem_budget_bytes {
        return Err(err("capability grant does not cover budget"));
    }
    let environment = env.ok_or_else(|| err("missing required (environment ...)"))?;
    let time_plan = time_plan.ok_or_else(|| err("missing required (time-plan ...)"))?;
    bind_envelopes(&envelopes, &environment, &mut parts, &sources, &probes)?;
    let scenario = Scenario::new(&name, seed, environment.base.clone());
    let draft = DraftAssembly::admit(
        DraftAssemblyInput {
            name: name.clone(),
            root,
            catalog,
            reference_state: ref_state,
            environment,
            time_plan,
            parts,
            joints,
            gear_meshes,
            interfaces,
            sources,
            controllers,
            probes,
        },
        &scenario,
    )
    .map_err(|e| err(format!("structural admission refused: {e}")))?;
    for r in &requirements {
        let ok = match r.analysis {
            Some(AssemblyAnalysisMode::Modal) => matches!(
                r.probe.as_str(),
                "modal.natural_rad_s" | "modal.frequency_hz" | "modal.damping_ratio"
            ),
            Some(AssemblyAnalysisMode::Harmonic) => r.probe == "harmonic.transfer_magnitude",
            Some(AssemblyAnalysisMode::Stationary) => {
                r.probe == "stationary.residual_norm"
                    || r.probe
                        .strip_prefix("stationary.state.")
                        .is_some_and(|s| !s.is_empty())
                    || draft.input().probes.iter().any(|p| p.name == r.probe)
            }
            None | Some(AssemblyAnalysisMode::Transient) => {
                draft.input().probes.iter().any(|p| p.name == r.probe)
            }
        };
        if !ok {
            return Err(err(format!(
                "requirement `{}` references unknown probe `{}`",
                r.id, r.probe
            )));
        }
    }
    for g in &envelopes.geometry {
        sourced_parts.insert(g.part.clone());
    }
    let literal_warnings = audit_dimensional_literals(&draft, &sourced_parts, &sourced_interfaces);
    if literal_policy == LiteralAdmissionPolicy::Refuse
        && let Some(first) = literal_warnings.first()
    {
        let why = match first.kind {
            UnsourcedLiteralKind::BarePhysicalLiteral => {
                "dimensional literal is neither a card reference nor a geometry dimension"
            }
            UnsourcedLiteralKind::GeometryWithoutSource => {
                "geometry dimension has no :source citation or geometry envelope"
            }
        };
        return Err(CodecRefusal {
            code: "cli-assembly-unsourced-literal",
            what: format!(
                "{} parameter `{}` ({} {:?}): {why}",
                first.clause, first.parameter, first.value.value, first.value.dims
            ),
            fix: "replace bare physical constants with a material/interface card or add a :source note to geometry dimensions".into(),
        });
    }
    let card_store = build_card_store(packs, &families)?;
    let joint_substitutes = check_joints(&draft, &card_store, interface_sides)?;
    Ok(AdmittedAssembly {
        canonical_source,
        source_hash,
        name,
        seed,
        constellation,
        workspace,
        wall_budget_s,
        mem_budget_bytes,
        cores,
        granted_ops,
        draft,
        card_store,
        entity_names,
        harmonic_frequencies_hz: harm_hz,
        modal_max_modes: modal_max,
        requirements,
        envelopes,
        precision: precision.unwrap_or(BlockPrecision::F64),
        literal_warnings,
        joint_substitutes,
        resolved_options: crate::resolver::AttachOptionSet::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);

    #[test]
    fn unsourced_bare_2p5hz_warns_in_grace_tier_and_fails_strict_admission() {
        let bare_hz = "(assembly \"watch_cheat\" (version 1) (units \"SI\") (seed 0x1) \
             (versions (constellation \"2026-07\") (workspace \"lint\")) \
             (budget (wall 60s) (mem 64MiB)) \
             (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
             (reference-state unloaded) (environment earth-lab-air) \
             (time-plan :horizon 1s :dt 0.01s :sample-rate 100Hz) \
             (part \"balance\" :kind rigid-body :geometry (box 0.01m 0.01m 0.002m) \
               :source \"Calibre FS-1903 drawing\" :physics (mechanics) :fidelity lumped) \
             (source \"beat\" :part \"balance\" :port \"mechanics\" \
               :history (harmonic :amplitude 1N :frequency 2.5Hz :phase 0 :offset 0N)))\n";
        let packs = PackCatalog::default();
        // First-month grace tier admits with a structured warning naming 2.5 Hz.
        let warned = admit_assembly_source(bare_hz.as_bytes(), &packs).unwrap();
        assert_eq!(warned.literal_warnings.len(), 1);
        assert_eq!(warned.literal_warnings[0].clause, "source `beat`");
        assert_eq!(warned.literal_warnings[0].parameter, "history.frequency");
        assert_eq!(
            warned.literal_warnings[0].kind,
            UnsourcedLiteralKind::BarePhysicalLiteral
        );
        assert!((warned.literal_warnings[0].value.value - 2.5).abs() < 1e-12);
        // Strict tier refuses the bare 2.5 Hz literal.
        let refused = admit_assembly_source_with_policy(
            bare_hz.as_bytes(),
            &packs,
            LiteralAdmissionPolicy::Refuse,
        )
        .err()
        .expect("bare 2.5 Hz should refuse");
        assert_eq!(refused.code, "cli-assembly-unsourced-literal");
        assert!(refused.what.contains("2.5"), "{}", refused.what);
    }

    #[test]
    fn sourced_geometry_and_cards_pass_strict_while_unsourced_geom_and_stiffness_fail() {
        let packs = PackCatalog::default();
        let clean = "(assembly \"clean_geom\" (version 1) (units \"SI\") (seed 0x1) \
             (versions (constellation \"2026-07\") (workspace \"lint\")) \
             (budget (wall 60s) (mem 64MiB)) \
             (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
             (reference-state unloaded) (environment earth-lab-air) \
             (time-plan :horizon 0.1s :dt 0.01s :sample-rate 100Hz) \
             (part \"slab\" :kind solid :geometry (box 0.048m 0.024m 0.024m) \
               :source \"Specimen drawing DWG-01\" :physics (thermal) :fidelity lumped))\n";
        let ok = admit_assembly_source_with_policy(
            clean.as_bytes(),
            &packs,
            LiteralAdmissionPolicy::Refuse,
        )
        .unwrap();
        assert!(ok.literal_warnings.is_empty());

        // Removing :source makes geometry fail strict admission.
        let no_src = clean.replace(" :source \"Specimen drawing DWG-01\"", "");
        let g_err = admit_assembly_source_with_policy(
            no_src.as_bytes(),
            &packs,
            LiteralAdmissionPolicy::Refuse,
        )
        .err()
        .expect("unsourced geometry should refuse");
        assert_eq!(g_err.code, "cli-assembly-unsourced-literal");
        assert!(g_err.what.contains("geometry.lx"), "{}", g_err.what);

        // Bare joint stiffness fails strict admission even when part geometry is sourced.
        let stiff = clean.replace(
            ":physics (thermal) :fidelity lumped))",
            ":physics (mechanics) :fidelity lumped) \
             (joint \"k\" :kind prismatic :parent root :child \"slab\" :axis (1 0 0) :stiffness 200N/m))",
        );
        let k_err = admit_assembly_source_with_policy(
            stiff.as_bytes(),
            &packs,
            LiteralAdmissionPolicy::Refuse,
        )
        .err()
        .expect("bare stiffness should refuse");
        assert_eq!(k_err.code, "cli-assembly-unsourced-literal");
        assert!(k_err.what.contains("stiffness"), "{}", k_err.what);

        // Empty :source string is refused unconditionally.
        let empty = clean.replace("Specimen drawing DWG-01", "   ");
        let e_err = admit_assembly_source(empty.as_bytes(), &packs)
            .err()
            .expect("empty :source should refuse");
        assert!(e_err.what.contains("non-empty :source"), "{}", e_err.what);
    }

    fn admit(attrs: &str) -> Result<AdmittedAssembly, SolveRefusal> {
        admit_with(attrs, &[])
    }

    fn admit_with(attrs: &str, raw: &[&[u8]]) -> Result<AdmittedAssembly, SolveRefusal> {
        let src = format!(
            "(assembly \"init_check\" (version 1) (units \"SI\") (seed 0x1) \
             (versions (constellation \"2026-07\") (workspace \"pkg-1c\")) \
             (budget (wall 60s) (mem 64MiB)) \
             (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
             (reference-state unloaded) (environment earth-lab-air) \
             (time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz) \
             (part \"rotor\" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m) \
             :physics (mechanics thermal) :fidelity lumped {attrs}))\n"
        );
        let packs = PackCatalog::from_raw_bytes(raw).unwrap();
        admit_assembly_source(src.as_bytes(), &packs)
    }

    #[test]
    fn part_initial_round_trips_sexpr_and_json_with_rad_per_s_and_optional_temp() {
        let q = QtyAny::new;
        let full = ":initial (:position (0.1m -0.2m 0.05m) :orientation (0.6 0.0 0.8 0.0) \
                    :linear-velocity (1.5m/s 0m/s -0.5m/s) \
                    :angular-velocity (0rad/s -2.5rad/s 120rad/s) :temperature 320K)";
        let expected = DraftInitialState {
            position: [q(0.1, LENGTH), q(-0.2, LENGTH), q(0.05, LENGTH)],
            orientation: [0.6, 0.0, 0.8, 0.0],
            linear_velocity: [q(1.5, VELOCITY), q(0.0, VELOCITY), q(-0.5, VELOCITY)],
            angular_velocity: [q(0.0, FREQUENCY), q(-2.5, FREQUENCY), q(120.0, FREQUENCY)],
            temperature: Some(q(320.0, TEMPERATURE)),
            fission_power: None,
        };
        let packs = PackCatalog::default();
        let a1 = admit(full).expect("full :initial admits");
        let init1 = a1.draft.input().parts[0].initial.as_ref().unwrap();
        assert_eq!(init1, &expected);
        assert_eq!(init1.angular_velocity[2].dims, FREQUENCY);

        let a2 = admit_assembly_source(&a1.canonical_source, &packs).unwrap();
        assert_eq!(a2.draft.input().parts[0].initial.as_ref(), Some(&expected));

        let ast = crate::sexpr::parse(std::str::from_utf8(&a1.canonical_source).unwrap()).unwrap();
        let json = crate::json::print_checked(&ast).unwrap();
        let a3 = admit_assembly_source(json.as_bytes(), &packs).unwrap();
        assert_eq!(a3.draft.input().parts[0].initial.as_ref(), Some(&expected));

        let no_temp = full.replace(" :temperature 320K", "");
        let a4 = admit(&no_temp).expect("omitted :temperature admits");
        let want_no_temp = DraftInitialState {
            temperature: None,
            ..expected
        };
        assert_eq!(
            a4.draft.input().parts[0].initial.as_ref(),
            Some(&want_no_temp)
        );
        assert_eq!(admit("").unwrap().draft.input().parts[0].initial, None);
    }

    #[test]
    fn a_time_plan_is_explicit_unless_it_names_an_implicit_scheme() {
        let packs = PackCatalog::default();
        let plain = admit("").unwrap();
        assert_eq!(plain.draft.input().time_plan.scheme, TimeScheme::Explicit);
        let source = std::str::from_utf8(&plain.canonical_source).unwrap();
        let scheme = |name: &str| {
            let named = format!(":scheme {name} :sample-rate");
            let src = source.replace(":sample-rate", &named);
            let admitted = admit_assembly_source(src.as_bytes(), &packs);
            admitted.map(|a| a.draft.input().time_plan.scheme)
        };
        assert_eq!(scheme("backward-euler").unwrap(), TimeScheme::BackwardEuler);
        assert_eq!(scheme("sdirk2").unwrap(), TimeScheme::Sdirk2);
        assert!(scheme("rk4").is_err());
    }

    fn source_for_time_plan(policy: &str) -> String {
        format!(
            r#"(assembly "adaptive" (version 1) (units "SI") (seed 0x1)
             (versions (constellation "2026-07") (workspace "adaptive-test"))
             (budget (wall 60s) (mem 64MiB))
             (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
             (reference-state unloaded) (environment earth-lab-air)
             (time-plan :horizon 0.05s {policy} :sample-rate 1000Hz :scheme sdirk2)
             (part "body" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m)
             :physics (mechanics) :fidelity lumped))"#
        )
    }

    #[test]
    fn adaptive_time_plan_round_trips_both_syntaxes_with_explicit_controls() {
        let source = source_for_time_plan(
            ":dt-initial 5ms :dt-min 0.000001s :dt-max 10ms :relative-tol 1e-5 :order 2",
        );
        let packs = PackCatalog::default();
        let admitted = admit_assembly_source(source.as_bytes(), &packs).unwrap();
        let expected = TimePlan {
            horizon: QtyAny::new(0.05, TIME),
            step_policy: StepPolicy::Adaptive {
                dt_initial: QtyAny::new(0.005, TIME),
                dt_min: QtyAny::new(1e-6, TIME),
                dt_max: QtyAny::new(0.01, TIME),
                relative_tol: 1e-5,
                order: 2,
            },
            default_sample_rate: QtyAny::new(1000.0, FREQUENCY),
            scheme: TimeScheme::Sdirk2,
        };
        assert_eq!(&admitted.draft.input().time_plan, &expected);
        let canonical = admit_assembly_source(&admitted.canonical_source, &packs).unwrap();
        assert_eq!(&canonical.draft.input().time_plan, &expected);
        let ast = crate::sexpr::parse(&source).unwrap();
        let json = crate::json::print_checked(&ast).unwrap();
        let from_json = admit_assembly_source(json.as_bytes(), &packs).unwrap();
        assert_eq!(&from_json.draft.input().time_plan, &expected);
        assert_eq!(from_json.source_hash, admitted.source_hash);

        // Admission keeps the kernel's supported order endpoints, and fixed
        // stepping still uses the same explicit integration-scheme spelling.
        for order in [1, 32] {
            let src = source.replace(":order 2", &format!(":order {order}"));
            assert!(admit_assembly_source(src.as_bytes(), &packs).is_ok());
        }
        let fixed = source_for_time_plan(":dt 0.001s");
        let fixed = admit_assembly_source(fixed.as_bytes(), &packs).unwrap();
        assert_eq!(
            fixed.draft.input().time_plan.step_policy,
            StepPolicy::Fixed {
                dt: QtyAny::new(0.001, TIME)
            }
        );
        assert_eq!(fixed.draft.input().time_plan.scheme, TimeScheme::Sdirk2);
    }

    #[test]
    fn adaptive_time_plan_refuses_partial_mixed_and_invalid_controls_by_name() {
        let controls =
            ":dt-initial 0.005s :dt-min 0.000001s :dt-max 0.01s :relative-tol 1e-5 :order 2";
        let packs = PackCatalog::default();
        let refuses = |policy: &str, expected: &str| {
            let source = source_for_time_plan(policy);
            let Err(refusal) = admit_assembly_source(source.as_bytes(), &packs) else {
                panic!("invalid time plan admitted: {policy}");
            };
            assert_eq!(refusal.code, "cli-assembly-admit");
            assert!(
                refusal.what.contains(expected),
                "{expected}: {}",
                refusal.what
            );
        };
        for (field, value) in [
            ("dt-initial", "0.005s"),
            ("dt-min", "0.000001s"),
            ("dt-max", "0.01s"),
            ("relative-tol", "1e-5"),
            ("order", "2"),
        ] {
            refuses(
                &controls.replace(&format!(":{field} {value}"), ""),
                &format!("missing `:{field}`"),
            );
            refuses(
                &format!(":dt 0.001s :{field} {value}"),
                "cannot combine :dt",
            );
        }
        refuses(&format!(":dt 0.001s {controls}"), "cannot combine :dt");
        refuses(&format!("{controls} :dt-min 1s"), "repeats `:dt-min`");
        for (before, after, expected) in [
            (
                ":dt-initial 0.005s",
                ":dt-initial 5m",
                "dt-initial has wrong SI dimensions",
            ),
            (":dt-min 0.000001s", ":dt-min 0s", "step_policy.dt_min"),
            (":dt-max 0.01s", ":dt-max 0.1s", "adaptive step bounds"),
            (
                ":dt-initial 0.005s",
                ":dt-initial 0.02s",
                "adaptive step bounds",
            ),
            (
                ":dt-min 0.000001s",
                ":dt-min 0.008s",
                "adaptive step bounds",
            ),
            (":relative-tol 1e-5", ":relative-tol 0", "relative_tol"),
            (":relative-tol 1e-5", ":relative-tol 1", "relative_tol"),
            (
                ":relative-tol 1e-5",
                ":relative-tol 1s",
                "finite number for relative-tol",
            ),
            (
                ":order 2",
                ":order 0",
                ":order must be an integer in 1..=32",
            ),
            (
                ":order 2",
                ":order 33",
                ":order must be an integer in 1..=32",
            ),
            (
                ":order 2",
                ":order 1.5",
                ":order must be an integer in 1..=32",
            ),
        ] {
            refuses(&controls.replace(before, after), expected);
        }
    }

    #[test]
    fn part_initial_refusals_report_shape_and_admission_item_names() {
        let base = ":position (0m 0m 0m) :orientation (1 0 0 0) \
                    :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)";
        let rep = |old: &str, new: &str| format!(":initial ({})", base.replace(old, new));
        let cases = [
            (
                rep("(1 0 0 0)", "(2.0 0.0 0.0 0.0)"),
                "part:rotor.initial.orientation",
            ),
            (
                format!(":initial ({base} :temperature 0K)"),
                "part:rotor.initial.temperature",
            ),
            (
                rep("(0m 0m 0m)", "(1K 0m 0m)"),
                "part:rotor.initial.position[0]",
            ),
            (
                rep("(0m/s 0m/s 0m/s)", "(1m 0m/s 0m/s)"),
                "part:rotor.initial.linear_velocity[0]",
            ),
            (
                rep("(0rad/s 0rad/s 0rad/s)", "(0rad/s 1K 0rad/s)"),
                "part:rotor.initial.angular_velocity[1]",
            ),
            (
                format!(":initial ({base} :temperature 1m)"),
                "part:rotor.initial.temperature",
            ),
            (
                rep("(0m 0m 0m)", "(0m 0m)"),
                "initial.position must have 3 elements",
            ),
            (
                rep("(1 0 0 0)", "(1 0 0)"),
                "initial.orientation must have 4 elements",
            ),
            (
                rep("(1 0 0 0)", "(1 \"x\" 0 0)"),
                "expected finite number for initial.orientation",
            ),
            (
                rep(":linear-velocity (0m/s 0m/s 0m/s) ", ""),
                "missing `:linear-velocity`",
            ),
            (
                format!(":initial ({base} :bogus 1m)"),
                "rejects unknown keyword `:bogus`",
            ),
            (
                format!(":initial ({base}) :initial ({base})"),
                "repeats `:initial`",
            ),
        ];
        for (attrs, needle) in cases {
            let Err(r) = admit(&attrs) else {
                panic!("expected refusal for `{attrs}`");
            };
            assert_eq!(r.code, "cli-assembly-admit");
            assert!(
                r.what.contains(needle),
                "got `{}` without `{needle}`",
                r.what
            );
        }
    }

    #[test]
    fn requirement_clause_parses_and_refuses_bad_probe_stat_relation_and_dup() {
        let with = |extra: &str| {
            let src = format!(
                "(assembly \"req_check\" (version 1) (units \"SI\") (seed 0x1) \
                 (versions (constellation \"2026-07\") (workspace \"t\")) \
                 (budget (wall 60s) (mem 64MiB)) \
                 (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
                 (reference-state unloaded) (environment earth-lab-air) \
                 (time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz) \
                 (part \"p\" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m) :physics (thermal) :fidelity lumped) \
                 (probe \"tp\" :kind thermocouple :target \"p\" :sample-rate 1000Hz) {extra})\n"
            );
            admit_assembly_source(src.as_bytes(), &PackCatalog::default())
        };
        let ok = with("(requirement \"r1\" :probe \"tp\" :stat max :relation at-most :limit 310K)")
            .unwrap();
        assert_eq!(
            (
                ok.requirements.len(),
                ok.requirements[0].id.as_str(),
                ok.requirements[0].stat
            ),
            (1, "r1", ProbeStat::Max)
        );
        for (bad, needle) in [
            (
                "(requirement \"r1\" :probe \"missing\" :stat max :relation at-most :limit 310K)",
                "unknown probe",
            ),
            (
                "(requirement \"r1\" :probe \"tp\" :stat mean :relation at-most :limit 310K)",
                "unsupported stat",
            ),
            (
                "(requirement \"r1\" :probe \"tp\" :stat min :relation eq :limit 310K)",
                "unsupported relation",
            ),
            (
                "(requirement \"r1\" :probe \"tp\" :stat final :relation at-least :limit 290K) (requirement \"r1\" :probe \"tp\" :stat max :relation at-most :limit 310K)",
                "duplicate",
            ),
        ] {
            let Err(e) = with(bad) else {
                panic!("expected refusal for {bad}")
            };
            assert!(e.what.contains(needle), "`{}` missing `{needle}`", e.what);
        }
    }

    #[test]
    fn a_normal_load_admits_without_a_card_round_trips_and_refuses_by_name() {
        let nl = |kind: &str, extra: &str| {
            admit(&format!(
                ") (part \"sled\" :kind rigid-body :geometry (box 0.1m 0.1m 0.05m) \
                 :physics (mechanics) :fidelity lumped) (interface \"press\" :kind {kind} \
                 :a \"sled\" :b \"rotor\"{extra}"
            ))
        };
        let a = nl("normal-load", "").expect("a normal load admits without a card");
        let txt = std::str::from_utf8(&a.canonical_source).unwrap();
        let js = crate::json::print_checked(&crate::sexpr::parse(txt).unwrap()).unwrap();
        let none = PackCatalog::from_raw_bytes(&[]).unwrap();
        for b in [a.canonical_source.as_slice(), js.as_bytes()] {
            let again = admit_assembly_source(b, &none).unwrap();
            let kind = &again.draft.input().interfaces[0].kind;
            assert_eq!(kind, &DraftInterfaceKind::NormalLoad);
        }
        let nc = "a normal load takes no card or state";
        let hc = ":maximum-force needs a hertz contact";
        let mc = ":reference-normal-force needs a mechanical contact";
        for (kind, extra, want) in [
            ("normal-load", " :card \"x\" :family \"y\"", nc),
            ("normal-load", " :normal-force 5N", nc),
            ("normal-load", " :maximum-force 5N", hc),
            ("heat-route", " :reference-normal-force 5N", mc),
            ("normal-lode", "", "unsupported kind `normal-lode`"),
        ] {
            let e = nl(kind, extra).err().unwrap();
            assert!(e.what.contains(want), "{kind}{extra}: {}", e.what);
        }
    }

    #[test]
    fn heat_route_takes_a_fraction_and_no_card() {
        // `admit` wraps its text in the rotor's part form; this closes it.
        let route = |extra: &str| {
            admit(&format!(
                ") (part \"cell\" :kind solid :geometry (box 0.1m 0.1m 0.1m) \
                 :physics (thermal) :fidelity lumped) (interface \"route\" :kind heat-route \
                 :a \"rotor\" :b \"cell\" :fraction 0.7{extra}"
            ))
        };
        let a = route("").expect("a heat route admits without a card");
        let key = ParameterKey::new("fraction", Dims::NONE);
        let state = vec![(key, QtyAny::dimensionless(0.7))];
        let kind = &a.draft.input().interfaces[0].kind;
        assert_eq!(kind, &DraftInterfaceKind::HeatRoute { state });
        let r = route(" :card \"x\" :family \"y\"").err().unwrap();
        assert!(r.what.contains("a heat route takes no card"), "{}", r.what);
    }

    /// `admit_with`'s text closing the rotor's part, a thermal cell, and
    /// `forms`, whose last parenthesis `admit_with` writes.
    fn with_cell(forms: &str, raw: &[&[u8]]) -> Result<AdmittedAssembly, SolveRefusal> {
        let forms = forms.strip_suffix(')').expect("closed forms");
        let cell = "(part \"cell\" :kind solid :geometry (box 0.1m 0.1m 0.1m) \
                    :physics (thermal) :fidelity lumped)";
        admit_with(&format!(") {cell} {forms}"), raw)
    }

    #[test]
    fn memory_a_temperature_source_and_a_source_on_an_interface_admit_and_round_trip() {
        // Any interface card shows the memory; admission reads no bushing law.
        let bytes: &[u8] = include_bytes!("../../../examples/contact-pair/cold-hot.fsintpk");
        let packs = PackCatalog::from_raw_bytes(&[bytes]).unwrap();
        let law_card = packs.interfaces()[0].card;
        let pad = "(part \"pad\" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m) \
                   :physics (mechanics) :fidelity lumped)";
        let memory = "displacement-0-x 0.4m displacement-0-y 0m displacement-0-z 0m \
                      displacement-0-rx 0rad displacement-0-ry 0rad displacement-1-rz 0.1rad \
                      displacement-eq-x 0.2m";
        let mount = format!(
            "(interface \"mount\" :kind mechanical-contact :a \"rotor\" :b \"pad\" \
             :card \"{}\" :family \"relaxation-bushing\" :memory ({memory}) \
             :accept-substitute \"parser fixture\")",
            law_card.to_hex()
        );
        let warm = "(interface \"warm\" :kind temperature-source :a \"rotor\" :b \"cell\")";
        // Admission knows no ports: the lowering owns them.
        let hold = "(source \"hold\" :interface \"mount\" :port \"drive_x\" \
                    :history (constant 0.7N))";
        let forms = format!("{pad} {mount} {warm} {hold}");
        let a = with_cell(&forms, &[bytes]).expect("all three admit");
        let input = a.draft.input();
        let key = |name, value, dims| (ParameterKey::new(name, dims), QtyAny::new(value, dims));
        let state = vec![
            key("displacement_0_x", 0.4, LENGTH),
            key("displacement_0_y", 0.0, LENGTH),
            key("displacement_0_z", 0.0, LENGTH),
            key("displacement_0_rx", 0.0, Dims::NONE),
            key("displacement_0_ry", 0.0, Dims::NONE),
            key("displacement_1_rz", 0.1, Dims::NONE),
            key("displacement_eq_x", 0.2, LENGTH),
        ];
        let third_body = None;
        let contact = DraftInterfaceKind::MechanicalContact {
            law_card,
            third_body,
            state,
        };
        assert_eq!(input.interfaces[0].kind, contact);
        let source = &DraftInterfaceKind::TemperatureSource;
        assert_eq!(&input.interfaces[1].kind, source);
        let (entity, port) = (input.interfaces[0].entity, "drive_x".to_owned());
        assert_eq!(input.sources[0].target, SourceTarget::Port { entity, port });
        let again = admit_assembly_source(&a.canonical_source, &packs).unwrap();
        let ast = crate::sexpr::parse(std::str::from_utf8(&a.canonical_source).unwrap()).unwrap();
        let json = crate::json::print_checked(&ast).unwrap();
        let from_json = admit_assembly_source(json.as_bytes(), &packs).unwrap();
        for b in [again, from_json] {
            assert_eq!(b.draft.input().interfaces, input.interfaces);
            assert_eq!(b.draft.input().sources, input.sources);
        }
    }

    #[test]
    fn a_part_states_its_work_cap_as_a_positive_integer() {
        let a = admit(" :max-work-units 340023768").expect("a positive cap admits");
        let budget = &a.draft.input().parts[0].fidelity.error_budget;
        assert_eq!(budget.max_work_units, Some(340_023_768));
        for bad in ["0", "-1", "1.5e9"] {
            let why = admit(&format!(" :max-work-units {bad}"))
                .err()
                .unwrap()
                .what;
            assert!(
                why.contains(":max-work-units is a positive integer"),
                "{bad}: {why}"
            );
        }
    }

    #[test]
    fn a_pid_controller_admits_round_trips_and_refuses_by_name() {
        let law = "(pid :kp 72N/m :ki 36N/m/s :kd 38.4N*s/m :setpoint 0.05m)";
        let form = |sensor: &str, law: &str| {
            format!(
                "(controller \"servo\" :sensor ({sensor}) :actuator (\"rotor\" \"mechanics\") \
                 :sample-rate 16Hz :law {law})"
            )
        };
        let a1 = with_cell(&form("\"rotor\" \"position\"", law), &[]).unwrap();
        let input = a1.draft.input();
        let rotor = input
            .parts
            .iter()
            .find(|p| p.name == "rotor")
            .unwrap()
            .entity;
        let q = QtyAny::new;
        let expected = ControllerDecl {
            name: "servo".to_owned(),
            sensor_ports: vec![(rotor, "position".to_owned())],
            actuator_port: (rotor, "mechanics".to_owned()),
            sample_rate: q(16.0, FREQUENCY),
            law: ControllerLaw::Pid {
                kp: q(72.0, Dims([0, 1, -2, 0, 0, 0])),
                ki: q(36.0, Dims([0, 1, -3, 0, 0, 0])),
                kd: q(38.4, Dims([0, 1, -1, 0, 0, 0])),
                setpoint: q(0.05, LENGTH),
            },
        };
        assert_eq!(input.controllers, std::slice::from_ref(&expected));
        let a2 = admit_assembly_source(&a1.canonical_source, &PackCatalog::default()).unwrap();
        assert_eq!(a2.draft.input().controllers, [expected]);

        let refused = |forms: &str| with_cell(forms, &[]).err().unwrap().what;
        for (sensor, law, named) in [
            (
                "\"rotor\" \"position\"",
                "(table)",
                "law `table` does not parse",
            ),
            ("\"nowhere\" \"position\"", law, "unknown part `nowhere`"),
            ("\"rotor\"", law, ":sensor is (\"part\" \"port\")"),
            (
                "\"rotor\" \"position\"",
                "(pid :kp 72N/m :ki 36N/m/s :kd 38.4N*s/m)",
                "missing `:setpoint`",
            ),
        ] {
            let why = refused(&form(sensor, law));
            assert!(why.contains(named), "{named}: {why}");
        }
    }

    #[test]
    fn a_lookup_controller_round_trips_and_refuses_invalid_breakpoints_by_name() {
        let form = |law: &str| {
            format!(
                "(controller \"schedule\" :sensor (\"rotor\" \"position\") \
                 :actuator (\"rotor\" \"mechanics\") :sample-rate 16Hz :law {law})"
            )
        };
        let a = with_cell(&form("(lookup-table (-10mm 2N) (0m 0N) (20mm -3N))"), &[]).unwrap();
        let expected = ControllerLaw::LookupTable {
            breakpoints: vec![
                (QtyAny::new(-0.01, LENGTH), QtyAny::new(2.0, FORCE)),
                (QtyAny::new(0.0, LENGTH), QtyAny::new(0.0, FORCE)),
                (QtyAny::new(0.02, LENGTH), QtyAny::new(-3.0, FORCE)),
            ],
        };
        assert_eq!(a.draft.input().controllers[0].law, expected);
        let packs = PackCatalog::default();
        let canonical = admit_assembly_source(&a.canonical_source, &packs).unwrap();
        assert_eq!(
            canonical.draft.input().controllers,
            a.draft.input().controllers
        );
        let ast = crate::sexpr::parse(std::str::from_utf8(&a.canonical_source).unwrap()).unwrap();
        let json = crate::json::print_checked(&ast).unwrap();
        let from_json = admit_assembly_source(json.as_bytes(), &packs).unwrap();
        assert_eq!(
            from_json.draft.input().controllers,
            a.draft.input().controllers
        );
        assert_eq!(from_json.source_hash, a.source_hash);

        for (law, named) in [
            ("(lookup-table)", "at least 2 breakpoints"),
            ("(lookup-table (0m 0N))", "at least 2 breakpoints"),
            ("(lookup-table (0m) (1m 1N))", "breakpoint 0 must pair"),
            (
                "(lookup-table (0m 0N 3N) (1m 1N))",
                "breakpoint 0 must pair",
            ),
            ("(lookup-table (0 0N) (1m 1N))", "breakpoint 0 input"),
            ("(lookup-table (0m 0) (1m 1N))", "breakpoint 0 output"),
            ("(lookup-table (0m 0N) (1s 1N))", "breakpoints[1].x"),
            ("(lookup-table (0m 0N) (1m 1K))", "breakpoints[1].y"),
            ("(lookup-table (0m 0N) (0m 1N))", "strictly increasing"),
            ("(lookup-table (1m 0N) (0m 1N))", "strictly increasing"),
        ] {
            let refusal = with_cell(&form(law), &[]).err().unwrap();
            assert!(refusal.what.contains(named), "{law}: {}", refusal.what);
        }
    }

    #[test]
    fn memory_keys_temperature_sources_and_interface_sources_refuse_by_name() {
        let refused = |forms: &str| with_cell(forms, &[]).err().unwrap().what;
        let route = "(interface \"route\" :kind heat-route :a \"rotor\" :b \"cell\" :fraction 0.7";
        for row in [
            "displacement-0-w 0m | no :memory key `displacement-0-w`",
            "displacement-01-x 0m | no :memory key `displacement-01-x`",
            "displacement-Eq-x 0m | no :memory key `displacement-Eq-x`",
            "displacement-0-x 0.1s | displacement-0-x has wrong SI dimensions",
            "displacement-0-x 0m displacement-0-x 0m | repeats `displacement-0-x`",
            "displacement-0-x 0m | :memory needs a mechanical contact",
        ] {
            let (memory, named) = row.split_once(" | ").unwrap();
            let why = refused(&format!("{route} :memory ({memory}))"));
            assert!(why.contains(named), "{memory}: {why}");
        }
        let warm =
            "(interface \"warm\" :kind temperature-source :a \"rotor\" :b \"cell\" :card \"x\")";
        let (why, bare) = (refused(warm), "a temperature source takes no card or state");
        assert!(why.contains(bare), "{why}");
        for row in [
            ":part \"rotor\" :interface \"x\" | names one :part or one :interface",
            " | names one :part or one :interface",
            ":interface \"nowhere\" | unknown interface",
        ] {
            let (n, named) = row.split_once(" | ").unwrap();
            let source = format!("(source \"s\" {n} :port \"p\" :history (constant 1N))");
            let why = refused(&source);
            assert!(why.contains(named), "{n}: {why}");
        }
    }

    #[test]
    fn shear_film_names_its_fluid_gap_and_query_point_and_no_card() {
        // Any material card shows the binding; the lowering reads its viscosity.
        let bytes: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"
        );
        let film = |extra: &str| {
            let pad = "(part \"pad\" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m) \
                 :physics (mechanics) :fidelity lumped)";
            let film = "(interface \"film\" :kind shear-film :a \"rotor\" :b \"pad\" \
                 :fluid \"aluminum-pure-nbs-c447\" :gap 0.0001m";
            let at = ":fluid-at (T 313.15K phase-liquid 1)";
            admit_with(
                &format!(") {pad} {film} {at} :area 0.01m^2{extra}"),
                &[bytes],
            )
        };
        let a = film("").expect("a shear film admits with its fluid");
        let kind = &a.draft.input().interfaces[0].kind;
        let DraftInterfaceKind::ShearFilm { third_body, state } = kind else {
            panic!("{kind:?}")
        };
        let fluid = a.card_store.material(&third_body.material_card).unwrap();
        assert_eq!(fluid.id().chemistry, "aluminum-pure-nbs-c447");
        assert_eq!(third_body.film_thickness, QtyAny::new(0.0001, LENGTH));
        let key = |name, value, dims| (ParameterKey::new(name, dims), QtyAny::new(value, dims));
        let t = key("T", 313.15, TEMPERATURE);
        let liquid = key("phase-liquid", 1.0, Dims::NONE);
        assert_eq!(third_body.query_point, vec![t, liquid]);
        assert_eq!(state, &vec![key("area", 0.01, AREA)]);
        let why = film(" :card \"x\"").err().unwrap().what;
        assert!(why.contains("a film's one card is its fluid"), "{why}");
    }

    #[test]
    fn envelope_clauses_bind_uncertainty_and_refuse_non_box_or_bad_targets() {
        let with = |extra: &str| {
            admit(&format!(
                ") (part \"c\" :kind solid :geometry (cylinder 0.02m 0.05m) :physics (thermal) :fidelity lumped) \
                 (source \"h\" :part \"rotor\" :port \"thermal\" :history (constant 10W)) {extra} \
                 (probe \"tp\" :kind thermocouple :target \"rotor\" :sample-rate 1000Hz"
            ))
        };
        let ok = with(
            "(envelope geometry :part \"rotor\" :axis lx :half-width 0.001m :source \"ISO 2768-m\") \
             (envelope product-tolerance :property \"thermal-conductivity\") \
             (envelope boundary-conditions :target \"h\" :half-width 0.5W :source \"PSU 5%\") \
             (envelope measurement :probe \"tp\" :half-width 0.05K :source \"SPRT\") \
             (envelope model-form :probe \"tp\" :half-width 0.1K :source \"Biot<0.01\")",
        )
        .unwrap();
        assert_eq!(
            (
                ok.draft.input().parts[0].uncertainty.len(),
                ok.envelopes.boundary_conditions.len()
            ),
            (1, 1)
        );
        assert!(
            ok.envelopes
                .product_tolerances
                .contains("thermal_conductivity")
        );
        let chk = |bad: &str, needle: &str| {
            let e = with(bad).err().unwrap();
            assert!(e.what.contains(needle), "`{}` missing `{needle}`", e.what);
        };
        chk(
            "(envelope product-tolerance :property \"thermal-conductivity\") \
             (envelope product-tolerance :property \"thermal_conductivity\")",
            "duplicate property",
        );
        chk("(envelope product-tolerance :property \" \")", "invalid");
        chk(
            "(envelope geometry :part \"c\" :axis lx :half-width 0.001m :source \"s\")",
            "cylinder",
        );
        chk(
            "(envelope geometry :part \"rotor\" :axis lx :half-width 0.1m :source \"s\")",
            "< nominal",
        );
        chk(
            "(envelope boundary-conditions :target \"h\" :half-width 1K :source \"s\")",
            "dims do not match",
        );
        chk(
            "(envelope model-form :probe \"tp\" :half-width 0K :source \"s\")",
            "invalid :half-width",
        );
        chk(
            "(envelope measurement :probe \"missing\" :half-width 0.1K :source \"s\")",
            "unknown probe",
        );
        chk(
            "(envelope measurement :probe \"tp\" :half-width 0.1K :source \" \")",
            "non-empty :source",
        );
        let cov =
            with("(envelope model-form :probe \"tp\" :covered-by-source \"NIST SP 260-175\")")
                .unwrap();
        assert!(cov.envelopes.model_form[0].half_width.is_none());
        chk(
            "(envelope model-form :probe \"tp\" :covered-by-source \"s\" :half-width 0.1K)",
            "cannot be combined",
        );
        chk(
            "(envelope model-form :probe \"tp\" :covered-by-source \" \")",
            "non-empty :covered-by-source",
        );
        chk(
            "(envelope measurement :probe \"tp\" :covered-by-source \"s\")",
            "rejects unknown keyword `:covered-by-source`",
        );

        let cyl_and_modal = with(
            "(envelope geometry :part \"c\" :axis radius :half-width 0.001m :source \"ISO 2768-m\") \
             (envelope geometry :part \"c\" :axis height :half-width 0.002m :source \"ISO 2768-m\") \
             (envelope boundary-conditions :target \"environment.ambient-pressure\" :half-width 500Pa :source \"barometer\") \
             (envelope boundary-conditions :target \"environment.ambient-temp\" :half-width 1K :source \"PRT\") \
             (envelope model-form :probe \"modal.frequency_hz\" :half-width 0.05Hz :source \"ideal-gas\") \
             (envelope measurement :probe \"modal.frequency_hz\" :half-width 0.02Hz :source \"tach\")",
        )
        .unwrap();
        assert_eq!(
            (
                cyl_and_modal.draft.input().parts[1].uncertainty.len(),
                cyl_and_modal.envelopes.boundary_conditions.len(),
                cyl_and_modal.envelopes.model_form.len(),
                cyl_and_modal.envelopes.measurement.len(),
            ),
            (2, 2, 1, 1)
        );
        chk(
            "(envelope geometry :part \"rotor\" :axis radius :half-width 0.001m :source \"s\")",
            "requires cylinder, not `box`",
        );
        chk(
            "(envelope geometry :part \"c\" :axis radius :half-width 0.02m :source \"s\")",
            "< nominal",
        );
        chk(
            "(envelope boundary-conditions :target \"environment.ambient-pressure\" :half-width 1K :source \"s\")",
            "dims do not match pressure",
        );
        chk(
            "(envelope boundary-conditions :target \"environment.ambient-temp\" :half-width 500K :source \"s\")",
            "< nominal",
        );
    }

    #[test]
    fn part_query_at_and_one_d_field_fidelity_admit_and_refuse() {
        let b: &[u8] =
            include_bytes!("../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
        let slab = |e: &str, f: &str| {
            let s = format!(
                ") (part \"s\" :kind solid :geometry (box 0.0254m 0.25m 0.25m) :material \"eps-nist-srm1453-2013\" {e} :physics (thermal) :fidelity {f}"
            );
            admit_with(&s, &[b])
        };
        let ok = slab(
            ":query-at (mean-temperature 297.15K bulk-density 41kg/m^3 source-lot-srm1453 1)",
            "(one-d-field 1)",
        )
        .unwrap();
        let p = &ok.draft.input().parts[1];
        assert_eq!(p.fidelity.rungs, [FidelityRung::OneDField { cells: 1 }]);
        assert_eq!(p.materials[0].query_point.len(), 3);
        for (e, f, n) in [
            (":query-at (T 300K) :query-temp 300K", "lumped", "not both"),
            (":query-at (T)", "lumped", "pairs keys"),
            (":query-at (T 300K)", "(one-d-field 0)", "(one-d-field 0)"),
            (":query-at (T 300K)", "modal", "`modal`"),
            (
                ":query-at (T 300K)",
                "(finite-element :order 0 :h-target 0.01m)",
                ":order in 1..=6",
            ),
            (
                ":query-at (T 300K)",
                "(finite-element :order 1 :h-target 1s)",
                "dimensions",
            ),
        ] {
            assert!(slab(e, f).err().unwrap().what.contains(n));
        }
        let fe = slab(
            ":query-at (mean-temperature 297.15K bulk-density 41kg/m^3 source-lot-srm1453 1)",
            "(finite-element :order 1 :h-target 0.012m)",
        )
        .unwrap();
        assert_eq!(
            fe.draft.input().parts[1].fidelity.rungs,
            [FidelityRung::FiniteElement {
                order: 1,
                h_target: QtyAny::new(0.012, LENGTH),
            }]
        );
        let lbm = slab(
            ":query-at (mean-temperature 297.15K bulk-density 41kg/m^3 source-lot-srm1453 1)",
            "(lattice-boltzmann :dx 0.005m)",
        )
        .unwrap();
        assert_eq!(
            lbm.draft.input().parts[1].fidelity.rungs,
            [FidelityRung::LatticeBoltzmann {
                dx: QtyAny::new(0.005, LENGTH),
            }]
        );
        assert!(
            slab(
                ":query-at (mean-temperature 297.15K bulk-density 41kg/m^3 source-lot-srm1453 1)",
                "(lattice-boltzmann :dx 0m)",
            )
            .is_err()
        );
        let reqs = admit(
            ") (requirement \"m\" :analysis modal :probe \"modal.frequency_hz\" :stat min :relation at-least :limit 1Hz) \
               (requirement \"h\" :analysis harmonic :probe \"harmonic.transfer_magnitude\" :stat max :relation at-most :limit 0.5s) \
               (requirement \"s\" :analysis stationary :probe \"stationary.state.x\" :stat final :relation at-least :limit -1m",
        )
        .unwrap();
        assert_eq!(reqs.requirements.len(), 3);
        assert!(admit(") (requirement \"b\" :analysis bogus :probe \"modal.frequency_hz\" :stat min :relation at-least :limit 1Hz").is_err());
        assert!(admit(") (requirement \"b\" :analysis modal :probe \"mass_pos\" :stat min :relation at-least :limit 1Hz").is_err());
    }

    const VALID_TENSIONED_DISK: &str = "(tensioned-disk :radius 0.1778m :thickness 0.00025m \
:tension 2500N/m :radial-intervals 8 :azimuths 24)";

    fn admit_drum_head(geom: &str, fid: &str) -> Result<AdmittedAssembly, SolveRefusal> {
        let steel: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[steel]).unwrap();
        let src = format!(
            "(assembly \"drum_head\" (version 1) (units \"SI\") (seed 0x1) \
             (versions (constellation \"2026-07\") (workspace \"test\")) \
             (budget (wall 60s) (mem 64MiB)) \
             (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
             (reference-state assembled) (environment earth-lab-air) \
             (time-plan :horizon 0.01s :dt 0.0001s :sample-rate 10000Hz) \
             (part \"head\" :kind shell :geometry {geom} \
              :material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K \
              :physics (mechanics) :fidelity {fid}))"
        );
        admit_assembly_source(src.as_bytes(), &packs)
    }

    #[test]
    fn shell_modal_tensioned_disk_admits_roundtrips_and_pins_missing_lowering() {
        let steel: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[steel]).unwrap();
        let ok = admit_drum_head(VALID_TENSIONED_DISK, "(modal 12)").unwrap();
        let part = &ok.draft.input().parts[0];
        assert_eq!(part.kind, DraftPartKind::Shell);
        assert_eq!(
            part.fidelity.rungs,
            [FidelityRung::Modal { mode_count: 12 }]
        );
        assert_eq!(
            part.geometry,
            DraftGeometrySource::TensionedDisk(TensionedDiskGenerator {
                radius: QtyAny::new(0.1778, LENGTH),
                thickness: QtyAny::new(0.00025, LENGTH),
                tension: QtyAny::new(2500.0, SURFACE_TENSION),
                radial_intervals: 8,
                azimuths: 24,
            })
        );
        // Round-trip through canonical s-expr and isomorphic JSON preserves geometry & modal rung.
        let ast = crate::sexpr::parse(std::str::from_utf8(&ok.canonical_source).unwrap()).unwrap();
        let json = crate::json::print_checked(&ast).unwrap();
        for src in [ok.canonical_source.as_slice(), json.as_bytes()] {
            let again = admit_assembly_source(src, &packs).unwrap();
            assert_eq!(again.draft.input().parts[0].geometry, part.geometry);
            assert_eq!(
                again.draft.input().parts[0].fidelity.rungs,
                part.fidelity.rungs
            );
        }
        // Condition 2: lowering refuses by name until .11.9.2 registers (Shell, {Mechanics}, Modal).
        let low_err = fs_system::LoweringRegistry::with_kernel_defaults()
            .lower(&ok.draft, &ok.card_store)
            .err()
            .expect("expected MissingPartConstructor refusal");
        let msg = low_err.to_string();
        assert!(
            matches!(
                low_err,
                fs_system::LoweringError::MissingPartConstructor {
                    ref part,
                    kind: DraftPartKind::Shell,
                    ref tried_rungs,
                    ..
                } if part == "head"
                    && tried_rungs == &[fs_system::lowering::FidelityRungKind::Modal]
            ),
            "unexpected lowering error: {msg}"
        );
        for tok in ["head", "shell", "mechanics", "modal"] {
            assert!(msg.contains(tok), "missing `{tok}` in `{msg}`");
        }
    }

    #[test]
    fn shell_modal_tensioned_disk_refuses_invalid_inputs() {
        for (g, f, needle) in [
            (
                "(tensioned-disk :radius 0.17m :thickness 0.00025m :tension 100N :radial-intervals 8 :azimuths 24)",
                "(modal 12)",
                "tensioned-disk.tension has wrong SI dimensions",
            ),
            (
                "(tensioned-disk :radius 0.17m :thickness 0.00025m :tension 100Pa :radial-intervals 8 :azimuths 24)",
                "(modal 12)",
                "tensioned-disk.tension has wrong SI dimensions",
            ),
            (
                "(tensioned-disk :thickness 0.00025m :tension 2500N/m :radial-intervals 8 :azimuths 24)",
                "(modal 12)",
                "missing `:radius`",
            ),
            (
                "(tensioned-disk :radius 0.17m :tension 2500N/m :radial-intervals 8 :azimuths 24)",
                "(modal 12)",
                "missing `:thickness`",
            ),
            (
                "(tensioned-disk :radius 0.17m :thickness 0.00025m :radial-intervals 8 :azimuths 24)",
                "(modal 12)",
                "missing `:tension`",
            ),
            (
                "(tensioned-disk :radius 0.17m :thickness 0.00025m :tension 2500N/m :azimuths 24)",
                "(modal 12)",
                "missing `:radial-intervals`",
            ),
            (
                "(tensioned-disk :radius 0.17m :thickness 0.00025m :tension 2500N/m :radial-intervals 8)",
                "(modal 12)",
                "missing `:azimuths`",
            ),
            (
                "(tensioned-disk :radius 0.17m :thickness 0.00025m :tension 0N/m :radial-intervals 8 :azimuths 24)",
                "(modal 12)",
                "tensioned_disk.tension",
            ),
            (
                "(tensioned-disk :radius 0.17m :thickness 0.00025m :tension 2500N/m :radial-intervals 0 :azimuths 24)",
                "(modal 12)",
                ":radial-intervals requires a positive integer",
            ),
            (
                "(tensioned-disk :radius 0.17m :thickness 0.00025m :tension 2500N/m :radial-intervals 8 :azimuths 2)",
                "(modal 12)",
                "azimuths must be at least 3",
            ),
            (VALID_TENSIONED_DISK, "(modal)", "mode_count"),
            (VALID_TENSIONED_DISK, "(modal 0)", "positive mode_count"),
            (VALID_TENSIONED_DISK, "(modal -3)", "positive mode_count"),
            (VALID_TENSIONED_DISK, "(modal 1.5)", "integer mode_count"),
            (VALID_TENSIONED_DISK, "modal", "`modal`"),
        ] {
            let err = admit_drum_head(g, f)
                .err()
                .unwrap_or_else(|| panic!("expected err for {g} / {f}"));
            assert!(
                err.what.contains(needle),
                "got `{}` expected `{needle}`",
                err.what
            );
        }
    }

    #[test]
    fn hertz_contact_station_admits_roundtrips_and_refuses() {
        let s: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[s]).unwrap();
        let m =
            ":material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K :physics (mechanics)";
        let run = |k: &str, ex: &str| {
            let src = format!(
                "(assembly \"s\" (version 1) (units \"SI\") (seed 0x1) \
                 (versions (constellation \"2026-07\") (workspace \"t\")) \
                 (budget (wall 60s) (mem 64MiB)) \
                 (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
                 (reference-state assembled) (environment earth-lab-air) \
                 (time-plan :horizon 0.01s :dt 0.0001s :sample-rate 10000Hz) \
                 (part \"st\" :kind rigid-body :geometry (sphere 0.005m) {m} :fidelity lumped) \
                 (part \"hd\" :kind shell :geometry {VALID_TENSIONED_DISK} {m} :fidelity (modal 3)) \
                 (interface \"hit\" :kind {k} :a \"st\" :b \"hd\" {ex}))"
            );
            admit_assembly_source(src.as_bytes(), &packs)
        };
        let f = ":maximum-force 10000N :maximum-penetration 0.01m";
        let st = format!("{f} :station-x 0.06m :station-y -0.02m");
        let ok = run("hertz-contact", &st).unwrap();
        let txt = std::str::from_utf8(&ok.canonical_source).unwrap();
        let ast = crate::sexpr::parse(txt).unwrap();
        let js = crate::json::print_checked(&ast).unwrap();
        for b in [ok.canonical_source.as_slice(), js.as_bytes()] {
            let a = admit_assembly_source(b, &packs).unwrap();
            let DraftInterfaceKind::HertzContact { state } = &a.draft.input().interfaces[0].kind
            else {
                panic!()
            };
            let v = |k| state.iter().find(|(p, _)| p.name == k).unwrap().1;
            assert_eq!(v("station_x"), QtyAny::new(0.06, LENGTH));
            assert_eq!(v("station_y"), QtyAny::new(-0.02, LENGTH));
        }
        for (k, ex, w) in [
            ("hertz-contact", ":station-x 0.06m", "pair required"),
            ("hertz-contact", ":station-y 0.02m", "pair required"),
            ("hertz-contact", ":station-x 1N :station-y 0m", "wrong SI"),
            ("hertz-contact", ":force-tolerance 0N", "strictly"),
            ("piston-face", ":station-x 0.06m", "needs a hertz contact"),
        ] {
            let arg = if k == "piston-face" {
                ex.into()
            } else {
                format!("{f} {ex}")
            };
            assert!(run(k, &arg).err().unwrap().what.contains(w));
        }
    }

    #[test]
    fn rope_admits_its_card_and_state_roundtrips_and_refuses() {
        let s: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let r: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[s, r]).unwrap();
        let m =
            ":material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K :physics (mechanics)";
        let run = |ex: &str| {
            let src = format!(
                "(assembly \"r\" (version 1) (units \"SI\") (seed 0x1) \
                 (versions (constellation \"2026-07\") (workspace \"t\")) \
                 (budget (wall 60s) (mem 64MiB)) \
                 (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
                 (reference-state assembled) (environment earth-lab-air) \
                 (time-plan :horizon 0.01s :dt 0.0001s :sample-rate 10000Hz) \
                 (part \"st\" :kind rigid-body :geometry (sphere 0.005m) {m} :fidelity lumped) \
                 (part \"hd\" :kind shell :geometry {VALID_TENSIONED_DISK} {m} \
                 :fidelity (modal 3)) (interface \"rope\" :a \"st\" :b \"hd\" {ex}))"
            );
            admit_assembly_source(src.as_bytes(), &packs)
        };
        let keys = [
            ":kind rope",
            ":material \"wire-rope-6x19m-fc\"",
            ":diameter 0.003m",
            ":length 0.95m",
            ":maximum-force 4890N",
            ":point (0m 0m 0.025m)",
            ":normal (0 0 1)",
        ];
        let all = keys.join(" ");
        let ok = run(&all).unwrap();
        let ast = crate::sexpr::parse(std::str::from_utf8(&ok.canonical_source).unwrap()).unwrap();
        let js = crate::json::print_checked(&ast).unwrap();
        for b in [ok.canonical_source.as_slice(), js.as_bytes()] {
            let a = admit_assembly_source(b, &packs).unwrap();
            let DraftInterfaceKind::Rope { rope, state } = &a.draft.input().interfaces[0].kind
            else {
                panic!()
            };
            // The card is read at 293.15 K when no :query-temp is declared.
            let key = ParameterKey::new("T", TEMPERATURE);
            let t = QtyAny::new(293.15, TEMPERATURE);
            assert_eq!(rope.query_point, [(key, t)]);
            let v = |k| state.iter().find(|(p, _)| p.name == k).unwrap().1;
            assert_eq!(v("diameter"), QtyAny::new(0.003, LENGTH));
            assert_eq!(v("length"), QtyAny::new(0.95, LENGTH));
            assert_eq!(v("maximum_force"), QtyAny::new(4890.0, FORCE));
            assert_eq!(v("point_z"), QtyAny::new(0.025, LENGTH));
            assert_eq!(v("normal_z"), QtyAny::dimensionless(1.0));
        }
        let without = |i: usize| {
            let rest = keys.iter().enumerate().filter(|&(j, _)| j != i);
            rest.map(|(_, k)| *k).collect::<Vec<_>>().join(" ")
        };
        for (ex, w) in [
            (without(1), "missing `:material`"),
            (without(2), "missing `:diameter`"),
            (without(4), "a rope needs 'maximum_force'"),
            (without(6), "a rope needs 'normal_x'"),
            (all.replace("wire", "hemp"), "card `hemp-rope-6x19m-fc`"),
            (all.replace("0.95m", "-0.95m"), "strictly positive"),
            (format!("{all} :card \"x\""), "a rope takes no :card"),
            (format!("{all} :tip-radius 1mm"), "needs a hertz contact"),
            (format!("{all} :force-tolerance 1N"), "needs a hertz"),
            (format!(":kind piston-face {}", keys[2]), "needs a rope"),
        ] {
            let got = run(&ex).err().unwrap().what;
            assert!(got.contains(w), "got `{got}` expected `{w}`");
        }
    }

    #[test]
    fn microphone_probe_admits_roundtrips_and_refuses() {
        let s: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[s]).unwrap();
        let run = |pr: &str| {
            let src = format!(
                "(assembly \"m\" (version 1) (units \"SI\") (seed 0x1) \
                 (versions (constellation \"2026-07\") (workspace \"t\")) \
                 (budget (wall 60s) (mem 64MiB)) \
                 (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
                 (reference-state assembled) \
                 (environment :ambient-temp 293.15K :ambient-pressure 101325Pa :relative-humidity 0) \
                 (time-plan :horizon 0.01s :dt 0.0001s :sample-rate 10000Hz) \
                 (part \"hd\" :kind shell :geometry {VALID_TENSIONED_DISK} \
                   :material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K :physics (mechanics) :fidelity (modal 3)) \
                 {pr})"
            );
            admit_assembly_source(src.as_bytes(), &packs)
        };
        let ok = run("(probe \"mic\" :kind microphone :target \"hd\" :position (0.08m 0.05m 0.35m) :pattern omnidirectional :sample-rate 48000Hz)").unwrap();
        let ast = crate::sexpr::parse(std::str::from_utf8(&ok.canonical_source).unwrap()).unwrap();
        let js = crate::json::print_checked(&ast).unwrap();
        for b in [ok.canonical_source.as_slice(), js.as_bytes()] {
            let a = admit_assembly_source(b, &packs).unwrap();
            assert_eq!(
                a.draft.input().environment.relative_humidity.to_bits(),
                0.0_f64.to_bits()
            );
            let ProbeKind::Microphone {
                target,
                position,
                pattern,
                ..
            } = &a.draft.input().probes[0].kind
            else {
                panic!()
            };
            assert_eq!(*target, a.draft.input().parts[0].entity);
            assert_eq!(position[2], QtyAny::new(0.35, LENGTH));
            assert_eq!(*pattern, MicrophonePattern::Omnidirectional);
        }
        for (pr, w) in [
            (
                "(probe \"m\" :kind microphone :position (0m 0m 0.5m) :sample-rate 48000Hz)",
                "missing `:target`",
            ),
            (
                "(probe \"m\" :kind microphone :target \"nope\" :position (0m 0m 0.5m) :sample-rate 48000Hz)",
                "unknown target",
            ),
            (
                "(probe \"m\" :kind microphone :target \"hd\" :position (0m 0m 0.5m) :pattern laser :sample-rate 48000Hz)",
                "unknown microphone pattern",
            ),
            (
                "(probe \"m\" :kind microphone :target \"hd\" :position (0m 0m 1N) :sample-rate 48000Hz)",
                "dimension",
            ),
            (
                "(probe \"t\" :kind thermocouple :target \"hd\" :pattern cardioid :sample-rate 100Hz)",
                ":pattern requires :kind microphone",
            ),
        ] {
            assert!(run(pr).err().unwrap().what.contains(w));
        }
    }

    /// Two gears and a box, then `extra`; `CARD` in `extra` names the interface card.
    fn gear_pair_source(teeth: u32, extra: &str) -> (String, PackCatalog) {
        let bytes: &[u8] = include_bytes!("../../../examples/contact-pair/cold-hot.fsintpk");
        let packs = PackCatalog::from_raw_bytes(&[bytes]).unwrap();
        let gear = |name: &str, z: u32, more: &str| {
            format!(
                "(part \"{name}\" :kind rigid-body :geometry (gear :teeth {z} :module 0.002m \
                 :face-width 0.015m :pressure-angle 20deg{more}) \
                 :physics (mechanics) :fidelity lumped)"
            )
        };
        let src = format!(
            "(assembly \"gears\" (version 1) (units \"SI\") (seed 0x1) \
             (versions (constellation \"2026-07\") (workspace \"gm2\")) \
             (budget (wall 60s) (mem 64MiB)) \
             (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
             (reference-state unloaded) (environment earth-lab-air) \
             (time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz) {} {} \
             (part \"frame\" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m) \
             :physics (mechanics) :fidelity lumped) {})",
            gear("pinion", teeth, " :bore-radius 0.004m"),
            gear("wheel", 40, " :profile-shift 0.25 :bore-radius 0.006m"),
            extra.replace("CARD", &packs.interfaces()[0].card.to_hex()),
        );
        (src, packs)
    }

    const MESH: &str = "(gear-mesh \"m\" :driver \"pinion\" :driven \"wheel\" \
                        :pressure-angle 20deg :center-distance 0.0605m :backlash 0.00005m \
                        :card \"CARD\")";

    #[test]
    fn a_gear_pair_and_its_mesh_admit_with_the_parts_own_teeth() {
        let (src, packs) = gear_pair_source(20, MESH);
        let a = admit_assembly_source(src.as_bytes(), &packs).expect("a gear pair admits");
        let input = a.draft.input();
        let q = QtyAny::new;
        let DraftGeometrySource::Gear(pinion) = &input.parts[0].geometry else {
            panic!("pinion geometry {:?}", input.parts[0].geometry);
        };
        let angle = pinion.pressure_angle;
        assert_eq!(angle.dims, Dims::NONE);
        assert!(
            (angle.value - 20.0_f64.to_radians()).abs() <= 1.0e-15,
            "{angle:?}"
        );
        let gear = |teeth, profile_shift, bore| {
            DraftGeometrySource::Gear(GearGenerator {
                teeth,
                module: q(0.002, LENGTH),
                face_width: q(0.015, LENGTH),
                pressure_angle: angle,
                profile_shift,
                bore_radius: q(bore, LENGTH),
                tip_relief: None,
                tip_relief_start: None,
                profile_crowning: None,
            })
        };
        assert_eq!(input.parts[0].geometry, gear(20, 0.0, 0.004));
        assert_eq!(input.parts[1].geometry, gear(40, 0.25, 0.006));
        let want = GearMeshDecl {
            name: "m".to_owned(),
            driver: input.parts[0].entity,
            driven: input.parts[1].entity,
            teeth_driver: 20,
            teeth_driven: 40,
            pressure_angle: angle,
            center_distance: q(0.0605, LENGTH),
            backlash: Some(q(0.000_05, LENGTH)),
            mesh_card: Some(packs.interfaces()[0].card),
        };
        assert_eq!(input.gear_meshes, vec![want]);
        let entry = a
            .card_store
            .interface(&input.gear_meshes[0].mesh_card.unwrap())
            .unwrap();
        assert_eq!(entry.family, "involute-gear-mesh");
        let b = admit_assembly_source(&a.canonical_source, &packs).unwrap();
        assert_eq!(b.draft.input().gear_meshes, input.gear_meshes);
        assert_eq!(b.draft.input().parts, input.parts);
    }

    #[test]
    fn gear_and_gear_mesh_refusals_name_the_form_and_the_field() {
        let cases = [
            (
                20,
                MESH.replace("\"wheel\" :pressure", "\"frame\" :pressure"),
                "driven `frame` has no gear geometry",
            ),
            (
                20,
                MESH.replace(":driver \"pinion\"", ":driver \"crank\""),
                "unknown driver `crank`",
            ),
            (
                20,
                MESH.replace(":card \"CARD\"", ":card \"no-such-card\""),
                "card `no-such-card`",
            ),
            (
                20,
                MESH.replace("0.0605m", "20deg"),
                "gear-mesh.center-distance has wrong SI dimensions",
            ),
            (
                20,
                MESH.replace(":pressure-angle 20deg", ""),
                "missing `:pressure-angle`",
            ),
            (2, MESH.to_owned(), "gear requires at least 3 teeth"),
            (0, MESH.to_owned(), ":teeth requires a positive integer"),
        ];
        for (teeth, extra, want) in cases {
            let (src, packs) = gear_pair_source(teeth, &extra);
            let Err(refusal) = admit_assembly_source(src.as_bytes(), &packs) else {
                panic!("{want}: admitted");
            };
            assert!(refusal.what.contains(want), "{want}: {}", refusal.what);
        }
    }

    /// A balance box and a hairspring part, then `joint`, the balance staff's clause.
    fn balance_source(joint: &str) -> (String, PackCatalog) {
        let bytes: &[u8] = include_bytes!("../../../examples/contact-pair/cold-hot.fsintpk");
        let packs = PackCatalog::from_raw_bytes(&[bytes]).unwrap();
        let src = format!(
            "(assembly \"watch\" (version 1) (units \"SI\") (seed 0x1) \
             (versions (constellation \"2026-07\") (workspace \"sp1\")) \
             (budget (wall 60s) (mem 64MiB)) \
             (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
             (reference-state unloaded) (environment earth-lab-air) \
             (time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz) \
             (part \"balance\" :kind rigid-body :geometry (box 0.01m 0.01m 0.001m) \
             :physics (mechanics) :fidelity lumped) \
             (part \"hairspring\" :kind spring-beam :geometry (spiral-spring \
             :inner-radius 0.0005m :outer-radius 0.0025m :turns 12 \
             :blade-thickness 0.00005m :blade-height 0.0003m) \
             :physics (mechanics) :fidelity lumped) {joint})"
        );
        (src, packs)
    }

    const STAFF: &str = "(joint \"staff\" :kind revolute :parent root :child \"balance\" \
                         :axis (0.0 0.0 1.0) :spring \"hairspring\")";

    #[test]
    fn a_hairspring_mounted_by_its_staff_admits_with_its_declared_blade() {
        let (src, packs) = balance_source(STAFF);
        let a = admit_assembly_source(src.as_bytes(), &packs).expect("a balance on a hairspring");
        let input = a.draft.input();
        let q = QtyAny::new;
        let want = DraftGeometrySource::SpiralSpring(SpiralSpringGenerator {
            inner_radius: q(0.0005, LENGTH),
            outer_radius: q(0.0025, LENGTH),
            turns: 12.0,
            blade_thickness: q(0.000_05, LENGTH),
            blade_height: q(0.0003, LENGTH),
        });
        assert_eq!(input.parts[1].geometry, want);
        assert_eq!(input.parts[1].kind, DraftPartKind::SpringBeam);
        assert_eq!(input.joints[0].spring, Some(input.parts[1].entity));
        let b = admit_assembly_source(&a.canonical_source, &packs).unwrap();
        assert_eq!(b.draft.input().joints, input.joints);
        assert_eq!(b.draft.input().parts, input.parts);
    }

    #[test]
    fn spring_mount_refusals_name_the_joint_and_the_spring() {
        let second = "(part \"balance2\" :kind rigid-body :geometry (box 0.01m 0.01m 0.001m) \
                      :physics (mechanics) :fidelity lumped) \
                      (joint \"staff2\" :kind revolute :parent root :child \"balance2\" \
                      :axis (0.0 0.0 1.0) :spring \"hairspring\")";
        let to = |a: &str, b: &str| STAFF.replace(a, b);
        let cases = [
            (
                to(":spring \"hairspring\"", ":spring \"coil\""),
                "joint `staff` unknown spring `coil`",
            ),
            (
                to(":spring \"hairspring\"", ":spring \"balance\""),
                "joint spring must be a declared spring-beam part",
            ),
            (
                to(":kind revolute", ":kind prismatic"),
                "a prismatic joint mounts an axial spring, not a spiral one",
            ),
            (
                to(":kind revolute", ":kind fixed"),
                "only a revolute or prismatic joint mounts a spring",
            ),
            (
                format!("{STAFF} {second}"),
                "spring part is already mounted by another joint",
            ),
        ];
        for (joint, want) in cases {
            let (src, packs) = balance_source(&joint);
            let Err(refusal) = admit_assembly_source(src.as_bytes(), &packs) else {
                panic!("{want}: admitted");
            };
            assert!(refusal.what.contains(want), "{want}: {}", refusal.what);
        }
        let (src, packs) = balance_source(STAFF);
        let src = src.replace(" :turns 12", "");
        let Err(refusal) = admit_assembly_source(src.as_bytes(), &packs) else {
            panic!("a blade without its turns admitted");
        };
        assert!(
            refusal.what.contains("missing `:turns`"),
            "{}",
            refusal.what
        );
    }

    #[test]
    fn part_expansion_material_admits_layer_one_and_refuses_misuse() {
        let steel: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[steel]).unwrap();
        let make = |kind: &str, mat_clause: &str| {
            format!(
                "(assembly \"watch\" (version 1) (units \"SI\") (seed 0x1) \
                 (versions (constellation \"2026-07\") (workspace \"sp1\")) \
                 (budget (wall 60s) (mem 64MiB)) \
                 (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
                 (reference-state unloaded) (environment earth-lab-air) \
                 (time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz) \
                 (part \"balance\" :kind {kind} :geometry (box 0.01m 0.01m 0.001m) \
                 {mat_clause} :physics (mechanics) :fidelity lumped))"
            )
        };
        let with_at = make(
            "rigid-body",
            ":material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K \
             :expansion-material \"steel-music-wire-ligo-p1400229\" \
             :expansion-query-at (temperature 275K source-pressure-known 0)",
        );
        let a = admit_assembly_source(with_at.as_bytes(), &packs).expect("expansion-query-at");
        assert_eq!(a.draft.input().parts[0].materials.len(), 2);
        assert_eq!(a.draft.input().parts[0].materials[1].layer, Some(1));
        assert_eq!(a.draft.input().parts[0].materials[1].query_point.len(), 2);
        let rt = admit_assembly_source(&a.canonical_source, &packs).unwrap();
        assert_eq!(
            rt.draft.input().parts[0].materials,
            a.draft.input().parts[0].materials
        );
        let with_temp = make(
            "rigid-body",
            ":material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K \
             :expansion-material \"steel-music-wire-ligo-p1400229\" \
             :expansion-query-temp 275K",
        );
        let b = admit_assembly_source(with_temp.as_bytes(), &packs).expect("expansion-query-temp");
        assert_eq!(b.draft.input().parts[0].materials[1].layer, Some(1));
        assert_eq!(
            b.draft.input().parts[0].materials[1].query_point,
            vec![(
                ParameterKey::new("T", TEMPERATURE),
                QtyAny::new(275.0, TEMPERATURE),
            )]
        );
        let bad_cases = [
            (
                make(
                    "rigid-body",
                    ":material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K \
                     :expansion-material \"steel-music-wire-ligo-p1400229\"",
                ),
                "requires :expansion-query-at or :expansion-query-temp",
            ),
            (
                make(
                    "rigid-body",
                    ":material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K \
                     :expansion-material \"steel-music-wire-ligo-p1400229\" \
                     :expansion-query-at (temperature 275K) :expansion-query-temp 275K",
                ),
                "use :expansion-query-at or :expansion-query-temp, not both",
            ),
            (
                make(
                    "rigid-body",
                    ":material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K \
                     :expansion-query-temp 275K",
                ),
                "require :expansion-material",
            ),
            (
                make(
                    "rigid-body",
                    ":expansion-material \"steel-music-wire-ligo-p1400229\" \
                     :expansion-query-temp 275K",
                ),
                ":expansion-material requires :material",
            ),
            (
                make(
                    "solid",
                    ":material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K \
                     :expansion-material \"steel-music-wire-ligo-p1400229\" \
                     :expansion-query-temp 275K",
                ),
                "rigid-body and spring-beam parts only",
            ),
        ];
        for (src, want) in bad_cases {
            let Err(refusal) = admit_assembly_source(src.as_bytes(), &packs) else {
                panic!("{want}: admitted");
            };
            assert!(refusal.what.contains(want), "{want}: {}", refusal.what);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn anchor_escapement_interface_admits_roundtrips_and_refuses_non_contact() {
        use fs_blake3::hash_bytes;
        use fs_evidence::ValidityDomain;
        use fs_matdb::{
            ClaimSet, InterpolationPolicy, MaterialStateId, NormalizedInterfacePack,
            NormalizedPack, ObservationDataset, PropertyClaim, PropertyKey, PropertyValue,
            Provenance, SurfaceSpec, SystemContext, UncertaintyModel,
        };

        let mut claims = ClaimSet::new();
        let obs = claims
            .register_observation(ObservationDataset {
                specimen: "bougoffa-pin".into(),
                method: "pin-on-disc".into(),
                artifact: hash_bytes(b"bougoffa-obs"),
                caveats: "test".into(),
                provenance: Provenance {
                    source: "test".into(),
                    license: "CC-BY-4.0".into(),
                    artifact: None,
                },
            })
            .unwrap();
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new("kinetic-friction-coefficient", Dims::NONE),
                value: PropertyValue::Scalar {
                    value: 0.24,
                    dims: Dims::NONE,
                },
                validity: ValidityDomain::unconstrained().with("T", 323.15, 323.15),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![obs],
                provenance: Provenance {
                    source: "test".into(),
                    license: "CC-BY-4.0".into(),
                    artifact: None,
                },
            })
            .unwrap();
        let surf = |chem: &str| SurfaceSpec {
            material: MaterialStateId {
                chemistry: chem.into(),
                phase: "wrought".into(),
                process: "hardened".into(),
                revision: 0,
            },
            texture_frame: "disc".into(),
        };
        let pack = NormalizedInterfacePack::new(
            surf("100Cr6"),
            surf("CuZn37Pb2"),
            SystemContext {
                medium: "oil".into(),
                third_body: Some("neutral-100".into()),
                environment: "oil-bath".into(),
                history: "run-in".into(),
            },
            NormalizedPack::new(
                "steel-brass-oil",
                "test-compiler",
                hash_bytes(b"steel-brass-oil"),
                "CC-BY-4.0",
                claims,
                Vec::new(),
                Vec::new(),
            )
            .unwrap(),
        )
        .unwrap();
        let card_hex = pack.card().content_hash().to_hex();
        let raw_bytes = pack.to_bytes();
        let packs = PackCatalog::from_raw_bytes(&[raw_bytes.as_slice()]).unwrap();
        let src = format!(
            r#"(assembly "esc_codec" (version 1) (units "SI") (seed 0x48)
  (versions (constellation "2026-07") (workspace "test-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 0.1s :dt 0.001s :sample-rate 1000Hz)
  (part "frame" :kind driven-body :geometry (box 0.02m 0.02m 0.002m)
    :physics (mechanics) :fidelity lumped)
  (part "balance" :kind rigid-body :geometry (box 0.01m 0.01m 0.001m)
    :physics (mechanics) :fidelity lumped)
  (interface "esc" :kind mechanical-contact :a "frame" :b "balance"
    :card "{card_hex}" :family "anchor-escapement" :accept-substitute "parser fixture"
    :query-at (T 323.15K)
    :unlock-start -0.15rad :unlock-end -0.05rad
    :impulse-start -0.05rad :impulse-end 0.25rad
    :pallet-lift-angle 0.45rad :draw-angle 0.15rad :gear-ratio 0.5)
  (source "mainspring" :interface "esc" :port "escape" :history (constant 1.0e-5N*m)))"#
        );
        let a = admit_assembly_source(src.as_bytes(), &packs).expect("escapement admits");
        let again = admit_assembly_source(&a.canonical_source, &packs).unwrap();
        let ast = crate::sexpr::parse(std::str::from_utf8(&a.canonical_source).unwrap()).unwrap();
        let json = crate::json::print_checked(&ast).unwrap();
        let from_json = admit_assembly_source(json.as_bytes(), &packs).unwrap();
        for b in [again, from_json] {
            assert_eq!(b.draft.input().interfaces, a.draft.input().interfaces);
        }
        for flag in [
            ":unlock-start -0.15rad",
            ":unlock-end -0.05rad",
            ":impulse-start -0.05rad",
            ":impulse-end 0.25rad",
            ":pallet-lift-angle 0.45rad",
            ":draw-angle 0.15rad",
            ":gear-ratio 0.5",
        ] {
            let bad = format!(
                r#"(assembly "bad" (version 1) (units "SI") (seed 0x1)
  (versions (constellation "2026-07") (workspace "test-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 0.1s :dt 0.001s :sample-rate 1000Hz)
  (part "frame" :kind driven-body :geometry (box 0.02m 0.02m 0.002m)
    :physics (mechanics) :fidelity lumped)
  (part "balance" :kind rigid-body :geometry (box 0.01m 0.01m 0.001m)
    :physics (mechanics) :fidelity lumped)
  (interface "hr" :kind heat-route :a "frame" :b "balance" :fraction 0.5 {flag}))"#
            );
            let err = admit_assembly_source(bad.as_bytes(), &packs)
                .err()
                .expect("expected refusal");
            assert!(
                err.what.contains("needs a mechanical contact"),
                "expected refusal for {flag}, got: {}",
                err.what
            );
        }
    }

    #[test]
    fn precision_and_fidelity_ladder_round_trip_and_refusals() {
        let packs = PackCatalog::default();
        let plain = admit("").unwrap();
        assert_eq!(plain.precision, BlockPrecision::F64);
        assert_eq!(plain.draft.input().parts[0].fidelity.rungs.len(), 1);

        let src_base = std::str::from_utf8(&plain.canonical_source).unwrap();
        for (tok, want) in [
            ("f64", BlockPrecision::F64),
            ("f32", BlockPrecision::F32),
            ("mixed", BlockPrecision::Mixed),
        ] {
            let s = src_base.replace("(seed 0x1)", &format!("(seed 0x1) (precision {tok})"));
            let a = admit_assembly_source(s.as_bytes(), &packs).expect(tok);
            assert_eq!(a.precision, want);
        }

        let ladder_src = src_base.replace(
            ":fidelity lumped",
            ":fidelity (ladder (reduced-order 1) (modal 1) (modal 3) (modal 6)) :relative-tol 0.02",
        );
        let al = admit_assembly_source(ladder_src.as_bytes(), &packs).expect("ladder admits");
        let fp = &al.draft.input().parts[0].fidelity;
        assert_eq!(
            fp.rungs,
            vec![
                FidelityRung::ReducedOrder { basis_dim: 1 },
                FidelityRung::Modal { mode_count: 1 },
                FidelityRung::Modal { mode_count: 3 },
                FidelityRung::Modal { mode_count: 6 },
            ]
        );
        assert!((fp.error_budget.relative_tol - 0.02).abs() < 1.0e-15);

        for (mutated, needle) in [
            (
                src_base.replace("(seed 0x1)", "(seed 0x1) (precision f16)"),
                "unsupported precision `f16`",
            ),
            (
                src_base.replace("(seed 0x1)", "(seed 0x1) (precision f32) (precision mixed)"),
                "duplicate (precision ...)",
            ),
            (
                src_base.replace(":fidelity lumped", ":fidelity (ladder)"),
                "requires at least one rung",
            ),
            (
                src_base.replace(":fidelity lumped", ":fidelity lumped :relative-tol 0"),
                ":relative-tol must be positive",
            ),
        ] {
            let e = admit_assembly_source(mutated.as_bytes(), &packs)
                .err()
                .expect("expected refusal");
            assert!(
                e.what.contains(needle),
                "expected `{needle}` in `{}`",
                e.what
            );
        }
    }

    #[test]
    fn a_joint_rest_admits_on_a_revolute_leaf_and_refuses_by_name() {
        let leaf = "(joint \"staff\" :kind revolute :parent root :child \"balance\" \
                    :axis (0.0 0.0 1.0) :stiffness 0.001N*m/rad)";
        let rested = leaf.replace("N*m/rad)", "N*m/rad :rest 0.5rad)");
        let (src, packs) = balance_source(&rested);
        let a = admit_assembly_source(src.as_bytes(), &packs).expect("a leaf with a rest");
        let joint = &a.draft.input().joints[0];
        assert_eq!(joint.rest, Some(QtyAny::dimensionless(0.5)));
        assert!(format!("{joint:?}").contains("rest"));
        let ast = crate::sexpr::parse(std::str::from_utf8(&a.canonical_source).unwrap()).unwrap();
        let js = crate::json::print_checked(&ast).unwrap();
        for bytes in [a.canonical_source.as_slice(), js.as_bytes()] {
            let rt = admit_assembly_source(bytes, &packs).expect("rest roundtrip");
            assert_eq!(rt.draft.input().joints[0].rest, Some(QtyAny::dimensionless(0.5)));
        }
        let (src, packs) = balance_source(leaf);
        let a = admit_assembly_source(src.as_bytes(), &packs).expect("a leaf");
        let joint = &a.draft.input().joints[0];
        assert!(joint.rest.is_none() && !format!("{joint:?}").contains("rest"));
        let to = |a: &str, b: &str| rested.replace(a, b);
        let spring = ":axis (0.0 0.0 1.0) :spring \"hairspring\"";
        let cases = [
            (
                to(":kind revolute", ":kind prismatic"),
                "only a revolute joint has a rest",
            ),
            (
                to(":rest 0.5rad", ":rest 0.5m"),
                "a joint rest must be a finite turn [rad]",
            ),
            (
                to(" :stiffness 0.001N*m/rad", ""),
                "a joint rest needs a positive stiffness",
            ),
            (
                to(":axis (0.0 0.0 1.0)", spring),
                "not for a mounted spring",
            ),
        ];
        for (joint, want) in cases {
            let (src, packs) = balance_source(&joint);
            let Err(refusal) = admit_assembly_source(src.as_bytes(), &packs) else {
                panic!("{want}: admitted");
            };
            assert!(refusal.what.contains(want), "{want}: {}", refusal.what);
        }
    }

    #[test]
    fn ball_joint_and_mechanics_attrs_round_trip_and_refuse_invalid() {
        let packs = PackCatalog::default();
        let source = |part_extra: &str, joint: &str| {
            format!(
                "(assembly \"ball_body\" (version 1) (units \"SI\") (seed 0x2602) \
                 (versions (constellation \"2026-07\") (workspace \"ball-joint\")) \
                 (budget (wall 60s) (mem 64MiB)) \
                 (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
                 (reference-state assembled) (environment earth-lab-air) \
                 (time-plan :horizon 1s :dt 0.001s :sample-rate 1000Hz) \
                 (part \"bob\" :kind rigid-body :geometry (sphere 0.1m) \
                   :physics (mechanics) :fidelity lumped {part_extra} \
                   :initial (:position (0.5m 0m 0m) :orientation (1 0 0 0) \
                     :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s))) \
                 (part \"other\" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m) \
                   :physics (mechanics) :fidelity lumped) \
                 {joint})"
            )
        };
        let joint = "(joint \"socket\" :kind ball :parent root :child \"bob\" \
                     :limits (0rad 0.75rad) :damping 0.1N*m*s/rad :stiffness 2.0N*m/rad \
                     :armature 0.05kg*m^2 :frictionloss 0.2N*m)";
        let admitted = admit_assembly_source(source(":gravcomp 0.8", joint).as_bytes(), &packs)
            .expect("ball joint with gravcomp/armature/frictionloss admits");
        assert_eq!(admitted.draft.input().parts[0].gravcomp, Some(0.8));
        let j = &admitted.draft.input().joints[0];
        assert_eq!(j.kind, JointKind::Ball);
        assert_eq!(j.axis, [0.0; 3]);
        assert_eq!(j.armature.map(|q| q.value), Some(0.05));
        assert_eq!(j.frictionloss.map(|q| q.value), Some(0.2));
        assert_eq!(
            crate::recompile::CompiledJointKind::from_draft_kind(j.kind),
            crate::recompile::CompiledJointKind::Ball
        );
        let ast = crate::sexpr::parse(std::str::from_utf8(&admitted.canonical_source).unwrap())
            .unwrap();
        let json = crate::json::print_checked(&ast).unwrap();
        for bytes in [admitted.canonical_source.as_slice(), json.as_bytes()] {
            let decoded = admit_assembly_source(bytes, &packs).expect("ball syntax round trip");
            assert_eq!(decoded.draft.content_hash(), admitted.draft.content_hash());
        }
        for (extra, want) in [
            (":axis (0 1 0)", "axis"),
            (":spring \"other\"", "spring"),
            (":rest 0.1rad", "rest"),
            (":limits (-0.2rad 0.5rad)", "limits"),
            (":armature 0.05kg", "armature"),
            (":frictionloss 0.2N", "frictionloss"),
        ] {
            let bad = format!("(joint \"socket\" :kind ball :parent root :child \"bob\" {extra})");
            let err = admit_assembly_source(source("", &bad).as_bytes(), &packs)
                .err()
                .expect("invalid ball joint refused");
            assert!(err.what.contains(want), "expected `{want}` in {}", err.what);
        }
    }

    #[test]
    fn free_root_joint_round_trips_pose_twist_and_refuses_scalar_constraints() {
        let packs = PackCatalog::default();
        let source = |joint: &str| {
            format!(
                "(assembly \"free_body\" (version 1) (units \"SI\") (seed 0x2601) \
                 (versions (constellation \"2026-07\") (workspace \"free-root\")) \
                 (budget (wall 60s) (mem 64MiB)) \
                 (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
                 (reference-state assembled) (environment earth-lab-air) \
                 (time-plan :horizon 1s :dt 0.001s :sample-rate 1000Hz) \
                 (part \"body\" :kind rigid-body :geometry (box 0.1m 0.2m 0.3m) \
                   :physics (mechanics) :fidelity lumped \
                   :initial (:position (0.25m -0.5m 2m) :orientation (0.6 0 0.8 0) \
                     :linear-velocity (1m/s -2m/s 0.5m/s) \
                     :angular-velocity (-3rad/s 0.25rad/s 2rad/s))) \
                 (part \"other\" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m) \
                   :physics (mechanics) :fidelity lumped) \
                 {joint})"
            )
        };
        let joint = "(joint \"floating\" :kind free :parent root :child \"body\")";
        let text = source(joint);
        let admitted = admit_assembly_source(text.as_bytes(), &packs).expect("free root admits");
        let expected_joint = &admitted.draft.input().joints[0];
        assert_eq!(expected_joint.kind, JointKind::Free);
        assert_eq!(expected_joint.parent, admitted.draft.input().root);
        assert_eq!(expected_joint.axis, [0.0; 3]);
        let initial = admitted.draft.input().parts[0].initial.as_ref().unwrap();
        assert_eq!(initial.position.map(|q| q.value), [0.25, -0.5, 2.0]);
        assert_eq!(initial.orientation, [0.6, 0.0, 0.8, 0.0]);
        assert_eq!(initial.linear_velocity.map(|q| q.value), [1.0, -2.0, 0.5]);
        assert_eq!(initial.angular_velocity.map(|q| q.value), [-3.0, 0.25, 2.0]);
        let ast = crate::sexpr::parse(std::str::from_utf8(&admitted.canonical_source).unwrap())
            .unwrap();
        let json = crate::json::print_checked(&ast).unwrap();
        for bytes in [admitted.canonical_source.as_slice(), json.as_bytes()] {
            let decoded = admit_assembly_source(bytes, &packs).expect("free syntax round trip");
            assert_eq!(&decoded.draft.input().joints[0], expected_joint);
            assert_eq!(decoded.draft.input().parts[0].initial.as_ref(), Some(initial));
            assert_eq!(decoded.draft.content_hash(), admitted.draft.content_hash());
        }

        for (attribute, field) in [
            (":axis (1 0 0)", "axis"),
            (":limits (-1rad 1rad)", "limits"),
            (":damping 0N*m*s/rad", "damping"),
            (":stiffness 0N*m/rad", "stiffness"),
            (":spring \"other\"", "spring"),
            (":rest 0rad", "rest"),
            (":pitch 0.1m", "pitch"),
        ] {
            let invalid_joint = format!(
                "(joint \"floating\" :kind free :parent root :child \"body\" {attribute})"
            );
            let refusal = admit_assembly_source(source(&invalid_joint).as_bytes(), &packs)
                .err()
                .expect("free root refuses scalar joint constraints");
            assert!(refusal.what.contains("floating"), "{}", refusal.what);
            assert!(refusal.what.contains(field), "{}", refusal.what);
        }
        let invalid_parent = joint.replace(":parent root", ":parent \"other\"");
        let refusal = admit_assembly_source(source(&invalid_parent).as_bytes(), &packs)
            .err()
            .expect("free joint parent must be root");
        assert!(refusal.what.contains("floating"), "{}", refusal.what);
        assert!(refusal.what.contains("root"), "{}", refusal.what);
    }

    #[test]
    fn admit_articulated_gallery_assemblies_and_joint_limits() {
        let steel: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[steel]).unwrap();

        let dp_src: &[u8] = include_bytes!("../../../examples/assemblies/double_pendulum.fsim");
        let dp = admit_assembly_source(dp_src, &packs).expect("double_pendulum.fsim admits");
        assert_eq!(dp.draft.input().parts.len(), 2);
        assert_eq!(dp.draft.input().joints.len(), 2);
        assert!(dp.draft.input().joints[0].limits.is_none());

        let arm_src: &[u8] =
            include_bytes!("../../../examples/assemblies/articulated_arm_7dof.fsim");
        let arm = admit_assembly_source(arm_src, &packs).expect("articulated_arm_7dof.fsim admits");
        assert_eq!(arm.draft.input().parts.len(), 7);
        assert_eq!(arm.draft.input().joints.len(), 7);
        let j2_lim = arm.draft.input().joints[1]
            .limits
            .as_ref()
            .expect("j2_shoulder_pitch declares :limits");
        assert!((j2_lim.lower.value - (-1.6)).abs() <= 1.0e-15);
        assert!((j2_lim.upper.value - 1.6).abs() <= 1.0e-15);

        // Canonical S-expr round-trip preserves parsed joint `:limits`.
        let rt = admit_assembly_source(&arm.canonical_source, &packs)
            .expect("canonical round-trip admits");
        assert_eq!(
            rt.draft.input().joints[1].limits,
            arm.draft.input().joints[1].limits
        );

        // Malformed 3-element `:limits` list is refused cleanly.
        let bad = String::from_utf8_lossy(arm_src)
            .replace(":limits (-1.6rad 1.6rad)", ":limits (-1.6rad 0rad 1.6rad)");
        assert!(admit_assembly_source(bad.as_bytes(), &packs).is_err());
    }

    #[test]
    fn nuclear_domain_card_and_fission_power_round_trip_and_refuse_by_name() {
        let pack_bytes: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[pack_bytes]).unwrap();
        let card_name = "steel-music-wire-ligo-p1400229";
        let make = |physics: &str, extra: &str| {
            format!(
                "(assembly \"pin\" (version 1) (units \"SI\") (seed 0x1) \
                 (versions (constellation \"2026-07\") (workspace \"nuc1\")) \
                 (budget (wall 60s) (mem 64MiB)) \
                 (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
                 (reference-state unloaded) (environment earth-lab-air) \
                 (time-plan :horizon 1.0s :dt 0.01s :sample-rate 100Hz) \
                 (part \"fuel\" :kind solid :geometry (cylinder 0.004m 1.0m) \
                 :material \"{card_name}\" :query-temp 600K \
                 :physics ({physics}) :fidelity lumped {extra}))\n"
            )
        };

        let ok_src = make(
            "thermal nuclear",
            &format!(
                ":nuclear-data \"{card_name}\" \
                 :initial (:position (0m 0m 0m) :orientation (1 0 0 0) \
                 :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s) \
                 :temperature 900K :fission-power 50000W)"
            ),
        );
        let admitted = admit_assembly_source(ok_src.as_bytes(), &packs).expect("nuclear admits");
        let part = &admitted.draft.input().parts[0];
        assert!(part.physics.contains(&PhysicsDomain::Nuclear));
        assert!(part.nuclear_data.is_some());
        assert_eq!(
            part.initial.as_ref().and_then(|i| i.fission_power),
            Some(QtyAny::new(50_000.0, POWER))
        );

        // S-expression canonical round-trip.
        let rt_sexpr = admit_assembly_source(&admitted.canonical_source, &packs)
            .expect("nuclear s-expr round-trip");
        assert_eq!(rt_sexpr.draft.input().parts[0], *part);
        assert_eq!(rt_sexpr.source_hash, admitted.source_hash);

        // Isomorphic JSON round-trip.
        let ast = crate::sexpr::parse(std::str::from_utf8(&admitted.canonical_source).unwrap())
            .expect("parse canonical s-expr");
        let json = crate::json::print_checked(&ast).expect("print json");
        let rt_json =
            admit_assembly_source(json.as_bytes(), &packs).expect("nuclear json round-trip");
        assert_eq!(rt_json.draft.input().parts[0], *part);
        assert_eq!(rt_json.source_hash, admitted.source_hash);

        // Zero initial fission power (subcritical / shutdown) is also admitted.
        let zero_src = ok_src.replace("50000W", "0W");
        let zero_admitted =
            admit_assembly_source(zero_src.as_bytes(), &packs).expect("0W fission power admits");
        assert_eq!(
            zero_admitted.draft.input().parts[0]
                .initial
                .as_ref()
                .and_then(|i| i.fission_power),
            Some(QtyAny::new(0.0, POWER))
        );

        // Refusals by name:
        let must_err = |src: &str, msg: &str| match admit_assembly_source(src.as_bytes(), &packs) {
            Err(err) => err,
            Ok(_) => panic!("{msg}"),
        };

        // 1. nuclear physics without :nuclear-data
        let err_missing = must_err(
            &make("thermal nuclear", ""),
            "nuclear without :nuclear-data must refuse",
        );
        assert!(
            err_missing.what.contains(":nuclear-data"),
            "{}",
            err_missing.what
        );

        // 2. :nuclear-data on a part without nuclear physics (even with unknown card name)
        let err_extra = must_err(
            &make("thermal", ":nuclear-data \"unloaded-card\""),
            ":nuclear-data without nuclear physics must refuse",
        );
        assert!(
            err_extra.what.contains(":nuclear-data") && err_extra.what.contains("nuclear"),
            "{}",
            err_extra.what
        );

        // 3. :fission-power with wrong dimensions
        for wrong_qty in ["50000J", "900K", "5m"] {
            let bad_dim = ok_src.replace("50000W", wrong_qty);
            let err_dim = must_err(&bad_dim, "wrong :fission-power dims must refuse");
            assert!(
                err_dim.what.contains("fission-power") && err_dim.what.contains("dimensions"),
                "{wrong_qty}: {}",
                err_dim.what
            );
        }

        // 4. Negative :fission-power refuses
        let neg_src = ok_src.replace("50000W", "-10W");
        let err_neg = must_err(&neg_src, "negative :fission-power must refuse");
        assert!(
            err_neg.what.contains("fission_power") || err_neg.what.contains("nonnegative"),
            "{}",
            err_neg.what
        );
    }

    #[test]
    fn aerodynamics_primitives_wind_and_boundary_element_round_trip_and_refuse_by_name() {
        let pack_bytes: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[pack_bytes]).unwrap();
        let card_name = "airfoil-naca0012-sheldahl-klimas-1981";
        let ok_src = format!(
            "(assembly \"glider-test\" (version 1) (units \"SI\") (seed 0x42) \
             (versions (constellation \"2026-07\") (workspace \"aero1\")) \
             (budget (wall 60s) (mem 64MiB)) \
             (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
             (reference-state unloaded) \
             (environment earth-lab-air :wind (10m/s -1.5m/s 0.25m/s)) \
             (time-plan :horizon 2.0s :dt 0.01s :sample-rate 100Hz) \
             (part \"wing\" :kind shell \
               :geometry (planform :span 1.6m :root-chord 0.2m :tip-chord 0.12m \
                                   :sweep 5deg :dihedral 3deg :twist -2deg :camber 0.02 \
                                   :section \"{card_name}\") \
               :physics (mechanics aerodynamics) :fidelity (boundary-element 12)) \
             (part \"prop\" :kind rigid-body \
               :geometry (rotor :radius 0.4m :hub-radius 0.08m :blades 2 \
                                :chord ((0.2 0.05m) (0.6 0.07m) (1.0 0.04m)) \
                                :twist ((0.2 35deg) (0.6 20deg) (1.0 12deg)) \
                                :section \"{card_name}\") \
               :physics (mechanics aerodynamics) :fidelity (one-d-field 8)))\n"
        );
        let admitted = admit_assembly_source(ok_src.as_bytes(), &packs).expect("aero admits");
        let input = admitted.draft.input();
        assert_eq!(
            input.environment.wind,
            Some([
                QtyAny::new(10.0, VELOCITY),
                QtyAny::new(-1.5, VELOCITY),
                QtyAny::new(0.25, VELOCITY),
            ])
        );
        assert!(input.parts[0].physics.contains(&PhysicsDomain::Aerodynamics));
        assert_eq!(
            input.parts[0].fidelity.rungs,
            vec![FidelityRung::BoundaryElement { panels: 12 }]
        );
        assert!(matches!(
            input.parts[0].geometry,
            DraftGeometrySource::Primitive(PrimitiveShape::Planform { .. })
        ));
        assert!(matches!(
            input.parts[1].geometry,
            DraftGeometrySource::Primitive(PrimitiveShape::Rotor { blades: 2, .. })
        ));

        // Plain `(environment :wind ...)` without `earth-lab-air` also admits identically.
        let alt_env_src = ok_src.replace(
            "(environment earth-lab-air :wind",
            "(environment :wind",
        );
        let alt = admit_assembly_source(alt_env_src.as_bytes(), &packs).expect("alt env admits");
        assert_eq!(alt.draft.input().environment, input.environment);

        // S-expression canonical round-trip.
        let rt_sexpr = admit_assembly_source(&admitted.canonical_source, &packs)
            .expect("aero s-expr round-trip");
        assert_eq!(rt_sexpr.draft.input(), input);
        assert_eq!(rt_sexpr.source_hash, admitted.source_hash);

        // Isomorphic JSON round-trip.
        let ast = crate::sexpr::parse(std::str::from_utf8(&admitted.canonical_source).unwrap())
            .expect("parse canonical s-expr");
        let json = crate::json::print_checked(&ast).expect("print json");
        let rt_json =
            admit_assembly_source(json.as_bytes(), &packs).expect("aero json round-trip");
        assert_eq!(rt_json.draft.input(), input);
        assert_eq!(rt_json.source_hash, admitted.source_hash);

        let must_err = |src: &str, msg: &str| match admit_assembly_source(src.as_bytes(), &packs) {
            Err(e) => e,
            Ok(_) => panic!("{msg}"),
        };

        // 1. Unknown section key refuses by name (planform & rotor).
        let bad_sec = ok_src.replacen(card_name, "nonexistent-airfoil-9999", 1);
        let e_sec = must_err(&bad_sec, "unknown planform section must refuse");
        assert_eq!(e_sec.code, "cli-assembly-card-missing");
        assert!(e_sec.what.contains("nonexistent-airfoil-9999"), "{}", e_sec.what);

        let bad_rsec = ok_src.replace(
            &format!(":twist ((0.2 35deg) (0.6 20deg) (1.0 12deg)) :section \"{card_name}\""),
            ":twist ((0.2 35deg) (0.6 20deg) (1.0 12deg)) :section \"missing-prop-foil\"",
        );
        let e_rsec = must_err(&bad_rsec, "unknown rotor section must refuse");
        assert_eq!(e_rsec.code, "cli-assembly-card-missing");
        assert!(e_rsec.what.contains("missing-prop-foil"), "{}", e_rsec.what);

        // 2. Non-positive span refuses by name.
        for bad in ["0m", "-1.2m"] {
            let e_span = must_err(
                &ok_src.replace(":span 1.6m", &format!(":span {bad}")),
                "non-positive span must refuse",
            );
            assert!(e_span.what.contains("planform.span"), "{bad}: {}", e_span.what);
        }

        // 3. Wind with wrong dimensions or arity refuses by name.
        let e_wdim = must_err(
            &ok_src.replace("10m/s -1.5m/s 0.25m/s", "10m -1.5m/s 0.25m/s"),
            "wrong wind dims must refuse",
        );
        assert!(
            e_wdim.what.contains("environment.wind") && e_wdim.what.contains("dimensions"),
            "{}",
            e_wdim.what
        );
        let e_wlen = must_err(
            &ok_src.replace("10m/s -1.5m/s 0.25m/s", "10m/s 0m/s"),
            "2-element wind must refuse",
        );
        assert!(e_wlen.what.contains("environment.wind"), "{}", e_wlen.what);

        // 4. Invalid (boundary-element ...) panel counts refuse by name.
        for bad_be in [
            "(boundary-element 0)",
            "(boundary-element -4)",
            "(boundary-element 4.5)",
            "(boundary-element 4 8)",
        ] {
            let e_be = must_err(
                &ok_src.replace("(boundary-element 12)", bad_be),
                "invalid boundary-element must refuse",
            );
            assert!(
                e_be.what.contains("boundary-element"),
                "{bad_be}: {}",
                e_be.what
            );
        }

        // 5. Invalid rotor geometry refuses by name.
        let e_hub = must_err(
            &ok_src.replace(":hub-radius 0.08m", ":hub-radius 0.45m"),
            "hub_radius >= radius must refuse",
        );
        assert!(e_hub.what.contains("rotor.hub_radius"), "{}", e_hub.what);

        let e_sort = must_err(
            &ok_src.replace("(0.2 0.05m) (0.6 0.07m)", "(0.6 0.07m) (0.2 0.05m)"),
            "unsorted rotor stations must refuse",
        );
        assert!(e_sort.what.contains("rotor.chord"), "{}", e_sort.what);
    }

    #[test]
    fn chemistry_physics_domain_admits_in_fsim_source() {
        let src = "(assembly \"chem-test\" (version 1) (units \"SI\") (seed 0x1) \
             (versions (constellation \"2026-07\") (workspace \"chem1\")) \
             (budget (wall 10s) (mem 32MiB)) \
             (capability :cores 1cores :mem 32MiB :wall 10s :ops (assembly.*)) \
             (reference-state unloaded) \
             (environment earth-lab-air) \
             (time-plan :horizon 1.0s :dt 0.01s :sample-rate 100Hz) \
             (part \"rx\" :kind cavity \
               :geometry (box 1m 1m 0.2m) \
               :physics (thermal fluid chemistry) :fidelity lumped))";
        let packs = PackCatalog::from_raw_bytes(&[]).unwrap();
        let admitted = admit_assembly_source(src.as_bytes(), &packs)
            .expect("chemistry physics domain must admit");
        assert!(
            admitted.draft.input().parts[0]
                .physics
                .contains(&PhysicsDomain::Chemistry)
        );
        let rt = admit_assembly_source(&admitted.canonical_source, &packs)
            .expect("chemistry s-expr round-trip");
        assert_eq!(rt.source_hash, admitted.source_hash);
    }

    #[test]
    fn materials_list_and_electrical_contact_admit_and_refuse_conflicts() {
        let eps_bytes: &[u8] =
            include_bytes!("../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
        let air_bytes: &[u8] =
            include_bytes!("../../../examples/assemblies/packs/air-dry-ussa1976.fsmcdpk");
        let int_bytes: &[u8] = include_bytes!("../../../examples/contact-pair/cold-hot.fsintpk");
        let packs = PackCatalog::from_raw_bytes(&[eps_bytes, air_bytes, int_bytes]).unwrap();
        let m0 = "eps-nist-srm1453-2013";
        let m1 = "air-dry-ussa1976";
        let ic_hex = packs.interfaces()[0].card.to_hex();
        let src = format!(
            "(assembly \"multi-mat-elec\" (version 1) (units \"SI\") (seed 0x2) \
             (versions (constellation \"2026-07\") (workspace \"m1\")) \
             (budget (wall 10s) (mem 32MiB)) \
             (capability :cores 1cores :mem 32MiB :wall 10s :ops (assembly.*)) \
             (reference-state unloaded) \
             (environment earth-lab-air) \
             (time-plan :horizon 1.0s :dt 0.01s :sample-rate 100Hz) \
             (part \"bed\" :kind solid :geometry (box 1m 1m 0.1m) \
               :materials (\"{m0}\" (\"{m1}\" :query-at (T 300K initial_gas_mass 0.12kg)) \
                           (\"{m1}\" :query-temp 310K)) \
               :physics (thermal fluid) :fidelity lumped) \
             (part \"gnd\" :kind driven-body :geometry (box 0.1m 0.1m 0.1m) \
               :physics (mechanics) :fidelity lumped) \
             (interface \"shunt\" :kind electrical-contact :a \"bed\" :b \"gnd\" \
               :card \"{ic_hex}\" :accept-substitute \"parser fixture\" \
               :family \"electrical-admittance\"))"
        );
        let admitted = admit_assembly_source(src.as_bytes(), &packs)
            .expect(":materials and electrical-contact must admit");
        let mats = &admitted.draft.input().parts[0].materials;
        assert_eq!(mats.len(), 3);
        assert_eq!(mats[0].query_point.len(), 1);
        assert_eq!(mats[1].query_point.len(), 2);
        assert_eq!(mats[1].query_point[1].0.name, "initial_gas_mass");
        assert!((mats[1].query_point[1].1.value - 0.12).abs() <= 1.0e-15);
        assert!((mats[2].query_point[0].1.value - 310.0).abs() <= 1.0e-15);
        assert!(matches!(
            admitted.draft.input().interfaces[0].kind,
            DraftInterfaceKind::ElectricalContact { .. }
        ));
        let rt = admit_assembly_source(&admitted.canonical_source, &packs)
            .expect(":materials s-expr round-trip");
        assert_eq!(rt.source_hash, admitted.source_hash);

        for bad in [
            src.replace(":materials (", &format!(":material \"{m0}\" :materials (")),
            src.replace(
                &format!(":materials (\"{m0}\" (\"{m1}\" :query-at (T 300K initial_gas_mass 0.12kg)) (\"{m1}\" :query-temp 310K))"),
                ":materials ()",
            ),
            src.replace(":materials (", ":query-temp 300K :materials ("),
            src.replace(":query-temp 310K", ":query-temp 310K :query-at (T 310K)"),
            src.replace(
                ":family \"electrical-admittance\")",
                &format!(":family \"electrical-admittance\" :materials (\"{m0}\"))"),
            ),
        ] {
            assert!(
                admit_assembly_source(bad.as_bytes(), &packs).is_err(),
                "expected refusal for {bad}"
            );
        }
    }

    #[test]
    fn default_class_overrides_between_material_materials_and_query_modes() {
        let eps_bytes: &[u8] =
            include_bytes!("../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
        let air_bytes: &[u8] =
            include_bytes!("../../../examples/assemblies/packs/air-dry-ussa1976.fsmcdpk");
        let packs = PackCatalog::from_raw_bytes(&[eps_bytes, air_bytes]).unwrap();
        let m0 = "eps-nist-srm1453-2013";
        let m1 = "air-dry-ussa1976";
        let src = format!(
            "(assembly \"default-mat-override\" (version 1) (units \"SI\") (seed 0x3) \
             (versions (constellation \"2026-07\") (workspace \"m1\")) \
             (budget (wall 10s) (mem 32MiB)) \
             (capability :cores 1cores :mem 32MiB :wall 10s :ops (assembly.*)) \
             (reference-state unloaded) \
             (environment earth-lab-air) \
             (time-plan :horizon 1.0s :dt 0.01s :sample-rate 100Hz) \
             (default \"base\" \
               (part :kind solid :geometry (box 1m 1m 0.1m) \
                     :material \"{m0}\" :query-temp 300K \
                     :physics (thermal) :fidelity lumped)) \
             (default \"bed-class\" :parent \"base\" \
               (part :materials (\"{m0}\" (\"{m1}\" :query-temp 310K)) \
                     :physics (thermal fluid))) \
             (part \"p-bed\" :class \"bed-class\") \
             (part \"p-direct-mats\" :class \"base\" \
               :materials (\"{m0}\" (\"{m1}\" :query-at (T 305K)))) \
             (part \"p-back-to-single\" :class \"bed-class\" \
               :material \"{m1}\" :query-temp 320K) \
             (part \"p-query-at\" :class \"base\" \
               :query-at (T 330K)))"
        );
        let admitted = admit_assembly_source(src.as_bytes(), &packs)
            .expect("part default overrides between :material, :materials, :query-temp, and :query-at must admit");
        let parts = &admitted.draft.input().parts;
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0].materials.len(), 2);
        assert_eq!(parts[1].materials.len(), 2);
        assert_eq!(parts[2].materials.len(), 1);
        assert!((parts[2].materials[0].query_point[0].1.value - 320.0).abs() <= 1.0e-15);
        assert_eq!(parts[3].materials.len(), 1);
        assert!((parts[3].materials[0].query_point[0].1.value - 330.0).abs() <= 1.0e-15);

        // Self-contradictory explicit clause must still refuse.
        let bad = src.replace(
            "(part \"p-bed\" :class \"bed-class\")",
            &format!("(part \"p-bed\" :class \"base\" :material \"{m0}\" :materials (\"{m1}\"))"),
        );
        assert!(admit_assembly_source(bad.as_bytes(), &packs).is_err());
    }

    #[test]
    fn thermocouple_position_and_shared_interface_face_names_admit() {
        let eps_bytes: &[u8] =
            include_bytes!("../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
        let iface_bytes: &[u8] = include_bytes!(
            "../../../examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk"
        );
        let packs = PackCatalog::from_raw_bytes(&[eps_bytes, iface_bytes]).unwrap();
        let card_name = packs.interfaces()[0].card.to_hex();
        let src = format!(
            "(assembly \"pos-and-face\" (version 1) (units \"SI\") (seed 0x4) \
             (versions (constellation \"2026-07\") (workspace \"m1\")) \
             (budget (wall 10s) (mem 32MiB)) \
             (capability :cores 1cores :mem 32MiB :wall 10s :ops (assembly.*)) \
             (reference-state unloaded) \
             (environment earth-lab-air) \
             (time-plan :horizon 1.0s :dt 0.1s :sample-rate 10Hz) \
             (part \"pan\" :kind solid :geometry (box 0.305m 0.508m 0.076m) \
               :material \"eps-nist-srm1453-2013\" :query-temp 300K \
               :physics (thermal) :fidelity (finite-element :order 1 :h-target 0.038m)) \
             (part \"ambient\" :kind driven-body :geometry (box 0.01m 0.01m 0.01m) \
               :source \"Stationary ambient air reference frame\" \
               :physics (mechanics) :fidelity lumped) \
             (interface \"top_conv\" :kind thermal-contact :a \"pan\" :face-a \"z_max\" :b \"ambient\" \
               :card \"{card_name}\" :family \"thermal-conductance\" \
               :accept-substitute \"parser fixture\") \
             (interface \"top_rad\" :kind thermal-contact :a \"pan\" :face-a \"z_max\" :b \"ambient\" \
               :card \"{card_name}\" :family \"thermal-conductance\" \
               :accept-substitute \"parser fixture\") \
             (probe \"core_tc\" :kind thermocouple :target \"pan\" \
               :position (0.1525m 0.254m 0.038m) :sample-rate 10Hz))"
        );
        let admitted = admit_assembly_source(src.as_bytes(), &packs)
            .expect("positioned thermocouple and shared :face-a must admit");
        let input = admitted.draft.input();
        assert_eq!(input.interfaces.len(), 2);
        assert_eq!(
            input.interfaces[0].feature_a, input.interfaces[1].feature_a,
            "interfaces sharing :face-a must reuse the same named Surface entity"
        );
        let surf = input
            .catalog
            .get(input.interfaces[0].feature_a)
            .expect("surface entity");
        assert_eq!(surf.declared_name(), "z_max");

        let ProbeKind::Thermocouple { position, .. } = &input.probes[0].kind else {
            panic!("expected thermocouple probe");
        };
        assert!((position[0].value - 0.1525).abs() < 1e-12);
        assert!((position[1].value - 0.254).abs() < 1e-12);
        assert!((position[2].value - 0.038).abs() < 1e-12);
    }

    /// A joint card counts for the pair it was measured between and no other,
    /// unless the file says why it may stand in.
    #[test]
    fn g0_a_joint_card_joins_only_the_pair_it_was_measured_between() {
        use fs_evidence::ValidityDomain;
        use fs_matdb::{
            ClaimSet, InterpolationPolicy, MaterialStateId, NormalizedPack, ObservationDataset,
            PropertyClaim, PropertyKey, PropertyValue, Provenance, SurfaceSpec, SystemContext,
            UncertaintyModel,
        };

        // `name`, or `name/form/temper`.
        let state = |text: &str| {
            let mut parts = text.split('/');
            let mut next = |or: &str| parts.next().unwrap_or(or).to_owned();
            MaterialStateId {
                chemistry: next(""),
                phase: next("wrought"),
                process: next("as-received"),
                revision: 0,
            }
        };
        // Every pack needs one value and the observation behind it; the values are not read here.
        let claims = |tag: &str| {
            let provenance = || Provenance {
                source: "test".into(),
                license: "CC-BY-4.0".into(),
                artifact: None,
            };
            let mut claims = ClaimSet::new();
            let observation = claims
                .register_observation(ObservationDataset {
                    specimen: tag.into(),
                    method: "test".into(),
                    artifact: hash_bytes(tag.as_bytes()),
                    caveats: "test".into(),
                    provenance: provenance(),
                })
                .unwrap();
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::new("emissivity", Dims::NONE),
                    value: PropertyValue::Scalar {
                        value: 0.5,
                        dims: Dims::NONE,
                    },
                    validity: ValidityDomain::unconstrained(),
                    uncertainty: UncertaintyModel::Unstated,
                    interpolation: InterpolationPolicy::ConstantWithinValidity,
                    observations: vec![observation],
                    provenance: provenance(),
                })
                .unwrap();
            NormalizedPack::new(
                tag,
                "test",
                hash_bytes(tag.as_bytes()),
                "CC-BY-4.0",
                claims,
                Vec::new(),
                Vec::new(),
            )
            .unwrap()
        };
        let metals = [
            "aluminum-6061-t6-cryogenic",
            "stainless-304-nist-cryogenic",
            "silver",
        ];
        // The handbook's card of the same alloy keeps its temper apart, and so does another alloy's.
        let split = ["Aluminum 6061/wrought/T6", "Aluminum 7075/sheet/T6"];
        let mut raw: Vec<Vec<u8>> = metals
            .iter()
            .chain(&split)
            .map(|name| {
                NormalizedMaterialCardPack::new(state(name), claims(name))
                    .unwrap()
                    .to_bytes()
            })
            .collect();
        let side = |chemistry: &str| SurfaceSpec {
            material: state(chemistry),
            texture_frame: "lathe-cut".into(),
        };
        let context = SystemContext {
            medium: "dry-contact".into(),
            third_body: None,
            environment: "vacuum".into(),
            history: "first loading".into(),
        };
        // The joint's source and the metals' source name the same metals differently.
        let (first, second) = ("6061-T6 aluminum alloy", "Type 304 stainless steel (SS304)");
        let joint =
            NormalizedInterfacePack::new(side(first), side(second), context, claims("joint"))
                .unwrap();
        raw.push(joint.to_bytes());
        let raw: Vec<&[u8]> = raw.iter().map(Vec::as_slice).collect();
        let packs = PackCatalog::from_raw_bytes(&raw).unwrap();
        let admit = |a: &str, b: &str, more: &str| {
            let part = |name: &str, metal: &str| {
                format!(
                    "(part \"{name}\" :kind solid :geometry (box 0.1m 0.1m 0.1m) \
                     :material \"{metal}\" :physics (thermal) :fidelity lumped)"
                )
            };
            let source = format!(
                "(assembly \"joint\" (version 1) (units \"SI\") (seed 0x4) \
                 (versions (constellation \"2026-07\") (workspace \"joint\")) \
                 (budget (wall 10s) (mem 32MiB)) \
                 (capability :cores 1cores :mem 32MiB :wall 10s :ops (assembly.*)) \
                 (reference-state unloaded) (environment earth-lab-air) \
                 (time-plan :horizon 1.0s :dt 0.1s :sample-rate 10Hz) {} {} \
                 (interface \"joint\" :kind thermal-contact :a \"a\" :b \"b\" \
                 :card \"{first}\" :family \"thermal-contact-resistance\" {more}))",
                part("a", a),
                part("b", b),
            );
            admit_assembly_source(source.as_bytes(), &packs)
        };
        let [aluminum, steel, silver] = metals;

        for metal in [aluminum, "Aluminum 6061"] {
            let measured = admit(metal, steel, "").expect("the measured pair needs no word");
            assert!(measured.joint_substitutes.is_empty());
        }

        // One wrong side, the other wrong side, and the measured pair turned round.
        for (a, b) in [
            (silver, steel),
            (aluminum, silver),
            (steel, aluminum),
            ("Aluminum 7075", steel),
        ] {
            let refusal = admit(a, b, "").err().expect("another pair is refused");
            assert_eq!(refusal.code, "cli-assembly-joint-material");
            for name in [first, second, a, b] {
                assert!(refusal.what.contains(&format!("`{name}`")), "{refusal}");
            }
            let reason = "no silver joint has been measured";
            let note = format!(":accept-substitute \"{reason}\"");
            let run = admit(a, b, &note).expect("a stated reason lets it run");
            let kept = &run.joint_substitutes["joint"];
            for name in [first, second, a, b, reason] {
                assert!(kept.contains(name), "{kept}");
            }
        }

        // A reason that explains nothing would mark a sound joint as doubtful.
        let idle = admit(aluminum, steel, ":accept-substitute \"to be safe\"");
        assert_eq!(idle.err().unwrap().code, "cli-assembly-joint-material");
        let blank = admit(silver, steel, ":accept-substitute \" \"");
        assert!(blank.err().unwrap().what.contains("non-empty"));
    }
}
