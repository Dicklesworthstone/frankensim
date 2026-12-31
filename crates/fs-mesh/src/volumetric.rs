//! Constrained multi-region PLC volumetricization (bead s93ej.1).
//!
//! Type-state: `UnverifiedPlc` → `AdmittedPlc` → `ConstraintRecoveredPlc`
//! → `LabeledTetComplex` → `AuditedLabeledTetComplex`. Only the audited
//! type is a downstream geometry authority. The producer classifies by
//! seed-flood across recovered constraint faces; the auditor reclassifies
//! each retained tet by generalized winding of each region's own closed
//! surface and independently recomputes volumes from a different formula
//! plus the closed-surface triple-product identity.

use crate::delaunay::{GHOST, MeshError, Tetrahedralization, delaunay};
use crate::recovery::{
    FacetCorrespondence, FacetRecoveryStats, RecoveryOptions, RecoveryStats, recover_facets,
    recover_segments,
};
use fs_exec::Cx;
use fs_geom::Point3;
use fs_ivl::{Sign, orient3d};
use fs_rep_mesh::{Soup, winding_exact};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::{self, Write as _};

mod contacts;
mod curved;
mod walls;

pub use contacts::{MatchedFaces, match_joined_faces};
pub use walls::WholeWalls;
use walls::{Wall, recover_walls};

/// Retain quoted, escaped path diagnostics, including non-Unicode paths.
struct PlcDumpPath<'a>(&'a std::ffi::OsString);

impl fmt::Display for PlcDumpPath<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.0, f)
    }
}

/// Facet opposite slot `i`, matching the Delaunay kernel so the remaining
/// vertex is Positive (interior below the facet).
const FACET: [[usize; 3]; 4] = [[1, 3, 2], [0, 2, 3], [0, 3, 1], [0, 1, 2]];

/// Smallest dihedral angle (degrees) below which `repair_flat_tets` treats a
/// tet as a sliver to remove, whatever its volume. Matches the conduction
/// stage's mesh-quality floor: a tet this thin pins its nodes like a flat one.
const REPAIR_SLIVER_DIHEDRAL_DEG: f64 = 1.0;

/// Flip attempts `repair_flat_tets` spends on dihedral slivers (zero-volume
/// tets are always attempted). Past this the body's tessellation, not its
/// triangulation, is the problem: it needs refinement, and the census
/// discloses what remains.
const SLIVER_ATTEMPT_CAP: u32 = 128;

/// Stable region identity. Caller-chosen, unique within one PLC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegionId(pub u32);

/// Declared use of a closed surface component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionKind {
    /// Retained solid.
    Solid,
    /// Enclosed void: tets are classified then discarded.
    Cavity,
}

/// How a volume witness was accumulated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolumeMethod {
    /// All retained coordinates were dyadic enough that the two
    /// independent f64 formulas agreed exactly.
    ExactDyadic,
    /// Formulas disagreed at the last bits; the witness records both.
    MeasuredF64,
}

/// Admission, recovery, classification, and audit refusals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VolumetricError {
    /// A named scalar or coordinate was non-finite.
    NonFinite {
        /// Field or locus.
        what: &'static str,
    },
    /// Length unit missing or empty.
    MissingUnit,
    /// Fewer than four vertices.
    TooFewVertices {
        /// How many arrived.
        got: usize,
    },
    /// A triangle referenced an out-of-range vertex.
    VertexIndex {
        /// Offending index.
        index: u32,
    },
    /// A triangle repeated a vertex.
    DegenerateTriangle {
        /// Triangle index within its region.
        triangle: usize,
    },
    /// Zero-area triangle (exact `orient3d` collinear in its plane via
    /// a constructed off-plane probe is not needed: the three points
    /// are treated as degenerate when every coordinate axis projection
    /// has `orient2d`-style zero area, implemented as a zero cross).
    ZeroAreaTriangle {
        /// Triangle index within its region.
        triangle: usize,
    },
    /// A region's surface is not a closed 2-manifold.
    NotClosedManifold {
        /// Region that failed.
        region: RegionId,
        /// Stable reason.
        reason: &'static str,
    },
    /// Two regions share an id.
    DuplicateRegion {
        /// Repeated id.
        region: RegionId,
    },
    /// No solid region was declared.
    NoSolid,
    /// A seed sits on a recovered constraint or tet face.
    SeedOnBoundary {
        /// Region whose seed failed.
        region: RegionId,
    },
    /// A seed is not inside any tet of the recovered complex.
    SeedNotLocated {
        /// Region whose seed failed.
        region: RegionId,
    },
    /// Two seeds landed in the same constraint chamber.
    AmbiguousChamber {
        /// First region.
        first: RegionId,
        /// Second region.
        second: RegionId,
    },
    /// An enclosed leftover chamber has no seed.
    UnlabeledChamber,
    /// Constraint recovery left an unrecovered segment or facet.
    UnrecoveredConstraint {
        /// Unrecovered PLC segments.
        segments: u64,
        /// Unrecovered PLC facets.
        facets: u64,
    },
    /// Vertex or tet budget exhausted.
    Budget {
        /// Which cap.
        what: &'static str,
        /// Requested count.
        requested: usize,
        /// Cap.
        maximum: usize,
    },
    /// Independent winding/volume/orientation audit failed.
    Audit {
        /// Stable diagnostic.
        reason: &'static str,
    },
    /// Kernel Delaunay/recovery error.
    Mesh(MeshError),
}

impl fmt::Display for VolumetricError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { what } => write!(f, "{what} must be finite"),
            Self::MissingUnit => write!(f, "length unit is required"),
            Self::TooFewVertices { got } => {
                write!(f, "volumetricization needs at least 4 vertices, got {got}")
            }
            Self::VertexIndex { index } => write!(f, "triangle vertex {index} is out of range"),
            Self::DegenerateTriangle { triangle } => {
                write!(f, "triangle {triangle} repeats a vertex")
            }
            Self::ZeroAreaTriangle { triangle } => {
                write!(f, "triangle {triangle} has zero area")
            }
            Self::NotClosedManifold { region, reason } => {
                write!(f, "region {} is not a closed manifold: {reason}", region.0)
            }
            Self::DuplicateRegion { region } => write!(f, "duplicate region {}", region.0),
            Self::NoSolid => write!(f, "at least one solid region is required"),
            Self::SeedOnBoundary { region } => {
                write!(f, "seed for region {} lies on a mesh face", region.0)
            }
            Self::SeedNotLocated { region } => {
                write!(
                    f,
                    "seed for region {} is not inside the recovered mesh",
                    region.0
                )
            }
            Self::AmbiguousChamber { first, second } => write!(
                f,
                "regions {} and {} share one constraint chamber",
                first.0, second.0
            ),
            Self::UnlabeledChamber => {
                write!(f, "an enclosed chamber has no region seed")
            }
            Self::UnrecoveredConstraint { segments, facets } => write!(
                f,
                "constraint recovery left {segments} segments and {facets} facets unrecovered"
            ),
            Self::Budget {
                what,
                requested,
                maximum,
            } => write!(f, "{what} requested {requested} exceeds cap {maximum}"),
            Self::Audit { reason } => write!(f, "independent audit failed: {reason}"),
            Self::Mesh(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for VolumetricError {}

impl From<MeshError> for VolumetricError {
    fn from(value: MeshError) -> Self {
        Self::Mesh(value)
    }
}

/// Caps and recovery policy for one volumetricization.
#[derive(Debug, Clone, PartialEq)]
pub struct VolumetricPolicy {
    /// SI length unit of the vertex coordinates, e.g. `"m"`.
    pub length_unit: String,
    /// Segment/facet recovery caps.
    pub recovery: RecoveryOptions,
    /// Maximum admitted input vertices (Steiner points may grow past
    /// this only up to the tet cap's implied need; input itself refuses).
    pub max_vertices: usize,
    /// Maximum retained solid tetrahedra.
    pub max_tets: usize,
    /// Constrained refinement between recovery and carving; `None` solves
    /// on the recovered PLC itself (the pre-B2 behaviour).
    pub refinement: Option<RefinementOptions>,
}

/// Constrained-refinement policy (bridge plan B2, WORK 1): worst-first
/// circumcenter insertion inside the seeded chambers with the recovered
/// walls protected by the diametral-ball rule, re-recovering and re-auditing
/// after every round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinementOptions {
    /// Radius-edge target (2.0 is the classical safe bound).
    pub max_radius_edge: f64,
    /// Rounds of insert / re-recover / audit.
    pub max_rounds: u32,
    /// Total refinement Steiner budget (recovery keeps its own).
    pub max_steiner: u32,
    /// Split an encroached wall at its in-plane point instead of skipping
    /// the offender. OFF by default: MEASURED 2026-09-02 on the two-fin comb,
    /// 23 wall splits left 13 of 60 facets unrecoverable within the recovery
    /// budget even with incremental re-recovery (the re-tiled facets are not
    /// recognised: `tile:none` in the trace) — the next increment. With it
    /// off, refinement inserts only strictly interior circumcenters that
    /// encroach no wall's equatorial sphere, so walls are never broken.
    pub split_walls: bool,
}

impl Default for RefinementOptions {
    fn default() -> Self {
        RefinementOptions {
            max_radius_edge: 2.0,
            max_rounds: 8,
            max_steiner: 20_000,
            split_walls: false,
        }
    }
}

/// What constrained refinement did (receipt evidence).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinementEvidence {
    /// Rounds run (0 when refinement was off or nothing offended).
    pub rounds: u32,
    /// Circumcenters and facet split points inserted by refinement.
    pub steiner_inserted: u32,
    /// Steiner points the re-recovery passes added on top.
    pub recovery_steiner: u64,
    /// Worst radius-edge ratio inside the solid before refinement.
    pub worst_before: f64,
    /// Worst radius-edge ratio inside the solid after refinement.
    pub worst_after: f64,
    /// Offenders left inside the solid when refinement stopped.
    pub offenders_remaining: u32,
    /// Circumcenters that landed outside the solid without encroaching a
    /// wall (skipped).
    pub skipped_outside: u32,
    /// Insertions the minimum-edge policy yielded.
    pub protected_by_policy: u32,
    /// Wall splits (encroached facets split in place; none until that
    /// increment lands).
    pub walls_split: u32,
    /// Circumcenters not inserted because they would encroach a wall.
    pub encroach_skipped: u32,
    /// Why it stopped: `off`, `converged`, `round-cap`, `steiner-budget`,
    /// `tet-cap`, `no-progress`.
    pub stop: &'static str,
}

impl Default for RefinementEvidence {
    fn default() -> Self {
        RefinementEvidence {
            rounds: 0,
            steiner_inserted: 0,
            recovery_steiner: 0,
            worst_before: 0.0,
            worst_after: 0.0,
            offenders_remaining: 0,
            skipped_outside: 0,
            protected_by_policy: 0,
            walls_split: 0,
            encroach_skipped: 0,
            stop: "off",
        }
    }
}

impl RefinementEvidence {
    /// Canonical JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"rounds\":{},\"steiner_inserted\":{},\"recovery_steiner\":{},\
             \"worst_before\":{:.4},\"worst_after\":{:.4},\"offenders_remaining\":{},\
             \"skipped_outside\":{},\"protected_by_policy\":{},\"walls_split\":{},\
             \"encroach_skipped\":{},\"stop\":\"{}\"}}",
            self.rounds,
            self.steiner_inserted,
            self.recovery_steiner,
            self.worst_before,
            self.worst_after,
            self.offenders_remaining,
            self.skipped_outside,
            self.protected_by_policy,
            self.walls_split,
            self.encroach_skipped,
            self.stop
        )
    }
}

impl VolumetricPolicy {
    /// Conservative fixture-scale defaults.
    #[must_use]
    pub fn fixture_default(length_unit: impl Into<String>) -> Self {
        Self {
            length_unit: length_unit.into(),
            recovery: RecoveryOptions::default(),
            max_vertices: 4_096,
            max_tets: 65_536,
            refinement: None,
        }
    }
}

/// One closed surface component with a seed and a kind.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionSpec {
    /// Stable id.
    pub id: RegionId,
    /// Solid or cavity.
    pub kind: RegionKind,
    /// Strictly interior seed, in the same units as the vertices.
    pub seed: [f64; 3],
    /// Outward-oriented triangles into the shared vertex table.
    pub triangles: Vec<[u32; 3]>,
}

/// Unchecked caller PLC. The only public constructor of later states
/// is [`UnverifiedPlc::admit`].
#[derive(Debug, Clone, PartialEq)]
pub struct UnverifiedPlc {
    vertices: Vec<[f64; 3]>,
    regions: Vec<RegionSpec>,
    /// `Some`: flat faces may be recovered whole, keeping these patches apart.
    patches: Option<Vec<BTreeSet<[u32; 3]>>>,
    /// `Some`: how far apart the mesh gets its points.
    apart: Option<f64>,
}

/// Closed-manifold, finite, uniquely labeled PLC.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmittedPlc {
    vertices: Vec<[f64; 3]>,
    regions: Vec<RegionSpec>,
    unique_facets: Vec<[u32; 3]>,
    walls: Vec<Wall>,
    unique_segments: Vec<[u32; 2]>,
    whole: Option<WholeWalls>,
    /// Points were laid at a distance the caller chose, and facets may be much
    /// longer than wide.
    strips: bool,
    policy: VolumetricPolicy,
}

/// Delaunay complex with every PLC constraint present as mesh faces.
#[derive(Debug)]
pub struct ConstraintRecoveredPlc {
    tetra: Tetrahedralization,
    regions: Vec<RegionSpec>,
    correspondence: FacetCorrespondence,
    unique_facets: Vec<[u32; 3]>,
    walls: Vec<Wall>,
    unique_segments: Vec<[u32; 2]>,
    policy: VolumetricPolicy,
    recovery: RecoveryEvidence,
}

/// What segment and facet recovery did, retained so a receipt can
/// reproduce the mesh row (budgets used, Steiner points, rounds) without
/// re-running the kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecoveryEvidence {
    /// Constrained refinement between recovery and carving.
    pub refinement: RefinementEvidence,
    /// The recovery policy that ran.
    pub options: RecoveryOptions,
    /// Segment recovery statistics.
    pub segments: RecoveryStats,
    /// Facet recovery statistics.
    pub facets: FacetRecoveryStats,
    /// Set when the body's own triangles could not all be recovered and its
    /// flat faces were recovered whole instead.
    pub whole_walls: Option<WholeWalls>,
}

impl RecoveryEvidence {
    /// Canonical JSON ledger row. `whole_walls` is absent, not null, for a
    /// body recovered triangle by triangle.
    #[must_use]
    pub fn to_json(&self) -> String {
        let whole = self.whole_walls.map_or(String::new(), |whole| {
            format!(",\"whole_walls\":{}", whole.to_json())
        });
        format!(
            "{{\"max_depth\":{},\"max_steiner\":{},\"segments\":{},\"facets\":{}{whole}}}",
            self.options.max_depth,
            self.options.max_steiner,
            self.segments.to_json(),
            self.facets.to_json()
        )
    }
}

/// Tet-quality census of a retained complex (disclosure, not enforcement:
/// the audited volume is exact even when the shapes are poor). Angles route
/// through `fs_math::det` so the census is bit-identical across targets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QualityCensus {
    /// Retained solid tets.
    pub tets: usize,
    /// Positions referenced by the complex (input + Steiner).
    pub vertices: usize,
    /// Smallest dihedral angle over all tets, degrees.
    pub min_dihedral_deg: f64,
    /// Largest circumradius-to-shortest-edge ratio over tets that are not
    /// flat (flat tets are counted separately; their ratio is unbounded).
    pub max_radius_edge: f64,
    /// Tets whose smallest dihedral is below 5 degrees.
    pub slivers_below_5deg: u32,
    /// Tets whose volume is below 1e-9 of the largest tet's volume —
    /// coplanar quadruples the kernel's symbolic perturbation admits.
    pub flat_tets: u32,
}

impl QualityCensus {
    /// Canonical JSON ledger row.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"tets\":{},\"vertices\":{},\"min_dihedral_deg\":{},\"max_radius_edge\":{},\
             \"slivers_below_5deg\":{},\"flat_tets\":{}}}",
            self.tets,
            self.vertices,
            self.min_dihedral_deg,
            self.max_radius_edge,
            self.slivers_below_5deg,
            self.flat_tets
        )
    }
}

/// Outcome of the flat-tet repair pass (disclosure; the audit re-checks the
/// complex afterwards, so these counts never stand in for it).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FlatTetRepair {
    /// Retained tets whose volume was below 1e-9 of the largest tet's or
    /// whose smallest dihedral angle was below 1° (CONTRACT item 22).
    pub found: u32,
    /// Flat tets and slivers no longer present after the pass
    /// (`found - unrepaired`).
    pub repaired: u32,
    /// Flat tets and slivers remaining after the pass (a face or ring face
    /// on a wall, a ring crossing a region, an open ring, or neither a
    /// volume-conserving fan nor, in [`volumetricize`], one new interior
    /// vertex that does not mint another thin tet).
    pub unrepaired: u32,
    /// Repair rounds run.
    pub rounds: u32,
    /// Steiner perturbation rounds accepted after flip/drop repair (CONTRACT item 23).
    pub perturbation_rounds: u32,
}

impl FlatTetRepair {
    /// Canonical JSON ledger row.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"found\":{},\"repaired\":{},\"unrepaired\":{},\"rounds\":{}}}",
            self.found, self.repaired, self.unrepaired, self.rounds
        )
    }
}

/// Carved, region-labeled solid tets. Not yet independently audited.
#[derive(Debug, Clone, PartialEq)]
pub struct LabeledTetComplex {
    positions: Vec<[f64; 3]>,
    tets: Vec<[u32; 4]>,
    region_of_tet: Vec<RegionId>,
    source_faces: Vec<([u32; 3], u32)>,
    length_unit: String,
    recovery: RecoveryEvidence,
    flat_repair: FlatTetRepair,
}

/// Volume witness computed by the auditor, not the producer flood.
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeConservationWitness {
    /// Accumulation method.
    pub method: VolumeMethod,
    /// Length unit copied from policy.
    pub length_unit: String,
    /// Cubic unit (`"{length_unit}^3"`).
    pub cubic_unit: String,
    /// Per-region retained volume (producer triple-product).
    pub per_region_producer: Vec<(RegionId, f64)>,
    /// Per-region retained volume (auditor homogeneous determinant).
    pub per_region_auditor: Vec<(RegionId, f64)>,
    /// Closed-surface volume of each solid region.
    pub per_region_surface: Vec<(RegionId, f64)>,
    /// Discarded cavity volume by auditor tet formula.
    pub excluded_cavity: f64,
    /// Discarded exterior volume by auditor tet formula.
    pub excluded_exterior: f64,
}

/// Independently audited labeled volume. The only type that satisfies
/// downstream geometry authority for this leaf.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditedLabeledTetComplex {
    labeled: LabeledTetComplex,
    witness: VolumeConservationWitness,
}

impl UnverifiedPlc {
    /// Wrap caller geometry. No checks run here.
    #[must_use]
    pub fn new(vertices: Vec<[f64; 3]>, regions: Vec<RegionSpec>) -> Self {
        Self {
            vertices,
            regions,
            patches: None,
            apart: None,
        }
    }

    /// Lets [`volumetricize`] recover the flat faces of this body whole when
    /// its own triangles cannot all be recovered, or leave slivers.
    ///
    /// Each of `patches` holds the facets the caller will address as one
    /// surface. No flat face is joined across the edge of a patch, so
    /// `source_faces` still gives every patch exactly; within one flat face a
    /// mesh face is attributed to the input triangle under its centroid.
    /// Vertices may move by the rounding error of single-precision
    /// coordinates, and [`RecoveryEvidence::whole_walls`] records how far.
    #[must_use]
    pub fn allowing_whole_walls(mut self, patches: Vec<Vec<[u32; 3]>>) -> Self {
        let sorted = |patch: Vec<[u32; 3]>| patch.into_iter().map(sorted3).collect();
        self.patches = Some(patches.into_iter().map(sorted).collect());
        self
    }

    /// Asks [`volumetricize`] for points about `spacing` apart, in the length
    /// unit of the body, on its edges, on its faces and inside it.
    ///
    /// Its flat faces are recovered whole, as [`Self::allowing_whole_walls`]
    /// describes, with the patches given there. The body's own corners stay,
    /// however close they lie. A spacing that leaves a tet without volume is
    /// tried again up to about three times finer. Slivers stay, and
    /// [`LabeledTetComplex::flat_repair`] counts them.
    #[must_use]
    pub fn with_points_apart(mut self, spacing: f64) -> Self {
        self.apart = Some(spacing);
        self
    }

    /// Finite coords, unique region ids, closed 2-manifold per region.
    ///
    /// # Errors
    /// [`VolumetricError`] for every listed admission refusal.
    pub fn admit(
        self,
        policy: VolumetricPolicy,
        cx: &Cx<'_>,
    ) -> Result<AdmittedPlc, VolumetricError> {
        if policy.length_unit.is_empty() {
            return Err(VolumetricError::MissingUnit);
        }
        if self.vertices.len() < 4 {
            return Err(VolumetricError::TooFewVertices {
                got: self.vertices.len(),
            });
        }
        if self.vertices.len() > policy.max_vertices {
            return Err(VolumetricError::Budget {
                what: "vertices",
                requested: self.vertices.len(),
                maximum: policy.max_vertices,
            });
        }
        for p in &self.vertices {
            cx.checkpoint().map_err(MeshError::from)?;
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(VolumetricError::NonFinite { what: "vertex" });
            }
        }
        let mut seen = BTreeSet::new();
        let mut solids = 0usize;
        let mut unique_faces: BTreeSet<[u32; 3]> = BTreeSet::new();
        for region in &self.regions {
            cx.checkpoint().map_err(MeshError::from)?;
            if !seen.insert(region.id) {
                return Err(VolumetricError::DuplicateRegion { region: region.id });
            }
            if !region.seed[0].is_finite()
                || !region.seed[1].is_finite()
                || !region.seed[2].is_finite()
            {
                return Err(VolumetricError::NonFinite { what: "seed" });
            }
            if region.kind == RegionKind::Solid {
                solids += 1;
            }
            check_closed_manifold(&self.vertices, region)?;
            for &tri in &region.triangles {
                let mut key = tri;
                key.sort_unstable();
                unique_faces.insert(key);
            }
        }
        if solids == 0 {
            return Err(VolumetricError::NoSolid);
        }
        let unique_facets: Vec<[u32; 3]> = unique_faces.into_iter().collect();
        let walls: Vec<Wall> = (0u32..)
            .zip(&unique_facets)
            .map(|(index, facet)| Wall::single(index, *facet))
            .collect();
        let mut segs = BTreeSet::new();
        for wall in &walls {
            for (u, v) in wall.outline_edges() {
                let seg = if self.vertices.len() <= 32 {
                    if (crate::delaunay::coord_key(self.vertices[u as usize]), u)
                        <= (crate::delaunay::coord_key(self.vertices[v as usize]), v)
                    {
                        [u, v]
                    } else {
                        [v, u]
                    }
                } else {
                    sorted2(u, v)
                };
                segs.insert(seg);
            }
        }
        let mut unique_segments: Vec<[u32; 2]> = segs.into_iter().collect();
        if self.vertices.len() <= 32 {
            unique_segments.sort_by_key(|&s| {
                (
                    s.map(|v| crate::delaunay::coord_key(self.vertices[v as usize])),
                    s,
                )
            });
        }
        Ok(AdmittedPlc {
            vertices: self.vertices,
            regions: self.regions,
            unique_facets,
            walls,
            unique_segments,
            whole: None,
            strips: false,
            policy,
        })
    }
}

impl AdmittedPlc {
    /// Incremental Delaunay of the PLC vertices plus segment/facet recovery.
    ///
    /// # Errors
    /// Kernel errors, cancellation, or honest unrecovered constraints.
    pub fn recover(self, cx: &Cx<'_>) -> Result<ConstraintRecoveredPlc, VolumetricError> {
        if let Some(path) = std::env::var_os("FS_MESH_DUMP_PLC") {
            // Debug aid: the admitted PLC exactly as the mesher sees it (`p x
            // y z` per vertex in order, `s id x y z` per region seed, `r id a
            // b c` per region triangle), so a failure seen through a product
            // path can be replayed in a crate test.
            let mut out = String::new();
            for p in &self.vertices {
                writeln!(out, "p {:?} {:?} {:?}", p[0], p[1], p[2])
                    .expect("writing to a String cannot fail");
            }
            for region in &self.regions {
                writeln!(
                    out,
                    "s {} {:?} {:?} {:?}",
                    region.id.0, region.seed[0], region.seed[1], region.seed[2]
                )
                .expect("writing to a String cannot fail");
                for t in &region.triangles {
                    writeln!(out, "r {} {} {} {}", region.id.0, t[0], t[1], t[2])
                        .expect("writing to a String cannot fail");
                }
            }
            if let Err(err) = std::fs::write(&path, out) {
                eprintln!(
                    "TRACE recovery: PLC dump to {} failed: {err}",
                    PlcDumpPath(&path)
                );
            }
        }
        let points: Vec<Point3> = self
            .vertices
            .iter()
            .map(|p| Point3::new(p[0], p[1], p[2]))
            .collect();
        let mut tetra = delaunay(&points, cx)?;
        let (seg_stats, _) =
            recover_segments(&mut tetra, &self.unique_segments, self.policy.recovery, cx)?;
        let (facet_stats, correspondence) = if self.vertices.len() <= 32 && self.whole.is_none() {
            let mut order: Vec<(usize, [u32; 3])> = self
                .unique_facets
                .iter()
                .copied()
                .enumerate()
                .map(|(idx, mut f)| {
                    f.sort_by_key(|&v| (crate::delaunay::coord_key(self.vertices[v as usize]), v));
                    (idx, f)
                })
                .collect();
            order.sort_by_key(|&(idx, f)| {
                (
                    f.map(|v| crate::delaunay::coord_key(self.vertices[v as usize])),
                    f,
                    idx,
                )
            });
            let facet_loops: Vec<Vec<u32>> =
                order.iter().map(|&(_, f)| vec![f[0], f[1], f[2]]).collect();
            let (stats, mut corr) =
                recover_facets(&mut tetra, &facet_loops, self.policy.recovery, cx)?;
            for (_, fid) in &mut corr.rows {
                *fid = u32::try_from(order[*fid as usize].0).expect("facet index fits u32");
            }
            corr.rows.sort_by_key(|&(face, fid)| (fid, face));
            (stats, corr)
        } else {
            // A joined wall starts from the points that lie on it.
            let mut seeds = Vec::new();
            for (id, wall) in (0u32..).zip(&self.walls) {
                if wall.facets.len() > 1 {
                    let tiles = wall.tiles(&tetra.mesh.points, &self.unique_facets, cx)?;
                    seeds.extend(tiles.into_iter().map(|tile| (tile, id)));
                }
            }
            recover_walls(
                &mut tetra,
                (&self.unique_facets, &self.walls),
                (&[], &seeds),
                self.strips,
                self.policy.recovery,
                cx,
            )?
        };
        // Audit FIRST: a kernel defect (a swallowed vertex, a non-Delaunay
        // cavity) shows up as unrecoverable constraints, and the constraint
        // count would mislabel it as a recovery budget problem.
        if !tetra.audit(false).clean() {
            return Err(VolumetricError::Audit {
                reason: "recovered complex failed the exact Delaunay audit",
            });
        }
        if seg_stats.unrecovered > 0 || facet_stats.unrecovered > 0 {
            return Err(VolumetricError::UnrecoveredConstraint {
                segments: seg_stats.unrecovered,
                facets: facet_stats.unrecovered,
            });
        }
        let recovered = ConstraintRecoveredPlc {
            tetra,
            regions: self.regions,
            correspondence,
            unique_facets: self.unique_facets,
            walls: self.walls,
            unique_segments: self.unique_segments,
            recovery: RecoveryEvidence {
                options: self.policy.recovery,
                refinement: RefinementEvidence::default(),
                segments: seg_stats,
                facets: facet_stats,
                whole_walls: self.whole,
            },
            policy: self.policy,
        };
        recovered.check_tile_surface_closed()?;
        Ok(recovered)
    }
}

impl ConstraintRecoveredPlc {
    /// The tiles of a region's facets must form a closed surface: every
    /// tile edge used exactly twice within the region. That is the property
    /// the seed flood relies on — the walls separate the region from the
    /// exterior only if they close — and per-facet tiling cannot prove it
    /// alone: two coplanar facets sharing a segment may each be tiled
    /// legitimately yet with different vertex chains along that segment
    /// (one through a recovery midpoint, one across the original edge when
    /// the midpoint sits a rounding hair off the line), leaving a sliver-
    /// shaped hole the flood walks through. Refused here with the gap
    /// named (trace `FS_MESH_TRACE_RECOVERY`), not downstream as a winding
    /// failure on some zero-volume tet.
    fn check_tile_surface_closed(&self) -> Result<(), VolumetricError> {
        for region in &self.regions {
            let gaps = tile_surface_gaps(&self.correspondence.rows, &self.unique_facets, region);
            if gaps.is_empty() {
                continue;
            }
            if std::env::var_os("FS_MESH_TRACE_RECOVERY").is_some() {
                let edges = crate::recovery::edge_set_of(&self.tetra);
                let shown: Vec<String> = gaps
                    .iter()
                    .take(16)
                    .map(|(edge, uses)| {
                        let p = &self.tetra.mesh.points;
                        format!(
                            "{edge:?}x{uses} mesh-edge:{} {:?}-{:?}",
                            edges.contains(edge),
                            p[edge[0] as usize],
                            p[edge[1] as usize]
                        )
                    })
                    .collect();
                eprintln!(
                    "TRACE recovery: region {} tile surface is not closed: {} edges used other than twice: {}",
                    region.id.0,
                    gaps.len(),
                    shown.join(" ")
                );
            }
            return Err(VolumetricError::Audit {
                reason: "recovered facet tiles do not close the region surface",
            });
        }
        Ok(())
    }

    /// The tets of every seeded chamber (what carve-and-label will keep),
    /// by the same flood carve uses; `None` when a seed cannot be located
    /// (carve will report that refusal).
    fn inside_tets(&self) -> Option<BTreeSet<u32>> {
        let mesh = &self.tetra.mesh;
        let walls: BTreeSet<[u32; 3]> = self
            .correspondence
            .rows
            .iter()
            .map(|(face, _)| *face)
            .collect();
        let live = live_real_tets(mesh);
        let mut inside = BTreeSet::new();
        for region in &self.regions {
            let tet = locate_seed_tet(mesh, region.seed, &live, &walls).ok()?;
            inside.extend(flood_chamber(mesh, tet, &walls));
        }
        Some(inside)
    }

    /// Constrained refinement (bridge plan B2, WORK 1): rounds of worst-first
    /// circumcenter insertion inside the seeded chambers with the recovered
    /// walls protected (`refine::refine_constrained_round`), each followed by
    /// segment and facet re-recovery and the exact Delaunay audit, until no
    /// tet inside the solid exceeds the radius-edge target or a cap stops it.
    /// Volumes, walls and labels are preserved by construction: refinement
    /// inserts points strictly inside the solid or on its facets, and the
    /// re-recovered correspondence is what carve-and-label reads.
    ///
    /// # Errors
    /// A re-recovery that leaves a constraint unrecovered, or an audit that
    /// fails, refuses like `recover` does; cancellation propagates.
    pub fn refine_constrained(
        mut self,
        opts: RefinementOptions,
        cx: &Cx<'_>,
    ) -> Result<Self, VolumetricError> {
        let mut evidence = RefinementEvidence {
            stop: "converged",
            ..RefinementEvidence::default()
        };
        let refine_opts = crate::refine::RefineOptions {
            max_radius_edge: opts.max_radius_edge,
            max_steiner: opts.max_steiner,
            split_hull_facets: opts.split_walls,
            min_edge_factor: 0.25,
        };
        let mut stats = crate::refine::RefineStats::default();
        let mut split_points: Vec<(u32, u32)> = Vec::new();
        let Some(inside0) = self.inside_tets() else {
            evidence.stop = "seed-unlocatable";
            self.recovery.refinement = evidence;
            return Ok(self);
        };
        let (worst0, offenders0) =
            crate::refine::inside_offenders(&self.tetra, &inside0, opts.max_radius_edge);
        evidence.worst_before = worst0;
        evidence.worst_after = worst0;
        evidence.offenders_remaining = offenders0;
        let mut inside = inside0;
        loop {
            if evidence.offenders_remaining == 0 {
                evidence.stop = "converged";
                break;
            }
            if evidence.rounds >= opts.max_rounds {
                evidence.stop = "round-cap";
                break;
            }
            if evidence.steiner_inserted >= opts.max_steiner {
                evidence.stop = "steiner-budget";
                break;
            }
            if inside.len() >= self.policy.max_tets {
                evidence.stop = "tet-cap";
                break;
            }
            let budget = opts.max_steiner - evidence.steiner_inserted;
            let inserted = crate::refine::refine_constrained_round(
                &mut self.tetra,
                &self.correspondence.rows,
                &inside,
                refine_opts,
                budget,
                (&mut stats, &mut split_points),
                cx,
            )?;
            evidence.rounds += 1;
            if inserted == 0 {
                evidence.stop = "no-progress";
                break;
            }
            evidence.steiner_inserted += inserted;
            self.recover_refinement_round(&split_points, &mut evidence, inserted, cx)?;
            let Some(next_inside) = self.inside_tets() else {
                evidence.stop = "seed-unlocatable";
                break;
            };
            inside = next_inside;
            let (worst, offenders) =
                crate::refine::inside_offenders(&self.tetra, &inside, opts.max_radius_edge);
            evidence.worst_after = worst;
            evidence.offenders_remaining = offenders;
        }
        evidence.skipped_outside = stats.skipped_outside_hull;
        evidence.protected_by_policy = stats.protected_by_policy;
        evidence.walls_split = stats.hull_facets_split;
        evidence.encroach_skipped = stats.unrefinable_remaining;
        self.recovery.refinement = evidence;
        Ok(self)
    }

    /// Re-recover constraints crossed by insertions, then audit the same round.
    fn recover_refinement_round(
        &mut self,
        split_points: &[(u32, u32)],
        evidence: &mut RefinementEvidence,
        inserted: u32,
        cx: &Cx<'_>,
    ) -> Result<(), VolumetricError> {
        let (seg_stats, _) = recover_segments(
            &mut self.tetra,
            &self.unique_segments,
            self.policy.recovery,
            cx,
        )?;
        let mut wall_of = vec![0u32; self.unique_facets.len()];
        for (id, wall) in (0u32..).zip(&self.walls) {
            for &facet in &wall.facets {
                wall_of[facet as usize] = id;
            }
        }
        let splits: Vec<(u32, u32)> = split_points
            .iter()
            .map(|&(facet, vertex)| (wall_of[facet as usize], vertex))
            .collect();
        let seeds: Vec<([u32; 3], u32)> = self
            .correspondence
            .rows
            .iter()
            .map(|&(tile, facet)| (tile, wall_of[facet as usize]))
            .collect();
        let (facet_stats, correspondence) = recover_walls(
            &mut self.tetra,
            (&self.unique_facets, &self.walls),
            (&splits, &seeds),
            false,
            self.policy.recovery,
            cx,
        )?;
        evidence.recovery_steiner += seg_stats.steiner_inserted + facet_stats.steiner_inserted;
        if std::env::var_os("FS_MESH_TRACE_RECOVERY").is_some() {
            eprintln!(
                "TRACE refine round {}: inserted {} (splits so far {}), recovery: segments {}/{} unrecovered {}, facets {}/{} unrecovered {} rounds_used {} steiner {}",
                evidence.rounds,
                inserted,
                split_points.len(),
                seg_stats.recovered,
                seg_stats.segments_in,
                seg_stats.unrecovered,
                facet_stats.recovered,
                facet_stats.facets_in,
                facet_stats.unrecovered,
                facet_stats.rounds_used,
                facet_stats.steiner_inserted
            );
        }
        if !self.tetra.audit(false).clean() {
            return Err(VolumetricError::Audit {
                reason: "refined complex failed the exact Delaunay audit",
            });
        }
        if seg_stats.unrecovered > 0 || facet_stats.unrecovered > 0 {
            return Err(VolumetricError::UnrecoveredConstraint {
                segments: seg_stats.unrecovered,
                facets: facet_stats.unrecovered,
            });
        }
        self.correspondence = correspondence;
        self.check_tile_surface_closed()
    }
}

impl ConstraintRecoveredPlc {
    /// Seed-flood through non-constraint faces, discard exterior and cavities.
    ///
    /// # Errors
    /// Seed location, ambiguous/unlabeled chambers, budget.
    pub fn carve_and_label(self, cx: &Cx<'_>) -> Result<LabeledTetComplex, VolumetricError> {
        let mesh = &self.tetra.mesh;
        let walls: BTreeSet<[u32; 3]> = self
            .correspondence
            .rows
            .iter()
            .map(|(face, _)| *face)
            .collect();
        let live = live_real_tets(mesh);
        let mut assigned: BTreeMap<u32, RegionId> = BTreeMap::new();
        let mut chamber_of: BTreeMap<u32, RegionId> = BTreeMap::new();
        for region in &self.regions {
            cx.checkpoint().map_err(MeshError::from)?;
            let tet = locate_seed_tet(mesh, region.seed, &live, &walls).map_err(|on_wall| {
                if on_wall {
                    VolumetricError::SeedOnBoundary { region: region.id }
                } else {
                    VolumetricError::SeedNotLocated { region: region.id }
                }
            })?;
            if let Some(&other) = chamber_of.get(&tet) {
                return Err(VolumetricError::AmbiguousChamber {
                    first: other,
                    second: region.id,
                });
            }
            let chamber = flood_chamber(mesh, tet, &walls);
            for &member in &chamber {
                if let Some(&other) = chamber_of.get(&member) {
                    return Err(VolumetricError::AmbiguousChamber {
                        first: other,
                        second: region.id,
                    });
                }
                chamber_of.insert(member, region.id);
                if region.kind == RegionKind::Solid {
                    assigned.insert(member, region.id);
                }
            }
        }
        let leftover: Vec<u32> = live
            .iter()
            .copied()
            .filter(|t| !chamber_of.contains_key(t))
            .collect();
        let leftover_chambers = leftover_components(mesh, &leftover, &walls);
        for chamber in leftover_chambers {
            cx.checkpoint().map_err(MeshError::from)?;
            if chamber_is_enclosed(mesh, &chamber, &walls) {
                return Err(VolumetricError::UnlabeledChamber);
            }
        }
        let mut kept: Vec<(RegionId, [u32; 4])> = assigned
            .iter()
            .map(|(&t, &region)| {
                (
                    region,
                    canonical_positive_tet(&mesh.points, mesh.tets[t as usize]),
                )
            })
            .collect();
        kept.sort_unstable_by_key(|(region, tet)| {
            let mut s = *tet;
            s.sort_unstable();
            (*region, tet_coord_keys(&mesh.points, *tet), s)
        });
        if kept.len() > self.policy.max_tets {
            return Err(VolumetricError::Budget {
                what: "tets",
                requested: kept.len(),
                maximum: self.policy.max_tets,
            });
        }
        if kept.is_empty() {
            return Err(VolumetricError::Audit {
                reason: "no solid tetrahedra remained after carving",
            });
        }
        let tets: Vec<[u32; 4]> = kept.iter().map(|(_, t)| *t).collect();
        let region_of_tet: Vec<RegionId> = kept.iter().map(|(r, _)| *r).collect();
        let kept_faces: BTreeSet<[u32; 3]> =
            tets.iter().flat_map(|tet| tet_sorted_faces(*tet)).collect();
        let source_faces: Vec<([u32; 3], u32)> = self
            .correspondence
            .rows
            .into_iter()
            .filter(|(face, _)| kept_faces.contains(face))
            .collect();
        Ok(LabeledTetComplex {
            positions: mesh.points.clone(),
            tets,
            region_of_tet,
            source_faces,
            length_unit: self.policy.length_unit,
            recovery: self.recovery,
            flat_repair: FlatTetRepair::default(),
        })
    }
}

impl LabeledTetComplex {
    /// Vertex coordinates, input order then Steiner.
    #[must_use]
    pub fn positions(&self) -> &[[f64; 3]] {
        &self.positions
    }

    /// Positively oriented retained solid tets, deterministic order.
    #[must_use]
    pub fn tets(&self) -> &[[u32; 4]] {
        &self.tets
    }

    /// Region of `tets()[i]`.
    #[must_use]
    pub fn region_of_tet(&self) -> &[RegionId] {
        &self.region_of_tet
    }

    /// Recovered PLC faces that remain on a retained tet, with parent facet.
    #[must_use]
    pub fn source_faces(&self) -> &[([u32; 3], u32)] {
        &self.source_faces
    }

    /// Length unit of the coordinates.
    #[must_use]
    pub fn length_unit(&self) -> &str {
        &self.length_unit
    }

    /// Segment/facet recovery evidence retained from the producer.
    #[must_use]
    pub const fn recovery(&self) -> &RecoveryEvidence {
        &self.recovery
    }

    /// What the flat-tet repair did (see [`Self::repair_flat_tets`]).
    #[must_use]
    pub const fn flat_repair(&self) -> &FlatTetRepair {
        &self.flat_repair
    }

    /// Remove zero-volume tets by 2-2 flips.
    ///
    /// A flat tet is a coplanar, co-circular quadruple the kernel's symbolic
    /// perturbation admits between two triangulations of the same planar
    /// quad: its faces `abc, acd` (diagonal `ac`) are shared with the tets
    /// on one side and `abd, bcd` (diagonal `bd`) with the tets on the other.
    /// When the two tets on one side share a single apex `p`, re-triangulating
    /// that side with the other diagonal — `(a,b,c,p),(a,c,d,p)` becomes
    /// `(a,b,d,p),(b,c,d,p)` — makes both sides agree and the flat tet
    /// disappears. The union, the boundary faces and the region labels are
    /// unchanged by construction; a flip is committed only if both new tets
    /// are positively oriented and their volumes sum to the two old ones
    /// (a non-convex quad fails that), and never when a face of the flat tet
    /// is a source (wall) face or the regions differ. Everything else is
    /// counted `unrepaired`. In a P1 solve a flat tet pins its four nodes to
    /// one value, so leaving them in is a silent constraint; the census that
    /// follows this pass is what the receipt discloses.
    pub fn repair_flat_tets(&mut self) -> FlatTetRepair {
        self.repair_flat_tets_adding(false)
    }

    /// [`Self::repair_flat_tets`]; with `points`, a tet no flip removes may
    /// cost one new interior vertex (see [`Self::cone_flat_ring`]).
    fn repair_flat_tets_adding(&mut self, points: bool) -> FlatTetRepair {
        let mut report = FlatTetRepair::default();
        let volume =
            |positions: &[[f64; 3]], tet: [u32; 4]| tet_volume_triple(positions, tet).abs();
        let largest = self
            .tets
            .iter()
            .map(|tet| volume(&self.positions, *tet))
            .fold(0.0f64, f64::max);
        // A tet is repaired when it is flat by volume OR a sliver by dihedral:
        // the two triangulations of a facet that an f32 import left a
        // rounding hair apart make tets whose volume is 1e-6 of the largest
        // (never "flat") and whose smallest dihedral is 1e-6 degrees. Both
        // pin the P1 solve the same way; the conduction floor is 1 degree.
        let volume_flat =
            |positions: &[[f64; 3]], tet: [u32; 4]| volume(positions, tet) <= 1e-9 * largest;
        let is_flat = |positions: &[[f64; 3]], tet: [u32; 4]| {
            volume_flat(positions, tet) || {
                let p: [[f64; 3]; 4] = core::array::from_fn(|k| positions[tet[k] as usize]);
                crate::exude::min_dihedral_deg(&p) < REPAIR_SLIVER_DIHEDRAL_DEG
            }
        };
        report.found = u32::try_from(
            self.tets
                .iter()
                .filter(|tet| is_flat(&self.positions, **tet))
                .count(),
        )
        .expect("tet count fits u32");
        if report.found == 0 {
            return report;
        }
        let mut gave_up: BTreeSet<[u32; 4]> = BTreeSet::new();
        // Attempts are bounded by the census, not by a fixed round count: a
        // hard 32 silently capped the pass at 32 removals however many
        // candidates there were (MEASURED 2026-09-03 on a 128-segment
        // tessellated cylinder: 767 found, 17 repaired). A refused attempt
        // changes nothing, so the face map is rebuilt only after a commit and
        // a body full of irreparable slivers costs one sweep, not one rebuild
        // per candidate.
        let attempt_cap = report.found.saturating_mul(2).saturating_add(64);
        let mut attempts = 0u32;
        // Zero-volume tets are FATAL (they pin four nodes to one value) and
        // few, so every one is attempted. Dihedral slivers are a QUALITY
        // problem: on a tessellation whose every rim is co-circular they
        // number in the hundreds, no flip helps (their neighbours are slivers
        // too), and the body needs refinement — so their attempts are capped
        // and what remains is disclosed. MEASURED 2026-09-03, 128-segment
        // cylinder: 529 sliver candidates, 159 removable, 12 s of sweeps for
        // a mesh whose census (1662 slivers under 5°, radius-edge 1661) the
        // conduction floor refuses either way.
        let mut sliver_attempts = 0u32;
        // The face map and each tet's (flat, zero-volume) classification are
        // kept CURRENT across commits from an index diff of the tet array,
        // instead of rebuilt and re-measured (dihedrals, atan) over every tet
        // per sweep: a commit touches a handful of slots, and the rescan made
        // repair O(commits x tets). MEASURED 2026-09-30: a third of a
        // 16.6k-facet oblique plate's mesh. Lists stay in index order, as a
        // rebuild produces them, so every decision is the rescan's.
        let classify = |positions: &[[f64; 3]], tet: [u32; 4]| {
            (is_flat(positions, tet), volume_flat(positions, tet))
        };
        let mut flat_of: Vec<(bool, bool)> = self
            .tets
            .iter()
            .map(|tet| classify(&self.positions, *tet))
            .collect();
        let mut by_face: BTreeMap<[u32; 3], Vec<usize>> = BTreeMap::new();
        for (index, tet) in self.tets.iter().enumerate() {
            for face in tet_sorted_faces(*tet) {
                by_face.entry(face).or_default().push(index);
            }
        }
        let mut snapshot = self.tets.clone();
        let mut progressed = false;
        'sweeps: loop {
            report.rounds += 1;
            // Bring the face map and classifications to the current tets.
            self.update_flat_repair_cache(&mut snapshot, &mut flat_of, &mut by_face, &classify);
            // Walls are re-read per sweep: dropping a boundary flat tet moves
            // two wall faces (see `drop_boundary_flat`).
            let walls: BTreeSet<[u32; 3]> =
                self.source_faces.iter().map(|(face, _)| *face).collect();
            // Candidates for this sweep, ZERO-VOLUME FIRST (`false < true`):
            // a fatal tet must not be starved of fresh face maps by the
            // sliver budget (MEASURED: sharing one queue left 53 zero-volume
            // tets on the 128-segment cylinder where priority leaves 1).
            let candidates = self.flat_repair_candidates(&flat_of, &gave_up);
            let mut committed = false;
            for (is_sliver, flat_index) in candidates {
                let flat = self.tets[flat_index];
                let mut key = flat;
                key.sort_unstable();
                if attempts >= attempt_cap {
                    break 'sweeps;
                }
                if is_sliver {
                    if sliver_attempts >= SLIVER_ATTEMPT_CAP {
                        gave_up.insert(key);
                        continue;
                    }
                    sliver_attempts += 1;
                }
                let degenerate = !is_sliver;
                attempts += 1;
                let region = self.region_of_tet[flat_index];
                let flipped = self
                    .try_remove_flat(flat_index, flat, region, &by_face, &walls, largest, points);
                // Dropping removes the tet's volume from the region: exact
                // only for a zero-volume flat, so a sliver that resists every
                // flip stays disclosed rather than shaved off.
                if flipped
                    || (degenerate && self.drop_boundary_flat(flat_index, region, &by_face, &walls))
                {
                    // The mesh changed under `by_face`: re-sweep.
                    committed = true;
                    break;
                }
                gave_up.insert(key);
            }
            if committed {
                progressed = true;
            } else if points && progressed {
                // A tet whose ring held another flat one may go now that the
                // other has gone.
                gave_up.clear();
                progressed = false;
            } else {
                break;
            }
        }
        if report.rounds > 1 {
            self.canonicalize_tet_order();
        }
        self.trace_remaining_flat_tets(largest, &is_flat, &volume);
        // Outcomes, not events: a census after the loop is what the receipt
        // discloses, so `unrepaired` is exactly what remains.
        report.unrepaired = u32::try_from(
            self.tets
                .iter()
                .filter(|tet| is_flat(&self.positions, **tet))
                .count(),
        )
        .expect("tet count fits u32");
        report.repaired = report.found.saturating_sub(report.unrepaired);
        self.flat_repair = report;
        report
    }

    fn canonicalize_tet_order(&mut self) {
        let mut order: Vec<usize> = (0..self.tets.len()).collect();
        order.sort_unstable_by_key(|&i| {
            let tet = self.tets[i];
            let mut s = tet;
            s.sort_unstable();
            (
                self.region_of_tet[i],
                tet_coord_keys(&self.positions, tet),
                s,
            )
        });
        self.tets = order.iter().map(|&i| self.tets[i]).collect();
        self.region_of_tet = order.iter().map(|&i| self.region_of_tet[i]).collect();
    }

    fn update_flat_repair_cache(
        &self,
        snapshot: &mut Vec<[u32; 4]>,
        flat_of: &mut Vec<(bool, bool)>,
        by_face: &mut BTreeMap<[u32; 3], Vec<usize>>,
        classify: &impl Fn(&[[f64; 3]], [u32; 4]) -> (bool, bool),
    ) {
        for index in 0..snapshot.len().max(self.tets.len()) {
            let (old, new) = (snapshot.get(index).copied(), self.tets.get(index).copied());
            if old == new {
                continue;
            }
            if let Some(old) = old {
                for face in tet_sorted_faces(old) {
                    if let Some(list) = by_face.get_mut(&face) {
                        list.retain(|&i| i != index);
                        if list.is_empty() {
                            by_face.remove(&face);
                        }
                    }
                }
            }
            if let Some(new) = new {
                for face in tet_sorted_faces(new) {
                    let list = by_face.entry(face).or_default();
                    let at = list.partition_point(|&i| i < index);
                    list.insert(at, index);
                }
                if index < flat_of.len() {
                    flat_of[index] = classify(&self.positions, new);
                } else {
                    flat_of.push(classify(&self.positions, new));
                }
            }
        }
        flat_of.truncate(self.tets.len());
        snapshot.clone_from(&self.tets);
        debug_assert!(
            {
                let mut rebuilt: BTreeMap<[u32; 3], Vec<usize>> = BTreeMap::new();
                for (index, tet) in self.tets.iter().enumerate() {
                    for face in tet_sorted_faces(*tet) {
                        rebuilt.entry(face).or_default().push(index);
                    }
                }
                rebuilt == *by_face
                    && self
                        .tets
                        .iter()
                        .zip(flat_of.iter())
                        .all(|(tet, cached)| classify(&self.positions, *tet) == *cached)
            },
            "incremental repair state diverged from a rescan"
        );
    }

    fn flat_repair_candidates(
        &self,
        flat_of: &[(bool, bool)],
        gave_up: &BTreeSet<[u32; 4]>,
    ) -> Vec<(bool, usize)> {
        let mut candidates: Vec<(bool, usize)> = (0..self.tets.len())
            .filter_map(|index| {
                let (flat, zero_volume) = flat_of[index];
                if !flat {
                    return None;
                }
                let mut key = self.tets[index];
                key.sort_unstable();
                if gave_up.contains(&key) {
                    return None;
                }
                Some((!zero_volume, index))
            })
            .collect();
        candidates.sort_unstable_by_key(|&(is_sliver, index)| {
            (
                is_sliver,
                tet_coord_keys(&self.positions, self.tets[index]),
                index,
            )
        });
        candidates
    }

    fn trace_remaining_flat_tets(
        &self,
        largest: f64,
        is_flat: &impl Fn(&[[f64; 3]], [u32; 4]) -> bool,
        volume: &impl Fn(&[[f64; 3]], [u32; 4]) -> f64,
    ) {
        if std::env::var_os("FS_MESH_TRACE_REPAIR").is_some() {
            let walls: BTreeSet<[u32; 3]> =
                self.source_faces.iter().map(|(face, _)| *face).collect();
            for tet in &self.tets {
                if !is_flat(&self.positions, *tet) {
                    continue;
                }
                let p: [[f64; 3]; 4] = core::array::from_fn(|k| self.positions[tet[k] as usize]);
                let wall_faces = tet_sorted_faces(*tet)
                    .iter()
                    .filter(|face| walls.contains(*face))
                    .count();
                eprintln!(
                    "TRACE repair: remaining {tet:?}: min dihedral {:.3e} deg, volume/largest {:.3e}, wall faces {wall_faces}",
                    crate::exude::min_dihedral_deg(&p),
                    volume(&self.positions, *tet) / largest
                );
            }
        }
    }

    /// Drop a flat tet that sits IN the boundary. A boundary quad of a body
    /// that is not axis-aligned leaves, after segment recovery, a Steiner point
    /// a rounding error off the quad's edge; the Delaunay then keeps the
    /// original triangle AND mints a zero-volume tet between it and the
    /// degenerate sliver face, so the retained complex holds a flat tet with
    /// two wall faces and two faces shared with same-region tets (MEASURED
    /// 2026-09-02 on the rotated two-fin comb: [0, 2, 3, 56], volume 1.9e-22).
    /// Edge removal cannot fix it — both diagonals are wall edges or the fan
    /// mints another zero-volume tet. Deleting the tet removes zero volume,
    /// keeps the boundary a closed surface (its two interior faces become the
    /// walls, inheriting the parent facet of the wall they share an edge with)
    /// and leaves every vertex attached; anything else is refused and stays
    /// disclosed as unrepaired.
    fn drop_boundary_flat(
        &mut self,
        flat_index: usize,
        region: RegionId,
        by_face: &BTreeMap<[u32; 3], Vec<usize>>,
        walls: &BTreeSet<[u32; 3]>,
    ) -> bool {
        let flat = self.tets[flat_index];
        let faces = tet_sorted_faces(flat);
        let wall_faces: Vec<[u32; 3]> = faces
            .iter()
            .copied()
            .filter(|face| walls.contains(face))
            .collect();
        let interior: Vec<[u32; 3]> = faces
            .iter()
            .copied()
            .filter(|face| !walls.contains(face))
            .collect();
        if wall_faces.len() != 2 {
            return false;
        }
        for face in &interior {
            let Some(list) = by_face.get(face) else {
                return false;
            };
            let others: Vec<usize> = list.iter().copied().filter(|&i| i != flat_index).collect();
            if others.len() != 1 || self.region_of_tet[others[0]] != region {
                return false;
            }
        }
        for &v in &flat {
            let attached = self
                .tets
                .iter()
                .enumerate()
                .any(|(i, tet)| i != flat_index && tet.contains(&v));
            if !attached {
                return false;
            }
        }
        let parent_of = |face: [u32; 3]| -> Option<u32> {
            self.source_faces
                .iter()
                .find(|(wall, _)| *wall == face)
                .map(|(_, parent)| *parent)
        };
        let mut new_rows = Vec::with_capacity(2);
        for face in &interior {
            let parent = wall_faces
                .iter()
                .max_by_key(|wall| wall.iter().filter(|v| face.contains(v)).count())
                .and_then(|wall| parent_of(*wall));
            let Some(parent) = parent else {
                return false;
            };
            new_rows.push((*face, parent));
        }
        self.source_faces
            .retain(|(face, _)| !wall_faces.contains(face));
        self.source_faces.extend(new_rows);
        let last = self.tets.len() - 1;
        self.tets.swap(flat_index, last);
        self.region_of_tet.swap(flat_index, last);
        self.tets.pop();
        self.region_of_tet.pop();
        true
    }
    /// One edge-removal attempt for the flat tet at `flat_index`; true when committed.
    ///
    /// The flat tet's two in-plane diagonals each carry a ring of tets on one
    /// side of the plane (the flat tet closes the ring). Removing a diagonal
    /// `uv` means re-triangulating the ring polygon `r0..rm` (from the flat
    /// tet's other two vertices around through the neighbours' apexes) and
    /// pairing every triangle with `u` and with `v`: `m + 1` tets become
    /// `2(m - 1)`, the edge `uv` and the flat tet disappear, and the faces on
    /// the far side of the quad are matched exactly. `m = 2` is the classic
    /// 2-2 flip; `m = 3` the 4-4 flip. A fan from each ring vertex is tried in
    /// turn; the first whose tets are all positively oriented and whose
    /// volumes sum to the removed ones is committed. Nothing is committed
    /// when a ring face is a wall, the ring crosses a region, or the ring is
    /// not a closed cycle. With `points`, [`Self::cone_flat_ring`] removes a
    /// diagonal that no fan does.
    #[allow(clippy::too_many_arguments)]
    fn try_remove_flat(
        &mut self,
        flat_index: usize,
        flat: [u32; 4],
        region: RegionId,
        by_face: &BTreeMap<[u32; 3], Vec<usize>>,
        walls: &BTreeSet<[u32; 3]>,
        largest: f64,
        points: bool,
    ) -> bool {
        // A flat tet may touch the walls: a rotated grid quad on the boundary
        // yields a sliver whose two wall faces are the quad's two surface
        // triangles (MEASURED 2026-09-02: volume 1.9e-22 on the rotated comb,
        // audit-refused because its centroid sits on the surface). Its
        // removable edge is the OTHER diagonal, whose ring never crosses a
        // wall, and the fan keeps both wall faces as faces of the new tets.
        // Wall safety is therefore decided per edge inside
        // `remove_edge_through_flat`, not by refusing every wall-touching flat.
        let [a, b, c, d] = flat;
        // Opposite-edge pairings; the two diagonals are the pairing whose
        // segments cross in the quad's plane.
        let pairings: [([u32; 2], [u32; 2]); 3] =
            [([a, c], [b, d]), ([a, b], [c, d]), ([a, d], [b, c])];
        // A needle: one vertex lies ON the chord of an edge of the tet — an
        // original edge the kernel kept alive beside its midpoint (item 20),
        // or two collinear input segments whose f32 rounding bent the line.
        // Its planar-quad diagonals are chord sub-edges (walls in the ring,
        // refused); the repair is to remove the stale edge itself, whose star
        // re-tiles through the on-chord vertex.
        for (edge, rest) in pairings {
            for (x, y, p, q) in [
                (edge[0], edge[1], rest[0], rest[1]),
                (rest[0], rest[1], edge[0], edge[1]),
            ] {
                let needle = {
                    let at = |z: u32| self.positions[z as usize];
                    crate::recovery::chord_parameter(at(p), at(x), at(y)).is_some()
                        || crate::recovery::chord_parameter(at(q), at(x), at(y)).is_some()
                };
                if needle
                    && self.remove_edge_through_flat(
                        flat_index,
                        [x, y],
                        [p, q],
                        region,
                        by_face,
                        walls,
                        largest,
                    )
                {
                    return true;
                }
            }
        }
        let pos = |v: u32| self.positions[v as usize];
        let normal = {
            // normal of the largest-area triangle among the four points
            let mut best = ([0.0f64; 3], 0.0f64);
            for tri in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
                let n = cross3(
                    sub3(pos(tri[1]), pos(tri[0])),
                    sub3(pos(tri[2]), pos(tri[0])),
                );
                let area2 = dot3(n, n);
                if area2 > best.1 {
                    best = (n, area2);
                }
            }
            best.0
        };
        let side = |u: u32, v: u32, w: u32| -> f64 {
            dot3(cross3(sub3(pos(v), pos(u)), sub3(pos(w), pos(u))), normal)
        };
        let crossing = |e: [u32; 2], f: [u32; 2]| -> bool {
            side(e[0], e[1], f[0]) * side(e[0], e[1], f[1]) < 0.0
                && side(f[0], f[1], e[0]) * side(f[0], f[1], e[1]) < 0.0
        };
        let Some((diag_1, diag_2)) = pairings.into_iter().find(|(e, f)| crossing(*e, *f)) else {
            if std::env::var_os("FS_MESH_TRACE_REPAIR").is_some() {
                eprintln!(
                    "TRACE repair: flat {flat:?}: no crossing diagonal pairing (not a planar quad)"
                );
            }
            return false;
        };
        for (edge, others) in [(diag_1, diag_2), (diag_2, diag_1)] {
            if self
                .remove_edge_through_flat(flat_index, edge, others, region, by_face, walls, largest)
            {
                return true;
            }
        }
        if points {
            for (edge, others) in [(diag_1, diag_2), (diag_2, diag_1)] {
                if self.cone_flat_ring(flat_index, edge, others, region, by_face, walls, largest) {
                    return true;
                }
            }
        }
        if std::env::var_os("FS_MESH_TRACE_REPAIR").is_some() {
            let wall_faces: Vec<[u32; 3]> = tet_sorted_faces(flat)
                .into_iter()
                .filter(|face| walls.contains(face))
                .collect();
            eprintln!(
                "TRACE repair: flat {flat:?} (wall faces {wall_faces:?}): both diagonals {diag_1:?}/{diag_2:?} refused"
            );
        }
        false
    }

    /// Edge removal of `edge` = [u, v] whose ring is closed by the flat tet
    /// `flat_index` with in-plane vertices `others` = [b, d].
    #[allow(clippy::too_many_arguments)]
    fn remove_edge_through_flat(
        &mut self,
        flat_index: usize,
        edge: [u32; 2],
        others: [u32; 2],
        region: RegionId,
        by_face: &BTreeMap<[u32; 3], Vec<usize>>,
        walls: &BTreeSet<[u32; 3]>,
        largest: f64,
    ) -> bool {
        let [u, v] = edge;
        let Some((ring, polygon)) =
            self.flat_edge_ring(flat_index, edge, others, region, by_face, walls)
        else {
            return false;
        };
        // The removed set is the ring AND the flat tet: their union is the
        // polyhedron the fan re-tiles, so conservation must include the flat
        // tet's own volume (zero for a true flat, 1e-6 of the largest for an
        // f32-import sliver).
        let old_volume: f64 = ring
            .iter()
            .chain(core::iter::once(&flat_index))
            .map(|&index| tet_volume_triple(&self.positions, self.tets[index]).abs())
            .sum();
        let oriented = |tet: [u32; 4]| -> Option<[u32; 4]> {
            match tet_orient(&self.positions, tet) {
                Sign::Positive => Some(canonical_positive_tet(&self.positions, tet)),
                Sign::Negative => Some(canonical_positive_tet(
                    &self.positions,
                    [tet[0], tet[2], tet[1], tet[3]],
                )),
                Sign::Zero => None,
            }
        };
        let m = polygon.len();
        let (mut rejected_orient, mut rejected_thin, mut rejected_volume) = (0u32, 0u32, 0u32);
        // Try a fan from each polygon vertex.
        for pivot in 0..m {
            let mut new_tets: Vec<[u32; 4]> = Vec::with_capacity(2 * (m - 2));
            let mut ok = true;
            for k in 1..(m - 1) {
                let i = (pivot + k) % m;
                let j = (pivot + k + 1) % m;
                let tri = [polygon[pivot], polygon[i], polygon[j]];
                for &apex_end in &[u, v] {
                    if let Some(tet) = oriented([tri[0], tri[1], tri[2], apex_end]) {
                        new_tets.push(tet);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                rejected_orient += 1;
                continue;
            }
            let volumes: Vec<f64> = new_tets
                .iter()
                .map(|tet| tet_volume_triple(&self.positions, *tet).abs())
                .collect();
            // A fan that mints a flat tet or a sliver is no repair.
            if new_tets.iter().zip(&volumes).any(|(tet, &volume)| {
                volume <= 1e-9 * largest || {
                    let p: [[f64; 3]; 4] =
                        core::array::from_fn(|k| self.positions[tet[k] as usize]);
                    crate::exude::min_dihedral_deg(&p) < REPAIR_SLIVER_DIHEDRAL_DEG
                }
            }) {
                rejected_thin += 1;
                continue;
            }
            let new_volume: f64 = volumes.iter().sum();
            if (new_volume - old_volume).abs() > 1e-9 * largest.max(old_volume) {
                rejected_volume += 1;
                continue;
            }
            // Commit: overwrite ring tets in place, drop the rest and the flat tet.
            self.commit_flat_edge_fan(flat_index, &ring, region, new_tets);
            return true;
        }
        if std::env::var_os("FS_MESH_TRACE_REPAIR").is_some() {
            let apex_heights: Vec<String> = polygon
                .iter()
                .map(|&w| {
                    let (pu, pv, pw) = (
                        self.positions[u as usize],
                        self.positions[v as usize],
                        self.positions[w as usize],
                    );
                    let d = sub3(pv, pu);
                    let dd = dot3(d, d);
                    let t = dot3(sub3(pw, pu), d) / dd;
                    let foot = [
                        t.mul_add(d[0], pu[0]),
                        t.mul_add(d[1], pu[1]),
                        t.mul_add(d[2], pu[2]),
                    ];
                    format!("{w}:{:.2e}", dot3(sub3(pw, foot), sub3(pw, foot)).sqrt())
                })
                .collect();
            eprintln!(
                "TRACE repair:   flat #{flat_index} edge {edge:?}: ring of {m} (polygon {polygon:?}, apex distances from the edge {}) — no fan accepted: {rejected_orient} not positively oriented, {rejected_thin} minted a thin tet, {rejected_volume} changed the volume",
                apex_heights.join(" ")
            );
        }
        false
    }

    /// Replace the flat tet and the ring of tets around its diagonal `edge`
    /// by one new vertex joined to every outer face of that polyhedron.
    ///
    /// On a surface gridded in squares no flip may do: the flat tet stands
    /// between two cubes cut along opposite diagonals, and one fan mints the
    /// next flat tet while the other is inverted (MEASURED 2026-12-22 inside
    /// the 6 mm fins of a heatsink gridded at 5 mm: 4 left of 4,422 tets).
    /// One vertex always does: the middle of `edge` sees every outer face of
    /// the ring, whose tets are positive, and lies in the plane of the flat
    /// tet's two far faces, so moved a little into the ring it sees those
    /// too. Of nine such points the one with the largest smallest angle is
    /// taken. No outer face changes, so neither do walls and regions.
    #[allow(clippy::too_many_arguments)]
    fn cone_flat_ring(
        &mut self,
        flat_index: usize,
        edge: [u32; 2],
        others: [u32; 2],
        region: RegionId,
        by_face: &BTreeMap<[u32; 3], Vec<usize>>,
        walls: &BTreeSet<[u32; 3]>,
        largest: f64,
    ) -> bool {
        let Some((ring, polygon)) =
            self.flat_edge_ring(flat_index, edge, others, region, by_face, walls)
        else {
            return false;
        };
        let Ok(new) = u32::try_from(self.positions.len()) else {
            return false;
        };
        let old_volume: f64 = ring
            .iter()
            .chain(core::iter::once(&flat_index))
            .map(|&index| tet_volume_triple(&self.positions, self.tets[index]).abs())
            .sum();
        let m = polygon.len();
        let [pu, pv] = edge.map(|w| self.positions[w as usize]);
        let middle: [f64; 3] = core::array::from_fn(|k| 0.5 * (pu[k] + pv[k]));
        let centre: [f64; 3] = core::array::from_fn(|k| {
            let sum: f64 = polygon.iter().map(|&w| self.positions[w as usize][k]).sum();
            sum / m as f64
        });
        let mut best: Option<(f64, [f64; 3], Vec<[u32; 4]>)> = None;
        self.positions.push(middle);
        for step in 1..10 {
            let s = f64::from(step) / 10.0;
            let point: [f64; 3] =
                core::array::from_fn(|k| s.mul_add(centre[k] - middle[k], middle[k]));
            self.positions[new as usize] = point;
            // The polygon's closing side is the flat tet's other diagonal.
            let cone: Option<Vec<[u32; 4]>> = (0..m)
                .flat_map(|i| edge.map(|end| [polygon[i], polygon[(i + 1) % m], end, new]))
                .map(|tet| match tet_orient(&self.positions, tet) {
                    Sign::Positive => Some(canonical_positive_tet(&self.positions, tet)),
                    Sign::Negative => Some(canonical_positive_tet(
                        &self.positions,
                        [tet[0], tet[2], tet[1], tet[3]],
                    )),
                    Sign::Zero => None,
                })
                .collect();
            let Some(cone) = cone else { continue };
            let (mut thinnest, mut new_volume, mut angle) = (f64::INFINITY, 0.0, f64::INFINITY);
            for tet in &cone {
                let volume = tet_volume_triple(&self.positions, *tet).abs();
                thinnest = volume.min(thinnest);
                new_volume += volume;
                let corners = tet.map(|w| self.positions[w as usize]);
                angle = crate::exude::min_dihedral_deg(&corners).min(angle);
            }
            // A tet on the wrong side of its face adds volume.
            if thinnest > 1e-9 * largest
                && (new_volume - old_volume).abs() <= 1e-9 * largest.max(old_volume)
                && angle >= REPAIR_SLIVER_DIHEDRAL_DEG
                && best.as_ref().is_none_or(|(held, _, _)| angle > *held)
            {
                best = Some((angle, point, cone));
            }
        }
        let Some((_, point, cone)) = best else {
            self.positions.pop();
            return false;
        };
        self.positions[new as usize] = point;
        self.commit_flat_edge_fan(flat_index, &ring, region, cone);
        true
    }

    fn flat_edge_ring(
        &self,
        flat_index: usize,
        edge: [u32; 2],
        others: [u32; 2],
        region: RegionId,
        by_face: &BTreeMap<[u32; 3], Vec<usize>>,
        walls: &BTreeSet<[u32; 3]>,
    ) -> Option<(Vec<usize>, Vec<u32>)> {
        let [u, v] = edge;
        let [b, d] = others;
        let sorted = |x: u32, y: u32, z: u32| {
            let mut key = [x, y, z];
            key.sort_unstable();
            key
        };
        let other_tet = |face: [u32; 3], not: usize| -> Option<usize> {
            by_face
                .get(&face)?
                .iter()
                .copied()
                .find(|&index| index != not)
        };
        // Walk from face (u, v, b) until the ring hands back to the flat tet.
        let mut ring: Vec<usize> = Vec::new();
        let mut polygon: Vec<u32> = vec![b];
        let mut current = flat_index;
        let mut apex = b;
        for _ in 0..64 {
            let face = sorted(u, v, apex);
            if walls.contains(&face) {
                if std::env::var_os("FS_MESH_TRACE_REPAIR").is_some() {
                    eprintln!(
                        "TRACE repair:   flat #{flat_index} edge {edge:?} refused at point 1: if walls.contains(&face)"
                    );
                }
                return None;
            }
            let Some(next) = other_tet(face, current) else {
                if std::env::var_os("FS_MESH_TRACE_REPAIR").is_some() {
                    eprintln!(
                        "TRACE repair:   flat #{flat_index} edge {edge:?} refused at point 2: let Some(next) = other_tet(face, current) else"
                    );
                }
                return None;
            };
            if next == flat_index {
                break;
            }
            if self.region_of_tet[next] != region {
                if std::env::var_os("FS_MESH_TRACE_REPAIR").is_some() {
                    eprintln!(
                        "TRACE repair:   flat #{flat_index} edge {edge:?} refused at point 3: if self.region_of_tet[next] != region"
                    );
                }
                return None;
            }
            let tet = self.tets[next];
            let Some(next_apex) = tet.iter().copied().find(|&w| w != u && w != v && w != apex)
            else {
                if std::env::var_os("FS_MESH_TRACE_REPAIR").is_some() {
                    eprintln!(
                        "TRACE repair:   flat #{flat_index} edge {edge:?} refused at point 4: else"
                    );
                }
                return None;
            };
            ring.push(next);
            polygon.push(next_apex);
            current = next;
            apex = next_apex;
        }
        if ring.is_empty() || *polygon.last().expect("polygon has b") != d {
            if std::env::var_os("FS_MESH_TRACE_REPAIR").is_some() {
                eprintln!(
                    "TRACE repair:   flat #{flat_index} edge {edge:?} refused at point 5: if ring.is_empty() || *polygon.last().expect('polygon has b') != d"
                );
            }
            return None;
        }
        Some((ring, polygon))
    }

    fn commit_flat_edge_fan(
        &mut self,
        flat_index: usize,
        ring: &[usize],
        region: RegionId,
        new_tets: Vec<[u32; 4]>,
    ) {
        let mut targets: Vec<usize> = ring.to_vec();
        targets.push(flat_index);
        targets.sort_unstable();
        let mut new_iter = new_tets.into_iter();
        let mut leftover: Vec<usize> = Vec::new();
        for &index in &targets {
            match new_iter.next() {
                Some(tet) => {
                    self.tets[index] = tet;
                    self.region_of_tet[index] = region;
                }
                None => leftover.push(index),
            }
        }
        for tet in new_iter {
            self.tets.push(tet);
            self.region_of_tet.push(region);
        }
        // Remove leftover slots from the back so earlier indices stay valid.
        for &index in leftover.iter().rev() {
            let last = self.tets.len() - 1;
            self.tets.swap(index, last);
            self.region_of_tet.swap(index, last);
            self.tets.pop();
            self.region_of_tet.pop();
        }
    }

    /// One uniform 1→8 refinement (the h-ladder control): every tet split
    /// by its edge midpoints into four corner copies and four interior tets
    /// on the octahedron's shortest diagonal, walls (source faces) split
    /// four ways in place with the parent facet inherited, region labels
    /// replicated, volume preserved. Recovery and flat-repair evidence are
    /// carried unchanged: they describe the base this rung derives from.
    /// See `crate::uniform` for the quality argument (Liu–Joe 1996).
    #[must_use]
    pub fn refine_uniform(&self) -> Self {
        let split = crate::uniform::split_uniform(&self.positions, &self.tets, &self.source_faces);
        let region_of_tet = self
            .region_of_tet
            .iter()
            .flat_map(|&region| std::iter::repeat_n(region, 8))
            .collect();
        Self {
            positions: split.positions,
            tets: split.tets,
            region_of_tet,
            source_faces: split.source_faces,
            length_unit: self.length_unit.clone(),
            recovery: self.recovery,
            flat_repair: self.flat_repair,
        }
    }

    /// Refine marked cells by conforming edge-star bisection, preserving region
    /// labels and source-facet ancestry on every child. Recovery evidence still
    /// describes the original mesh. This operation does not improve or certify
    /// element quality; consumers must check the resulting quality census.
    ///
    /// # Errors
    /// Refuses invalid marks, exceeded output limits, unrepresentable splits,
    /// missing source-face ancestry, or cancellation.
    pub fn refine_marked(
        &self,
        cx: &Cx<'_>,
        marked: &[usize],
        limits: crate::TetRefinementLimits,
    ) -> Result<Self, crate::TetRefinementError> {
        let split = crate::MarkedTetRefinement::build(
            cx,
            &self.positions,
            &self.tets,
            marked,
            &[],
            limits,
        )?;
        let mut source_faces = Vec::new();
        for (index, &(face, source)) in self.source_faces.iter().enumerate() {
            if index % 256 == 0 {
                cx.checkpoint()
                    .map_err(|_| crate::TetRefinementError::Cancelled)?;
            }
            source_faces.extend(
                split
                    .face_children(face)?
                    .into_iter()
                    .map(|face| (face, source)),
            );
        }
        Ok(Self {
            positions: split.positions().to_vec(),
            tets: split.tetrahedra().to_vec(),
            region_of_tet: split
                .parent_elements()
                .iter()
                .map(|&parent| self.region_of_tet[parent])
                .collect(),
            source_faces,
            length_unit: self.length_unit.clone(),
            recovery: self.recovery,
            flat_repair: self.flat_repair,
        })
    }

    /// Deterministic tet-quality census (see [`QualityCensus`]).
    #[must_use]
    pub fn quality(&self) -> QualityCensus {
        let mut census = QualityCensus {
            tets: self.tets.len(),
            vertices: self.positions.len(),
            min_dihedral_deg: 180.0,
            max_radius_edge: 0.0,
            slivers_below_5deg: 0,
            flat_tets: 0,
        };
        let mut volumes = Vec::with_capacity(self.tets.len());
        for tet in &self.tets {
            let p: [[f64; 3]; 4] = core::array::from_fn(|k| self.positions[tet[k] as usize]);
            let a = sub3(p[1], p[0]);
            let b = sub3(p[2], p[0]);
            let c = sub3(p[3], p[0]);
            volumes.push(dot3(a, cross3(b, c)).abs() / 6.0);
        }
        let largest = volumes.iter().copied().fold(0.0f64, f64::max);
        for (tet, volume) in self.tets.iter().zip(volumes) {
            let p: [[f64; 3]; 4] = core::array::from_fn(|k| self.positions[tet[k] as usize]);
            let dihedral = crate::exude::min_dihedral_deg(&p);
            census.min_dihedral_deg = census.min_dihedral_deg.min(dihedral);
            if dihedral < 5.0 {
                census.slivers_below_5deg += 1;
            }
            if volume <= 1e-9 * largest {
                census.flat_tets += 1;
                continue;
            }
            census.max_radius_edge = census.max_radius_edge.max(radius_edge_ratio(&p, volume));
        }
        census
    }

    /// Independent winding, orientation, partition, and volume audit.
    ///
    /// # Errors
    /// [`VolumetricError::Audit`] when any independent check fails.
    pub fn audit(
        self,
        regions: &[RegionSpec],
        discarded_cavity_volume: f64,
        discarded_exterior_volume: f64,
        cx: &Cx<'_>,
    ) -> Result<AuditedLabeledTetComplex, VolumetricError> {
        if self.tets.len() != self.region_of_tet.len() {
            return Err(VolumetricError::Audit {
                reason: "tet/region length mismatch",
            });
        }
        let soups: BTreeMap<RegionId, Soup> = regions
            .iter()
            .map(|r| (r.id, region_soup(&self.positions, r)))
            .collect();
        // Each seed's winding is a pure function of its own region's surface:
        // computed once here, not once per retained tet (it was half of the
        // winding work in a 16.6k-facet audit).
        let seed_winding: BTreeMap<RegionId, f64> = regions
            .iter()
            .map(|r| {
                let soup = &soups[&r.id];
                (
                    r.id,
                    winding_exact(soup, Point3::new(r.seed[0], r.seed[1], r.seed[2])),
                )
            })
            .collect();
        let kinds: BTreeMap<RegionId, RegionKind> =
            regions.iter().map(|r| (r.id, r.kind)).collect();
        let mut producer_vol: BTreeMap<RegionId, f64> = BTreeMap::new();
        let mut auditor_vol: BTreeMap<RegionId, f64> = BTreeMap::new();
        for (i, tet) in self.tets.iter().enumerate() {
            cx.checkpoint().map_err(MeshError::from)?;
            if tet_orient(&self.positions, *tet) != Sign::Positive {
                return Err(VolumetricError::Audit {
                    reason: "retained tet is not positively oriented",
                });
            }
            let region = self.region_of_tet[i];
            if kinds.get(&region) != Some(&RegionKind::Solid) {
                return Err(VolumetricError::Audit {
                    reason: "retained tet is not a declared solid",
                });
            }
            let centroid = tet_centroid(&self.positions, *tet);
            for (id, soup) in &soups {
                let at_q = winding_exact(soup, Point3::new(centroid[0], centroid[1], centroid[2]));
                let at_s = seed_winding[id];
                let match_seed = (at_q - at_s).abs() < 0.25;
                if *id == region && !match_seed {
                    if std::env::var_os("FS_MESH_TRACE_AUDIT").is_some() {
                        let p = &self.positions;
                        let q = [
                            p[tet[0] as usize],
                            p[tet[1] as usize],
                            p[tet[2] as usize],
                            p[tet[3] as usize],
                        ];
                        let volume = tet_volume_triple(&self.positions, *tet);
                        eprintln!(
                            "TRACE audit: tet {i} {:?} region {} centroid {:?} winding {at_q:.4} vs seed {at_s:.4}; volume {volume:.3e}; vertices {:?}",
                            tet, region.0, centroid, q
                        );
                    }
                    return Err(VolumetricError::Audit {
                        reason: "retained tet winding does not match its seed",
                    });
                }
                if *id != region && kinds[id] == RegionKind::Solid && match_seed && at_s.abs() > 0.5
                {
                    return Err(VolumetricError::Audit {
                        reason: "retained tet also matches another solid",
                    });
                }
            }
            *producer_vol.entry(region).or_insert(0.0) += tet_volume_triple(&self.positions, *tet);
            *auditor_vol.entry(region).or_insert(0.0) += tet_volume_homog(&self.positions, *tet);
        }
        let witness = self.audit_volume_conservation(
            regions,
            &soups,
            &producer_vol,
            &auditor_vol,
            discarded_cavity_volume,
            discarded_exterior_volume,
        )?;
        Ok(AuditedLabeledTetComplex {
            labeled: self,
            witness,
        })
    }

    fn audit_volume_conservation(
        &self,
        regions: &[RegionSpec],
        soups: &BTreeMap<RegionId, Soup>,
        producer_vol: &BTreeMap<RegionId, f64>,
        auditor_vol: &BTreeMap<RegionId, f64>,
        discarded_cavity_volume: f64,
        discarded_exterior_volume: f64,
    ) -> Result<VolumeConservationWitness, VolumetricError> {
        let mut per_region_surface = Vec::new();
        let mut exact = true;
        let mut per_region_producer = Vec::new();
        let mut per_region_auditor = Vec::new();
        for region in regions {
            if region.kind != RegionKind::Solid {
                continue;
            }
            let soup = &soups[&region.id];
            let surface = closed_surface_volume(soup);
            let prod = *producer_vol.get(&region.id).unwrap_or(&0.0);
            let aud = *auditor_vol.get(&region.id).unwrap_or(&0.0);
            if prod.to_bits() != aud.to_bits() || (prod - surface).abs() > 1.0e-9 {
                exact = false;
            }
            if (prod - surface).abs() > f64::max(1.0e-6, 1.0e-9 * surface.abs()) {
                if std::env::var_os("FS_MESH_TRACE_AUDIT").is_some() {
                    eprintln!(
                        "TRACE audit: region {} retained volume {prod:.9e} (homogeneous {aud:.9e}) vs closed-surface {surface:.9e}; {} tets retained, flat repair {}",
                        region.id.0,
                        self.tets.len(),
                        self.flat_repair.to_json()
                    );
                }
                return Err(VolumetricError::Audit {
                    reason: "retained tet volume disagrees with the closed-surface identity",
                });
            }
            per_region_surface.push((region.id, surface));
            per_region_producer.push((region.id, prod));
            per_region_auditor.push((region.id, aud));
        }
        Ok(VolumeConservationWitness {
            method: if exact {
                VolumeMethod::ExactDyadic
            } else {
                VolumeMethod::MeasuredF64
            },
            length_unit: self.length_unit.clone(),
            cubic_unit: format!("{}^3", self.length_unit),
            per_region_producer,
            per_region_auditor,
            per_region_surface,
            excluded_cavity: discarded_cavity_volume,
            excluded_exterior: discarded_exterior_volume,
        })
    }
}

impl AuditedLabeledTetComplex {
    /// The carved labeled complex.
    #[must_use]
    pub const fn labeled(&self) -> &LabeledTetComplex {
        &self.labeled
    }

    /// Independent volume witness.
    #[must_use]
    pub const fn witness(&self) -> &VolumeConservationWitness {
        &self.witness
    }

    /// Combine independently audited complexes whose regions are disjoint.
    ///
    /// Each part keeps its own vertex space (offset by the preceding vertex
    /// count) so non-conforming bodies stay decoupled at the mesh level and
    /// downstream region-owned operators see distinct nodal traces. When
    /// `parent_map` is supplied for a part, each local `source_faces` parent
    /// facet id is remapped to the caller's combined parent-facet numbering.
    ///
    /// # Errors
    /// Refuses an empty list, duplicate `RegionId`s, mismatched length units,
    /// `u32` vertex-index overflow, or an out-of-range `parent_map` entry.
    pub fn merge_disjoint(
        parts: Vec<(Self, Option<Vec<u32>>)>,
    ) -> Result<Self, VolumetricError> {
        let mut iter = parts.into_iter();
        let Some((first, first_map)) = iter.next() else {
            return Err(VolumetricError::NoSolid);
        };
        let length_unit = first.labeled.length_unit.clone();
        if length_unit.is_empty() || length_unit != first.witness.length_unit {
            return Err(VolumetricError::MissingUnit);
        }
        let cubic_unit = first.witness.cubic_unit.clone();
        let mut positions = Vec::new();
        let mut tets = Vec::new();
        let mut region_of_tet = Vec::new();
        let mut source_faces = Vec::new();
        let mut seen_regions = BTreeSet::new();
        let mut per_region_producer = Vec::new();
        let mut per_region_auditor = Vec::new();
        let mut per_region_surface = Vec::new();
        let mut excluded_cavity = 0.0f64;
        let mut excluded_exterior = 0.0f64;
        let mut all_exact = true;

        let mut refinement = RefinementEvidence::default();
        let mut stop_rank = 0u8;
        let stop_priority = |label: &str| match label {
            "off" => 0u8,
            "converged" => 1,
            "round-cap" => 2,
            "steiner-budget" => 3,
            "tet-cap" => 4,
            "no-progress" => 5,
            _ => 1,
        };
        let mut options = RecoveryOptions {
            max_depth: 0,
            max_steiner: 0,
        };
        let mut segments = RecoveryStats {
            segments_in: 0,
            recovered: 0,
            unrecovered: 0,
            steiner_inserted: 0,
            max_depth_used: 0,
            sub_edges: 0,
        };
        let mut facets = FacetRecoveryStats {
            facets_in: 0,
            recovered: 0,
            unrecovered: 0,
            steiner_inserted: 0,
            rounds_used: 0,
            sub_faces: 0,
        };
        let mut whole_walls: Option<WholeWalls> = None;
        let mut flat_repair = FlatTetRepair::default();

        for (part, parent_map) in std::iter::once((first, first_map)).chain(iter) {
            if part.labeled.length_unit != length_unit
                || part.witness.length_unit != length_unit
                || part.witness.cubic_unit != cubic_unit
            {
                return Err(VolumetricError::Audit {
                    reason: "merged complexes disagree on length unit",
                });
            }
            let v_off = u32::try_from(positions.len()).map_err(|_| VolumetricError::Budget {
                what: "vertices",
                requested: positions.len(),
                maximum: u32::MAX as usize,
            })?;
            let new_len = positions
                .len()
                .checked_add(part.labeled.positions.len())
                .ok_or(VolumetricError::Budget {
                    what: "vertices",
                    requested: usize::MAX,
                    maximum: u32::MAX as usize,
                })?;
            if u32::try_from(new_len).is_err() {
                return Err(VolumetricError::Budget {
                    what: "vertices",
                    requested: new_len,
                    maximum: u32::MAX as usize,
                });
            }
            for &(rid, _) in &part.witness.per_region_auditor {
                if !seen_regions.insert(rid) {
                    return Err(VolumetricError::DuplicateRegion { region: rid });
                }
            }
            positions.extend_from_slice(&part.labeled.positions);
            for &[a, b, c, d] in &part.labeled.tets {
                tets.push([a + v_off, b + v_off, c + v_off, d + v_off]);
            }
            region_of_tet.extend_from_slice(&part.labeled.region_of_tet);
            for &(tri, parent) in &part.labeled.source_faces {
                let mapped_parent = match &parent_map {
                    Some(map) => *map.get(parent as usize).ok_or(VolumetricError::Audit {
                        reason: "merged source_faces parent id out of range",
                    })?,
                    None => parent,
                };
                source_faces.push(([tri[0] + v_off, tri[1] + v_off, tri[2] + v_off], mapped_parent));
            }
            if part.witness.method != VolumeMethod::ExactDyadic {
                all_exact = false;
            }
            per_region_producer.extend_from_slice(&part.witness.per_region_producer);
            per_region_auditor.extend_from_slice(&part.witness.per_region_auditor);
            per_region_surface.extend_from_slice(&part.witness.per_region_surface);
            excluded_cavity += part.witness.excluded_cavity;
            excluded_exterior += part.witness.excluded_exterior;

            let r = part.labeled.recovery;
            refinement.rounds = refinement.rounds.saturating_add(r.refinement.rounds);
            refinement.steiner_inserted = refinement
                .steiner_inserted
                .saturating_add(r.refinement.steiner_inserted);
            refinement.recovery_steiner = refinement
                .recovery_steiner
                .saturating_add(r.refinement.recovery_steiner);
            refinement.worst_before = refinement.worst_before.max(r.refinement.worst_before);
            refinement.worst_after = refinement.worst_after.max(r.refinement.worst_after);
            refinement.offenders_remaining = refinement
                .offenders_remaining
                .saturating_add(r.refinement.offenders_remaining);
            refinement.skipped_outside = refinement
                .skipped_outside
                .saturating_add(r.refinement.skipped_outside);
            refinement.protected_by_policy = refinement
                .protected_by_policy
                .saturating_add(r.refinement.protected_by_policy);
            refinement.walls_split = refinement
                .walls_split
                .saturating_add(r.refinement.walls_split);
            refinement.encroach_skipped = refinement
                .encroach_skipped
                .saturating_add(r.refinement.encroach_skipped);
            let rank = stop_priority(r.refinement.stop);
            if rank >= stop_rank {
                stop_rank = rank;
                refinement.stop = r.refinement.stop;
            }
            options.max_depth = options.max_depth.max(r.options.max_depth);
            options.max_steiner = options.max_steiner.max(r.options.max_steiner);
            segments.segments_in = segments.segments_in.saturating_add(r.segments.segments_in);
            segments.recovered = segments.recovered.saturating_add(r.segments.recovered);
            segments.unrecovered = segments.unrecovered.saturating_add(r.segments.unrecovered);
            segments.steiner_inserted = segments
                .steiner_inserted
                .saturating_add(r.segments.steiner_inserted);
            segments.max_depth_used = segments.max_depth_used.max(r.segments.max_depth_used);
            segments.sub_edges = segments.sub_edges.saturating_add(r.segments.sub_edges);
            facets.facets_in = facets.facets_in.saturating_add(r.facets.facets_in);
            facets.recovered = facets.recovered.saturating_add(r.facets.recovered);
            facets.unrecovered = facets.unrecovered.saturating_add(r.facets.unrecovered);
            facets.steiner_inserted = facets
                .steiner_inserted
                .saturating_add(r.facets.steiner_inserted);
            facets.rounds_used = facets.rounds_used.max(r.facets.rounds_used);
            facets.sub_faces = facets.sub_faces.saturating_add(r.facets.sub_faces);
            if let Some(w) = r.whole_walls {
                whole_walls = Some(match whole_walls {
                    Some(prev) => WholeWalls {
                        walls: prev.walls.saturating_add(w.walls),
                        points_added: prev.points_added.saturating_add(w.points_added),
                        largest_move: prev.largest_move.max(w.largest_move),
                    },
                    None => w,
                });
            }
            let f = part.labeled.flat_repair;
            flat_repair.found = flat_repair.found.saturating_add(f.found);
            flat_repair.repaired = flat_repair.repaired.saturating_add(f.repaired);
            flat_repair.unrepaired = flat_repair.unrepaired.saturating_add(f.unrepaired);
            flat_repair.rounds = flat_repair.rounds.saturating_add(f.rounds);
            flat_repair.perturbation_rounds = flat_repair
                .perturbation_rounds
                .saturating_add(f.perturbation_rounds);
        }
        Ok(Self {
            labeled: LabeledTetComplex {
                positions,
                tets,
                region_of_tet,
                source_faces,
                length_unit: length_unit.clone(),
                recovery: RecoveryEvidence {
                    refinement,
                    options,
                    segments,
                    facets,
                    whole_walls,
                },
                flat_repair,
            },
            witness: VolumeConservationWitness {
                method: if all_exact {
                    VolumeMethod::ExactDyadic
                } else {
                    VolumeMethod::MeasuredF64
                },
                length_unit,
                cubic_unit,
                per_region_producer,
                per_region_auditor,
                per_region_surface,
                excluded_cavity,
                excluded_exterior,
            },
        })
    }

    /// Lossless bit-exact binary encoding for content-addressed mesh reuse across runs.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        const MAGIC: &[u8; 8] = b"FSAMV1\0\0";
        fn put_u32(out: &mut Vec<u8>, v: u32) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        fn put_u64(out: &mut Vec<u8>, v: u64) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        fn put_f64(out: &mut Vec<u8>, v: f64) {
            put_u64(out, v.to_bits());
        }
        fn put_str(out: &mut Vec<u8>, s: &str) {
            put_u64(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        let mut out = Vec::with_capacity(
            64 + self.labeled.positions.len() * 24 + self.labeled.tets.len() * 20,
        );
        out.extend_from_slice(MAGIC);
        put_u64(&mut out, self.labeled.positions.len() as u64);
        for p in &self.labeled.positions {
            put_f64(&mut out, p[0]);
            put_f64(&mut out, p[1]);
            put_f64(&mut out, p[2]);
        }
        put_u64(&mut out, self.labeled.tets.len() as u64);
        for t in &self.labeled.tets {
            for &idx in t {
                put_u32(&mut out, idx);
            }
        }
        put_u64(&mut out, self.labeled.region_of_tet.len() as u64);
        for r in &self.labeled.region_of_tet {
            put_u32(&mut out, r.0);
        }
        put_u64(&mut out, self.labeled.source_faces.len() as u64);
        for (tri, owner) in &self.labeled.source_faces {
            put_u32(&mut out, tri[0]);
            put_u32(&mut out, tri[1]);
            put_u32(&mut out, tri[2]);
            put_u32(&mut out, *owner);
        }
        put_str(&mut out, &self.labeled.length_unit);

        let r = &self.labeled.recovery;
        put_u32(&mut out, r.refinement.rounds);
        put_u32(&mut out, r.refinement.steiner_inserted);
        put_u64(&mut out, r.refinement.recovery_steiner);
        put_f64(&mut out, r.refinement.worst_before);
        put_f64(&mut out, r.refinement.worst_after);
        put_u32(&mut out, r.refinement.offenders_remaining);
        put_u32(&mut out, r.refinement.skipped_outside);
        put_u32(&mut out, r.refinement.protected_by_policy);
        put_u32(&mut out, r.refinement.walls_split);
        put_u32(&mut out, r.refinement.encroach_skipped);
        put_str(&mut out, r.refinement.stop);
        put_u32(&mut out, r.options.max_depth);
        put_u32(&mut out, r.options.max_steiner);
        put_u64(&mut out, r.segments.segments_in);
        put_u64(&mut out, r.segments.recovered);
        put_u64(&mut out, r.segments.unrecovered);
        put_u64(&mut out, r.segments.steiner_inserted);
        put_u32(&mut out, r.segments.max_depth_used);
        put_u64(&mut out, r.segments.sub_edges);
        put_u64(&mut out, r.facets.facets_in);
        put_u64(&mut out, r.facets.recovered);
        put_u64(&mut out, r.facets.unrecovered);
        put_u64(&mut out, r.facets.steiner_inserted);
        put_u32(&mut out, r.facets.rounds_used);
        put_u64(&mut out, r.facets.sub_faces);

        let f = &self.labeled.flat_repair;
        put_u32(&mut out, f.found);
        put_u32(&mut out, f.repaired);
        put_u32(&mut out, f.unrepaired);
        put_u32(&mut out, f.rounds);
        put_u32(&mut out, f.perturbation_rounds);

        let w = &self.witness;
        out.push(match w.method {
            VolumeMethod::ExactDyadic => 0,
            VolumeMethod::MeasuredF64 => 1,
        });
        put_str(&mut out, &w.length_unit);
        put_str(&mut out, &w.cubic_unit);
        for list in [
            &w.per_region_producer,
            &w.per_region_auditor,
            &w.per_region_surface,
        ] {
            put_u64(&mut out, list.len() as u64);
            for (rid, vol) in list {
                put_u32(&mut out, rid.0);
                put_f64(&mut out, *vol);
            }
        }
        put_f64(&mut out, w.excluded_cavity);
        put_f64(&mut out, w.excluded_exterior);
        // Absent for a body recovered triangle by triangle, whose bytes are
        // those of the format before this field.
        if let Some(whole) = &r.whole_walls {
            put_u32(&mut out, whole.walls);
            put_u32(&mut out, whole.points_added);
            put_f64(&mut out, whole.largest_move);
        }
        out
    }

    /// Decode a binary payload emitted by [`Self::encode_bytes`].
    ///
    /// # Errors
    /// Returns a human-readable error if the magic header, lengths, enum tags,
    /// or UTF-8 fields are truncated or invalid.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, String> {
        const MAGIC: &[u8; 8] = b"FSAMV1\0\0";
        if bytes.len() < 8 || &bytes[..8] != MAGIC {
            return Err("invalid audited mesh binary header".to_string());
        }
        let mut cursor = &bytes[8..];
        fn take<'a>(c: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
            if c.len() < n {
                return Err("truncated audited mesh payload".to_string());
            }
            let (head, tail) = c.split_at(n);
            *c = tail;
            Ok(head)
        }
        let get_u32 = |c: &mut &[u8]| -> Result<u32, String> {
            let b = take(c, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let get_u64 = |c: &mut &[u8]| -> Result<u64, String> {
            let b = take(c, 8)?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        };
        let get_f64 = |c: &mut &[u8]| -> Result<f64, String> { Ok(f64::from_bits(get_u64(c)?)) };
        let get_len = |c: &mut &[u8], cap: usize| -> Result<usize, String> {
            let n = usize::try_from(get_u64(c)?).map_err(|_| "length overflow".to_string())?;
            if n > cap {
                return Err(format!("decoded length {n} exceeds cap {cap}"));
            }
            Ok(n)
        };
        let get_str = |c: &mut &[u8]| -> Result<String, String> {
            let n = get_len(c, 4096)?;
            let b = take(c, n)?;
            std::str::from_utf8(b)
                .map(str::to_string)
                .map_err(|_| "invalid UTF-8 in audited mesh payload".to_string())
        };

        let n_pos = get_len(&mut cursor, 4_000_000)?;
        let mut positions = Vec::with_capacity(n_pos);
        for _ in 0..n_pos {
            positions.push([
                get_f64(&mut cursor)?,
                get_f64(&mut cursor)?,
                get_f64(&mut cursor)?,
            ]);
        }
        let n_tets = get_len(&mut cursor, 8_000_000)?;
        let mut tets = Vec::with_capacity(n_tets);
        for _ in 0..n_tets {
            tets.push([
                get_u32(&mut cursor)?,
                get_u32(&mut cursor)?,
                get_u32(&mut cursor)?,
                get_u32(&mut cursor)?,
            ]);
        }
        let n_reg = get_len(&mut cursor, 8_000_000)?;
        if n_reg != n_tets {
            return Err("region_of_tet length mismatch".to_string());
        }
        let mut region_of_tet = Vec::with_capacity(n_reg);
        for _ in 0..n_reg {
            region_of_tet.push(RegionId(get_u32(&mut cursor)?));
        }
        let n_faces = get_len(&mut cursor, 8_000_000)?;
        let mut source_faces = Vec::with_capacity(n_faces);
        for _ in 0..n_faces {
            let tri = [
                get_u32(&mut cursor)?,
                get_u32(&mut cursor)?,
                get_u32(&mut cursor)?,
            ];
            let owner = get_u32(&mut cursor)?;
            source_faces.push((tri, owner));
        }
        let length_unit = get_str(&mut cursor)?;

        let rounds = get_u32(&mut cursor)?;
        let steiner_inserted = get_u32(&mut cursor)?;
        let recovery_steiner = get_u64(&mut cursor)?;
        let worst_before = get_f64(&mut cursor)?;
        let worst_after = get_f64(&mut cursor)?;
        let offenders_remaining = get_u32(&mut cursor)?;
        let skipped_outside = get_u32(&mut cursor)?;
        let protected_by_policy = get_u32(&mut cursor)?;
        let walls_split = get_u32(&mut cursor)?;
        let encroach_skipped = get_u32(&mut cursor)?;
        let stop_raw = get_str(&mut cursor)?;
        let stop: &'static str = match stop_raw.as_str() {
            "off" => "off",
            "converged" => "converged",
            "round-cap" => "round-cap",
            "steiner-budget" => "steiner-budget",
            "tet-cap" => "tet-cap",
            "no-progress" => "no-progress",
            other => return Err(format!("unknown refinement stop label `{other}`")),
        };
        let options = RecoveryOptions {
            max_depth: get_u32(&mut cursor)?,
            max_steiner: get_u32(&mut cursor)?,
        };
        let segments = RecoveryStats {
            segments_in: get_u64(&mut cursor)?,
            recovered: get_u64(&mut cursor)?,
            unrecovered: get_u64(&mut cursor)?,
            steiner_inserted: get_u64(&mut cursor)?,
            max_depth_used: get_u32(&mut cursor)?,
            sub_edges: get_u64(&mut cursor)?,
        };
        let facets = FacetRecoveryStats {
            facets_in: get_u64(&mut cursor)?,
            recovered: get_u64(&mut cursor)?,
            unrecovered: get_u64(&mut cursor)?,
            steiner_inserted: get_u64(&mut cursor)?,
            rounds_used: get_u32(&mut cursor)?,
            sub_faces: get_u64(&mut cursor)?,
        };
        let mut recovery = RecoveryEvidence {
            refinement: RefinementEvidence {
                rounds,
                steiner_inserted,
                recovery_steiner,
                worst_before,
                worst_after,
                offenders_remaining,
                skipped_outside,
                protected_by_policy,
                walls_split,
                encroach_skipped,
                stop,
            },
            options,
            segments,
            facets,
            whole_walls: None,
        };
        let flat_repair = FlatTetRepair {
            found: get_u32(&mut cursor)?,
            repaired: get_u32(&mut cursor)?,
            unrepaired: get_u32(&mut cursor)?,
            rounds: get_u32(&mut cursor)?,
            perturbation_rounds: get_u32(&mut cursor)?,
        };

        let method_tag = take(&mut cursor, 1)?[0];
        let method = match method_tag {
            0 => VolumeMethod::ExactDyadic,
            1 => VolumeMethod::MeasuredF64,
            other => return Err(format!("invalid VolumeMethod tag {other}")),
        };
        let w_length_unit = get_str(&mut cursor)?;
        let w_cubic_unit = get_str(&mut cursor)?;
        let read_vols = |c: &mut &[u8]| -> Result<Vec<(RegionId, f64)>, String> {
            let n = get_len(c, 65_536)?;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push((RegionId(get_u32(c)?), get_f64(c)?));
            }
            Ok(v)
        };
        let per_region_producer = read_vols(&mut cursor)?;
        let per_region_auditor = read_vols(&mut cursor)?;
        let per_region_surface = read_vols(&mut cursor)?;
        let excluded_cavity = get_f64(&mut cursor)?;
        let excluded_exterior = get_f64(&mut cursor)?;
        if !cursor.is_empty() {
            recovery.whole_walls = Some(WholeWalls {
                walls: get_u32(&mut cursor)?,
                points_added: get_u32(&mut cursor)?,
                largest_move: get_f64(&mut cursor)?,
            });
        }
        if !cursor.is_empty() {
            return Err("trailing bytes in audited mesh payload".to_string());
        }
        Ok(Self {
            labeled: LabeledTetComplex {
                positions,
                tets,
                region_of_tet,
                source_faces,
                length_unit,
                recovery,
                flat_repair,
            },
            witness: VolumeConservationWitness {
                method,
                length_unit: w_length_unit,
                cubic_unit: w_cubic_unit,
                per_region_producer,
                per_region_auditor,
                per_region_surface,
                excluded_cavity,
                excluded_exterior,
            },
        })
    }
}

/// One-shot type-state pipeline.
///
/// The body's own triangles are recovered first. If that fails, or leaves
/// slivers, and the caller allowed it ([`UnverifiedPlc::allowing_whole_walls`]),
/// its flat faces are recovered whole, with points about one wall thickness
/// apart and closer on each further attempt. A caller who chose the distance
/// between points ([`UnverifiedPlc::with_points_apart`]) gets the second way
/// at once.
///
/// # Errors
/// Any admission, recovery, carving, or audit refusal. A body that neither
/// way can mesh keeps the refusal of the first. A spacing that is no length,
/// or that takes more points than one mesh may have, is refused.
pub fn volumetricize(
    mut plc: UnverifiedPlc,
    policy: VolumetricPolicy,
    cx: &Cx<'_>,
) -> Result<AuditedLabeledTetComplex, VolumetricError> {
    let patches = plc.patches.take();
    let apart = plc.apart.take();
    let admitted = plc.admit(policy, cx)?;
    if let Some(spacing) = apart {
        return spaced(&admitted, &patches.unwrap_or_default(), spacing, cx);
    }
    let Some(patches) = patches else {
        return mesh(admitted, cx)?.audit(cx);
    };
    // A round face can use up any budget, so the first attempt gets a small
    // one; the full one is kept for a body that nothing else can mesh.
    let full = admitted.policy.recovery;
    let few = OWN_TRIANGLES_POINTS.saturating_mul(admitted.unique_facets.len() + 50);
    let mut first = admitted.clone();
    first.policy.recovery.max_steiner =
        full.max_steiner.min(u32::try_from(few).unwrap_or(u32::MAX));
    match mesh(first, cx) {
        Ok(mut meshed) if meshed.labeled.flat_repair.unrepaired == 0 => {
            meshed.labeled.recovery.options = full;
            return meshed.audit(cx);
        }
        Ok(_) | Err(VolumetricError::UnrecoveredConstraint { .. }) => {}
        Err(error) => return Err(error),
    }
    for finer in WHOLE_WALL_SPACINGS {
        let apart = walls::Apart::Thicknesses(finer);
        let Ok(filled) = walls::filled(&admitted, &patches, apart, cx)? else {
            break;
        };
        match with_whole_walls(filled, finer, cx) {
            Ok(meshed) if meshed.labeled.flat_repair.unrepaired == 0 => return meshed.audit(cx),
            Err(VolumetricError::Mesh(MeshError::Cancelled)) => {
                return Err(VolumetricError::Mesh(MeshError::Cancelled));
            }
            _ => {}
        }
    }
    mesh(admitted, cx)?.audit(cx)
}

/// [`mesh`] of a body whose flat faces are whole and whose points are laid.
fn with_whole_walls(
    mut filled: AdmittedPlc,
    finer: f64,
    cx: &Cx<'_>,
) -> Result<Meshed, VolumetricError> {
    let full = filled.policy.recovery;
    // Once recovery has added as many points as the body was given, the
    // next spacing costs less than going on.
    let given = u32::try_from(filled.vertices.len()).unwrap_or(u32::MAX);
    let enough = given.max(RecoveryOptions::default().max_steiner);
    filled.policy.recovery.max_steiner = full.max_steiner.min(enough);
    let mut meshed = mesh(filled, cx);
    if std::env::var_os("FS_MESH_TRACE_RECOVERY").is_some() {
        match &meshed {
            Ok(meshed) => {
                let left = meshed.labeled.flat_repair.unrepaired;
                eprintln!("TRACE whole walls: spacing {finer}: {left} slivers left");
            }
            Err(error) => eprintln!("TRACE whole walls: spacing {finer}: {error}"),
        }
    }
    if let Ok(meshed) = &mut meshed {
        meshed.labeled.recovery.options = full;
    }
    meshed
}

/// A mesh with points about `spacing` apart: the first of ever finer ones
/// without a tet thinner than [`LEAST_ANGLE_DEG`]. Long narrow facets leave
/// slivers at every spacing, so these are counted and not avoided.
fn spaced(
    admitted: &AdmittedPlc,
    patches: &[BTreeSet<[u32; 3]>],
    spacing: f64,
    cx: &Cx<'_>,
) -> Result<AuditedLabeledTetComplex, VolumetricError> {
    if !(spacing > 0.0 && spacing.is_finite()) {
        return Err(VolumetricError::NonFinite {
            what: "distance between points",
        });
    }
    let mut with_flat_tets = None;
    let mut refused = None;
    for finer in WHOLE_WALL_SPACINGS {
        let apart = walls::Apart::Length(finer * spacing);
        let filled = match walls::filled(admitted, patches, apart, cx)? {
            Ok(filled) => filled,
            Err(walls::TooMany { points, most }) => {
                refused.get_or_insert(VolumetricError::Budget {
                    what: "points at this distance",
                    requested: points,
                    maximum: most,
                });
                break;
            }
        };
        match with_whole_walls(filled, finer, cx) {
            Ok(meshed) if meshed.thinnest_deg() >= LEAST_ANGLE_DEG => return meshed.audit(cx),
            Ok(meshed) => with_flat_tets = Some(meshed),
            Err(VolumetricError::Mesh(MeshError::Cancelled)) => {
                return Err(VolumetricError::Mesh(MeshError::Cancelled));
            }
            Err(error) => {
                refused.get_or_insert(error);
            }
        }
    }
    match with_flat_tets {
        Some(meshed) => meshed.audit(cx),
        None => Err(refused.expect("a spacing without a mesh has left its refusal")),
    }
}

/// Points per input facet that recovering a body's own triangles may add
/// before its flat faces are tried whole. MEASURED 2026-12-22: the twelve
/// bodies of `examples/` and `data/reference-project/` need at most 1.3.
const OWN_TRIANGLES_POINTS: usize = 2;

/// Spacings tried for a body meshed with its flat faces whole, in units of
/// the first one.
const WHOLE_WALL_SPACINGS: [f64; 4] = [1.0, 0.7, 0.5, 0.35];

/// A carved, repaired complex with what its audit needs.
struct Meshed {
    labeled: LabeledTetComplex,
    regions: Vec<RegionSpec>,
    cavity_vol: f64,
    exterior_vol: f64,
}

/// Least dihedral angle [deg] of a tet that still has a volume to compute with.
/// Rounding leaves one with four corners in a plane far below it.
const LEAST_ANGLE_DEG: f64 = 1e-3;

impl Meshed {
    fn thinnest_deg(&self) -> f64 {
        let corners = |tet: &[u32; 4]| tet.map(|v| self.labeled.positions[v as usize]);
        let angle = |tet| crate::exude::min_dihedral_deg(&corners(tet));
        let tets = self.labeled.tets.iter();
        tets.map(angle).fold(f64::INFINITY, f64::min)
    }

    fn audit(self, cx: &Cx<'_>) -> Result<AuditedLabeledTetComplex, VolumetricError> {
        let Self {
            labeled,
            regions,
            cavity_vol,
            exterior_vol,
        } = self;
        labeled.audit(&regions, cavity_vol, exterior_vol, cx)
    }
}

/// Recovery, carving and repair of one admitted body.
fn mesh(admitted: AdmittedPlc, cx: &Cx<'_>) -> Result<Meshed, VolumetricError> {
    let regions = admitted.regions.clone();
    let (whole, strips) = (admitted.whole, admitted.strips);
    // Points added to a body with whole walls may be moved like Steiner points.
    let added = whole.map_or(0, |whole| whole.points_added as usize);
    let input_vertices = admitted.vertices.len() - added;
    let mut recovered = admitted.recover(cx)?;
    if let Some(refinement) = recovered.policy.refinement {
        recovered = recovered.refine_constrained(refinement, cx)?;
    }
    let (unique_facets, walls, unique_segments, policy) = (
        recovered.unique_facets.clone(),
        recovered.walls.clone(),
        recovered.unique_segments.clone(),
        recovered.policy.clone(),
    );
    let (mut cavity_vol, mut exterior_vol) = discarded_volumes(&recovered);
    let mut labeled = recovered.carve_and_label(cx)?;
    labeled.repair_flat_tets();
    // Survivors of the repair are coplanar-cluster flats and slivers: four
    // (nearly) co-circular points in one facet plane whose every ring
    // re-triangulation mints another thin tet. Their vertices are Steiner
    // points, and a Steiner point is ours to place: nudge each one a few
    // percent of the survivor's shortest edge ALONG its own constraint (its
    // chord, its facet plane, or freely inside the solid), then rebuild
    // through the same kernel, recovery, carve and repair, and keep the
    // result only if the survivor count strictly drops. Input vertices are
    // never moved. The perturbation flavour of `exude`, inside the
    // constrained pipeline.
    let trace = std::env::var_os("FS_MESH_TRACE_REPAIR").is_some();
    for round in 1..=PERTURB_ROUNDS {
        // A finishing step for the last few, not a mesh-quality tool: past a
        // round's move budget the body is intrinsically sliver-rich and each
        // rebuild would be a different mesh rather than a repair of this one.
        if labeled.flat_repair.unrepaired == 0
            || labeled.flat_repair.unrepaired as usize > PERTURB_MAX_VERTICES
        {
            break;
        }
        let Some(points) = perturbed_points(&labeled, input_vertices, &unique_segments) else {
            if trace {
                eprintln!(
                    "TRACE perturb: round {round}: no Steiner vertex among the {} survivors",
                    labeled.flat_repair.unrepaired
                );
            }
            break;
        };
        let retry = AdmittedPlc {
            vertices: points,
            regions: regions.clone(),
            unique_facets: unique_facets.clone(),
            walls: walls.clone(),
            unique_segments: unique_segments.clone(),
            whole,
            strips,
            policy: policy.clone(),
        };
        let candidate = retry.recover(cx).and_then(|recovered| {
            let volumes = discarded_volumes(&recovered);
            recovered
                .carve_and_label(cx)
                .map(|labeled| (labeled, volumes))
        });
        let (mut candidate, volumes) = match candidate {
            Ok(value) => value,
            Err(VolumetricError::Mesh(MeshError::Cancelled)) => {
                return Err(VolumetricError::Mesh(MeshError::Cancelled));
            }
            Err(error) => {
                if trace {
                    eprintln!(
                        "TRACE perturb: round {round}: rebuild refused ({error}); keeping the previous mesh"
                    );
                }
                break;
            }
        };
        candidate.repair_flat_tets();
        if trace {
            eprintln!(
                "TRACE perturb: round {round}: survivors {} -> {} (tets {} -> {})",
                labeled.flat_repair.unrepaired,
                candidate.flat_repair.unrepaired,
                labeled.tets.len(),
                candidate.tets.len()
            );
        }
        if candidate.flat_repair.unrepaired < labeled.flat_repair.unrepaired {
            candidate.flat_repair.perturbation_rounds = round;
            labeled = candidate;
            (cavity_vol, exterior_vol) = volumes;
        } else {
            break;
        }
    }
    if labeled.flat_repair.unrepaired > 0 {
        let flips = labeled.flat_repair;
        let last = labeled.repair_flat_tets_adding(true);
        labeled.flat_repair = FlatTetRepair {
            repaired: flips.found.saturating_sub(last.unrepaired),
            unrepaired: last.unrepaired,
            rounds: flips.rounds + last.rounds,
            ..flips
        };
    }
    Ok(Meshed {
        labeled,
        regions,
        cavity_vol,
        exterior_vol,
    })
}

/// Rounds of Steiner perturbation and re-meshing `volumetricize` spends on
/// survivors of the flat-tet repair.
const PERTURB_ROUNDS: u32 = 3;

/// Perturbation step as a fraction of the survivor's shortest edge: large
/// enough that the re-triangulated tets clear the 1° sliver floor, small
/// enough to stay between the vertex's chord or facet neighbours.
const PERTURB_FRACTION: f64 = 0.05;

/// Steiner vertices one perturbation round may move. This is a FINISHING
/// step for the last few slivers, not a mesh-quality tool: a body whose
/// tessellation is intrinsically sliver-rich (a cylinder's co-circular rims)
/// needs refinement, and moving hundreds of vertices at once would make each
/// rebuild a different mesh rather than a repair of this one.
const PERTURB_MAX_VERTICES: usize = 32;

/// The complex's positions with every Steiner vertex of a surviving flat or
/// sliver moved toward that tet's centroid along its own constraint; `None`
/// when no survivor has a Steiner vertex to move.
fn perturbed_points(
    labeled: &LabeledTetComplex,
    input_vertices: usize,
    unique_segments: &[[u32; 2]],
) -> Option<Vec<[f64; 3]>> {
    let positions = &labeled.positions;
    let volume = |tet: [u32; 4]| tet_volume_triple(positions, tet).abs();
    let largest = labeled
        .tets
        .iter()
        .map(|tet| volume(*tet))
        .fold(0.0f64, f64::max);
    let survivor = |tet: [u32; 4]| {
        volume(tet) <= 1e-9 * largest || {
            let p: [[f64; 3]; 4] = core::array::from_fn(|k| positions[tet[k] as usize]);
            crate::exude::min_dihedral_deg(&p) < REPAIR_SLIVER_DIHEDRAL_DEG
        }
    };
    // Survivors worst-dihedral first, so a body with hundreds of them (a
    // tessellated cylinder's co-circular rims) still spends its bounded
    // budget on the worst, and the "strictly fewer survivors" test stays a
    // meaningful comparison rather than a global shotgun.
    let mut worst: Vec<(u64, [u32; 4])> = labeled
        .tets
        .iter()
        .filter(|tet| survivor(**tet))
        .map(|tet| {
            let p: [[f64; 3]; 4] = core::array::from_fn(|k| positions[tet[k] as usize]);
            (crate::exude::min_dihedral_deg(&p).to_bits(), *tet)
        })
        .collect();
    worst.sort_unstable();
    // Vertex → (target direction, step), first survivor wins.
    let mut moves: BTreeMap<u32, ([f64; 3], f64)> = BTreeMap::new();
    for (_, tet) in &worst {
        if moves.len() >= PERTURB_MAX_VERTICES {
            break;
        }
        let p: [[f64; 3]; 4] = core::array::from_fn(|k| positions[tet[k] as usize]);
        let centroid = tet_centroid(positions, *tet);
        let mut shortest = f64::INFINITY;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let d = sub3(p[i], p[j]);
                shortest = shortest.min(dot3(d, d).sqrt());
            }
        }
        // ONE vertex per survivor: moving every corner of a co-circular
        // rectangle toward its centre scales it and leaves it co-circular
        // (MEASURED: the flat survived the round unchanged).
        for (k, &v) in tet.iter().enumerate() {
            if (v as usize) < input_vertices || moves.contains_key(&v) {
                continue;
            }
            moves.insert(v, (sub3(centroid, p[k]), PERTURB_FRACTION * shortest));
            break;
        }
    }
    if moves.is_empty() {
        return None;
    }
    let mut out = positions.clone();
    let mut moved = 0usize;
    for (&v, &(direction, step)) in &moves {
        let p = positions[v as usize];
        let Some(target) = perturbation_target(labeled, v, direction, step, unique_segments) else {
            continue;
        };
        if target
            .iter()
            .zip(&p)
            .any(|(a, b)| a.partial_cmp(b) != Some(core::cmp::Ordering::Equal))
        {
            out[v as usize] = target;
            moved += 1;
        }
    }
    (moved > 0).then_some(out)
}

/// Move along an input chord, within a wall plane, or freely, in that order.
fn perturbation_target(
    labeled: &LabeledTetComplex,
    v: u32,
    direction: [f64; 3],
    step: f64,
    unique_segments: &[[u32; 2]],
) -> Option<[f64; 3]> {
    let positions = &labeled.positions;
    let input = |i: u32| positions[i as usize];
    let p = positions[v as usize];
    let chord = unique_segments
        .iter()
        .copied()
        .find(|&[a, b]| crate::recovery::chord_parameter(p, input(a), input(b)).is_some());
    let tile = labeled
        .source_faces
        .iter()
        .find(|(face, _)| face.contains(&v))
        .map(|(face, _)| *face);
    let mut d = direction;
    let target = if let Some([a, b]) = chord {
        let axis = sub3(input(b), input(a));
        let along = dot3(d, axis) / dot3(axis, axis);
        d = [along * axis[0], along * axis[1], along * axis[2]];
        let len = dot3(d, d).sqrt();
        if len == 0.0 {
            return None;
        }
        let q = [
            p[0] + step * d[0] / len,
            p[1] + step * d[1] / len,
            p[2] + step * d[2] / len,
        ];
        crate::recovery::snap_point_to_line(q, input(a), input(b))
    } else if let Some(face) = tile {
        let (a, b, c) = (
            positions[face[0] as usize],
            positions[face[1] as usize],
            positions[face[2] as usize],
        );
        let n = cross3(sub3(b, a), sub3(c, a));
        let nn = dot3(n, n);
        if nn == 0.0 {
            return None;
        }
        let off = dot3(d, n) / nn;
        d = [d[0] - off * n[0], d[1] - off * n[1], d[2] - off * n[2]];
        let len = dot3(d, d).sqrt();
        if len == 0.0 {
            return None;
        }
        let q = [
            p[0] + step * d[0] / len,
            p[1] + step * d[1] / len,
            p[2] + step * d[2] / len,
        ];
        crate::recovery::snap_point_to_plane(q, a, n)
    } else {
        let len = dot3(d, d).sqrt();
        if len == 0.0 {
            return None;
        }
        [
            p[0] + step * d[0] / len,
            p[1] + step * d[1] / len,
            p[2] + step * d[2] / len,
        ]
    };
    Some(target)
}

fn discarded_volumes(recovered: &ConstraintRecoveredPlc) -> (f64, f64) {
    // Best-effort diagnostic only: the auditor does not trust these
    // numbers for a pass. They record how much volume the producer
    // threw away so a later consumer can see the carve.
    let mesh = &recovered.tetra.mesh;
    let walls: BTreeSet<[u32; 3]> = recovered
        .correspondence
        .rows
        .iter()
        .map(|(face, _)| *face)
        .collect();
    let live = live_real_tets(mesh);
    let mut claimed = BTreeSet::new();
    let mut cavity = 0.0;
    for region in &recovered.regions {
        if let Ok(tet) = locate_seed_tet(mesh, region.seed, &live, &walls) {
            let chamber = flood_chamber(mesh, tet, &walls);
            if region.kind == RegionKind::Cavity {
                for &t in &chamber {
                    cavity += tet_volume_homog(&mesh.points, mesh.tets[t as usize]);
                }
            }
            claimed.extend(chamber);
        }
    }
    let mut exterior = 0.0;
    for t in live {
        if !claimed.contains(&t) {
            exterior += tet_volume_homog(&mesh.points, mesh.tets[t as usize]);
        }
    }
    (cavity, exterior)
}

fn check_closed_manifold(
    vertices: &[[f64; 3]],
    region: &RegionSpec,
) -> Result<(), VolumetricError> {
    if region.triangles.len() < 4 {
        return Err(VolumetricError::NotClosedManifold {
            region: region.id,
            reason: "fewer than 4 triangles",
        });
    }
    let n = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
    let mut directed: BTreeMap<[u32; 2], i32> = BTreeMap::new();
    let mut undirected: BTreeMap<[u32; 2], u32> = BTreeMap::new();
    for (ti, &tri) in region.triangles.iter().enumerate() {
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
            return Err(VolumetricError::DegenerateTriangle { triangle: ti });
        }
        for &v in &tri {
            if v >= n {
                return Err(VolumetricError::VertexIndex { index: v });
            }
        }
        if triangle_area2(vertices, tri) == 0.0 {
            return Err(VolumetricError::ZeroAreaTriangle { triangle: ti });
        }
        for e in [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]] {
            *directed.entry(e).or_insert(0) += 1;
            *undirected.entry(sorted2(e[0], e[1])).or_insert(0) += 1;
        }
    }
    for count in undirected.values() {
        if *count != 2 {
            return Err(VolumetricError::NotClosedManifold {
                region: region.id,
                reason: "an edge is not used exactly twice",
            });
        }
    }
    for (edge, count) in &directed {
        let opp = [edge[1], edge[0]];
        if *count != 1 || directed.get(&opp) != Some(&1) {
            return Err(VolumetricError::NotClosedManifold {
                region: region.id,
                reason: "an edge is not matched by its opposite orientation",
            });
        }
    }
    Ok(())
}

fn triangle_area2(vertices: &[[f64; 3]], tri: [u32; 3]) -> f64 {
    let a = vertices[tri[0] as usize];
    let b = vertices[tri[1] as usize];
    let c = vertices[tri[2] as usize];
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    n[0].mul_add(n[0], n[1].mul_add(n[1], n[2] * n[2]))
}

fn sorted2(a: u32, b: u32) -> [u32; 2] {
    if a < b { [a, b] } else { [b, a] }
}

/// Edges of `region`'s tile surface (the correspondence rows whose parent
/// facet is one of the region's triangles) used other than exactly twice,
/// with their use counts; empty iff the tiles close the region.
fn tile_surface_gaps(
    rows: &[([u32; 3], u32)],
    unique_facets: &[[u32; 3]],
    region: &RegionSpec,
) -> Vec<([u32; 2], u32)> {
    let mine: BTreeSet<[u32; 3]> = region.triangles.iter().map(|t| sorted3(*t)).collect();
    let mut edge_use: BTreeMap<[u32; 2], u32> = BTreeMap::new();
    for (face, parent) in rows {
        let Some(facet) = unique_facets.get(*parent as usize) else {
            continue;
        };
        if !mine.contains(&sorted3(*facet)) {
            continue;
        }
        for (x, y) in [(face[0], face[1]), (face[1], face[2]), (face[0], face[2])] {
            *edge_use.entry(sorted2(x, y)).or_insert(0) += 1;
        }
    }
    edge_use
        .into_iter()
        .filter(|(_, uses)| *uses != 2)
        .collect()
}

fn sorted3(mut f: [u32; 3]) -> [u32; 3] {
    f.sort_unstable();
    f
}

fn tet_coord_keys(positions: &[[f64; 3]], tet: [u32; 4]) -> [[u64; 3]; 4] {
    let mut keys = tet.map(|v| crate::delaunay::coord_key(positions[v as usize]));
    keys.sort_unstable();
    keys
}

/// Unique even permutation of `tet` that places the vertex with minimum
/// `(coord_key, v)` in slot 0 and the minimum of the remaining three in slot 1
/// via a cyclic shift of `(1, 2, 3)`. Preserves `orient3d` sign.
fn canonical_positive_tet(positions: &[[f64; 3]], tet: [u32; 4]) -> [u32; 4] {
    let key = |v: u32| (crate::delaunay::coord_key(positions[v as usize]), v);
    let [a, b, c, d] = tet;
    let mut min_slot = 0usize;
    let mut min_key = key(a);
    for (idx, v) in [(1usize, b), (2, c), (3, d)] {
        let kv = key(v);
        if kv < min_key {
            min_key = kv;
            min_slot = idx;
        }
    }
    let [v0, r0, r1, r2] = match min_slot {
        0 => [a, b, c, d],
        1 => [b, a, d, c],
        2 => [c, d, a, b],
        _ => [d, c, b, a],
    };
    let (k0, k1, k2) = (key(r0), key(r1), key(r2));
    if k0 <= k1 && k0 <= k2 {
        [v0, r0, r1, r2]
    } else if k1 <= k0 && k1 <= k2 {
        [v0, r1, r2, r0]
    } else {
        [v0, r2, r0, r1]
    }
}

fn live_real_tets(mesh: &crate::delaunay::Mesh) -> Vec<u32> {
    (0..mesh.tets.len() as u32)
        .filter(|&t| mesh.alive[t as usize] && mesh.tets[t as usize][3] != GHOST)
        .collect()
}

fn locate_seed_tet(
    mesh: &crate::delaunay::Mesh,
    p: [f64; 3],
    live: &[u32],
    walls: &BTreeSet<[u32; 3]>,
) -> Result<u32, bool> {
    let mut interior = Vec::new();
    let mut internal_boundary = Vec::new();
    let mut on_wall = false;
    for &t in live {
        match tet_vs_point(mesh, t, p, walls) {
            PointInTet::Interior => interior.push(t),
            PointInTet::Boundary { on_constraint } => {
                if on_constraint {
                    on_wall = true;
                } else {
                    internal_boundary.push(t);
                }
            }
            PointInTet::Outside => {}
        }
    }
    if !interior.is_empty() {
        interior.sort_unstable();
        return Ok(interior[0]);
    }
    if on_wall {
        return Err(true);
    }
    if !internal_boundary.is_empty() {
        internal_boundary.sort_unstable();
        return Ok(internal_boundary[0]);
    }
    Err(false)
}

enum PointInTet {
    Interior,
    Boundary { on_constraint: bool },
    Outside,
}

fn tet_vs_point(
    mesh: &crate::delaunay::Mesh,
    t: u32,
    p: [f64; 3],
    walls: &BTreeSet<[u32; 3]>,
) -> PointInTet {
    let tv = mesh.tets[t as usize];
    let mut boundary = false;
    let mut on_constraint = false;
    for i in 0..4 {
        let f = [tv[FACET[i][0]], tv[FACET[i][1]], tv[FACET[i][2]]];
        match orient3d(
            mesh.points[f[0] as usize],
            mesh.points[f[1] as usize],
            mesh.points[f[2] as usize],
            p,
        ) {
            Sign::Negative => return PointInTet::Outside,
            Sign::Zero => {
                boundary = true;
                if walls.contains(&sorted3(f)) {
                    on_constraint = true;
                }
            }
            Sign::Positive => {}
        }
    }
    if boundary {
        PointInTet::Boundary { on_constraint }
    } else {
        PointInTet::Interior
    }
}

fn flood_chamber(
    mesh: &crate::delaunay::Mesh,
    start: u32,
    walls: &BTreeSet<[u32; 3]>,
) -> BTreeSet<u32> {
    let mut seen = BTreeSet::new();
    let mut q = VecDeque::new();
    seen.insert(start);
    q.push_back(start);
    while let Some(t) = q.pop_front() {
        for i in 0..4 {
            let n = mesh.adj[t as usize][i];
            if n == GHOST || !mesh.alive[n as usize] || mesh.tets[n as usize][3] == GHOST {
                continue;
            }
            let face = sorted3(mesh.facet_verts(t, i));
            if walls.contains(&face) {
                continue;
            }
            if seen.insert(n) {
                q.push_back(n);
            }
        }
    }
    seen
}

fn leftover_components(
    mesh: &crate::delaunay::Mesh,
    leftover: &[u32],
    walls: &BTreeSet<[u32; 3]>,
) -> Vec<BTreeSet<u32>> {
    let leftover_set: BTreeSet<u32> = leftover.iter().copied().collect();
    let mut remaining = leftover_set.clone();
    let mut out = Vec::new();
    while let Some(&start) = remaining.iter().next() {
        let chamber = flood_chamber(mesh, start, walls)
            .into_iter()
            .filter(|t| leftover_set.contains(t))
            .collect::<BTreeSet<_>>();
        for t in &chamber {
            remaining.remove(t);
        }
        out.push(chamber);
    }
    out
}

fn chamber_is_enclosed(
    mesh: &crate::delaunay::Mesh,
    chamber: &BTreeSet<u32>,
    walls: &BTreeSet<[u32; 3]>,
) -> bool {
    for &t in chamber {
        for i in 0..4 {
            let n = mesh.adj[t as usize][i];
            let face = sorted3(mesh.facet_verts(t, i));
            if walls.contains(&face) {
                continue;
            }
            if n == GHOST || !mesh.alive[n as usize] || mesh.tets[n as usize][3] == GHOST {
                return false;
            }
        }
    }
    true
}

fn tet_sorted_faces(tet: [u32; 4]) -> [[u32; 3]; 4] {
    [
        sorted3([tet[1], tet[3], tet[2]]),
        sorted3([tet[0], tet[2], tet[3]]),
        sorted3([tet[0], tet[3], tet[1]]),
        sorted3([tet[0], tet[1], tet[2]]),
    ]
}

fn tet_orient(positions: &[[f64; 3]], tet: [u32; 4]) -> Sign {
    orient3d(
        positions[tet[0] as usize],
        positions[tet[1] as usize],
        positions[tet[2] as usize],
        positions[tet[3] as usize],
    )
}

fn tet_centroid(positions: &[[f64; 3]], tet: [u32; 4]) -> [f64; 3] {
    let mut acc = [0.0; 3];
    for v in tet {
        let p = positions[v as usize];
        acc[0] += p[0];
        acc[1] += p[1];
        acc[2] += p[2];
    }
    [acc[0] * 0.25, acc[1] * 0.25, acc[2] * 0.25]
}

/// Producer volume: (1/6) scalar triple product of edge vectors.
fn tet_volume_triple(positions: &[[f64; 3]], tet: [u32; 4]) -> f64 {
    let a = positions[tet[0] as usize];
    let b = positions[tet[1] as usize];
    let c = positions[tet[2] as usize];
    let d = positions[tet[3] as usize];
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let w = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0]);
    // Shewchuk Positive (the kernel storage convention) is the opposite
    // of this origin-edge triple product, so the solid volume is −det/6.
    -det / 6.0
}

/// Auditor volume: (1/6) determinant of the 4×4 homogeneous matrix,
/// negated to match Shewchuk Positive storage.
fn tet_volume_homog(positions: &[[f64; 3]], tet: [u32; 4]) -> f64 {
    let p = [
        positions[tet[0] as usize],
        positions[tet[1] as usize],
        positions[tet[2] as usize],
        positions[tet[3] as usize],
    ];
    // det |x y z 1| expanded on the last column of ones.
    let det = det3(p[1], p[2], p[3]) - det3(p[0], p[2], p[3]) + det3(p[0], p[1], p[3])
        - det3(p[0], p[1], p[2]);
    -det / 6.0
}

fn det3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

fn region_soup(positions: &[[f64; 3]], region: &RegionSpec) -> Soup {
    Soup {
        positions: positions
            .iter()
            .map(|p| Point3::new(p[0], p[1], p[2]))
            .collect(),
        triangles: region.triangles.clone(),
    }
}

fn closed_surface_volume(soup: &Soup) -> f64 {
    soup.triangles
        .iter()
        .map(|&[i, j, k]| {
            let a = [
                soup.positions[i as usize].x,
                soup.positions[i as usize].y,
                soup.positions[i as usize].z,
            ];
            let b = [
                soup.positions[j as usize].x,
                soup.positions[j as usize].y,
                soup.positions[j as usize].z,
            ];
            let c = [
                soup.positions[k as usize].x,
                soup.positions[k as usize].y,
                soup.positions[k as usize].z,
            ];
            det3(a, b, c) / 6.0
        })
        .sum()
}

/// Eight corners of an axis-aligned box, in the order used by [`box_triangles`].
#[must_use]
pub fn box_vertices(x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> Vec<[f64; 3]> {
    vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]
}

/// Outward triangles for an 8-vertex axis-aligned box in `box_vertices` order.
#[must_use]
pub fn box_triangles(base: u32) -> Vec<[u32; 3]> {
    let i = |k: u32| base + k;
    vec![
        // z = z0, outward −z
        [i(0), i(2), i(1)],
        [i(0), i(3), i(2)],
        // z = z1, outward +z
        [i(4), i(5), i(6)],
        [i(4), i(6), i(7)],
        // y = y0, outward −y
        [i(0), i(1), i(5)],
        [i(0), i(5), i(4)],
        // y = y1, outward +y
        [i(3), i(7), i(6)],
        [i(3), i(6), i(2)],
        // x = x0, outward −x
        [i(0), i(4), i(7)],
        [i(0), i(7), i(3)],
        // x = x1, outward +x
        [i(1), i(2), i(6)],
        [i(1), i(6), i(5)],
    ]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Circumradius over shortest edge for a tet of known positive volume.
/// Circumradius = |a^2 (b x c) + b^2 (c x a) + c^2 (a x b)| / (12 V).
fn radius_edge_ratio(p: &[[f64; 3]; 4], volume: f64) -> f64 {
    let a = sub3(p[1], p[0]);
    let b = sub3(p[2], p[0]);
    let c = sub3(p[3], p[0]);
    let (aa, bb, cc) = (dot3(a, a), dot3(b, b), dot3(c, c));
    let (bc, ca, ab) = (cross3(b, c), cross3(c, a), cross3(a, b));
    let num = [
        aa * bc[0] + bb * ca[0] + cc * ab[0],
        aa * bc[1] + bb * ca[1] + cc * ab[1],
        aa * bc[2] + bb * ca[2] + cc * ab[2],
    ];
    let circumradius = dot3(num, num).sqrt() / (12.0 * volume);
    let mut shortest = f64::INFINITY;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let d = sub3(p[i], p[j]);
            shortest = shortest.min(dot3(d, d).sqrt());
        }
    }
    circumradius / shortest
}

#[cfg(test)]
mod merge_disjoint_tests {
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};

    #[test]
    fn merge_disjoint_preserves_volumes_parent_maps_and_codec_roundtrip() {
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 7,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let a = volumetricize(
                UnverifiedPlc::new(
                    box_vertices(0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
                    vec![RegionSpec {
                        id: RegionId(1),
                        kind: RegionKind::Solid,
                        seed: [0.5, 0.5, 0.5],
                        triangles: box_triangles(0),
                    }],
                ),
                VolumetricPolicy::fixture_default("m"),
                &cx,
            )
            .expect("mesh box A");
            let b = volumetricize(
                UnverifiedPlc::new(
                    box_vertices(0.25, 0.75, 0.25, 0.75, 1.0, 1.5),
                    vec![RegionSpec {
                        id: RegionId(2),
                        kind: RegionKind::Solid,
                        seed: [0.5, 0.5, 1.25],
                        triangles: box_triangles(0),
                    }],
                ),
                VolumetricPolicy::fixture_default("m"),
                &cx,
            )
            .expect("mesh box B");
            let map_a: Vec<u32> = (0..12).collect();
            let map_b: Vec<u32> = (12..24).collect();
            let merged = AuditedLabeledTetComplex::merge_disjoint(vec![
                (a.clone(), Some(map_a)),
                (b.clone(), Some(map_b)),
            ])
            .expect("merge disjoint boxes");

            assert_eq!(
                merged.labeled().positions().len(),
                a.labeled().positions().len() + b.labeled().positions().len()
            );
            assert_eq!(
                merged.labeled().tets().len(),
                a.labeled().tets().len() + b.labeled().tets().len()
            );
            assert_eq!(merged.witness().per_region_auditor.len(), 2);
            assert!((merged.witness().per_region_auditor[0].1 - 1.0).abs() < 1e-12);
            assert!((merged.witness().per_region_auditor[1].1 - 0.125).abs() < 1e-12);
            let parents: BTreeSet<u32> = merged
                .labeled()
                .source_faces()
                .iter()
                .map(|&(_, p)| p)
                .collect();
            assert_eq!(parents.len(), 24);
            assert_eq!(*parents.first().unwrap(), 0);
            assert_eq!(*parents.last().unwrap(), 23);

            // Round-trip through lossless binary cache codec.
            let encoded = merged.encode_bytes();
            let decoded = AuditedLabeledTetComplex::decode_bytes(&encoded).expect("decode merged");
            assert_eq!(decoded, merged);

            // Duplicate RegionId must refuse.
            let dup = AuditedLabeledTetComplex::merge_disjoint(vec![(a.clone(), None), (a, None)]);
            assert!(matches!(
                dup,
                Err(VolumetricError::DuplicateRegion {
                    region: RegionId(1)
                })
            ));
        });
    }
}
