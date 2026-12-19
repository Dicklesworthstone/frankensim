//! Render-only watertight matched-tessellation fracture surface relief and
//! closed-interface transmissive dielectric seam culling (`0vyf4.13`, Layer L5).
//!
//! # Display-Only Scope & Isolation Contract
//! Every type and operation in this module lives strictly on the **rendering /
//! presentation** side (mirroring [`crate::surface_detail`]). It NEVER mutates
//! collision meshes, rigid-body mass properties, contact geometry, or continuum
//! fracture mechanics state:
//! - Procedural fracture relief morphologies (`Granular`, `FibrousPullout`,
//!   `ConchoidalGlass`) are explicitly visual display-geometry generators
//!   ([`NumericalKind::Estimate`]), never mechanical fracture-mechanics
//!   predictions.
//! - Mating-face pairing, non-piercing proximity tapering
//!   (`||bounded_offset|| = d_skin * ||offset|| / (d_skin + ||offset||) < d_skin`),
//!   and pose-gated optical seam culling (`ClosedInterfaceGate`) obey exact
//!   deterministic discrete invariants and carry explicit provenance receipts.
//!
//! Pure safe Rust (`#![deny(unsafe_code)]`), deterministic (`BTreeMap`/`BTreeSet`
//! only, `fs_math::det` transcendentals, integer-lattice rest-frame gradient
//! noise), budget-guarded, and cancellation-aware via [`fs_exec::Cx`].

#![deny(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use fs_blake3::{ContentHash, DomainHasher};
use fs_evidence::NumericalKind;
use fs_exec::Cx;
use fs_geom::{Point3, Vec3};
use fs_math::det;
use fs_rep_mesh::voronoi_cut::{VoronoiCutResult, VoronoiPiece};
use fs_rep_mesh::{Bvh, Soup};

use crate::charts::TriMesh;
use crate::instances::{GeometryInstance, InstanceError, RigidTransform, SharedGeometry};

/// Version tag recorded on matched-tessellation and relief receipts.
pub const FRACTURE_SURFACE_VERSION: &str = "fs-render.fracture-surface.v1";
/// Domain-separated BLAKE3 identity tag for fracture-surface render artifacts
/// (strictly disjoint from physical chart/mass/contact identities).
pub const FRACTURE_SURFACE_IDENTITY_DOMAIN: &str = "org.frankensim.fs-render.fracture-surface.v1";
/// Domain-separated BLAKE3 identity tag for evaluated closed-interface optical gates.
pub const CLOSED_INTERFACE_GATE_DOMAIN: &str = "org.frankensim.fs-render.closed-interface-gate.v1";
/// Maximum admitted uniform subdivision level (`0..=4`).
pub const MAX_FRACTURE_SUBDIV_LEVEL: u8 = 4;
/// Default relative optical closure tolerance (`motion < close_tol_rel * span`).
pub const DEFAULT_CLOSED_INTERFACE_TOL_REL: f64 = 1.0e-5;
/// Default triangle-count ceiling for subdivided procedural fracture relief.
pub const DEFAULT_MAX_RELIEF_TRIANGLES: usize = 2_000_000;
/// Hard ceiling on triangle count across an assembly.
pub const HARD_MAX_RELIEF_TRIANGLES: usize = 8_000_000;
/// Cooperative cancellation polling stride.
const CANCEL_POLL_STRIDE: usize = 256;

/// Typed fail-closed refusals for fracture display-surface construction and
/// optical closed-interface evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum FractureSurfaceError {
    /// Assembly has zero shards.
    EmptyAssembly,
    /// A coordinate, vector, tolerance, or scalar parameter was non-finite.
    NonFiniteInput {
        /// Offending field or stage.
        what: &'static str,
    },
    /// A shard mesh failed structural validation (empty, out-of-bounds index,
    /// mismatched provenance length, or degenerate vertex indices).
    InvalidShardMesh {
        /// Zero-based shard index.
        shard_id: u32,
        /// Actionable diagnostic detail.
        detail: String,
    },
    /// A declared bond referenced an invalid or duplicate shard pair.
    InvalidBond {
        /// Smaller shard index.
        piece_a: u32,
        /// Larger shard index.
        piece_b: u32,
        /// Actionable diagnostic detail.
        detail: String,
    },
    /// Mating interior cut patches disagreed along their boundary edge loops
    /// (T-junction, mismatched clip boundary, or unmatched interior cut face).
    MismatchedCutBoundary {
        /// Smaller shard index (or owning shard for an unmatched cut face).
        piece_a: u32,
        /// Larger shard index (`u32::MAX` if unmatched to any bond).
        piece_b: u32,
        /// Actionable diagnostic detail.
        detail: String,
    },
    /// Invalid configuration parameter (e.g., negative tolerance or depth ratio).
    InvalidConfig {
        /// Offending parameter name.
        what: &'static str,
        /// Actionable diagnostic detail.
        detail: String,
    },
    /// Subdivision level or output triangle count exceeds the declared budget.
    BudgetExceeded {
        /// Resource name.
        what: &'static str,
        /// Requested quantity.
        requested: usize,
        /// Admitted maximum.
        maximum: usize,
    },
    /// Excessive procedural relief folded or collapsed a triangle normal.
    FoldedTriangle {
        /// Zero-based shard index.
        shard_id: u32,
        /// Offending triangle index within the shard.
        triangle_index: usize,
    },
    /// Pose slice length or rigid transform validation failed.
    InvalidPose {
        /// Actionable diagnostic detail.
        detail: String,
    },
    /// Cooperative cancellation observed via [`Cx::checkpoint`].
    Cancelled,
}

impl fmt::Display for FractureSurfaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyAssembly => write!(f, "fracture surface assembly must contain at least one shard"),
            Self::NonFiniteInput { what } => {
                write!(f, "fracture surface non-finite input in {what}")
            }
            Self::InvalidShardMesh { shard_id, detail } => {
                write!(f, "fracture surface invalid shard {shard_id}: {detail}")
            }
            Self::InvalidBond {
                piece_a,
                piece_b,
                detail,
            } => write!(
                f,
                "fracture surface invalid bond ({piece_a}, {piece_b}): {detail}"
            ),
            Self::MismatchedCutBoundary {
                piece_a,
                piece_b,
                detail,
            } => write!(
                f,
                "fracture surface mismatched cut boundary ({piece_a}, {piece_b}): {detail}"
            ),
            Self::InvalidConfig { what, detail } => {
                write!(f, "fracture surface invalid config {what}: {detail}")
            }
            Self::BudgetExceeded {
                what,
                requested,
                maximum,
            } => write!(
                f,
                "fracture surface budget exceeded for {what}: requested {requested} > maximum {maximum}"
            ),
            Self::FoldedTriangle {
                shard_id,
                triangle_index,
            } => write!(
                f,
                "fracture surface relief folded triangle {triangle_index} on shard {shard_id}"
            ),
            Self::InvalidPose { detail } => {
                write!(f, "fracture surface invalid pose: {detail}")
            }
            Self::Cancelled => write!(f, "fracture surface operation cancelled"),
        }
    }
}

impl std::error::Error for FractureSurfaceError {}

impl From<InstanceError> for FractureSurfaceError {
    fn from(err: InstanceError) -> Self {
        Self::InvalidPose {
            detail: format!("instance construction failed: {err:?}"),
        }
    }
}

/// Input shard geometry in common assembly rest-frame coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct FractureShardInput {
    /// Vertex positions in common assembly rest coordinates `[m]`.
    pub rest_positions: Vec<[f64; 3]>,
    /// Outward-oriented triangle vertex index triples.
    pub triangles: Vec<[u32; 3]>,
    /// Exact provenance per triangle (`Some(orig_face)` for exterior skin,
    /// `None` for interior fracture cut faces).
    pub source_face: Vec<Option<u32>>,
    /// Rest-frame centroid (or chosen local reference origin) of this shard `[m]`.
    pub rest_centroid_m: [f64; 3],
}

impl FractureShardInput {
    /// Convert a watertight [`VoronoiPiece`] from `fs-rep-mesh::voronoi_cut`.
    #[must_use]
    pub fn from_voronoi_piece(piece: &VoronoiPiece) -> Self {
        Self {
            rest_positions: piece
                .mesh
                .positions
                .iter()
                .map(|p| [p.x, p.y, p.z])
                .collect(),
            triangles: piece.mesh.triangles.clone(),
            source_face: piece.mesh.source_face.clone(),
            rest_centroid_m: [piece.centroid_m.x, piece.centroid_m.y, piece.centroid_m.z],
        }
    }
}

/// Input bond descriptor connecting two shards across a shared interior cut interface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FractureBondInput {
    /// First shard index (`0..shards.len()`).
    pub piece_a: usize,
    /// Second shard index (`0..shards.len()`, distinct from `piece_a`).
    pub piece_b: usize,
    /// Optional area-weighted centroid of the shared cut interface in rest frame `[m]`.
    /// When `None`, computed automatically from matched cut-patch vertices.
    pub anchor_m: Option<[f64; 3]>,
    /// Optional unit normal pointing from `piece_b` toward `piece_a` (inward to `piece_a`,
    /// matching [`fs_rep_mesh::VoronoiBond::normal`]). When `None`, matching uses shared
    /// vertices and exact boundary-edge cancellation alone.
    pub normal_b_to_a: Option<[f64; 3]>,
}

/// Configuration for [`match_cut_tessellations`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutMatchConfig {
    /// If `true` (default), every interior cut triangle (`source_face == None`)
    /// MUST belong to a verified matched bond; any unmatched interior cut face
    /// refuses fail-closed with [`FractureSurfaceError::MismatchedCutBoundary`].
    pub require_all_cuts_matched: bool,
    /// Relative coplanarity tolerance (fraction of assembly bounding diagonal)
    /// used when filtering candidate cut faces along a bond's declared plane.
    pub plane_tol_rel: f64,
    /// If `true`, shift each emitted shard's local mesh vertices by
    /// `-rest_centroid_m` so each shard renders in its local COM frame (with rest
    /// pose `RigidTransform::try_new([0,0,0,1], rest_centroid_m)`). If `false`
    /// (default), keep local vertices in common assembly rest coordinates (with
    /// rest pose `RigidTransform::identity()`).
    pub center_local_meshes_at_centroid: bool,
}

impl Default for CutMatchConfig {
    fn default() -> Self {
        Self {
            require_all_cuts_matched: true,
            plane_tol_rel: 1.0e-7,
            center_local_meshes_at_centroid: false,
        }
    }
}

/// One matched shard with mirror-consistent cut tessellations, per-triangle
/// `neighbor_slot` tags (`0` = exterior skin, `1..=K` = bonded neighbor slot),
/// and preserved common rest-frame coordinates per vertex.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchedShardMesh {
    /// Zero-based shard index.
    pub shard_id: u32,
    /// Local reference origin subtracted from `rest_positions` to produce local
    /// render coordinates (`[0, 0, 0]` when uncentered, or `rest_centroid_m`
    /// when centered).
    pub local_origin_m: [f64; 3],
    /// Rest-frame centroid of this shard `[m]`.
    pub rest_centroid_m: [f64; 3],
    /// Vertex positions in common assembly rest coordinates `[m]` (invariant
    /// across mating cut faces).
    pub rest_positions: Vec<[f64; 3]>,
    /// Outward-oriented triangle index triples (with cut faces mirrored bitwise
    /// identically to their bonded neighbor).
    pub triangles: Vec<[u32; 3]>,
    /// Per-triangle neighbor slot tag: `0` for exterior skin, `1..=K` indexing
    /// `neighbor_bonds[slot - 1]` for matched interior cut faces.
    pub neighbor_slot: Vec<u32>,
    /// Original exterior `source_face` tag per triangle (`Some` iff `neighbor_slot == 0`).
    pub source_face: Vec<Option<u32>>,
    /// Neighbor bond indices (into [`MatchedFractureAssembly::interfaces`]) for
    /// each nonzero slot `1..=neighbor_interfaces.len()`.
    pub neighbor_interfaces: Vec<u32>,
}

impl MatchedShardMesh {
    /// Vertex positions in this shard's local render frame (`rest_pos - local_origin_m`).
    #[must_use]
    pub fn local_positions(&self) -> Vec<[f64; 3]> {
        self.rest_positions
            .iter()
            .map(|&p| sub3(p, self.local_origin_m))
            .collect()
    }

    /// Build a [`TriMesh`] in this shard's local render frame.
    #[must_use]
    pub fn to_tri_mesh(&self) -> TriMesh {
        TriMesh::new(self.local_positions(), self.triangles.clone())
    }
}

/// Canonical symmetric metadata for one matched interior fracture interface
/// between two bonded shards (`shard_a < shard_b`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchedBondInterface {
    /// Canonical interface index (`0..interfaces.len()`).
    pub interface_id: u32,
    /// Smaller shard index (`shard_a < shard_b`).
    pub shard_a: u32,
    /// Nonzero neighbor slot on `shard_a` (`>= 1`).
    pub slot_a: u32,
    /// Larger shard index (`shard_a < shard_b`).
    pub shard_b: u32,
    /// Nonzero neighbor slot on `shard_b` (`>= 1`).
    pub slot_b: u32,
    /// Shared interface midpoint in common rest-frame coordinates `[m]`.
    pub rest_midpoint_m: [f64; 3],
    /// Offset from `shard_a.local_origin_m` to `rest_midpoint_m` in `shard_a`'s rest frame `[m]`.
    pub midpoint_offset_a_m: [f64; 3],
    /// Offset from `shard_b.local_origin_m` to `rest_midpoint_m` in `shard_b`'s rest frame `[m]`.
    pub midpoint_offset_b_m: [f64; 3],
    /// Number of mirrored cut triangles on each side of this interface.
    pub triangle_count: usize,
}

/// Audit receipt emitted by [`match_cut_tessellations`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutMatchReceipt {
    /// Semantics version tag.
    pub version: &'static str,
    /// Discrete exact-matching verification authority.
    pub authority: NumericalKind,
    /// Number of shards processed.
    pub shard_count: usize,
    /// Number of verified symmetric bond interfaces.
    pub interface_count: usize,
    /// Total matched interior cut triangles mirrored onto neighbor slots.
    pub mirrored_cut_triangles: usize,
    /// Total exterior skin triangles across the assembly.
    pub exterior_skin_triangles: usize,
    /// Assembly bounding-box diagonal span `[m]`.
    pub assembly_span_m: f64,
    /// Domain-separated content identity of the matched display assembly.
    pub content_identity: ContentHash,
}

/// Output of [`match_cut_tessellations`].
#[derive(Debug, Clone, PartialEq)]
pub struct MatchedFractureAssembly {
    /// Matched shards in canonical `0..shards.len()` order.
    pub shards: Vec<MatchedShardMesh>,
    /// Canonical symmetric bond interfaces in ascending `(shard_a, shard_b)` order.
    pub interfaces: Vec<MatchedBondInterface>,
    /// Minimum corner of the common assembly rest-frame AABB `[m]`.
    pub aabb_min_m: [f64; 3],
    /// Maximum corner of the common assembly rest-frame AABB `[m]`.
    pub aabb_max_m: [f64; 3],
    /// Characteristic assembly bounding diagonal `[m]`.
    pub assembly_span_m: f64,
    /// Structured audit receipt.
    pub receipt: CutMatchReceipt,
}

impl MatchedFractureAssembly {
    /// Rest-frame rigid transforms placing every shard at its exact intact assembly pose.
    pub fn rest_poses(&self) -> Result<Vec<RigidTransform>, FractureSurfaceError> {
        self.shards
            .iter()
            .map(|s| {
                RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], s.local_origin_m).map_err(Into::into)
            })
            .collect()
    }
}

/// Named render-only procedural fracture-surface relief morphologies.
///
/// Explicitly documented as visual surface-detail generators
/// ([`NumericalKind::Estimate`]), never mechanical fracture-mechanics
/// predictions. Every variant evaluates strictly in common rest-frame
/// coordinates so opposite mating faces receive bitwise-identical displacement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FractureReliefMorphology {
    /// Exact zero-displacement limit (subdivision only, zero vertex motion).
    None,
    /// Concrete / stone granular multi-octave isotropic gradient noise.
    Granular {
        /// Number of fBM octaves (`1..=6`).
        octaves: u8,
        /// Spatial frequency multiplier relative to `1 / assembly_span_m`.
        frequency_scale: f64,
        /// Target relief amplitude as a fraction of `assembly_span_m` (`>= 0`).
        relief_depth_ratio: f64,
    },
    /// Wood / directional composite fibrous splinter pullout using grain-stretched
    /// rest-frame sampling and continuous `fs_math::det::tanh(12 * (noise - 0.5))`.
    FibrousPullout {
        /// Unit (or nonzero) fiber/grain direction in assembly rest coordinates.
        grain_axis: [f64; 3],
        /// Cross-grain frequency stretch factor (`>= 1.0`).
        grain_stretch: f64,
        /// Target pullout amplitude as a fraction of `assembly_span_m` (`>= 0`).
        relief_depth_ratio: f64,
    },
    /// Glass / obsidian conchoidal hackle and concentric Wallner-line ridges
    /// `(1 - |sin(6.5 * r / size)|)^2` from a finite-focal-depth surface origin.
    ConchoidalGlass {
        /// Unit (or nonzero) pane/sheet thin axis in assembly rest coordinates.
        thin_axis: [f64; 3],
        /// Target relief amplitude as a fraction of `assembly_span_m` (`>= 0`).
        relief_depth_ratio: f64,
    },
}

impl FractureReliefMorphology {
    /// Preset concrete/stone granular morphology (`octaves = 4`, `frequency_scale = 8.0`,
    /// `relief_depth_ratio = 0.015`).
    #[must_use]
    pub const fn granular_default() -> Self {
        Self::Granular {
            octaves: 4,
            frequency_scale: 8.0,
            relief_depth_ratio: 0.015,
        }
    }

    /// Preset wood/composite fibrous pullout along `grain_axis`.
    #[must_use]
    pub const fn fibrous_pullout_default(grain_axis: [f64; 3]) -> Self {
        Self::FibrousPullout {
            grain_axis,
            grain_stretch: 6.0,
            relief_depth_ratio: 0.018,
        }
    }

    /// Preset conchoidal glass hackle + Wallner ridges for a pane with `thin_axis`.
    #[must_use]
    pub const fn conchoidal_glass_default(thin_axis: [f64; 3]) -> Self {
        Self::ConchoidalGlass {
            thin_axis,
            relief_depth_ratio: 0.008,
        }
    }

    fn validate(&self) -> Result<(), FractureSurfaceError> {
        match *self {
            Self::None => Ok(()),
            Self::Granular {
                octaves,
                frequency_scale,
                relief_depth_ratio,
            } => {
                if octaves == 0 || octaves > 6 {
                    return Err(FractureSurfaceError::InvalidConfig {
                        what: "octaves",
                        detail: format!("octaves must be in 1..=6, got {octaves}"),
                    });
                }
                if !frequency_scale.is_finite() || frequency_scale <= 0.0 {
                    return Err(FractureSurfaceError::InvalidConfig {
                        what: "frequency_scale",
                        detail: format!("must be finite and > 0, got {frequency_scale}"),
                    });
                }
                if !relief_depth_ratio.is_finite() || relief_depth_ratio < 0.0 {
                    return Err(FractureSurfaceError::InvalidConfig {
                        what: "relief_depth_ratio",
                        detail: format!("must be finite and >= 0, got {relief_depth_ratio}"),
                    });
                }
                Ok(())
            }
            Self::FibrousPullout {
                grain_axis,
                grain_stretch,
                relief_depth_ratio,
            } => {
                if !vec3_is_finite(grain_axis) || norm3(grain_axis) <= 1.0e-12 {
                    return Err(FractureSurfaceError::InvalidConfig {
                        what: "grain_axis",
                        detail: "grain_axis must be finite and nonzero".to_string(),
                    });
                }
                if !grain_stretch.is_finite() || grain_stretch < 1.0 {
                    return Err(FractureSurfaceError::InvalidConfig {
                        what: "grain_stretch",
                        detail: format!("must be finite and >= 1.0, got {grain_stretch}"),
                    });
                }
                if !relief_depth_ratio.is_finite() || relief_depth_ratio < 0.0 {
                    return Err(FractureSurfaceError::InvalidConfig {
                        what: "relief_depth_ratio",
                        detail: format!("must be finite and >= 0, got {relief_depth_ratio}"),
                    });
                }
                Ok(())
            }
            Self::ConchoidalGlass {
                thin_axis,
                relief_depth_ratio,
            } => {
                if !vec3_is_finite(thin_axis) || norm3(thin_axis) <= 1.0e-12 {
                    return Err(FractureSurfaceError::InvalidConfig {
                        what: "thin_axis",
                        detail: "thin_axis must be finite and nonzero".to_string(),
                    });
                }
                if !relief_depth_ratio.is_finite() || relief_depth_ratio < 0.0 {
                    return Err(FractureSurfaceError::InvalidConfig {
                        what: "relief_depth_ratio",
                        detail: format!("must be finite and >= 0, got {relief_depth_ratio}"),
                    });
                }
                Ok(())
            }
        }
    }
}

/// Configuration and explicit resource budgets for [`generate_fracture_relief`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FractureReliefConfig {
    /// Procedural visual relief morphology.
    pub morphology: FractureReliefMorphology,
    /// Uniform full-shard subdivision depth (`0..=4`). Every round splits both
    /// interior cut triangles and exterior skin triangles conformingly so zero
    /// silhouette T-junctions can ever form.
    pub subdiv_level: u8,
    /// Deterministic noise seed (replay identity).
    pub seed: u64,
    /// Explicit total output triangle ceiling checked BEFORE allocation.
    pub max_output_triangles: usize,
    /// Fail-closed check refusing displaced triangles whose geometric normal
    /// collapses or inverts relative to their rest-frame normal (default `true`).
    pub reject_folded_triangles: bool,
}

impl Default for FractureReliefConfig {
    fn default() -> Self {
        Self {
            morphology: FractureReliefMorphology::granular_default(),
            subdiv_level: 1,
            seed: 0x0046_5241_4354_5552,
            max_output_triangles: DEFAULT_MAX_RELIEF_TRIANGLES,
            reject_folded_triangles: true,
        }
    }
}

/// One subdivided, relief-displaced render-only display shard.
#[derive(Debug, Clone, PartialEq)]
pub struct DisplacedShardMesh {
    /// Zero-based shard index.
    pub shard_id: u32,
    /// Local reference origin subtracted from world-rest displaced vertices `[m]`.
    pub local_origin_m: [f64; 3],
    /// Rest-frame centroid `[m]`.
    pub rest_centroid_m: [f64; 3],
    /// Unperturbed rest-frame vertex coordinates `[m]`.
    pub rest_positions: Vec<[f64; 3]>,
    /// Displaced world-rest-frame vertex coordinates `[m]` (bitwise identical
    /// across opposite sides of every intact bond; exact `rest_positions[v]`
    /// on every vertex incident to an exterior-skin face).
    pub displaced_rest_positions: Vec<[f64; 3]>,
    /// Exact exterior-skin distance `d_skin` queried at each vertex (`0.0` on
    /// exterior-skin vertices) `[m]`.
    pub skin_distance_m: Vec<f64>,
    /// `true` iff this vertex is incident to at least one exterior-skin triangle
    /// (strictly pinned to zero displacement).
    pub is_exterior_pinned: Vec<bool>,
    /// Subdivided outward-oriented triangles.
    pub triangles: Vec<[u32; 3]>,
    /// Per-triangle neighbor slot (`0` = exterior skin, `1..=K` = matched cut slot).
    pub neighbor_slot: Vec<u32>,
    /// Interface indices for nonzero slots `1..=neighbor_interfaces.len()`.
    pub neighbor_interfaces: Vec<u32>,
}

impl DisplacedShardMesh {
    /// Vertex positions in this shard's local render frame
    /// (`displaced_rest_positions[v] - local_origin_m`).
    #[must_use]
    pub fn local_positions(&self) -> Vec<[f64; 3]> {
        self.displaced_rest_positions
            .iter()
            .map(|&p| sub3(p, self.local_origin_m))
            .collect()
    }

    /// Build a [`TriMesh`] in this shard's local render frame.
    #[must_use]
    pub fn to_tri_mesh(&self) -> TriMesh {
        TriMesh::new(self.local_positions(), self.triangles.clone())
    }
}

/// Audit receipt emitted by [`generate_fracture_relief`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FractureReliefReceipt {
    /// Semantics version tag.
    pub version: &'static str,
    /// Honest render-only procedural-geometry authority (`NumericalKind::Estimate`).
    pub authority: NumericalKind,
    /// Subdivision level applied.
    pub subdiv_level: u8,
    /// Total output triangles across all shards.
    pub total_triangles: usize,
    /// Total output vertices across all shards.
    pub total_vertices: usize,
    /// Count of vertices strictly pinned to zero displacement on exterior skin.
    pub pinned_exterior_vertices: usize,
    /// Count of strictly interior vertices evaluated for relief displacement.
    pub displaced_interior_vertices: usize,
    /// Maximum Euclidean displacement magnitude applied to any vertex `[m]`.
    pub max_displacement_m: f64,
    /// Maximum observed ratio `||bounded_offset|| / d_skin` over all interior
    /// vertices with `d_skin > 0` (guaranteed strictly `< 1.0`).
    pub max_skin_taper_ratio: f64,
    /// Deterministic seed recorded from config.
    pub seed: u64,
    /// Domain-separated content identity of the displaced display assembly.
    pub content_identity: ContentHash,
}

/// Full output of [`generate_fracture_relief`].
#[derive(Debug, Clone, PartialEq)]
pub struct DisplacedFractureAssembly {
    /// Subdivided and relief-displaced display shards.
    pub shards: Vec<DisplacedShardMesh>,
    /// Canonical symmetric bond interfaces inherited from the matched assembly.
    pub interfaces: Vec<MatchedBondInterface>,
    /// Assembly bounding-box diagonal span `[m]`.
    pub assembly_span_m: f64,
    /// Structured provenance and non-piercing audit receipt.
    pub receipt: FractureReliefReceipt,
}

impl DisplacedFractureAssembly {
    /// Rest-frame rigid transforms placing every shard at its exact intact assembly pose.
    pub fn rest_poses(&self) -> Result<Vec<RigidTransform>, FractureSurfaceError> {
        self.shards
            .iter()
            .map(|s| {
                RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], s.local_origin_m).map_err(Into::into)
            })
            .collect()
    }

    /// Build a [`ClosedInterfaceGate`] for optical seam culling on this assembly.
    pub fn closed_interface_gate(
        &self,
        close_tol_rel: f64,
    ) -> Result<ClosedInterfaceGate, FractureSurfaceError> {
        ClosedInterfaceGate::new(
            self.shards.len(),
            self.interfaces.clone(),
            self.assembly_span_m,
            close_tol_rel,
        )
    }
}

/// Pose-gated optical seam-culling evaluator for intact transmissive dielectric
/// shards (glass, crystal, quartz, clear ceramics).
///
/// For each bonded pair `(i, j)`, evaluates the rigid-motion-invariant relative
/// interface separation:
///
/// `motion = ||t_rel + R_rel * h_j - h_i|| + 2 * acos(|q_rel.w|) * span`
///
/// (which equals `||t_rel - h - R_rel * h|| + angle(q_rel) * span` for
/// COM-centered shards where `h_i = +h`, `h_j = -h`), marking the interface
/// optically closed iff `motion < close_tol_rel * span`.
#[derive(Debug, Clone, PartialEq)]
pub struct ClosedInterfaceGate {
    shard_count: usize,
    interfaces: Vec<MatchedBondInterface>,
    span_m: f64,
    close_tol_rel: f64,
}

/// Evaluation audit receipt for [`ClosedInterfaceGate::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosedInterfaceReceipt {
    /// Semantics version tag.
    pub version: &'static str,
    /// Discrete pose-gate evaluation authority.
    pub authority: NumericalKind,
    /// Relative closure tolerance recorded in render provenance.
    pub close_tol_rel: f64,
    /// Assembly characteristic span `[m]`.
    pub span_m: f64,
    /// Total bonded interfaces evaluated.
    pub total_interfaces: usize,
    /// Number of interfaces classified optically closed.
    pub closed_interfaces: usize,
    /// Number of interfaces classified optically open (rendering full Fresnel).
    pub open_interfaces: usize,
    /// Maximum motion metric observed among closed interfaces `[m]`.
    pub max_closed_motion_m: f64,
    /// Minimum motion metric observed among open interfaces `[m]` (`0.0` if none open).
    pub min_open_motion_m: f64,
    /// Domain-separated content identity of this evaluated optical gate.
    pub content_identity: ContentHash,
}

/// Result of evaluating [`ClosedInterfaceGate`] at one frame's shard poses.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluatedClosedInterfaces {
    /// Per-interface boolean (`true` = optically closed / culled).
    interface_closed: Vec<bool>,
    /// Per-interface rigid-motion-invariant separation metric `[m]`.
    interface_motion_m: Vec<f64>,
    /// Lookup from canonical `(shard_a, shard_b)` (`shard_a < shard_b`) to interface index.
    pair_to_interface: BTreeMap<(u32, u32), usize>,
    /// Structured provenance receipt.
    pub receipt: ClosedInterfaceReceipt,
}

impl ClosedInterfaceGate {
    /// Construct a validated [`ClosedInterfaceGate`] from matched interface metadata.
    pub fn new(
        shard_count: usize,
        interfaces: Vec<MatchedBondInterface>,
        span_m: f64,
        close_tol_rel: f64,
    ) -> Result<Self, FractureSurfaceError> {
        if shard_count == 0 {
            return Err(FractureSurfaceError::EmptyAssembly);
        }
        if !span_m.is_finite() || span_m <= 0.0 {
            return Err(FractureSurfaceError::InvalidConfig {
                what: "span_m",
                detail: format!("assembly span must be finite and > 0, got {span_m}"),
            });
        }
        if !close_tol_rel.is_finite() || close_tol_rel < 0.0 {
            return Err(FractureSurfaceError::InvalidConfig {
                what: "close_tol_rel",
                detail: format!("close_tol_rel must be finite and >= 0, got {close_tol_rel}"),
            });
        }
        Ok(Self {
            shard_count,
            interfaces,
            span_m,
            close_tol_rel,
        })
    }

    /// Construct a [`ClosedInterfaceGate`] directly from a [`MatchedFractureAssembly`].
    pub fn from_matched(
        assembly: &MatchedFractureAssembly,
        close_tol_rel: f64,
    ) -> Result<Self, FractureSurfaceError> {
        Self::new(
            assembly.shards.len(),
            assembly.interfaces.clone(),
            assembly.assembly_span_m,
            close_tol_rel,
        )
    }

    /// Configured relative optical closure tolerance.
    #[must_use]
    pub const fn close_tol_rel(&self) -> f64 {
        self.close_tol_rel
    }

    /// Assembly characteristic span `[m]`.
    #[must_use]
    pub const fn span_m(&self) -> f64 {
        self.span_m
    }

    /// Evaluate optical closure for all bonded interfaces at the given world poses
    /// (`poses[shard_id]` for `0..shard_count`).
    pub fn evaluate(
        &self,
        poses: &[RigidTransform],
    ) -> Result<EvaluatedClosedInterfaces, FractureSurfaceError> {
        if poses.len() != self.shard_count {
            return Err(FractureSurfaceError::InvalidPose {
                detail: format!(
                    "expected {} shard poses, got {}",
                    self.shard_count,
                    poses.len()
                ),
            });
        }

        let threshold = self.close_tol_rel * self.span_m;
        let mut interface_closed = Vec::with_capacity(self.interfaces.len());
        let mut interface_motion_m = Vec::with_capacity(self.interfaces.len());
        let mut pair_to_interface = BTreeMap::new();
        let mut closed_interfaces = 0usize;
        let mut open_interfaces = 0usize;
        let mut max_closed_motion_m = 0.0_f64;
        let mut min_open_motion_m = f64::INFINITY;

        let mut hasher = DomainHasher::new(CLOSED_INTERFACE_GATE_DOMAIN);
        hasher.update(FRACTURE_SURFACE_VERSION.as_bytes());
        hasher.update(&self.close_tol_rel.to_bits().to_le_bytes());
        hasher.update(&self.span_m.to_bits().to_le_bytes());
        hasher.update(&(self.interfaces.len() as u64).to_le_bytes());

        for (idx, iface) in self.interfaces.iter().enumerate() {
            let pose_a = poses[iface.shard_a as usize];
            let pose_b = poses[iface.shard_b as usize];
            let motion = interface_relative_motion_m(
                pose_a,
                pose_b,
                iface.midpoint_offset_a_m,
                iface.midpoint_offset_b_m,
                self.span_m,
            )?;
            let closed = motion < threshold;
            if closed {
                closed_interfaces += 1;
                if motion > max_closed_motion_m {
                    max_closed_motion_m = motion;
                }
            } else {
                open_interfaces += 1;
                if motion < min_open_motion_m {
                    min_open_motion_m = motion;
                }
            }
            interface_closed.push(closed);
            interface_motion_m.push(motion);
            let pair = if iface.shard_a < iface.shard_b {
                (iface.shard_a, iface.shard_b)
            } else {
                (iface.shard_b, iface.shard_a)
            };
            pair_to_interface.insert(pair, idx);

            hasher.update(&iface.shard_a.to_le_bytes());
            hasher.update(&iface.shard_b.to_le_bytes());
            hasher.update(&[u8::from(closed)]);
        }

        if open_interfaces == 0 {
            min_open_motion_m = 0.0;
        }

        let receipt = ClosedInterfaceReceipt {
            version: FRACTURE_SURFACE_VERSION,
            authority: NumericalKind::Exact,
            close_tol_rel: self.close_tol_rel,
            span_m: self.span_m,
            total_interfaces: self.interfaces.len(),
            closed_interfaces,
            open_interfaces,
            max_closed_motion_m,
            min_open_motion_m,
            content_identity: hasher.finalize(),
        };

        Ok(EvaluatedClosedInterfaces {
            interface_closed,
            interface_motion_m,
            pair_to_interface,
            receipt,
        })
    }
}

impl EvaluatedClosedInterfaces {
    /// Symmetric pair closure query: guaranteed `is_pair_closed(i, j) == is_pair_closed(j, i)`.
    #[must_use]
    pub fn is_pair_closed(&self, shard_a: u32, shard_b: u32) -> bool {
        let pair = if shard_a < shard_b {
            (shard_a, shard_b)
        } else {
            (shard_b, shard_a)
        };
        self.pair_to_interface
            .get(&pair)
            .is_some_and(|&idx| self.interface_closed[idx])
    }

    /// Rigid-motion-invariant relative motion metric `[m]` for a bonded pair.
    #[must_use]
    pub fn pair_motion_m(&self, shard_a: u32, shard_b: u32) -> Option<f64> {
        let pair = if shard_a < shard_b {
            (shard_a, shard_b)
        } else {
            (shard_b, shard_a)
        };
        self.pair_to_interface
            .get(&pair)
            .map(|&idx| self.interface_motion_m[idx])
    }

    /// Build a per-triangle optical cull mask for one shard (`None` when zero
    /// triangles on this shard are culled).
    #[must_use]
    pub fn shard_cull_mask(
        &self,
        neighbor_slot: &[u32],
        neighbor_interfaces: &[u32],
    ) -> Option<Arc<[bool]>> {
        let mut any_culled = false;
        let mut mask = Vec::with_capacity(neighbor_slot.len());
        for &slot in neighbor_slot {
            let culled = if slot == 0 {
                false
            } else {
                neighbor_interfaces
                    .get((slot - 1) as usize)
                    .and_then(|&iface_id| self.interface_closed.get(iface_id as usize))
                    .copied()
                    .unwrap_or(false)
            };
            any_culled |= culled;
            mask.push(culled);
        }
        if any_culled {
            Some(Arc::from(mask.into_boxed_slice()))
        } else {
            None
        }
    }
}

struct ComponentShardRef<'a> {
    shard_id: u32,
    local_positions: Vec<[f64; 3]>,
    triangles: &'a [[u32; 3]],
    neighbor_slot: &'a [u32],
    neighbor_interfaces: &'a [u32],
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

fn build_closed_component_instances(
    shards: &[ComponentShardRef<'_>],
    interfaces: &[MatchedBondInterface],
    poses: &[RigidTransform],
    evaluated: &EvaluatedClosedInterfaces,
    base_object_id: u64,
) -> Result<Vec<GeometryInstance>, FractureSurfaceError> {
    if base_object_id == 0 {
        return Err(FractureSurfaceError::InvalidConfig {
            what: "base_object_id",
            detail: "base_object_id must be >= 1".to_string(),
        });
    }
    if poses.len() != shards.len() {
        return Err(FractureSurfaceError::InvalidPose {
            detail: format!("expected {} shard poses, got {}", shards.len(), poses.len()),
        });
    }
    if evaluated.interface_closed.len() != interfaces.len() {
        return Err(FractureSurfaceError::InvalidConfig {
            what: "evaluated",
            detail: format!(
                "evaluated interface count {} does not match assembly interface count {}",
                evaluated.interface_closed.len(),
                interfaces.len()
            ),
        });
    }

    // Partition shards into connected intact dielectric components joined by
    // currently closed optical interfaces. Each closed component is physically
    // one homogeneous optical medium bounded by a single closed 2-manifold, so
    // emitting one GeometryInstance per intact component satisfies the tracer's
    // strict LIFO MediumStack and smooth dielectric slab NEE invariants while
    // open cracks split the assembly into separate closed solids with full
    // internal Fresnel reflection/refraction.
    let mut parent: Vec<usize> = (0..shards.len()).collect();
    for (idx, iface) in interfaces.iter().enumerate() {
        if evaluated.interface_closed[idx] {
            let a = iface.shard_a as usize;
            let b = iface.shard_b as usize;
            if a < shards.len() && b < shards.len() {
                uf_union(&mut parent, a, b);
            }
        }
    }

    let mut components: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for idx in 0..shards.len() {
        let root = uf_find(&mut parent, idx);
        components.entry(root).or_default().push(idx);
    }

    let mut instances = Vec::with_capacity(components.len());
    for (root_idx, members) in components {
        let root_shard = &shards[root_idx];
        let pose_root = poses[root_idx];
        let object_id = base_object_id
            .checked_add(u64::from(root_shard.shard_id))
            .ok_or_else(|| FractureSurfaceError::InvalidConfig {
                what: "base_object_id",
                detail: "object_id overflow".to_string(),
            })?;

        if members.len() == 1 {
            let tri_mesh = TriMesh::new(
                root_shard.local_positions.clone(),
                root_shard.triangles.to_vec(),
            );
            let geom_id = hash_shard_geometry_identity(
                root_shard.shard_id,
                &tri_mesh.vertices,
                &tri_mesh.triangles,
            );
            let mask = evaluated
                .shard_cull_mask(root_shard.neighbor_slot, root_shard.neighbor_interfaces);
            let inst = GeometryInstance::try_new(
                object_id,
                geom_id,
                SharedGeometry::mesh(tri_mesh),
                pose_root,
            )?
            .with_closed_interface_cull(mask);
            instances.push(inst);
            continue;
        }

        let inv_root = pose_root.inverse()?;
        let mut merged_vertices: Vec<[f64; 3]> = Vec::new();
        let mut merged_triangles: Vec<[u32; 3]> = Vec::new();

        for &member_idx in &members {
            let member = &shards[member_idx];
            let pose_member = poses[member_idx];
            let rel_xform = if pose_member == pose_root {
                None
            } else {
                Some(inv_root.compose(pose_member)?)
            };
            let mask = evaluated.shard_cull_mask(member.neighbor_slot, member.neighbor_interfaces);
            let mut remap: Vec<u32> = vec![u32::MAX; member.local_positions.len()];

            for (ti, &tri) in member.triangles.iter().enumerate() {
                if mask.as_deref().is_some_and(|m| m[ti]) {
                    continue;
                }
                let mut out_tri = [0u32; 3];
                for corner in 0..3 {
                    let old_v = tri[corner] as usize;
                    let mapped = if remap[old_v] != u32::MAX {
                        remap[old_v]
                    } else {
                        let p_local = member.local_positions[old_v];
                        let p_root = match rel_xform {
                            None => p_local,
                            Some(xf) => {
                                let p = xf.transform_point(Point3::new(
                                    p_local[0], p_local[1], p_local[2],
                                ));
                                [p.x, p.y, p.z]
                            }
                        };
                        let new_idx = merged_vertices.len() as u32;
                        merged_vertices.push(p_root);
                        remap[old_v] = new_idx;
                        new_idx
                    };
                    out_tri[corner] = mapped;
                }
                merged_triangles.push(out_tri);
            }
        }

        let tri_mesh = TriMesh::new(merged_vertices, merged_triangles);
        let geom_id = hash_shard_geometry_identity(
            root_shard.shard_id,
            &tri_mesh.vertices,
            &tri_mesh.triangles,
        );
        let inst = GeometryInstance::try_new(
            object_id,
            geom_id,
            SharedGeometry::mesh(tri_mesh),
            pose_root,
        )?;
        instances.push(inst);
    }

    Ok(instances)
}

/// Build ray-traceable [`GeometryInstance`]s for all shards in a
/// [`DisplacedFractureAssembly`] with pose-gated closed-interface optical
/// culling attached (ready for `crate::tracer::Shape::Instance` inside a
/// dielectric `Scene`).
///
/// Shards connected by currently closed optical interfaces are merged into one
/// watertight dielectric component instance per intact cluster so the ray
/// tracer's LIFO medium stack and smooth dielectric slab NEE remain exact
/// across culled internal seams. Open cracks separate clusters into distinct
/// closed instances with full internal Fresnel optics.
///
/// `base_object_id` must be `>= 1` (`object_id = base_object_id + root_shard_id`).
pub fn build_displaced_shard_instances(
    assembly: &DisplacedFractureAssembly,
    poses: &[RigidTransform],
    evaluated: &EvaluatedClosedInterfaces,
    base_object_id: u64,
) -> Result<Vec<GeometryInstance>, FractureSurfaceError> {
    let refs: Vec<ComponentShardRef<'_>> = assembly
        .shards
        .iter()
        .map(|shard| ComponentShardRef {
            shard_id: shard.shard_id,
            local_positions: shard.local_positions(),
            triangles: &shard.triangles,
            neighbor_slot: &shard.neighbor_slot,
            neighbor_interfaces: &shard.neighbor_interfaces,
        })
        .collect();
    build_closed_component_instances(&refs, &assembly.interfaces, poses, evaluated, base_object_id)
}

/// Build ray-traceable [`GeometryInstance`]s directly from a
/// [`MatchedFractureAssembly`] (zero relief displacement) with pose-gated
/// closed-interface optical culling attached.
///
/// Intact clusters joined by closed optical interfaces emit one watertight
/// component instance per cluster so dielectric LIFO medium nesting and slab
/// NEE match a monolithic solid exactly.
pub fn build_matched_shard_instances(
    assembly: &MatchedFractureAssembly,
    poses: &[RigidTransform],
    evaluated: &EvaluatedClosedInterfaces,
    base_object_id: u64,
) -> Result<Vec<GeometryInstance>, FractureSurfaceError> {
    let refs: Vec<ComponentShardRef<'_>> = assembly
        .shards
        .iter()
        .map(|shard| ComponentShardRef {
            shard_id: shard.shard_id,
            local_positions: shard.local_positions(),
            triangles: &shard.triangles,
            neighbor_slot: &shard.neighbor_slot,
            neighbor_interfaces: &shard.neighbor_interfaces,
        })
        .collect();
    build_closed_component_instances(&refs, &assembly.interfaces, poses, evaluated, base_object_id)
}

/// Convenience wrapper running [`match_cut_tessellations`] directly on a
/// [`VoronoiCutResult`] from `fs-rep-mesh::voronoi_cut`.
pub fn match_voronoi_cut_tessellations(
    cut: &VoronoiCutResult,
    config: &CutMatchConfig,
    cx: &Cx<'_>,
) -> Result<MatchedFractureAssembly, FractureSurfaceError> {
    let shards: Vec<FractureShardInput> = cut
        .pieces
        .iter()
        .map(FractureShardInput::from_voronoi_piece)
        .collect();
    let bonds: Vec<FractureBondInput> = cut
        .bonds
        .iter()
        .map(|b| FractureBondInput {
            piece_a: b.piece_a,
            piece_b: b.piece_b,
            anchor_m: Some([b.anchor_m.x, b.anchor_m.y, b.anchor_m.z]),
            normal_b_to_a: Some([b.normal.x, b.normal.y, b.normal.z]),
        })
        .collect();
    match_cut_tessellations(&shards, &bonds, config, cx)
}

/// Pair and mirror interior cut-face tessellations across every bonded shard
/// pair, tagging every face with its `neighbor_slot` (`0` = exterior skin,
/// `1..=K` = bonded neighbor) and failing closed on any T-junction or
/// boundary-edge disagreement.
#[allow(clippy::too_many_lines)]
pub fn match_cut_tessellations(
    shards: &[FractureShardInput],
    bonds: &[FractureBondInput],
    config: &CutMatchConfig,
    cx: &Cx<'_>,
) -> Result<MatchedFractureAssembly, FractureSurfaceError> {
    check_cancel(cx)?;
    if shards.is_empty() {
        return Err(FractureSurfaceError::EmptyAssembly);
    }
    if !config.plane_tol_rel.is_finite() || config.plane_tol_rel < 0.0 {
        return Err(FractureSurfaceError::InvalidConfig {
            what: "plane_tol_rel",
            detail: format!(
                "plane_tol_rel must be finite and >= 0, got {}",
                config.plane_tol_rel
            ),
        });
    }

    // 1. Validate shards, compute common assembly AABB, and build canonical
    //    exact-position vertex lookup tables per shard.
    let n_shards = shards.len();
    let mut aabb_min = [f64::INFINITY; 3];
    let mut aabb_max = [f64::NEG_INFINITY; 3];
    let mut shard_pos_maps: Vec<BTreeMap<PosKey, u32>> = Vec::with_capacity(n_shards);

    for (si, shard) in shards.iter().enumerate() {
        check_cancel(cx)?;
        let sid = u32::try_from(si).map_err(|_| FractureSurfaceError::BudgetExceeded {
            what: "shards",
            requested: n_shards,
            maximum: u32::MAX as usize,
        })?;
        if shard.rest_positions.is_empty() || shard.triangles.is_empty() {
            return Err(FractureSurfaceError::InvalidShardMesh {
                shard_id: sid,
                detail: "shard has empty positions or triangles".to_string(),
            });
        }
        if shard.source_face.len() != shard.triangles.len() {
            return Err(FractureSurfaceError::InvalidShardMesh {
                shard_id: sid,
                detail: format!(
                    "source_face len {} != triangles len {}",
                    shard.source_face.len(),
                    shard.triangles.len()
                ),
            });
        }
        if !vec3_is_finite(shard.rest_centroid_m) {
            return Err(FractureSurfaceError::NonFiniteInput {
                what: "rest_centroid_m",
            });
        }
        let mut pmap = BTreeMap::new();
        for (vi, &p) in shard.rest_positions.iter().enumerate() {
            if !vec3_is_finite(p) {
                return Err(FractureSurfaceError::NonFiniteInput {
                    what: "rest_positions",
                });
            }
            for k in 0..3 {
                if p[k] < aabb_min[k] {
                    aabb_min[k] = p[k];
                }
                if p[k] > aabb_max[k] {
                    aabb_max[k] = p[k];
                }
            }
            let key = pos_key(p);
            pmap.entry(key).or_insert(vi as u32);
        }
        let n_verts = shard.rest_positions.len();
        for (ti, &[i0, i1, i2]) in shard.triangles.iter().enumerate() {
            if (i0 as usize) >= n_verts || (i1 as usize) >= n_verts || (i2 as usize) >= n_verts {
                return Err(FractureSurfaceError::InvalidShardMesh {
                    shard_id: sid,
                    detail: format!(
                        "triangle {ti} index [{i0}, {i1}, {i2}] out of bounds ({n_verts})"
                    ),
                });
            }
            if i0 == i1 || i1 == i2 || i2 == i0 {
                return Err(FractureSurfaceError::InvalidShardMesh {
                    shard_id: sid,
                    detail: format!("triangle {ti} has duplicate vertex indices [{i0}, {i1}, {i2}]"),
                });
            }
        }
        shard_pos_maps.push(pmap);
    }

    let diag = sub3(aabb_max, aabb_min);
    let assembly_span_m = norm3(diag);
    if !assembly_span_m.is_finite() || assembly_span_m <= 0.0 {
        return Err(FractureSurfaceError::InvalidShardMesh {
            shard_id: 0,
            detail: "degenerate zero-span assembly bounding box".to_string(),
        });
    }
    let plane_tol = config.plane_tol_rel * assembly_span_m;

    // 1.5. Deterministic assembly-wide vertex canonicalization within a tiny
    //      floating-point snap tolerance (`1e-2 * plane_tol`, floored at `1e-11 * span`)
    //      so 1-10 ULP triple-plane intersection discrepancies across adjacent Voronoi
    //      shards snap to a single exact bitwise coordinate while any real T-junction
    //      still fails closed in step 3.
    let snap_tol = (plane_tol * 1.0e-2).max(1.0e-11 * assembly_span_m);
    let snap_tol_sq = snap_tol * snap_tol;
    let inv_cell = 1.0 / (2.0 * snap_tol).max(1.0e-30);
    let mut global_pos: Vec<[f64; 3]> = Vec::new();
    let mut shard_offsets: Vec<usize> = Vec::with_capacity(n_shards);
    for shard in shards {
        shard_offsets.push(global_pos.len());
        global_pos.extend_from_slice(&shard.rest_positions);
    }
    let total_verts = global_pos.len();
    let mut uf_parent: Vec<usize> = (0..total_verts).collect();
    let find_root = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            let grand = parent[parent[x]];
            parent[x] = grand;
            x = grand;
        }
        x
    };
    let mut grid: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    for (gi, &p) in global_pos.iter().enumerate() {
        if gi % CANCEL_POLL_STRIDE == 0 {
            check_cancel(cx)?;
        }
        let cx_i = ((p[0] - aabb_min[0]) * inv_cell).floor() as i64;
        let cy_i = ((p[1] - aabb_min[1]) * inv_cell).floor() as i64;
        let cz_i = ((p[2] - aabb_min[2]) * inv_cell).floor() as i64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx_i + dx, cy_i + dy, cz_i + dz)) {
                        for &hj in bucket {
                            let d = sub3(p, global_pos[hj]);
                            if dot3(d, d) <= snap_tol_sq {
                                let ra = find_root(&mut uf_parent, gi);
                                let rb = find_root(&mut uf_parent, hj);
                                if ra < rb {
                                    uf_parent[rb] = ra;
                                } else if rb < ra {
                                    uf_parent[ra] = rb;
                                }
                            }
                        }
                    }
                }
            }
        }
        grid.entry((cx_i, cy_i, cz_i)).or_default().push(gi);
    }
    let mut canon_positions: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n_shards);
    shard_pos_maps.clear();
    for (si, shard) in shards.iter().enumerate() {
        let base = shard_offsets[si];
        let mut cpos = Vec::with_capacity(shard.rest_positions.len());
        let mut pmap = BTreeMap::new();
        for vi in 0..shard.rest_positions.len() {
            let root = find_root(&mut uf_parent, base + vi);
            let p = global_pos[root];
            cpos.push(p);
            pmap.entry(pos_key(p)).or_insert(vi as u32);
        }
        canon_positions.push(cpos);
        shard_pos_maps.push(pmap);
    }

    // 2. Canonicalize and validate bond list (strictly sorted `(a < b)`, unique pairs).
    let mut canonical_bonds: Vec<(usize, usize, Option<[f64; 3]>, Option<[f64; 3]>)> =
        Vec::with_capacity(bonds.len());
    for b in bonds {
        if b.piece_a >= n_shards || b.piece_b >= n_shards || b.piece_a == b.piece_b {
            return Err(FractureSurfaceError::InvalidBond {
                piece_a: b.piece_a as u32,
                piece_b: b.piece_b as u32,
                detail: "bond piece indices must be distinct and in bounds".to_string(),
            });
        }
        if let Some(anc) = b.anchor_m
            && !vec3_is_finite(anc)
        {
            return Err(FractureSurfaceError::NonFiniteInput { what: "bond.anchor_m" });
        }
        let unit_normal = if let Some(n_raw) = b.normal_b_to_a {
            if !vec3_is_finite(n_raw) {
                return Err(FractureSurfaceError::NonFiniteInput {
                    what: "bond.normal_b_to_a",
                });
            }
            let nn = norm3(n_raw);
            if nn <= 1.0e-12 {
                return Err(FractureSurfaceError::InvalidBond {
                    piece_a: b.piece_a as u32,
                    piece_b: b.piece_b as u32,
                    detail: "bond normal is degenerate".to_string(),
                });
            }
            Some(scale3(n_raw, 1.0 / nn))
        } else {
            None
        };
        if b.piece_a < b.piece_b {
            canonical_bonds.push((b.piece_a, b.piece_b, b.anchor_m, unit_normal));
        } else {
            canonical_bonds.push((
                b.piece_b,
                b.piece_a,
                b.anchor_m,
                unit_normal.map(|n| [-n[0], -n[1], -n[2]]),
            ));
        }
    }
    canonical_bonds.sort_by_key(|&(a, b, _, _)| (a, b));
    for pair in canonical_bonds.windows(2) {
        if pair[0].0 == pair[1].0 && pair[0].1 == pair[1].1 {
            return Err(FractureSurfaceError::InvalidBond {
                piece_a: pair[0].0 as u32,
                piece_b: pair[0].1 as u32,
                detail: "duplicate bond entry".to_string(),
            });
        }
    }

    // Mutable per-shard working state: start with all exterior-skin triangles (`slot = 0`),
    // track which original interior cut triangles have been claimed by a bond, and append
    // verified mirrored cut triangles per bond.
    let mut out_positions: Vec<Vec<[f64; 3]>> = canon_positions.clone();
    let mut out_triangles: Vec<Vec<[u32; 3]>> = Vec::with_capacity(n_shards);
    let mut out_slots: Vec<Vec<u32>> = Vec::with_capacity(n_shards);
    let mut out_source_face: Vec<Vec<Option<u32>>> = Vec::with_capacity(n_shards);
    let mut out_neighbor_interfaces: Vec<Vec<u32>> = vec![Vec::new(); n_shards];
    let mut claimed_cut_tris: Vec<Vec<bool>> = shards
        .iter()
        .map(|s| vec![false; s.triangles.len()])
        .collect();
    let mut exterior_skin_triangles = 0usize;

    for shard in shards {
        let mut tris = Vec::with_capacity(shard.triangles.len());
        let mut slots = Vec::with_capacity(shard.triangles.len());
        let mut sfaces = Vec::with_capacity(shard.triangles.len());
        for (ti, &tri) in shard.triangles.iter().enumerate() {
            if let Some(sf) = shard.source_face[ti] {
                tris.push(tri);
                slots.push(0);
                sfaces.push(Some(sf));
                exterior_skin_triangles += 1;
            }
        }
        out_triangles.push(tris);
        out_slots.push(slots);
        out_source_face.push(sfaces);
    }

    // 3. Verify and mirror cut tessellations for every canonical bond `(a, b)`.
    let mut interfaces = Vec::with_capacity(canonical_bonds.len());
    let mut mirrored_cut_triangles = 0usize;

    for (iface_idx, &(a, b, anchor_opt, normal_b_to_a)) in canonical_bonds.iter().enumerate() {
        if iface_idx % CANCEL_POLL_STRIDE == 0 {
            check_cancel(cx)?;
        }
        let shard_a = &shards[a];
        let shard_b = &shards[b];
        let map_a = &shard_pos_maps[a];
        let map_b = &shard_pos_maps[b];

        // Candidate interior cut triangles on `a` facing `b` (`-normal_b_to_a`)
        // and on `b` facing `a` (`+normal_b_to_a`).
        let mut patch_a: Vec<usize> = Vec::new();
        let mut patch_b: Vec<usize> = Vec::new();

        for (ti, &tri) in shard_a.triangles.iter().enumerate() {
            if shard_a.source_face[ti].is_some() || claimed_cut_tris[a][ti] {
                continue;
            }
            if triangle_belongs_to_bond(
                &canon_positions[a],
                tri,
                map_b,
                anchor_opt,
                normal_b_to_a.map(|n| [-n[0], -n[1], -n[2]]),
                plane_tol,
            ) {
                patch_a.push(ti);
            }
        }
        for (ti, &tri) in shard_b.triangles.iter().enumerate() {
            if shard_b.source_face[ti].is_some() || claimed_cut_tris[b][ti] {
                continue;
            }
            if triangle_belongs_to_bond(
                &canon_positions[b],
                tri,
                map_a,
                anchor_opt,
                normal_b_to_a,
                plane_tol,
            ) {
                patch_b.push(ti);
            }
        }

        if patch_a.is_empty() || patch_b.is_empty() {
            return Err(FractureSurfaceError::MismatchedCutBoundary {
                piece_a: a as u32,
                piece_b: b as u32,
                detail: format!(
                    "empty mating cut patch (patch_a={} tris, patch_b={} tris)",
                    patch_a.len(),
                    patch_b.len()
                ),
            });
        }

        // Exact directed boundary edge loop cancellation check (fail-closed T-junction gate).
        let boundary_a = directed_patch_boundary(&canon_positions[a], &shard_a.triangles, &patch_a);
        let boundary_b = directed_patch_boundary(&canon_positions[b], &shard_b.triangles, &patch_b);
        if boundary_a.is_empty() || boundary_a.len() != boundary_b.len() {
            return Err(FractureSurfaceError::MismatchedCutBoundary {
                piece_a: a as u32,
                piece_b: b as u32,
                detail: format!(
                    "boundary edge count mismatch (|E_a|={}, |E_b|={})",
                    boundary_a.len(),
                    boundary_b.len()
                ),
            });
        }
        for (&(u, v), &count_a) in &boundary_a {
            let count_b_rev = boundary_b.get(&(v, u)).copied().unwrap_or(0);
            if count_b_rev != count_a {
                return Err(FractureSurfaceError::MismatchedCutBoundary {
                    piece_a: a as u32,
                    piece_b: b as u32,
                    detail: "directed boundary edge loops do not cancel identically (T-junction or mismatched clip boundary)".to_string(),
                });
            }
        }

        // Mark all original patch triangles on both sides as claimed.
        for &ti in &patch_a {
            claimed_cut_tris[a][ti] = true;
        }
        for &ti in &patch_b {
            claimed_cut_tris[b][ti] = true;
        }

        let iface_id = iface_idx as u32;
        out_neighbor_interfaces[a].push(iface_id);
        let slot_a = out_neighbor_interfaces[a].len() as u32;
        out_neighbor_interfaces[b].push(iface_id);
        let slot_b = out_neighbor_interfaces[b].len() as u32;

        // Copy shard `a`'s cut tessellation onto `a` (`slot_a`) and mirror it with
        // reversed winding `(x, z, y)` onto shard `b` (`slot_b`), adding any interior
        // vertex from `a` not yet present in `b` so both meshes stay bitwise mirrored.
        let mut midpoint_sum = [0.0_f64; 3];
        let mut midpoint_weight = 0.0_f64;

        for &ti in &patch_a {
            let [u0, u1, u2] = shard_a.triangles[ti];
            let p0 = canon_positions[a][u0 as usize];
            let p1 = canon_positions[a][u1 as usize];
            let p2 = canon_positions[a][u2 as usize];
            let v0 = get_or_insert_pos(&mut out_positions[b], &mut shard_pos_maps[b], p0);
            let v1 = get_or_insert_pos(&mut out_positions[b], &mut shard_pos_maps[b], p1);
            let v2 = get_or_insert_pos(&mut out_positions[b], &mut shard_pos_maps[b], p2);
            if v0 == v1 || v1 == v2 || v2 == v0 {
                continue;
            }
            let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
            let w = if area > 0.0 { area } else { 1.0e-18 };
            let cx_tri = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
            midpoint_sum = add3(midpoint_sum, scale3(cx_tri, w));
            midpoint_weight += w;

            out_triangles[a].push([u0, u1, u2]);
            out_slots[a].push(slot_a);
            out_source_face[a].push(None);

            // Reversed winding `(v0, v2, v1)` faces outward from shard `b` (exact opposite of `a`).
            out_triangles[b].push([v0, v2, v1]);
            out_slots[b].push(slot_b);
            out_source_face[b].push(None);
            mirrored_cut_triangles += 1;
        }

        let rest_midpoint_m = if let Some(anc) = anchor_opt {
            anc
        } else if midpoint_weight > 0.0 {
            scale3(midpoint_sum, 1.0 / midpoint_weight)
        } else {
            scale3(add3(shard_a.rest_centroid_m, shard_b.rest_centroid_m), 0.5)
        };

        let origin_a = if config.center_local_meshes_at_centroid {
            shard_a.rest_centroid_m
        } else {
            [0.0, 0.0, 0.0]
        };
        let origin_b = if config.center_local_meshes_at_centroid {
            shard_b.rest_centroid_m
        } else {
            [0.0, 0.0, 0.0]
        };

        interfaces.push(MatchedBondInterface {
            interface_id: iface_id,
            shard_a: a as u32,
            slot_a,
            shard_b: b as u32,
            slot_b,
            rest_midpoint_m,
            midpoint_offset_a_m: sub3(rest_midpoint_m, origin_a),
            midpoint_offset_b_m: sub3(rest_midpoint_m, origin_b),
            triangle_count: patch_a.len(),
        });
    }

    // 4. Fail-closed verification that no interior cut triangle was left unmatched.
    for (si, shard) in shards.iter().enumerate() {
        for (ti, sf) in shard.source_face.iter().enumerate() {
            if sf.is_none() && !claimed_cut_tris[si][ti] {
                if config.require_all_cuts_matched {
                    return Err(FractureSurfaceError::MismatchedCutBoundary {
                        piece_a: si as u32,
                        piece_b: u32::MAX,
                        detail: format!(
                            "interior cut triangle {ti} on shard {si} has no matching bonded partner"
                        ),
                    });
                }
                out_triangles[si].push(shard.triangles[ti]);
                out_slots[si].push(0);
                out_source_face[si].push(None);
            }
        }
    }

    // 5. Assemble matched shards and deterministic domain-separated identity.
    let mut matched_shards = Vec::with_capacity(n_shards);
    let mut hasher = DomainHasher::new(FRACTURE_SURFACE_IDENTITY_DOMAIN);
    hasher.update(b"matched-assembly.v1");
    hasher.update(&(n_shards as u64).to_le_bytes());

    for si in 0..n_shards {
        let local_origin_m = if config.center_local_meshes_at_centroid {
            shards[si].rest_centroid_m
        } else {
            [0.0, 0.0, 0.0]
        };
        let shard_out = MatchedShardMesh {
            shard_id: si as u32,
            local_origin_m,
            rest_centroid_m: shards[si].rest_centroid_m,
            rest_positions: core::mem::take(&mut out_positions[si]),
            triangles: core::mem::take(&mut out_triangles[si]),
            neighbor_slot: core::mem::take(&mut out_slots[si]),
            source_face: core::mem::take(&mut out_source_face[si]),
            neighbor_interfaces: core::mem::take(&mut out_neighbor_interfaces[si]),
        };
        hash_matched_shard(&mut hasher, &shard_out);
        matched_shards.push(shard_out);
    }

    let receipt = CutMatchReceipt {
        version: FRACTURE_SURFACE_VERSION,
        authority: NumericalKind::Exact,
        shard_count: n_shards,
        interface_count: interfaces.len(),
        mirrored_cut_triangles,
        exterior_skin_triangles,
        assembly_span_m,
        content_identity: hasher.finalize(),
    };

    Ok(MatchedFractureAssembly {
        shards: matched_shards,
        interfaces,
        aabb_min_m: aabb_min,
        aabb_max_m: aabb_max,
        assembly_span_m,
        receipt,
    })
}

/// Subdivide the full matched shard meshes conformingly, evaluate deterministic
/// rest-frame procedural fracture relief, and apply the exact non-piercing
/// outer-skin proximity taper `bounded_offset = offset * d_skin / (d_skin + ||offset||)`.
///
/// Guarantees:
/// - **Zero exterior silhouette cracks:** every vertex incident to any
///   exterior-skin triangle (`neighbor_slot == 0`) receives exact `0.0` displacement.
/// - **Zero intact-bond cracks:** opposite sides of every matched bond share
///   bitwise-identical `rest_positions`, `d_skin`, and `bounded_offset`.
/// - **Zero exterior poke-through:** `||bounded_offset|| < d_skin` strictly on
///   every displaced interior vertex with `d_skin > 0`.
#[allow(clippy::too_many_lines)]
pub fn generate_fracture_relief(
    assembly: &MatchedFractureAssembly,
    config: &FractureReliefConfig,
    cx: &Cx<'_>,
) -> Result<DisplacedFractureAssembly, FractureSurfaceError> {
    check_cancel(cx)?;
    if assembly.shards.is_empty() {
        return Err(FractureSurfaceError::EmptyAssembly);
    }
    config.morphology.validate()?;
    if config.subdiv_level > MAX_FRACTURE_SUBDIV_LEVEL {
        return Err(FractureSurfaceError::BudgetExceeded {
            what: "subdiv_level",
            requested: usize::from(config.subdiv_level),
            maximum: usize::from(MAX_FRACTURE_SUBDIV_LEVEL),
        });
    }
    if config.max_output_triangles == 0 || config.max_output_triangles > HARD_MAX_RELIEF_TRIANGLES {
        return Err(FractureSurfaceError::InvalidConfig {
            what: "max_output_triangles",
            detail: format!(
                "must be in 1..={HARD_MAX_RELIEF_TRIANGLES}, got {}",
                config.max_output_triangles
            ),
        });
    }

    // Preflight triangle budget check BEFORE any subdivision allocation.
    let base_triangles: usize = assembly.shards.iter().map(|s| s.triangles.len()).sum();
    let mult = 1usize
        .checked_shl(2 * u32::from(config.subdiv_level))
        .unwrap_or(usize::MAX);
    let projected_triangles = base_triangles.saturating_mul(mult);
    if projected_triangles > config.max_output_triangles {
        return Err(FractureSurfaceError::BudgetExceeded {
            what: "output_triangles",
            requested: projected_triangles,
            maximum: config.max_output_triangles,
        });
    }

    // Build global exterior-skin BVH ONCE from all original exterior-skin triangles
    // (`neighbor_slot == 0`) in common assembly rest coordinates. Using one shared
    // exterior-skin BVH guarantees `d_skin(rest_pos)` is bitwise identical on
    // opposite mating vertices of every intact bond!
    let mut skin_positions: Vec<Point3> = Vec::new();
    let mut skin_triangles: Vec<[u32; 3]> = Vec::new();
    let mut skin_pos_map: BTreeMap<PosKey, u32> = BTreeMap::new();
    for shard in &assembly.shards {
        check_cancel(cx)?;
        for (ti, &[i0, i1, i2]) in shard.triangles.iter().enumerate() {
            if shard.neighbor_slot[ti] != 0 {
                continue;
            }
            let mut mapped = [0u32; 3];
            for (k, &vi) in [i0, i1, i2].iter().enumerate() {
                let p = shard.rest_positions[vi as usize];
                let key = pos_key(p);
                let next_id = skin_positions.len() as u32;
                let id = *skin_pos_map.entry(key).or_insert_with(|| {
                    skin_positions.push(Point3::new(p[0], p[1], p[2]));
                    next_id
                });
                mapped[k] = id;
            }
            skin_triangles.push(mapped);
        }
    }
    let skin_soup = Soup {
        positions: skin_positions,
        triangles: skin_triangles,
    };
    let skin_bvh = if skin_soup.triangles.is_empty() {
        None
    } else {
        Some(Bvh::build(&skin_soup))
    };

    let assembly_center = scale3(add3(assembly.aabb_min_m, assembly.aabb_max_m), 0.5);
    let span = assembly.assembly_span_m;

    let mut displaced_shards = Vec::with_capacity(assembly.shards.len());
    let mut total_triangles = 0usize;
    let mut total_vertices = 0usize;
    let mut pinned_exterior_vertices = 0usize;
    let mut displaced_interior_vertices = 0usize;
    let mut max_displacement_m = 0.0_f64;
    let mut max_skin_taper_ratio = 0.0_f64;

    let mut hasher = DomainHasher::new(FRACTURE_SURFACE_IDENTITY_DOMAIN);
    hasher.update(b"displaced-assembly.v1");
    hasher.update(&[config.subdiv_level]);
    hasher.update(&config.seed.to_le_bytes());
    hash_morphology(&mut hasher, config.morphology);

    for shard in &assembly.shards {
        check_cancel(cx)?;
        // 1. Full-shard conforming 1-to-4 uniform subdivision.
        let mut rest_pos = shard.rest_positions.clone();
        let mut tris = shard.triangles.clone();
        let mut slots = shard.neighbor_slot.clone();

        for _lvl in 0..config.subdiv_level {
            check_cancel(cx)?;
            let (next_pos, next_tris, next_slots) = subdivide_uniform_1to4(&rest_pos, &tris, &slots, cx)?;
            rest_pos = next_pos;
            tris = next_tris;
            slots = next_slots;
        }

        // 2. Pin EVERY vertex incident to at least one exterior-skin triangle (`slot == 0`).
        let mut is_exterior_pinned = vec![false; rest_pos.len()];
        for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
            if slots[ti] == 0 {
                is_exterior_pinned[i0 as usize] = true;
                is_exterior_pinned[i1 as usize] = true;
                is_exterior_pinned[i2 as usize] = true;
            }
        }

        // 3. Evaluate deterministic rest-frame relief + exact non-piercing proximity taper.
        let mut displaced_rest_positions = Vec::with_capacity(rest_pos.len());
        let mut skin_distance_m = Vec::with_capacity(rest_pos.len());

        for (vi, &p) in rest_pos.iter().enumerate() {
            if vi % CANCEL_POLL_STRIDE == 0 {
                check_cancel(cx)?;
            }
            if is_exterior_pinned[vi] {
                pinned_exterior_vertices += 1;
                displaced_rest_positions.push(p);
                skin_distance_m.push(0.0);
                continue;
            }
            displaced_interior_vertices += 1;
            let d_skin = match &skin_bvh {
                Some(bvh) => bvh.closest_distance(&skin_soup, Point3::new(p[0], p[1], p[2])),
                None => f64::INFINITY,
            };
            skin_distance_m.push(d_skin);

            let raw_offset = evaluate_relief_offset(
                p,
                assembly_center,
                span,
                config.morphology,
                config.seed,
            );
            let bounded_offset = apply_non_piercing_taper(raw_offset, d_skin);
            let mag = norm3(bounded_offset);
            if mag > max_displacement_m {
                max_displacement_m = mag;
            }
            if d_skin.is_finite() && d_skin > 0.0 {
                let ratio = mag / d_skin;
                if ratio > max_skin_taper_ratio {
                    max_skin_taper_ratio = ratio;
                }
            }
            displaced_rest_positions.push(add3(p, bounded_offset));
        }

        // 4. Post-displacement triangle non-degeneracy / non-folding audit.
        if config.reject_folded_triangles {
            for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
                let r0 = rest_pos[i0 as usize];
                let r1 = rest_pos[i1 as usize];
                let r2 = rest_pos[i2 as usize];
                let rest_n = cross3(sub3(r1, r0), sub3(r2, r0));
                let rest_a2 = dot3(rest_n, rest_n);
                // Only check orientation preservation against non-degenerate rest triangles.
                if rest_a2 <= 1.0e-30 {
                    continue;
                }
                let d0 = displaced_rest_positions[i0 as usize];
                let d1 = displaced_rest_positions[i1 as usize];
                let d2 = displaced_rest_positions[i2 as usize];
                let disp_n = cross3(sub3(d1, d0), sub3(d2, d0));
                let disp_a2 = dot3(disp_n, disp_n);
                if !disp_a2.is_finite()
                    || disp_a2 <= 1.0e-30 * rest_a2
                    || dot3(rest_n, disp_n) <= 0.0
                {
                    return Err(FractureSurfaceError::FoldedTriangle {
                        shard_id: shard.shard_id,
                        triangle_index: ti,
                    });
                }
            }
        }

        total_triangles += tris.len();
        total_vertices += rest_pos.len();

        let displaced = DisplacedShardMesh {
            shard_id: shard.shard_id,
            local_origin_m: shard.local_origin_m,
            rest_centroid_m: shard.rest_centroid_m,
            rest_positions: rest_pos,
            displaced_rest_positions,
            skin_distance_m,
            is_exterior_pinned,
            triangles: tris,
            neighbor_slot: slots,
            neighbor_interfaces: shard.neighbor_interfaces.clone(),
        };
        hash_displaced_shard(&mut hasher, &displaced);
        displaced_shards.push(displaced);
    }

    let receipt = FractureReliefReceipt {
        version: FRACTURE_SURFACE_VERSION,
        authority: NumericalKind::Estimate,
        subdiv_level: config.subdiv_level,
        total_triangles,
        total_vertices,
        pinned_exterior_vertices,
        displaced_interior_vertices,
        max_displacement_m,
        max_skin_taper_ratio,
        seed: config.seed,
        content_identity: hasher.finalize(),
    };

    Ok(DisplacedFractureAssembly {
        shards: displaced_shards,
        interfaces: assembly.interfaces.clone(),
        assembly_span_m: assembly.assembly_span_m,
        receipt,
    })
}

// ---------------------------------------------------------------------------
// Internal Geometry, Matching, Subdivision, Noise, and Pose-Gate Kernels
// ---------------------------------------------------------------------------

type PosKey = [u64; 3];

#[inline]
fn canon_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

#[inline]
fn pos_key(p: [f64; 3]) -> PosKey {
    [canon_bits(p[0]), canon_bits(p[1]), canon_bits(p[2])]
}

#[inline]
fn vec3_is_finite(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    det::sqrt(dot3(a, a))
}

fn check_cancel(cx: &Cx<'_>) -> Result<(), FractureSurfaceError> {
    if cx.checkpoint().is_err() {
        Err(FractureSurfaceError::Cancelled)
    } else {
        Ok(())
    }
}

fn get_or_insert_pos(
    positions: &mut Vec<[f64; 3]>,
    map: &mut BTreeMap<PosKey, u32>,
    p: [f64; 3],
) -> u32 {
    let key = pos_key(p);
    if let Some(&id) = map.get(&key) {
        return id;
    }
    let id = positions.len() as u32;
    positions.push(p);
    map.insert(key, id);
    id
}

fn triangle_belongs_to_bond(
    positions: &[[f64; 3]],
    tri: [u32; 3],
    neighbor_map: &BTreeMap<PosKey, u32>,
    anchor_opt: Option<[f64; 3]>,
    expected_outward_normal: Option<[f64; 3]>,
    plane_tol: f64,
) -> bool {
    let p0 = positions[tri[0] as usize];
    let p1 = positions[tri[1] as usize];
    let p2 = positions[tri[2] as usize];

    if !neighbor_map.contains_key(&pos_key(p0))
        || !neighbor_map.contains_key(&pos_key(p1))
        || !neighbor_map.contains_key(&pos_key(p2))
    {
        return false;
    }

    // If a bond plane `(anchor, expected_outward_normal)` is supplied, also verify
    // all 3 vertices lie on the plane and any non-degenerate normal faces the neighbor.
    if let (Some(anc), Some(exp_n)) = (anchor_opt, expected_outward_normal) {
        for p in [p0, p1, p2] {
            if dot3(sub3(p, anc), exp_n).abs() > plane_tol {
                return false;
            }
        }
        let tri_n = cross3(sub3(p1, p0), sub3(p2, p0));
        let tri_n_len = norm3(tri_n);
        if tri_n_len > 1.0e-18 && dot3(tri_n, exp_n) <= 0.0 {
            return false;
        }
    }

    true
}

/// Compute the directed boundary edge multiset of a triangle patch using exact
/// canonical vertex-position keys, canceling opposite internal shared edges
/// `(u, v)` + `(v, u)`.
fn directed_patch_boundary(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    patch_tris: &[usize],
) -> BTreeMap<(PosKey, PosKey), usize> {
    let mut edges: BTreeMap<(PosKey, PosKey), usize> = BTreeMap::new();
    for &ti in patch_tris {
        let [i0, i1, i2] = triangles[ti];
        let k0 = pos_key(positions[i0 as usize]);
        let k1 = pos_key(positions[i1 as usize]);
        let k2 = pos_key(positions[i2 as usize]);
        for (u, v) in [(k0, k1), (k1, k2), (k2, k0)] {
            if u == v {
                continue;
            }
            if let Some(rev_count) = edges.get_mut(&(v, u)) {
                if *rev_count > 1 {
                    *rev_count -= 1;
                } else {
                    edges.remove(&(v, u));
                }
            } else {
                *edges.entry((u, v)).or_insert(0) += 1;
            }
        }
    }
    edges
}

/// Conforming 1-to-4 uniform edge-midpoint subdivision over an entire shard mesh
/// (both exterior skin and interior cut triangles). Uses commutative midpoint
/// evaluation `0.5 * (p + q)` keyed by canonical `(u.min(v), u.max(v))` so
/// opposite-wound mating cut patches produce bitwise-identical edge midpoints.
fn subdivide_uniform_1to4(
    rest_pos: &[[f64; 3]],
    tris: &[[u32; 3]],
    slots: &[u32],
    cx: &Cx<'_>,
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<u32>), FractureSurfaceError> {
    let mut new_pos: Vec<[f64; 3]> = rest_pos.to_vec();
    let mut new_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len().saturating_mul(4));
    let mut new_slots: Vec<u32> = Vec::with_capacity(slots.len().saturating_mul(4));
    let mut edge_mid: BTreeMap<(u32, u32), u32> = BTreeMap::new();

    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        if ti % CANCEL_POLL_STRIDE == 0 {
            check_cancel(cx)?;
        }
        let slot = slots[ti];
        let mut midpoint = |u: u32, v: u32| -> u32 {
            let key = if u < v { (u, v) } else { (v, u) };
            if let Some(&mid) = edge_mid.get(&key) {
                return mid;
            }
            // Canonical ordered addition guarantees bit-identity regardless of
            // triangle winding order across opposite sides of a cut!
            let pa = new_pos[key.0 as usize];
            let pb = new_pos[key.1 as usize];
            let (lo, hi) = if pos_key(pa) <= pos_key(pb) {
                (pa, pb)
            } else {
                (pb, pa)
            };
            let m = [
                0.5 * (lo[0] + hi[0]),
                0.5 * (lo[1] + hi[1]),
                0.5 * (lo[2] + hi[2]),
            ];
            let id = new_pos.len() as u32;
            new_pos.push(m);
            edge_mid.insert(key, id);
            id
        };

        let mab = midpoint(a, b);
        let mbc = midpoint(b, c);
        let mca = midpoint(c, a);

        new_tris.push([a, mab, mca]);
        new_tris.push([mab, b, mbc]);
        new_tris.push([mca, mbc, c]);
        new_tris.push([mab, mbc, mca]);
        new_slots.extend_from_slice(&[slot, slot, slot, slot]);
    }

    Ok((new_pos, new_tris, new_slots))
}

/// Apply the exact smooth outer-skin proximity taper:
/// `bounded = offset * (d_skin / (d_skin + ||offset||))`.
///
/// Guarantees `||bounded|| < d_skin` strictly in IEEE-754 binary64 for every
/// finite `d_skin > 0`, preventing interior fracture relief from ever piercing
/// an exterior wall.
#[inline]
fn apply_non_piercing_taper(offset: [f64; 3], d_skin: f64) -> [f64; 3] {
    if !d_skin.is_finite() {
        return offset;
    }
    if d_skin <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let mag = norm3(offset);
    if !mag.is_finite() || mag <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let mut scale = d_skin / (d_skin + mag);
    let mut bounded = scale3(offset, scale);
    // Guard last-ULP saturation when `mag >> d_skin`.
    if norm3(bounded) >= d_skin {
        scale *= 1.0 - 4.0 * f64::EPSILON;
        bounded = scale3(offset, scale);
    }
    bounded
}

/// Evaluate deterministic 3D rest-frame procedural fracture relief strictly as
/// a pure function of `(rest_pos, assembly_center, span, morphology, seed)`.
fn evaluate_relief_offset(
    rest_pos: [f64; 3],
    assembly_center: [f64; 3],
    span: f64,
    morphology: FractureReliefMorphology,
    seed: u64,
) -> [f64; 3] {
    match morphology {
        FractureReliefMorphology::None => [0.0, 0.0, 0.0],
        FractureReliefMorphology::Granular {
            octaves,
            frequency_scale,
            relief_depth_ratio,
        } => {
            if relief_depth_ratio <= 0.0 {
                return [0.0, 0.0, 0.0];
            }
            let base_freq = frequency_scale / span;
            let q = scale3(sub3(rest_pos, assembly_center), base_freq);
            let amp = span * relief_depth_ratio;
            [
                amp * fbm3(q, octaves, seed ^ 0xA1B2_C3D4_E5F6_0101),
                amp * fbm3(q, octaves, seed ^ 0x1020_3040_5060_7081),
                amp * fbm3(q, octaves, seed ^ 0x9988_7766_5544_3321),
            ]
        }
        FractureReliefMorphology::FibrousPullout {
            grain_axis,
            grain_stretch,
            relief_depth_ratio,
        } => {
            if relief_depth_ratio <= 0.0 {
                return [0.0, 0.0, 0.0];
            }
            let g = scale3(grain_axis, 1.0 / norm3(grain_axis));
            let rel = sub3(rest_pos, assembly_center);
            let axial = dot3(rel, g);
            let perp = sub3(rel, scale3(g, axial));
            // Stretch spatial frequency across the grain while keeping fibers long along `g`.
            let freq_along = 2.0 / span;
            let freq_perp = (2.0 * grain_stretch) / span;
            let sample_pt = add3(scale3(g, axial * freq_along), scale3(perp, freq_perp));
            // Map noise in `[-1, 1]` -> `[0, 1]` and pass through steep continuous `tanh`.
            let n01 = 0.5 + 0.5 * fbm3(sample_pt, 3, seed ^ 0xF1B3_0055_AA11_2233);
            let pullout = det::tanh(12.0 * (n01 - 0.5));
            let lateral_noise = [
                0.15 * fbm3(sample_pt, 2, seed ^ 0x5544_3322_1100_AA01),
                0.15 * fbm3(sample_pt, 2, seed ^ 0x5544_3322_1100_BB02),
                0.15 * fbm3(sample_pt, 2, seed ^ 0x5544_3322_1100_CC03),
            ];
            let amp = span * relief_depth_ratio;
            scale3(add3(scale3(g, pullout), lateral_noise), amp)
        }
        FractureReliefMorphology::ConchoidalGlass {
            thin_axis,
            relief_depth_ratio,
        } => {
            if relief_depth_ratio <= 0.0 {
                return [0.0, 0.0, 0.0];
            }
            let thin = scale3(thin_axis, 1.0 / norm3(thin_axis));
            let rel = sub3(rest_pos, assembly_center);
            let planar = sub3(rel, scale3(thin, dot3(rel, thin)));
            let r = norm3(planar);
            // Finite-focal-depth surface origin: `focus = planar + 0.35 * size * thin_axis`.
            let focus = add3(planar, scale3(thin, 0.35 * span));
            let focus_len = norm3(focus);
            let ray = if focus_len > 1.0e-18 {
                scale3(focus, 1.0 / focus_len)
            } else {
                thin
            };
            let raw_tangent = cross3(ray, thin);
            let tan_len = norm3(raw_tangent);
            let tangent = if tan_len > 1.0e-18 {
                scale3(raw_tangent, 1.0 / tan_len)
            } else {
                [0.0, 0.0, 0.0]
            };
            // Concentric Wallner-line ridges: `ridge = (1 - |sin(6.5 * r / size)|)^2`.
            let s = det::sin(6.5 * r / span).abs();
            let one_minus = 1.0 - s;
            let ridge = one_minus * one_minus;
            let q = scale3(rel, 6.0 / span);
            let variation = [
                0.35 * fbm3(q, 3, seed ^ 0xC04C_401D_0001_0001),
                0.35 * fbm3(q, 3, seed ^ 0xC04C_401D_0002_0002),
                0.35 * fbm3(q, 3, seed ^ 0xC04C_401D_0003_0003),
            ];
            let amp = span * relief_depth_ratio;
            scale3(add3(tangent, variation), amp * ridge)
        }
    }
}

/// Deterministic multi-octave 3D gradient fBM normalized to approximately `[-1, 1]`.
fn fbm3(p: [f64; 3], octaves: u8, seed: u64) -> f64 {
    let mut sum = 0.0_f64;
    let mut amp = 0.5_f64;
    let mut norm_acc = 0.0_f64;
    let mut freq = 1.0_f64;
    for oct in 0..octaves {
        let q = scale3(p, freq);
        let oct_seed = seed.wrapping_add((u64::from(oct) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        sum += amp * gradient_noise_3d(q, oct_seed);
        norm_acc += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    if norm_acc > 0.0 { sum / norm_acc } else { 0.0 }
}

/// Pure integer-lattice 3D Perlin gradient noise (cross-ISA deterministic, zero libm).
fn gradient_noise_3d(p: [f64; 3], seed: u64) -> f64 {
    let x0 = p[0].floor();
    let y0 = p[1].floor();
    let z0 = p[2].floor();
    let ix = x0 as i64;
    let iy = y0 as i64;
    let iz = z0 as i64;

    let fx = p[0] - x0;
    let fy = p[1] - y0;
    let fz = p[2] - z0;

    let u = fade(fx);
    let v = fade(fy);
    let w = fade(fz);

    let c000 = grad_dot(ix, iy, iz, seed, fx, fy, fz);
    let c100 = grad_dot(ix + 1, iy, iz, seed, fx - 1.0, fy, fz);
    let c010 = grad_dot(ix, iy + 1, iz, seed, fx, fy - 1.0, fz);
    let c110 = grad_dot(ix + 1, iy + 1, iz, seed, fx - 1.0, fy - 1.0, fz);
    let c001 = grad_dot(ix, iy, iz + 1, seed, fx, fy, fz - 1.0);
    let c101 = grad_dot(ix + 1, iy, iz + 1, seed, fx - 1.0, fy, fz - 1.0);
    let c011 = grad_dot(ix, iy + 1, iz + 1, seed, fx, fy - 1.0, fz - 1.0);
    let c111 = grad_dot(ix + 1, iy + 1, iz + 1, seed, fx - 1.0, fy - 1.0, fz - 1.0);

    let x00 = lerp(c000, c100, u);
    let x10 = lerp(c010, c110, u);
    let x01 = lerp(c001, c101, u);
    let x11 = lerp(c011, c111, u);

    let y0_val = lerp(x00, x10, v);
    let y1_val = lerp(x01, x11, v);
    lerp(y0_val, y1_val, w)
}

#[inline]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + t * (b - a)
}

#[inline]
fn grad_dot(ix: i64, iy: i64, iz: i64, seed: u64, dx: f64, dy: f64, dz: f64) -> f64 {
    // 12 canonical Perlin cube-edge gradients (`||g|| = sqrt(2)`).
    const GRADS: [[f64; 3]; 12] = [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.0, 1.0, -1.0],
        [0.0, -1.0, -1.0],
    ];
    let mut h = seed
        ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (iz as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    let g = GRADS[(h % 12) as usize];
    g[0] * dx + g[1] * dy + g[2] * dz
}

/// Rigid-motion-invariant relative interface separation metric `[m]` between
/// bonded shards `a` and `b`:
///
/// `motion = ||t_rel + R_rel * h_b - h_a|| + 2 * acos(|q_rel.w|) * span`
///
/// Note: when shards are COM-centered (`h_a = +h`, `h_b = -h`), this simplifies
/// identically to `||t_rel - h - R_rel * h|| + angle(q_rel) * span`.
fn interface_relative_motion_m(
    pose_a: RigidTransform,
    pose_b: RigidTransform,
    midpoint_offset_a_m: [f64; 3],
    midpoint_offset_b_m: [f64; 3],
    span_m: f64,
) -> Result<f64, FractureSurfaceError> {
    let inv_a = pose_a.inverse()?;
    let rel = inv_a.compose(pose_b)?;
    let q_rel = rel.rotation_xyzw();
    let t_rel = rel.translation_m();

    let rot_hb = rel.transform_vector(Vec3::new(
        midpoint_offset_b_m[0],
        midpoint_offset_b_m[1],
        midpoint_offset_b_m[2],
    ));
    let sep = [
        t_rel[0] + rot_hb.x - midpoint_offset_a_m[0],
        t_rel[1] + rot_hb.y - midpoint_offset_a_m[1],
        t_rel[2] + rot_hb.z - midpoint_offset_a_m[2],
    ];
    let sep_norm = norm3(sep);
    let cos_half = q_rel[3].abs().min(1.0);
    let angle = 2.0 * det::acos(cos_half);
    let motion = sep_norm + angle * span_m;
    if !motion.is_finite() {
        return Err(FractureSurfaceError::NonFiniteInput {
            what: "interface_relative_motion_m",
        });
    }
    Ok(motion)
}

fn hash_shard_geometry_identity(
    shard_id: u32,
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
) -> ContentHash {
    let mut hasher = DomainHasher::new(FRACTURE_SURFACE_IDENTITY_DOMAIN);
    hasher.update(b"shard-display-mesh.v1");
    hasher.update(&shard_id.to_le_bytes());
    hasher.update(&(vertices.len() as u64).to_le_bytes());
    for v in vertices {
        for &c in v {
            hasher.update(&canon_bits(c).to_le_bytes());
        }
    }
    hasher.update(&(triangles.len() as u64).to_le_bytes());
    for t in triangles {
        for &idx in t {
            hasher.update(&idx.to_le_bytes());
        }
    }
    hasher.finalize()
}

fn hash_matched_shard(hasher: &mut DomainHasher, shard: &MatchedShardMesh) {
    hasher.update(&shard.shard_id.to_le_bytes());
    for &c in &shard.local_origin_m {
        hasher.update(&canon_bits(c).to_le_bytes());
    }
    hasher.update(&(shard.rest_positions.len() as u64).to_le_bytes());
    for p in &shard.rest_positions {
        for &c in p {
            hasher.update(&canon_bits(c).to_le_bytes());
        }
    }
    hasher.update(&(shard.triangles.len() as u64).to_le_bytes());
    for (t, &slot) in shard.triangles.iter().zip(&shard.neighbor_slot) {
        for &idx in t {
            hasher.update(&idx.to_le_bytes());
        }
        hasher.update(&slot.to_le_bytes());
    }
}

fn hash_displaced_shard(hasher: &mut DomainHasher, shard: &DisplacedShardMesh) {
    hasher.update(&shard.shard_id.to_le_bytes());
    hasher.update(&(shard.displaced_rest_positions.len() as u64).to_le_bytes());
    for p in &shard.displaced_rest_positions {
        for &c in p {
            hasher.update(&canon_bits(c).to_le_bytes());
        }
    }
    hasher.update(&(shard.triangles.len() as u64).to_le_bytes());
    for (t, &slot) in shard.triangles.iter().zip(&shard.neighbor_slot) {
        for &idx in t {
            hasher.update(&idx.to_le_bytes());
        }
        hasher.update(&slot.to_le_bytes());
    }
}

fn hash_morphology(hasher: &mut DomainHasher, morphology: FractureReliefMorphology) {
    match morphology {
        FractureReliefMorphology::None => {
            hasher.update(&[0u8]);
        }
        FractureReliefMorphology::Granular {
            octaves,
            frequency_scale,
            relief_depth_ratio,
        } => {
            hasher.update(&[1u8, octaves]);
            hasher.update(&canon_bits(frequency_scale).to_le_bytes());
            hasher.update(&canon_bits(relief_depth_ratio).to_le_bytes());
        }
        FractureReliefMorphology::FibrousPullout {
            grain_axis,
            grain_stretch,
            relief_depth_ratio,
        } => {
            hasher.update(&[2u8]);
            for c in grain_axis {
                hasher.update(&canon_bits(c).to_le_bytes());
            }
            hasher.update(&canon_bits(grain_stretch).to_le_bytes());
            hasher.update(&canon_bits(relief_depth_ratio).to_le_bytes());
        }
        FractureReliefMorphology::ConchoidalGlass {
            thin_axis,
            relief_depth_ratio,
        } => {
            hasher.update(&[3u8]);
            for c in thin_axis {
                hasher.update(&canon_bits(c).to_le_bytes());
            }
            hasher.update(&canon_bits(relief_depth_ratio).to_le_bytes());
        }
    }
}

/// Diagnostic helper verifying mating-vertex coincidence across every bonded
/// interface of a [`DisplacedFractureAssembly`], returning `(checked_vertices,
/// max_gap_m)` for Gauntlet G0 audits.
#[must_use]
pub fn audit_mating_vertex_gaps(assembly: &DisplacedFractureAssembly) -> (usize, f64) {
    let mut checked = 0usize;
    let mut max_gap = 0.0_f64;

    for iface in &assembly.interfaces {
        let sa = &assembly.shards[iface.shard_a as usize];
        let sb = &assembly.shards[iface.shard_b as usize];

        let mut map_b: BTreeMap<PosKey, [f64; 3]> = BTreeMap::new();
        let mut verts_b: BTreeSet<u32> = BTreeSet::new();
        for (ti, &slot) in sb.neighbor_slot.iter().enumerate() {
            if slot == iface.slot_b {
                for &v in &sb.triangles[ti] {
                    verts_b.insert(v);
                }
            }
        }
        for v in verts_b {
            map_b.insert(
                pos_key(sb.rest_positions[v as usize]),
                sb.displaced_rest_positions[v as usize],
            );
        }

        let mut verts_a: BTreeSet<u32> = BTreeSet::new();
        for (ti, &slot) in sa.neighbor_slot.iter().enumerate() {
            if slot == iface.slot_a {
                for &v in &sa.triangles[ti] {
                    verts_a.insert(v);
                }
            }
        }
        for v in verts_a {
            let key = pos_key(sa.rest_positions[v as usize]);
            if let Some(&pb) = map_b.get(&key) {
                let pa = sa.displaced_rest_positions[v as usize];
                let gap = norm3(sub3(pa, pb));
                if gap > max_gap {
                    max_gap = gap;
                }
                checked += 1;
            }
        }
    }

    (checked, max_gap)
}
