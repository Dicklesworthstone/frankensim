//! fs-mesh — body-fitted tet meshing (plan §7.5). Layer: L2.
//!
//! When a body-fitted mesh is WANTED (final verification, shells,
//! export): BRIO-ordered incremental Delaunay tetrahedralization on
//! EXACT predicates (fs-ivl `orient3d`/`insphere`, SoS tie-breaking) —
//! remembering CutFEM-on-SDF exists precisely so that meshing stays
//! optional inside optimization loops.
//!
//! What this crate certifies, it AUDITS with the same exact predicates
//! it builds with ([`Tetrahedralization::audit`]): the local Delaunay
//! property on every internal facet (the Delaunay lemma makes local ⇒
//! global), positive orientation of every tet, mutual adjacency, the
//! Euler-characteristic ball check, and exact convexity of the boundary
//! hull. Degenerate inputs (grids: massively cospherical/coplanar
//! configurations) complete correctly BECAUSE the predicates are exact —
//! cospherical ties resolve deterministically (`Zero` = not in
//! conflict), so identical input bytes give identical meshes (P2).
//!
//! v1 kernel scope: sequential Bowyer–Watson with ghost tets (hull at
//! infinity), jump-and-walk location with BRIO locality hints, cavity
//! GROWTH repair for degenerate visibility, radius-edge quality
//! refinement by circumcenter insertion, sliver exudation, and
//! deterministic parallel domain coloring (read-parallel rounds,
//! canonical application — bitwise thread-count-invariant).
//! Constrained boundary recovery (PLC conformity) and full-Ruppert
//! quality remain successor scope — recorded as CONTRACT no-claims,
//! not silently absent.

mod adaptivity;
mod delaunay;
mod exude;
#[cfg(feature = "frontier-hexmesh")]
pub mod hexdom;
mod marked_tet;
/// Actual tetrahedron/Cartesian-cell intersections and volume moments.
pub mod overlap;
mod parallel;
/// Exact-sign constrained planar outlines, hole carving and quality refinement.
pub mod planar;
mod recovery;
mod refine;
mod remesh;
mod rounded_cylinder;
/// Parametric bars and extruded outlines as closed PLCs with exact surfaces.
pub mod solid_parts;
/// Deterministic quadratic boxes and variable-depth mapped profile extrusions.
pub mod structured_hex;
/// Boundary-frozen tet quality improvement (smoothing and 2-3/3-2 flips).
pub mod tet_improve;
mod tet_refinement;
mod uniform;
mod volumetric;

pub use adaptivity::{
    ADAPTIVITY_RECEIPT_SCHEMA_V1, AdaptivityAction, AdaptivityEffects, AdaptivityError,
    AdaptivityReceipt, AdaptivityReceiptAuthority, AdaptivityTrigger, BalanceStatus,
    CONSERVATIVE_REMAP_REPORT_SCHEMA_V1, ConservativeRemapError, ConservativeRemapOutcome,
    ConservativeRemapReport, LineageRecordId, MAX_REMAP_AUXILIARY_BYTES, MAX_REMAP_CONTRIBUTIONS,
    MAX_REMAP_SOURCE_CELLS, MAX_REMAP_SOURCE_COVERAGE_TOLERANCE, MAX_REMAP_TARGET_CELLS,
    MeshStateId, QoiBoundSnapshot, QoiBoundTrend, QoiEvidenceId, QoiId, RemapAccounting,
    RemapContribution, RemapEvidenceId, RemapInvariantId, TopologyLineage, conservative_cell_remap,
};
pub use delaunay::{AuditReport, DelaunayStats, GHOST, MeshError, Tetrahedralization, delaunay};
pub use exude::{ExudeOptions, ExudeStats, exude};
pub use marked_tet::MarkedTetRefinement;
pub use parallel::{ColoredStats, delaunay_colored, delaunay_colored_reversed};
pub use recovery::{
    Correspondence, FacetCorrespondence, FacetRecoveryStats, PolygonalFacet, RecoveryOptions,
    RecoveryStats, recover_facets, recover_facets_with_points, recover_polygonal_facets,
    recover_polygonal_facets_with_points, recover_segments,
};
pub use refine::{RefineOptions, RefineStats, refine};
pub use remesh::{MetricField, RemeshOptions, RemeshStats, UniformMetric, remesh};
pub use rounded_cylinder::{
    BoundaryPanelMesh, RoundedCylinderMeshError, RoundedCylinderMeshSpec, RoundedCylinderTetMesh,
    rounded_cylinder_tet_mesh,
};
pub use tet_refinement::{TetRefinement, TetRefinementError, TetRefinementLimits};
pub use volumetric::{
    AdmittedPlc, AuditedLabeledTetComplex, ConstraintRecoveredPlc, FlatTetRepair,
    LabeledTetComplex, MatchedFaces, QualityCensus, RecoveryEvidence, RefinementEvidence,
    RefinementOptions, RegionId, RegionKind, RegionSpec, UnverifiedPlc, VolumeConservationWitness,
    VolumeMethod, VolumetricError, VolumetricPolicy, WholeWalls, box_triangles, box_vertices,
    match_joined_faces, volumetricize,
};

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_stamped() {
        assert!(!super::VERSION.is_empty());
    }
}
