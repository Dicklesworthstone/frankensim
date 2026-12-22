//! fs-rep-mesh — mesh charts (plan §7.2). Layer: L2.
//!
//! - [`HalfEdgeMesh`]: manifold connectivity with boundary loops, a
//!   flip-edit core, and an invariant checker the property battery runs
//!   after every random edit;
//! - [`TetComplex`]: oriented volume elements whose signed incidence
//!   operators satisfy δδ = 0 EXACTLY (integer arithmetic) — the
//!   pre-FEEC sanity that makes fs-feec's exact sequences possible;
//! - [`TriComplex2`]: a genuine oriented 2-D complex with exact d1*d0,
//!   typed stable feature IDs, selected-side trace maps, and explicit planar
//!   or axisymmetric measure metadata;
//! - [`Soup`] + generalized winding numbers ([`winding_exact`],
//!   [`WindingOctree`]): robust inside/outside on broken input, with the
//!   dipole octree's error MEASURED against exact;
//! - [`MeshChart`]: BVH-accelerated point-triangle magnitude with a
//!   generalized-winding sign and Woop watertight raycasts; raw soup exposes
//!   `NoClaim`, no Lipschitz bound, and Estimate/NoClaim numerical evidence;
//! - [`repair`]: dedupe/degenerate/orientation/hole pipeline with
//!   structured receipts;
//! - [`dual_contour`] + [`bracket_certificate`]: bounded uniform-grid
//!   extraction and an `ExactDistance`-only, enclosure-backed whole-triangle
//!   proximity certificate with structured refusal/cancellation progress;
//! - [`shapes`]: the public mesh fixture vocabulary (cube, icosphere,
//!   deterministic corruption).

/// Certified outward-rounded hierarchical dipole solid-angle winding enclosures.
pub mod certified_winding;
mod chart;
mod complex;
mod contour;
mod convert;
/// Separate front/back-winding SAH+vEB+slab BVHs for two-sided thin sheets
/// preserving manifold edge valence `<= 2` (`frankensim-physika-uplift-root-0vyf4.2`).
pub mod dual_winding;
/// EFT expansion-fallback exact-volume watertight ray-triangle intersector and
/// quantized-BVH monotone decoded-extrema AABB inflation.
pub mod exact_ray;
mod halfedge;
mod polygon;
mod repair;
pub mod sah_bvh;
pub mod shapes;
/// Closed-shell decomposition and dihedral-angle splitting for multi-solid or
/// touching-shell polygon soups (`frankensim-a1etx`).
pub mod shells;
/// Bounded diffuse enclosure geometry with opaque visibility and explicit
/// sampling/projection diagnostics; estimates, not topology certificates.
pub mod view_factors;
/// KD-tree pruned anisotropic Voronoi pre-fracture, hierarchical padded-window
/// subdivision, exact half-space mesh clipping/subtraction, shared-area bonds,
/// and cross-cell `Corners` vertex sharing.
pub mod voronoi_cut;
mod winding;

pub use certified_winding::{
    CertifiedWindingBudget, CertifiedWindingStats, CertifiedWindingTree, IndeterminateReason,
    SignVerdict, atan2_full_plane_ivl, triangle_winding_enclosure,
};
pub use chart::{Bvh, MeshChart, point_triangle_distance, ray_triangle_watertight};
pub use complex::{
    HexComplex, Incidence, Metric2, Metric2Error, TetComplex, TraceEdge2, TraceMap2, TriComplex2,
    TriComplex2Error, TriComplex2LineageId, TriComplex2LineageSchema, TriFeatureId,
    TriFeatureSchema, tri_complex2_lineage_id,
};
pub use contour::{
    BracketCertificateError, BracketEvidenceIssue, BracketFailure, BracketGeometryStage,
    BracketReport, ContourArithmeticStage, ContourError, ContourSampleStage, DC_MAX_CELLS_PER_AXIS,
    DcOptions, DcStats, NoLipschitz, Placement, bracket_certificate, dual_contour,
    dual_contour_clipped,
};
pub use convert::{
    IncrementalMeshSdf, MESH_TO_SDF_CONVERSION_SCHEMA_V2, MeshQuality, MeshSdfError,
    assess_quality, mesh_soup_content_digest, mesh_to_sdf, mesh_to_sdf_policy_digest,
};
pub use dual_winding::{
    DegeneratePolicy, DualWindingError, DualWindingHit, DualWindingMeshBvh, EdgeValenceReport,
    Side, SideFilter,
};
pub use exact_ray::{
    ExactBvhHit, ExactHitKind, ExactTriangleHit, ScaledSignedVolume, encapsulate_decoded_extrema,
    encapsulate_decoded_extrema_per_leaf, ray_triangle_exact_volume,
    ray_triangle_exact_volume_classified, ray_triangle_exact_volume_strict_min,
    signed_volume_exact, signed_volume_exact_scaled, signed_volume_exact_sign,
};
pub use halfedge::{HalfEdge, HalfEdgeMesh, MeshBuildError, NO_FACE};
pub use polygon::{MAX_POLYGON_VERTICES, MAX_POLYGON_WORK, PolygonError, triangulate_polygon};
pub use repair::{RepairOutcome, RepairReceipt, repair};
pub use sah_bvh::{
    BvhBuildError, BvhFlatNode, BvhHit, BvhLayoutKind, BvhTraversalStats, BvhWithSlabs,
    DEFAULT_SAH_MAX_DEPTH, HARD_SAH_MAX_DEPTH, MAX_SAH_BINS, MIN_SAH_BINS,
    ORIENTED_SLAB_AXIS_DOT_MIN, ORIENTED_SLAB_LEAF_RATIO, ORIENTED_SLAB_MERGE_RATIO, OrientedSlab,
    SAH_MIN_TRIANGLES, SahBuildBudget, SahCostCertificate, SlabBvhError, SlabTraversalStats,
    aabb_surface_area, morton30_for_point,
};
pub use voronoi_cut::{
    ActiveCutPlane, Axis, ConvexCell, Corners, CutPlane, DEFAULT_AXIAL_METRIC_SCALE,
    DEFAULT_RADIAL_EXPONENT, DisconnectedPiecePolicy, FracturePattern, MAX_VORONOI_SITES,
    MIN_VORONOI_SITES, TaggedMesh, VOLUME_CONSERVATION_REL_TOL, VoronoiBond, VoronoiCutBudget,
    VoronoiCutConfig, VoronoiCutError, VoronoiCutReceipt, VoronoiCutResult, VoronoiPiece,
    VoronoiSites, build_voronoi_cell, clip_mesh_by_plane, split_mesh_by_plane,
    subtract_convex_polyhedron, voronoi_cut, voronoi_cut_tagged,
};
pub use shells::{
    NonManifoldEdgeDiagnostic, NonManifoldEdgeReason, ShellDecomposition,
    ShellDecompositionRefusal, decompose_closed_shells, signed_enclosed_volume,
};
pub use winding::{Soup, WindingOctree, triangle_winding, winding_exact};

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_stamped() {
        assert!(!super::VERSION.is_empty());
    }
}
