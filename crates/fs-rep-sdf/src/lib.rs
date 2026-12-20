//! fs-rep-sdf — signed-distance-field charts (plan §7.2). Layer: L2.
//!
//! Four representations, one honesty discipline:
//! - [`TiledSdf`] — dense Morton-tiled grids (fs-substrate fields), f32
//!   STORAGE / f64 EVALUATION, C¹ triquadratic B-spline reconstruction
//!   (shape optimization differentiates through samples), a CONSTRUCTED
//!   error enclosure, MEASURED eikonal statistics, and sphere-traced
//!   raycasts that respect the chart's own bounds;
//! - [`VdbGrid`] — FrankenVDB, the in-house sparse hierarchical tile tree
//!   (root map → 32³ internal → 8³ bitmasked leaves): the shared spatial
//!   substrate LBM lattices, CutFEM background grids, and voxel charts
//!   sit on, with deterministic iteration and measured footprint stats;
//! - [`FlatVdbGrid`] — compiled flat 8³ sparse tile companion to [`VdbGrid`]
//!   with canonical `(z, y, x)` tile storage, precomputed 6-neighbor tile
//!   indirection, O(1) open-addressed fingerprint lookups, leaf-boundary-split
//!   mass-conserving compact quartic splatting ([`splat_quartic_conserving`]),
//!   and 2-level hierarchy memory-budget tracking ([`VdbBudgetTracker`]);
//! - [`NarrowBand`] — band-limited level sets on the VDB for level-set
//!   evolution (advect + reinitialize + rebuild, drift measured);
//! - [`AdaptiveSdf`] — octree with per-cell trilinear fits, refined where
//!   probe residuals exceed tolerance (Estimate-grade error, ledgered).
//!
//! Everything implements (or serves) fs-geom's [`fs_geom::Chart`], so the
//! agreement checker and conversion receipts apply unchanged.

mod adaptive;
mod band;
mod dense;
/// Compiled flat 8³ sparse tile grid, leaf-boundary-split conserving compact
/// quartic splatting, and FrankenVDB / flat-grid memory-budget accounting.
pub mod flat_vdb;
/// Crack-free `C^0` angle-weighted-pseudonormal octree SDF and triangle BVH
/// (bead `frankensim-mujoco-robotics-k6d9k.41`).
pub mod octree_sdf;
mod vdb;

pub use adaptive::{ADAPTIVE_MAX_NODES, AdaptiveSdf, AdaptiveStats};
pub use band::{
    BandStats, NARROW_BAND_MAX_SAMPLES_PER_AXIS, NARROW_BAND_MAX_SCAN_SAMPLES, NarrowBand,
};
pub use dense::{
    DENSE_MAX_SAMPLES_PER_AXIS, EikonalStats, SdfBuildError, TILED_SDF_ARTIFACT_SCHEMA_V1, TiledSdf,
};
pub use flat_vdb::{
    FLAT_VDB_MASK_WORDS, FLAT_VDB_TILE_DIM, FLAT_VDB_TILE_LOG2, FLAT_VDB_TILE_VOLUME, Face6,
    FlatVdbError, FlatVdbGrid, FlatVdbStats, FlatVdbTile, MAX_FLAT_VDB_TILES, MAX_SPLAT_GRID_COORD,
    SplatParticle, SplatReport, TILE_ABSENT, TileStencil6, VDB_INTERNAL_DIM,
    VDB_INTERNAL_VOXEL_SHIFT, VDB_INTERNAL_VOXEL_SPAN, VdbBudgetError, VdbBudgetTracker,
    flat_lookup_slots, is_tile_aligned, local_voxel_index, splat_quartic_conserving,
    splat_quartic_into_existing, splat_quartic_weights_1d, stencil_27_index, tile_fingerprint,
    tile_key_zyx, tile_origin_of, vdb_internal_key,
};
pub use octree_sdf::{
    ClosestFeature, ClosestTriangleHit, OCTREE_SDF_DEFAULT_EXTERIOR_FD_EPS,
    OCTREE_SDF_DEFAULT_MAX_DEPTH, OCTREE_SDF_DEFAULT_MAX_NODES, OCTREE_SDF_DEFAULT_PADDING_FACTOR,
    OCTREE_SDF_MAX_ALLOWED_DEPTH, OCTREE_SDF_MIN_HALF_EXTENT, OctreeSdf, OctreeSdfConfig,
    OctreeSdfError, OctreeSdfNode, OctreeSdfStats, TriangleBvh, TriangleBvhNode,
};
pub use vdb::{VdbGrid, VdbStats};

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_stamped() {
        assert!(!super::VERSION.is_empty());
    }
}
