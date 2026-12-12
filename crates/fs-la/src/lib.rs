//! fs-la — Dense linear algebra: GEMM, batched small dense, factorizations, eigensolvers.
//!
//! Layer: L1. See CONTRACT.md for invariants, error model, determinism
//! class, cancellation behavior, and no-claim boundaries. This crate is part
//! of the FrankenSim workspace; the layer dependency direction is enforced by
//! `cargo run -p xtask -- check-all`.

pub mod batched;
/// Band-plus-dense-border symmetric positive-definite Cholesky factorization.
pub mod band_chol;
/// Sparse-tile reverse block Cholesky and augmented-border fused factorize+solve kernels.
pub mod block_cholesky;
pub mod batched_f32;
pub mod canonical_check;
pub mod canonical_qr;
pub mod canonical_tree;
pub mod canonical_tree_gauge;
/// Incremental dense forward `L * L^T +/- x * x^T` rank-1 Cholesky updates.
pub mod chol_update;
/// Positive acyclic population evolution and integrated transformation counts.
pub mod decay;
pub mod eigen;
pub mod eigen_complex;
pub mod factor;
pub mod gemm;
pub mod mixed;
pub mod nonlinear_eig;
/// 3×3 polar `SO(3)` rotation extraction and right-handed symmetric eigendecomposition.
pub mod polar3;
/// Prepared force residues and analytic parameter tangents of resolved poles.
pub mod pole_response;
pub mod rand_nla;
/// Reusable dense solves for repeated small nonlinear systems.
pub mod prepared_lu;
/// Admitted physical subspaces and work-conjugate operator projections.
pub mod subspace;
pub use prepared_lu::{LuWorkspace, LuWorkspaceError};
/// Reusable linear-work structured solves with adjacent partial pivoting.
pub mod tridiagonal;

pub use gemm::{
    GEMM_BUILD_FINGERPRINT, GEMM_DEPGRAPH_RECEIPT, GEMM_DEPGRAPH_RECEIPT_DIGEST,
    GEMM_DEPGRAPH_RECEIPT_DOMAIN, GEMM_GRAPH_EVIDENCE, GEMM_GRAPH_EVIDENCE_KIND,
    GEMM_IMPLEMENTATION_VERSION, GEMM_MAX_FMAS_BETWEEN_POLLS, GEMM_PANEL_RUN_DOMAIN,
    GEMM_SCALAR_SEMANTICS_VERSION, GemmCancelled, GemmGraphEvidence, GemmGraphEvidenceClass,
    GemmMemoryEnvelope, GemmMemoryReport, GemmRunError, GemmScalar, GemmShapeError,
    Trans, gemm_build_identity, gemm_execution_tier, gemm_f32, gemm_f64, gemm_f64_op,
    gemm_f64_parallel, gemm_f64_parallel_with, gemm_f64_parallel_with_cancel,
    gemm_f64_parallel_with_pool, gemm_f64_parallel_with_pool_budgeted,
    gemm_f64_parallel_with_pool_declared, gemm_graph_evidence, gemm_mixed, gemm_panel_run_id,
    gemm_scalar_checked, gemm_tuning_is_effective,
};

/// Crate version, re-exported for provenance stamping (the Five Explicits'
/// "versions" pillar reaches down to individual crates).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_stamped() {
        assert!(!super::VERSION.is_empty());
    }
}
