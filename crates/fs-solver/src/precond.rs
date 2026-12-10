//! Sparse preconditioners built directly over assembled `fs-sparse` CSR matrices.

#![forbid(unsafe_code)]

/// Zero-extra-memory Eisenstat Symmetric Gauss--Seidel (SGS) preconditioner and PCG drivers.
pub mod eisenstat_sgs;
/// Hybrid rigid-tree block Cholesky + 3×3 deformable vertex-block Cholesky preconditioner (H2).
pub mod hybrid_rigid_block;
