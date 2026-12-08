//! Sparse preconditioners built directly over assembled `fs-sparse` CSR matrices.

#![forbid(unsafe_code)]

/// Zero-extra-memory Eisenstat Symmetric Gauss--Seidel (SGS) preconditioner and PCG drivers.
pub mod eisenstat_sgs;
