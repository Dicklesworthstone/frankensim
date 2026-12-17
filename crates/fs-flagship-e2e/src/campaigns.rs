//! Consolidated single-campaign verification and discovery suites.
//!
//! Consolidates 13 former standalone single-campaign `fs-*-e2e` crates into
//! `fs-flagship-e2e::campaigns` while keeping browser-exposed campaigns
//! wasm32-clean when `default-features = false`.

/// Consolidated from `fs-truss-e2e`.
pub mod truss;
/// Consolidated from `fs-flutter-e2e`.
pub mod flutter;
/// Consolidated from `fs-flowcert-e2e`.
pub mod flowcert;
/// Consolidated from `fs-grammar-e2e`.
pub mod grammar;
/// Consolidated from `fs-metamat-e2e`.
pub mod metamat;
/// Consolidated from `fs-neuroshape-e2e`.
pub mod neuroshape;
/// Consolidated from `fs-robustopt-e2e`.
pub mod robustopt;
/// Consolidated from `fs-schedule-e2e`.
pub mod schedule;
/// Consolidated from `fs-adaptbo-e2e`.
pub mod adaptbo;
/// Consolidated from `fs-selfknow-e2e`.
#[cfg(feature = "full-campaigns")]
pub mod selfknow;
/// Consolidated from `fs-epi-e2e`.
#[cfg(feature = "full-campaigns")]
pub mod epi;
/// Consolidated from `fs-thrust-e2e`.
#[cfg(feature = "full-campaigns")]
pub mod thrust;
/// Consolidated from `fs-flywheel-e2e`.
#[cfg(feature = "flywheel-e2e")]
pub mod flywheel;
