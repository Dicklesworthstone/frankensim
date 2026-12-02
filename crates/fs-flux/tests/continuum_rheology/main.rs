//! Consolidated `fs-flux` continuum rheology, slip, and rigid-ALE integration tests (bead 3gc12.10.2).
#![cfg(feature = "continuum")]

#[path = "../mixed_rheology.rs"]
mod mixed_rheology;
#[path = "../navier_slip.rs"]
mod navier_slip;
#[path = "../rheology_linearization.rs"]
mod rheology_linearization;
#[path = "../rheology_newton.rs"]
mod rheology_newton;
#[path = "../rigid_ale.rs"]
mod rigid_ale;
