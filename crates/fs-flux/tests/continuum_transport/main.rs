//! Consolidated `fs-flux` continuum transport and material-flow integration tests (bead 3gc12.10.2).
#![cfg(feature = "continuum")]

#[path = "../ale_gcl.rs"]
mod ale_gcl;
#[path = "../conservative_density_momentum.rs"]
mod conservative_density_momentum;
#[path = "../density_momentum.rs"]
mod density_momentum;
#[path = "../density_transport.rs"]
mod density_transport;
#[cfg(feature = "capillary")]
#[path = "../material_capillary.rs"]
mod material_capillary;
#[path = "../material_flow.rs"]
mod material_flow;
