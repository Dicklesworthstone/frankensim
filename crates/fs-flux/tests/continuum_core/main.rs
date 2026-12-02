//! Consolidated `fs-flux` continuum core integration tests (bead 3gc12.10.2).
#![cfg(feature = "continuum")]

#[path = "../adjoint.rs"]
mod adjoint;
#[path = "../battery.rs"]
mod battery;
#[path = "../brinkman.rs"]
mod brinkman;
#[path = "../coriolis.rs"]
mod coriolis;
#[path = "../face_transport.rs"]
mod face_transport;
#[path = "../gas_film.rs"]
mod gas_film;
#[path = "../parallel_assembly.rs"]
mod parallel_assembly;
#[path = "../reduced_aero.rs"]
mod reduced_aero;
#[path = "../stokes_boundary.rs"]
mod stokes_boundary;
#[path = "../vorticity.rs"]
mod vorticity;
