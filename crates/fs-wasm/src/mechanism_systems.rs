//! Browser (WASM) bindings over FrankenSim's generic dynamic mechanism families
//! in `fs_system::mechanisms`.
//!
//! Consolidates five legacy single-machine browser crates (`fs-goddard-wasm`,
//! `fs-howe-wasm`, `fs-otis-wasm`, `fs-otto-wasm`, `fs-roomba-wasm`) into
//! FrankenSim's single generic `fs-wasm` browser surface while keeping all
//! physical Components and `fs_system::Ledger` conservation in `fs-system`.

/// Rotary flywheel/belt drive, cam-driven reciprocating actuator, and shuttle boundary.
pub mod cam_shuttle;
/// Ideal-gas Wiebe-combustion four-stroke cylinder + slider-crank flywheel boundary.
pub mod four_stroke;
/// Winding drum, compliant rope, leaf-spring pawl, rail platform, and rack-arrest boundary.
pub mod hoist_arrest;
/// Choked de Laval nozzle thruster + variable-mass vertical atmospheric airframe boundary.
pub mod nozzle_rocket;
/// Differential-drive wheel traction, 3-DOF planar rigid chassis, and bumper-wall boundary.
pub mod planar_rover;
