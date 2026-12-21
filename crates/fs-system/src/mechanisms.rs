//! Generic multi-component dynamic mechanism families composed on [`crate::System`]
//! with [`crate::Ledger`] First- and Second-Law conservation accounting.
//!
//! Consolidated from five legacy single-machine browser crates (`fs-goddard-wasm`,
//! `fs-howe-wasm`, `fs-otis-wasm`, `fs-otto-wasm`, `fs-roomba-wasm`) so that every
//! reusable [`fs_ports::component::Component`] building block lives in `fs-system`
//! rather than inside single-patent wrapper crates:
//!
//! - [`nozzle_rocket`]: choked calorically-perfect de Laval nozzle thruster and
//!   variable-mass vertical atmospheric airframe with pad contact.
//! - [`cam_shuttle`]: rotary main-shaft flywheel/belt drive, cam-driven reciprocating
//!   actuator/take-up, and prismatic trough shuttle.
//! - [`hoist_arrest`]: winding drum, compliant hoist rope, spring-loaded pawl,
//!   guided rail platform, and toothed-rack arrest contact.
//! - [`four_stroke`]: ideal-gas Wiebe-combustion piston-cylinder cavity coupled to
//!   a slider-crank flywheel with bearing/brake dissipation.
//! - [`planar_rover`]: differential-drive wheel traction, 3-DOF planar rigid chassis,
//!   and unilateral viscoelastic bumper-obstacle contact.

/// Rotary flywheel/belt drive, cam-driven reciprocating actuator, and prismatic shuttle.
pub mod cam_shuttle;
/// Ideal-gas Wiebe-combustion cylinder coupled to a slider-crank flywheel.
pub mod four_stroke;
/// Winding drum, compliant tension rope, leaf-spring pawl, rail platform, and rack arrest.
pub mod hoist_arrest;
/// Choked de Laval nozzle thruster and variable-mass vertical atmospheric airframe.
pub mod nozzle_rocket;
/// Differential-drive wheel traction, 3-DOF planar rigid chassis, and bumper-wall contact.
pub mod planar_rover;

/// Articulated multi-link arm manipulation with unilateral gripper/object/obstacle contact.
#[cfg(feature = "locomotion-systems")]
pub mod articulated_arm;
/// 29-DoF bipedal humanoid locomotion with contact-patch ground reaction and terrain push recovery.
#[cfg(feature = "locomotion-systems")]
pub mod biped_locomotion;
#[cfg(feature = "locomotion-systems")]
mod joint_stops;
/// 6-DOF table/obstacle/object unilateral contact dynamics on `crate::System`.
#[cfg(feature = "locomotion-systems")]
pub mod table_contact;
