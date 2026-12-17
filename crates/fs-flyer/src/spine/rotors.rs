//! Geared and passive rigid-body rotors re-exported from
//! [`fs_mbd::rigid_spine::rotors`], with aircraft propulsion coupling attached.

pub use fs_mbd::rigid_spine::rotors::*;
#[cfg(test)]
use fs_ga::Vec3;
#[cfg(test)]
use fs_math::det;

/// Coupled aircraft propeller propulsion over the geared and passive rotor spine.
#[path = "rotors/propulsion.rs"]
pub mod propulsion;
