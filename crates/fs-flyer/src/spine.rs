//! 6-DOF rigid-body spine re-exported from [`fs_mbd::rigid_spine`],
//! attaching aircraft-specific propulsion coupling under [`rotors::propulsion`].

pub use fs_mbd::rigid_spine::{
    Loads, MAX_DT_S, MAX_STEPS, MIN_DT_S, RigidBody, SixDofState, TICK_DIGEST_DOMAIN, TICK_HZ,
    admit_and_canonicalize_state, admitted_state_and_rotation, advance, step, tick_digest,
};

/// Rigid-body rotors (re-exported from `fs_mbd::rigid_spine::rotors`) plus aircraft propulsion.
#[path = "spine/rotors.rs"]
pub mod rotors;
