//! Partitioned integrator and time-scale certificate re-exported from
//! [`fs_mbd::partitioned`], attaching lifting-surface aerodynamics under
//! [`articulated::aerodynamics`].

pub use fs_mbd::partitioned::{
    HingeParams, IntegratorClass, MAX_CERT_STATES, MAX_EXPLICIT_RATIO, MemoryState,
    PartitionedState, TimeScaleCertificate, TimeScaleEntry, certify, coupled,
    hinge_implicit_midpoint, partitioned_step,
};

/// Shared native articulated dry and fluid inertia (re-exported from `fs_mbd`)
/// plus aircraft lifting-surface aerodynamics.
#[path = "partitioned/articulated.rs"]
pub mod articulated;
