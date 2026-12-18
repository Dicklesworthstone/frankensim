//! First-class `fs-ports::component::Component` wrappers for Layer-L3
//! [`fs_kinematics`] linkages/cams and [`fs_machine`] rotating-machinery
//! diagnostics stepped atomically on [`crate::System`] with full
//! [`crate::Ledger`] First- and Second-Law conservation accounting
//! (bead `frankensim-rc-1109-root-3gc12.28.7`).

#![deny(unsafe_code)]
#![warn(missing_docs)]

/// Lossless power-preserving kinematic transmission Components (`PlanarFourBarTransmission`,
/// `CamFollowerTransmission`) backed directly by [`fs_kinematics`].
pub mod kinematics_linkage;

/// Fail-closed rotating-machinery envelope monitor and order-excitation diagnostics
/// Component (`RotatingMachineMonitor`) backed directly by [`fs_machine`].
pub mod machine_diagnostics;

pub use kinematics_linkage::{
    CamFollowerState, CamFollowerTransmission, DEFAULT_MIN_TRANSMISSION_SIN, FourBarLinkageState,
    KinematicsComponentError, PlanarFourBarTransmission,
};
pub use machine_diagnostics::{
    MachineDiagnosticsBundle, MachineMonitorError, MachineMonitorState, RotatingMachineMonitor,
};
