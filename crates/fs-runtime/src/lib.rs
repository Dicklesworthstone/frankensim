//! Generic runtime binding over the FrankenSim composition kernel
//! (`frankensim-rc-1109-root-3gc12.11.9`).

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod acoustic;

/// Native CPU `BatchRunner` with dual allocation modes, `step2` continuation,
/// shallow-copy `Arc<[T]>` assets, modulo broadcasting, `Mixed-3` heterogeneous
/// batches, auto-derived `set_const` domain randomization, divergence
/// quarantine, global burst contact pool, and `Cx` cancellation.
pub mod batch;
pub mod descriptor;
mod draft;
/// Browser-neutral landfill scene bindings and fixed-step clocks.
#[cfg(feature = "landfill")]
pub mod landfill;
pub mod live_source;
#[cfg(feature = "performance")]
mod performance;
mod probes;
/// Three-level GPU (`f32`) ↔ CPU (`f64`) physics referee parity harness
/// (stage-by-stage isolation, stiff-actuator & CRB parallel-axis conditioning bounds,
/// order-insensitive contact matching, and `f32` shadow-rollout verdicts; Round-2 M1).
#[cfg(feature = "robotics-world")]
pub mod parity;
/// Delayed, multi-rate robotics sensor bank wiring over `fs-control` history rings.
#[path = "runtime/robotics_sensors.rs"]
pub mod robotics_sensors;
/// Unified multi-robot / multi-prop simulation world facade (`sap`, `dispatch`,
/// `discrete_metric`, `primal_proximal`, `sleep`, `sensors`, split peer substep;
/// feature `robotics-world`, bead `frankensim-lhv7v.6`).
#[cfg(feature = "robotics-world")]
pub mod robotics_world;
/// Persistent worker-pool parallel runner over heterogeneous [`robotics_world::RoboticsWorld`]
/// instances (feature `robotics-world`, bead `frankensim-lhv7v.6`).
#[cfg(feature = "robotics-world")]
pub mod robotics_world_batch;
/// End-to-end MJCF/URDF loader bridging `fs-mbd-material::robot_import` directly
/// into a live [`robotics_world::RoboticsWorld`] with sensors, actuators, tendons,
/// equalities, `<pair>` overrides, `<exclude>` filters, and keyframes
/// (opt-in feature `robotics-import`).
#[cfg(feature = "robotics-import")]
pub mod robotics_import;
/// Persistent worker-pool parallel RL rollout runner over [`robotics_import::LoadedRoboticsScene`]
/// instances with shared `Arc` mesh/hull assets, fused step+observe, and targeted subset resets
/// (opt-in feature `robotics-import`).
#[cfg(feature = "robotics-import")]
pub mod robotics_scene_batch;
/// Trajectory-level system identification over [`robotics_import::LoadedRoboticsScene`]
/// wiring `fs-opt::sysid` (box-LM, Huber/Cauchy, delay windows, CIs) and Rucker–Wensing
/// `LogCholeskyInertia` directly onto live rollouts (opt-in feature `robotics-sysid`).
#[cfg(feature = "robotics-sysid")]
pub mod robotics_sysid;
/// Mixed 2D shell + 3D hyperelastic tetrahedral `<flexcomp>` deformables coupled with
/// [`robotics_import::LoadedRoboticsScene`] rigid, mocap, and static geoms via K6
/// metric-carried passive contact and two-way reaction wrenches (opt-in feature `robotics-flex`).
#[cfg(feature = "robotics-flex")]
pub mod robotics_flex;
/// Persistent worker-pool parallel RL & VLA rollout executor over
/// [`robotics_flex::LoadedFlexRoboticsScene`] environments with shared `Arc` rigid assets,
/// fused mocap+control+observe+deformable-camera steps, targeted subset resets, and 0-ULP
/// parity across worker counts (opt-in feature `robotics-flex`).
#[cfg(feature = "robotics-flex")]
pub mod robotics_flex_batch;
mod runtime;
/// Frontier `[F]` octree-SDF vertex `TactileTaxelSensor` and spherical
/// `TouchGridSensor` (opt-in feature `tactile-sensors`, bead `k6d9k.37`).
#[cfg(feature = "tactile-sensors")]
pub mod tactile;

pub use descriptor::{
    InputDescriptor, ProbeDescriptor, RuntimeRefusal, SNAPSHOT_DESCRIPTOR_SCHEMA,
    SnapshotDescriptor, inputs_to_json,
};
pub use acoustic::AcousticInputSpec;
pub use fs_control::history::{HistoryBuffer, HistoryChannelSpec, HistoryInterp, HistoryPosition};
pub use fs_fsim::{MAX_PACKS, UNIT_DIMS, dims_to_unit};
pub use fs_system::{BlockPrecision, EventSetConfig, FidelitySelectionPolicy};
pub use live_source::{LiveInputSpec, LiveSource, RUNTIME_INPUT_FAMILY};
#[cfg(feature = "performance")]
pub use performance::PluckedBank;
pub use runtime::{
    AssemblyRuntime, CustomProbeFn, InputBinding, ProbeBinding, RuntimeCheckpoint, RuntimeConfig,
};
