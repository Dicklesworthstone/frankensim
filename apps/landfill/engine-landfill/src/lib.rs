//! Browser bindings for the typed landfill runtime.
//!
//! The page supplies the job, geometry, commands and elapsed time. See the
//! app README for the estimates and the limits of each model.

pub mod compactor;
pub mod flare;
pub mod gulls;
pub mod trees;
pub mod unload;
#[cfg(target_arch = "wasm32")]
mod web;

pub use fs_runtime::landfill::flank;
