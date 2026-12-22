//! Both assemblies link the same time adapter. fs-biomech itself
//! remains usable without a dependency on a particular time solver.
#[path = "../../../fs-biomech/blocks/driven_lever.rs"]
mod driven_lever;
pub use driven_lever::{Motion, Samples, ease};
