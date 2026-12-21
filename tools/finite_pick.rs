//! Original standalone tool entry point. The contact law and its tests live
//! with the other unilateral contact laws, also used by the live solver.
#[path = "../crates/fs-tribo/src/flexural_detent.rs"]
mod flexural_detent;
pub use flexural_detent::{Contact, Leaf};
