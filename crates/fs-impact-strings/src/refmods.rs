//! Shared span, substrate and exciter descriptions used by the live and
//! offline engines. The mechanical laws for fiber contact, creep and the
//! flexible drive link are independent public fs-couple modules.
//!
//! * the 88-key RT-0425 string scale and per-key hammer cards (`steinway_scale`),
//! * the stiff-string partial law and strike projection (`geometry::Course`),
//! * the Model D soundboard reconstruction and its FE eigen-solve
//!   (`steinway_d`, `board_geometry`),
//! * the energy-discrete WoolFelt contact adapter (`felt`),
//! * the felt pack's per-key hammers, Stulov's 88 measured Abel hammers (`hammer_felt`),
//! * the Prony creep realization (`relaxation`) and the geometry-derived
//!   hammer shank (`shank`),
//! * the reference string/board bank (`linear`), used here for its
//!   `BoardMode` type and, natively, as the validation oracle.
//!
//! The reference `engine.rs` (the complete `Instrument`) is NOT part of the
//! live path: measured at 48 kHz x 1 substep it costs about 22 ns per string
//! mode per step, i.e. roughly 450 string modes at real time natively.
#![allow(dead_code, unused_imports, clippy::all)]

#[path = "../../fs-couple/blocks/impact_strings/geometry.rs"]
pub mod geometry;
#[path = "../../fs-couple/blocks/impact_strings/course_cards.rs"]
pub mod course_cards;
pub use course_cards as steinway_scale;
#[path = "../../fs-couple/blocks/impact_strings/stretch_tuning.rs"]
pub mod stretch_tuning;
#[path = "../../fs-couple/blocks/impact_strings/linear.rs"]
pub mod linear;
#[path = "../../fs-couple/blocks/impact_strings/board_geometry.rs"]
pub mod board_geometry;
#[path = "../../fs-couple/blocks/impact_strings/ribbed_panel.rs"]
pub mod ribbed_panel;
pub use ribbed_panel as steinway_d;
pub use fs_couple::{fiber_pad as felt, fiber_pad::relaxation, flexure_link as shank};
#[path = "../../fs-couple/blocks/impact_strings/hammer_felt.rs"]
pub mod hammer_felt;
/// The complete offline reference engine (`Instrument`). Native only: it is
/// the validation oracle of `examples/validate.rs`, never the live path.
#[cfg(not(target_arch = "wasm32"))]
#[path = "../../fs-couple/blocks/impact_strings/engine.rs"]
pub mod engine;
#[cfg(not(target_arch = "wasm32"))]
#[path = "../../fs-couple/blocks/impact_strings/hammer_materials.rs"]
pub mod hammer_materials;

/// Per-partial intrinsic string-loss coefficients of a prepared reference bank
/// (`pub(super)` in `linear.rs`, hence this accessor lives in its parent
/// module). The live kernel takes them from the bank instead of restating the
/// authored loss card.
pub fn bank_string_losses(bank: &linear::Bank) -> (&[linear::string_damping::ModeLoss], &[f64]) {
    (&bank.string_loss.modes, &bank.string_loss.endpoint_drag)
}
