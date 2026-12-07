//! Importable musical instrument engine library modules moved out of
//! `crates/fs-couple/examples/` (bead `frankensim-rc-1109-root-3gc12.10.1`).
//!
//! No physics, discretization, or arithmetic order is changed relative to the
//! original examples; the `fs-couple` example binaries stay thin CLI entry
//! points delegating directly to [`kettle::run_cli`] and [`bar_strike::run_cli`].

#![deny(unsafe_code)]
#![allow(missing_docs)]

pub mod bar_strike;
pub mod breath_noise;
pub mod kettle;
pub mod mutes;
pub mod room;
pub mod valve_port;
