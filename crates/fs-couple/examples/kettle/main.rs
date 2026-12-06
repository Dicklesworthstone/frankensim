//! Thin CLI wrapper for the `kettle` timpani engine library module
//! relocated to `crates/fs-instruments/src/kettle.rs` (bead `3gc12.10.1`).
//!
//! `cargo run --release -p fs-couple --example kettle -- instrument.fsk 4096`

fn main() -> Result<(), Box<dyn std::error::Error>> {
    fs_instruments::kettle::run_cli(std::env::args().skip(1).collect())
}
