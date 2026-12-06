//! Thin CLI wrapper for the `bar_strike` struck-bar engine library module
//! relocated to `crates/fs-instruments/src/bar_strike.rs` (bead `3gc12.10.1`).
//!
//! `cargo run --release -p fs-couple --example bar_strike -- CARD.bar OUT_DIR`

fn main() -> Result<(), Box<dyn std::error::Error>> {
    fs_instruments::bar_strike::run_cli(std::env::args().skip(1).collect())
}
