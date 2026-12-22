//! CLI entry point for profile-driven struck church bell synthesis (bead `.29.58`).
//!
//! `cargo run --release -p fs-instruments --bin bell_strike -- data/instruments/descriptions/bell/taylor-d5-1983.bell OUT_DIR`

fn main() -> Result<(), Box<dyn std::error::Error>> {
    fs_instruments::bell_strike::run_cli(std::env::args().skip(1).collect())
}
