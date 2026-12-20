//! Solve a shell assembly with force locations supplied by its table.
#[path = "shell_body_modes/analysis.rs"]
mod analysis;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    analysis::run(std::env::args().collect(), None)
}
