//! CLI entry point for the declarative composable instrument-chain renderer
//! (`frankensim-rc-1109-root-3gc12.29.57`).

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(err) = fs_instruments::chain::run_cli(&args) {
        eprintln!("instrument_chain error: {err}");
        std::process::exit(1);
    }
}
