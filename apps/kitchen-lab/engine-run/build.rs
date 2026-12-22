//! Build-time generator for compact kitchen static tables (bead `frankensim-hzfis.17`).

#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;

#[allow(dead_code)]
#[path = "../../../crates/fs-cli/src/json_read.rs"]
mod json_read;

#[path = "../../../crates/fs-cli/kitchen_tables_build.rs"]
mod kitchen_tables_build;

fn main() {
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("engine-run sits three directories below repo root");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    kitchen_tables_build::generate_kitchen_tables(repo_root, &out_dir);
}
