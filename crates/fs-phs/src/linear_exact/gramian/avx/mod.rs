#![allow(unsafe_code)]

//! Runtime-checked AVX leaf for the packed Gramian product.

use super::{Pass, PassTile, TILE_COLUMNS, TILE_ROWS};

pub(super) fn select_tile() -> Option<PassTile> {
    std::arch::is_x86_feature_detected!("avx").then_some(dispatch)
}

fn dispatch(pass: &Pass<'_>, out: &mut [f64], a: &[f64], panel: &[f64], column: usize) {
    // SAFETY: select_tile is the sole route to this private function and
    // returns it only when the CPU and operating system support AVX.
    unsafe { tile_avx(pass, out, a, panel, column) }
}

define_tile!(
    #[target_feature(enable = "avx")]
    tile_avx
);
