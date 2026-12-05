//! Runtime dispatch for the compensated arithmetic in one reciprocal Gram tile.

#![allow(unsafe_code)] // Registered CPU-feature boundary. See SAFETY.md.

use super::{C64, Wave};
use core::ops::Range;

pub(super) fn accumulate_tile(
    rows: &mut [C64],
    width: usize,
    first_row: usize,
    columns: Range<usize>,
    waves: &[Wave],
    scales: &[f64],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: The runtime check established FMA support on this host.
        unsafe { accumulate_tile_fma(rows, width, first_row, columns, waves, scales) };
        return;
    }
    accumulate_tile_body(rows, width, first_row, columns, waves, scales);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn accumulate_tile_fma(
    rows: &mut [C64],
    width: usize,
    first_row: usize,
    columns: Range<usize>,
    waves: &[Wave],
    scales: &[f64],
) {
    accumulate_tile_body(rows, width, first_row, columns, waves, scales);
}

#[inline(always)]
fn accumulate_tile_body(
    rows: &mut [C64],
    width: usize,
    first_row: usize,
    columns: Range<usize>,
    waves: &[Wave],
    scales: &[f64],
) {
    for (wave, &scale) in waves.iter().zip(scales) {
        let coefficients = &wave.coefficients;
        for (offset, row) in rows.chunks_exact_mut(width).enumerate() {
            let i = first_row + offset;
            let active = columns.start.max(i)..columns.end;
            let ci = coefficients[i].conj();
            for (entry, &cj) in row[active.clone()].iter_mut().zip(&coefficients[active]) {
                entry.im += scale * (ci * cj).re;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_tile_matches_portable_bits() {
        let coefficients = [
            C64::new(0.1, -0.3),
            C64::new(0.3, 0.1),
            C64::new(-0.0, 0.0),
            C64::new(f64::from_bits(1), -1.0),
            C64::new(1.000_000_000_000_000_2, 1.0),
        ];
        let waves = [
            Wave {
                weight: 1.0,
                coefficients: coefficients.to_vec(),
            },
            Wave {
                weight: 0.7,
                coefficients: coefficients.iter().rev().copied().collect(),
            },
        ];
        let width = coefficients.len();
        let seed = C64::new(-0.0, -0.0);
        let scales = [0.3, 0.117];
        for (first_row, columns) in [(0, 0..3), (0, 3..5), (2, 2..5)] {
            let mut portable = vec![seed; 2 * width];
            let mut dispatched = portable.clone();
            accumulate_tile_body(
                &mut portable,
                width,
                first_row,
                columns.clone(),
                &waves,
                &scales,
            );
            accumulate_tile(&mut dispatched, width, first_row, columns, &waves, &scales);
            for (expected, actual) in portable.iter().zip(dispatched) {
                assert_eq!(actual.re.to_bits(), expected.re.to_bits());
                assert_eq!(actual.im.to_bits(), expected.im.to_bits());
            }
        }
    }
}
