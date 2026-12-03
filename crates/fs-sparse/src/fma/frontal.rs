//! Portable safe frontal rank-one and batched update kernels and their unit tests.
//!
//! Split out of `fma/mod.rs` so the x86 `#[target_feature]` capsule stays well below the
//! 300-line `xtask check-unsafe` cap while keeping `#[inline(always)]` bodies identical.
#![forbid(unsafe_code)]

#[inline(always)]
fn next_lower_column<const PACKED: bool>(
    words: &mut [f64],
    width: usize,
    column: usize,
) -> (&mut [f64], &mut [f64]) {
    if PACKED {
        words.split_at_mut(width - column)
    } else {
        let (head, tail) = words.split_at_mut(width);
        (&mut head[column..], tail)
    }
}

#[inline(always)]
pub(super) fn front_rank_one<const PACKED: bool>(
    mut trailing: &mut [f64],
    multipliers: &[f64],
    first: usize,
    diagonal: f64,
) {
    let width = multipliers.len();
    let mut index = first;
    while !trailing.is_empty() {
        let (column, rest) = next_lower_column::<PACKED>(trailing, width, index);
        trailing = rest;
        let coefficient = diagonal * multipliers[index];
        for (value, &multiplier) in column.iter_mut().zip(&multipliers[index..]) {
            *value -= multiplier * coefficient;
        }
        index += 1;
    }
}

#[inline(always)]
pub(super) fn front_rank_block<const PACKED: bool>(
    mut trailing: &mut [f64],
    pivots: &[f64],
    width: usize,
    first_pivot: usize,
    first_column: usize,
    column_count: usize,
) {
    const TILE_COLUMNS: usize = 8;
    const TILE_ROWS: usize = 256;
    const GROUP: usize = 4;
    let group_words = GROUP * width;
    let (groups, remainder) = pivots.split_at(pivots.len() / group_words * group_words);
    let last_column = first_column + column_count;
    for column_start in (first_column..last_column).step_by(TILE_COLUMNS) {
        let column_end = (column_start + TILE_COLUMNS).min(last_column);
        let count = column_end - column_start;
        let tile_words = if PACKED {
            count * (width - column_start) - count * (count - 1) / 2
        } else {
            count * width
        };
        let (columns, rest) = trailing.split_at_mut(tile_words);
        trailing = rest;
        for row_start in (column_start..width).step_by(TILE_ROWS) {
            let row_end = (row_start + TILE_ROWS).min(width);
            for (offset, group) in groups.chunks_exact(group_words).enumerate() {
                let index = first_pivot + offset * GROUP;
                let (a, rest) = group.split_at(width);
                let (b, rest) = rest.split_at(width);
                let (c, d) = rest.split_at(width);
                let mut remaining = &mut *columns;
                for j in column_start..column_end {
                    let (column, rest) = next_lower_column::<PACKED>(remaining, width, j);
                    remaining = rest;
                    let row = row_start.max(j);
                    let ca = a[index] * a[j];
                    let cb = b[index + 1] * b[j];
                    let cc = c[index + 2] * c[j];
                    let cd = d[index + 3] * d[j];
                    for ((((value, &la), &lb), &lc), &ld) in column[row - j..row_end - j]
                        .iter_mut()
                        .zip(&a[row..row_end])
                        .zip(&b[row..row_end])
                        .zip(&c[row..row_end])
                        .zip(&d[row..row_end])
                    {
                        let v = *value - la * ca;
                        let v = v - lb * cb;
                        let v = v - lc * cc;
                        *value = v - ld * cd;
                    }
                }
            }
            let tail_start = first_pivot + groups.len() / width;
            for (index, pivot) in (tail_start..).zip(remainder.chunks_exact(width)) {
                let diagonal = pivot[index];
                let mut remaining = &mut *columns;
                for j in column_start..column_end {
                    let (column, rest) = next_lower_column::<PACKED>(remaining, width, j);
                    remaining = rest;
                    let row = row_start.max(j);
                    let coefficient = diagonal * pivot[j];
                    for (value, &multiplier) in column[row - j..row_end - j]
                        .iter_mut()
                        .zip(&pivot[row..row_end])
                    {
                        *value -= multiplier * coefficient;
                    }
                }
            }
        }
    }
    debug_assert!(trailing.is_empty());
}

#[cfg(test)]
mod frontal_tests {
    use super::front_rank_one;
    use super::super::{front_rank_block_dispatch, front_rank_one_dispatch};

    #[test]
    fn blocked_frontal_updates_match_sequential_pivots_bitwise() {
        let width = 65;
        let first_pivot = 2;
        let first_column = 27;
        let pivots: Vec<_> = (0..width * 19)
            .map(|i| ((i % 61) as f64 - 30.0) / 61.0)
            .collect();
        let mut blocked: Vec<_> = (0..width * (width - first_column))
            .map(|i| if i % 3 == 0 { -0.0 } else { 1.0 + f64::EPSILON })
            .collect();
        let mut sequential = blocked.clone();
        let packed_rows = |dense: &[f64]| {
            (first_column..)
                .zip(dense.chunks_exact(width))
                .flat_map(|(index, column)| column[index..].iter().map(|v| v.to_bits()))
                .collect::<Vec<_>>()
        };
        let mut packed: Vec<_> = packed_rows(&blocked)
            .into_iter()
            .map(f64::from_bits)
            .collect();
        for (index, column) in (first_pivot..).zip(pivots.chunks_exact(width)) {
            front_rank_one::<false>(&mut sequential, column, first_column, column[index]);
        }
        front_rank_block_dispatch::<false>(
            &mut blocked,
            &pivots,
            width,
            first_pivot,
            first_column,
            width - first_column,
        );
        front_rank_block_dispatch::<true>(
            &mut packed,
            &pivots,
            width,
            first_pivot,
            first_column,
            width - first_column,
        );
        assert_eq!(
            packed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            packed_rows(&sequential),
        );
        assert!(
            blocked
                .iter()
                .map(|v| v.to_bits())
                .eq(sequential.iter().map(|v| v.to_bits()))
        );
    }

    #[test]
    fn rank_one_dispatch_preserves_two_roundings_and_signed_zero() {
        let width = 21;
        let multipliers: Vec<_> = (0..width)
            .map(|index| match index % 4 {
                0 => -0.0,
                1 => 1.0 + f64::EPSILON,
                2 => -1.0,
                _ => 1.0 - f64::EPSILON,
            })
            .collect();
        for first in [1, 5, 6, width] {
            let mut portable: Vec<_> = (0..width * (width - first))
                .map(|index| if index % 3 == 0 { -0.0 } else { 1.0 })
                .collect();
            let mut dispatched = portable.clone();
            front_rank_one::<false>(&mut portable, &multipliers, first, 1.0 - f64::EPSILON);
            front_rank_one_dispatch::<false>(
                &mut dispatched,
                &multipliers,
                first,
                1.0 - f64::EPSILON,
            );
            assert!(
                portable
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(dispatched.iter().map(|value| value.to_bits())),
                "first trailing column {first}"
            );
        }
    }
}
