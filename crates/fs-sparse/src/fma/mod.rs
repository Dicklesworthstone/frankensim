//! x86 FMA-codegen capsule for the CSR hot loops (bead nabk; the a55x
//! pattern): baseline x86-64 lowers every `f64::mul_add` in the spmv /
//! spmm reduction chains to a PER-ELEMENT libm `fma()` CALL (no
//! compile-time FMA) — the hazard class measured at 14–28x deficits on
//! the 5995WX across feec/batch-gemm/batch-lu. This capsule
//! re-compiles the SAME `#[inline(always)]` bodies under
//! `#[target_feature(enable = "avx2,fma")]`, where `mul_add` becomes a
//! native fused instruction. One correctly-rounded fused IEEE op per
//! element either way: BIT-IDENTICAL to the portable path (the crate's
//! cross-format bitwise suites gate it), and the reduction SHAPE —
//! ascending-column fused chain from +0.0 — is untouched: this is pure
//! codegen, never reordering. Registered capsule; SAFETY.md beside.
//! The frontal rank-one path also uses AVX for wider, unfused updates.
#![allow(unsafe_code)] // registered capsule — see SAFETY.md beside this file

use crate::Csr;

/// Subtract a rank-one update from the stored lower triangle.
/// Keep multiplication and subtraction separately rounded on every route.
#[inline]
pub(crate) fn front_rank_one_dispatch<const PACKED: bool>(
    trailing: &mut [f64],
    multipliers: &[f64],
    first: usize,
    diagonal: f64,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if multipliers.len() - first >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: an available AVX2 feature implies AVX. The wide kernel uses the same checked
        // slices and separately rounded operations as the portable kernel.
        return unsafe { front_rank_one_avx::<PACKED>(trailing, multipliers, first, diagonal) };
    }
    front_rank_one::<PACKED>(trailing, multipliers, first, diagonal);
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx")]
unsafe fn front_rank_one_avx<const PACKED: bool>(
    trailing: &mut [f64],
    multipliers: &[f64],
    first: usize,
    diagonal: f64,
) {
    front_rank_one::<PACKED>(trailing, multipliers, first, diagonal);
}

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
fn front_rank_one<const PACKED: bool>(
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

pub(crate) fn front_rank_block_dispatch<const PACKED: bool>(
    trailing: &mut [f64],
    pivots: &[f64],
    width: usize,
    first_pivot: usize,
    first_column: usize,
    column_count: usize,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 implies AVX, and both layouts use the same checked slice code.
        return unsafe {
            front_rank_block_avx::<PACKED>(
                trailing,
                pivots,
                width,
                first_pivot,
                first_column,
                column_count,
            )
        };
    }
    front_rank_block::<PACKED>(
        trailing,
        pivots,
        width,
        first_pivot,
        first_column,
        column_count,
    );
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx")]
unsafe fn front_rank_block_avx<const PACKED: bool>(
    trailing: &mut [f64],
    pivots: &[f64],
    width: usize,
    first_pivot: usize,
    first_column: usize,
    column_count: usize,
) {
    front_rank_block::<PACKED>(
        trailing,
        pivots,
        width,
        first_pivot,
        first_column,
        column_count,
    );
}

#[inline(always)]
fn front_rank_block<const PACKED: bool>(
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
    use super::{front_rank_block_dispatch, front_rank_one, front_rank_one_dispatch};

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

/// Run spmv with FMA codegen when the CPU has it. Safe to call.
#[inline]
pub(crate) fn spmv_dispatch(csr: &Csr, x: &[f64], y: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2+fma verified immediately above; the inlined
            // body is pure safe slice arithmetic.
            return unsafe { spmv_x86(csr, x, y) };
        }
    }
    csr.spmv_body(x, y);
}

/// Run spmm with FMA codegen when the CPU has it. Safe to call.
#[inline]
pub(crate) fn spmm_dispatch(csr: &Csr, x: &[f64], k: usize, y: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2+fma verified immediately above; the inlined
            // body is pure safe slice arithmetic.
            return unsafe { spmm_x86(csr, x, k, y) };
        }
    }
    csr.spmm_body(x, k, y);
}

/// # Safety
/// Requires avx2+fma, verified by the dispatcher immediately before the
/// call. The body itself is safe code.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn spmv_x86(csr: &Csr, x: &[f64], y: &mut [f64]) {
    csr.spmv_body(x, y);
}

/// # Safety
/// Requires avx2+fma, verified by the dispatcher immediately before the
/// call. The body itself is safe code.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn spmm_x86(csr: &Csr, x: &[f64], k: usize, y: &mut [f64]) {
    csr.spmm_body(x, k, y);
}

use crate::bsr::Bsr;
use crate::direct::LdltFactor;
use crate::direct::positive::{PositiveFactorError, PositiveWhitening};
use crate::perf::CsrCompact;
use crate::sell::Sell;

// The checkpointed kernels retain these same admitted instruction sets and
// safe, inlined bodies; cancellation does not force per-entry libm FMA calls.
macro_rules! checkpointed_dispatch {
    ($name:ident, $ty:ty) => {
        #[inline]
        pub(crate) fn $name<E, F: FnMut() -> Result<(), E>>(
            this: &$ty,
            x: &[f64],
            nrhs: usize,
            y: &mut [f64],
            poll: &mut crate::checked_apply::WorkPoll<F>,
        ) -> Result<(), E> {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn accelerated<E, F: FnMut() -> Result<(), E>>(
                    this: &$ty,
                    x: &[f64],
                    nrhs: usize,
                    y: &mut [f64],
                    poll: &mut crate::checked_apply::WorkPoll<F>,
                ) -> Result<(), E> {
                    this.spmm_checkpointed_body(x, nrhs, y, poll)
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    // SAFETY: both features were checked; the numerical and
                    // callback bodies use only safe Rust and checked slices.
                    return unsafe { accelerated(this, x, nrhs, y, poll) };
                }
            }
            this.spmm_checkpointed_body(x, nrhs, y, poll)
        }
    };
}
checkpointed_dispatch!(csr_checkpointed_dispatch, Csr);
checkpointed_dispatch!(bsr_checkpointed_dispatch, Bsr);
checkpointed_dispatch!(sell_checkpointed_dispatch, Sell);
checkpointed_dispatch!(compact_checkpointed_dispatch, CsrCompact);

macro_rules! fma_dispatch {
    ($name:ident, $ty:ty, $body:ident, ($($arg:ident: $t:ty),*) $(-> $ret:ty)?) => {
        /// FMA-codegen dispatch (bead nabk): native fused instruction
        /// when the CPU has avx2+fma, the identical portable body
        /// otherwise. Safe to call; bit-identical either way.
        #[inline]
        pub(crate) fn $name(this: &$ty $(, $arg: $t)*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    // SAFETY: avx2+fma verified immediately above; the
                    // inlined body is pure safe slice arithmetic.
                    return unsafe { paste_x86::$name(this $(, $arg)*) };
                }
            }
            this.$body($($arg),*)
        }
    };
}

fma_dispatch!(positive_apply_dispatch, PositiveWhitening<'_>, apply_body, (x: &[f64], y: &mut [f64], scratch: &mut [f64], cancelled: &dyn Fn() -> bool) -> Result<(), PositiveFactorError>);
fma_dispatch!(positive_transpose_dispatch, PositiveWhitening<'_>, transpose_body, (x: &[f64], y: &mut [f64], scratch: &mut [f64], cancelled: &dyn Fn() -> bool) -> Result<(), PositiveFactorError>);
fma_dispatch!(direct_solve_dispatch, LdltFactor, solve_body, (b: &[f64]) -> Vec<f64>);
fma_dispatch!(direct_solve_in_place_dispatch, LdltFactor, solve_in_place_body, (values: &mut [f64]));
fma_dispatch!(bsr_spmv_dispatch, Bsr, spmv_body, (x: &[f64], y: &mut [f64]));
fma_dispatch!(bsr_spmm_dispatch, Bsr, spmm_body, (x: &[f64], nrhs: usize, y: &mut [f64]));
fma_dispatch!(bsr_spmm_blocked_dispatch, Bsr, spmm_blocked_body, (x: &[f64], nrhs: usize, y: &mut [f64]));
fma_dispatch!(sell_spmv_dispatch, Sell, spmv_body, (x: &[f64], y: &mut [f64]));
fma_dispatch!(sell_spmm_dispatch, Sell, spmm_body, (x: &[f64], nrhs: usize, y: &mut [f64]));
fma_dispatch!(sell_spmm_blocked_dispatch, Sell, spmm_blocked_body, (x: &[f64], nrhs: usize, y: &mut [f64]));
fma_dispatch!(sell_spmv_chunked_dispatch, Sell, spmv_chunked_body, (x: &[f64], y: &mut [f64]));
fma_dispatch!(sell_shard_dispatch, Sell, shard_body, (x: &[f64], lo: usize, hi: usize) -> Vec<(usize, f64)>);
fma_dispatch!(compact_spmv_dispatch, CsrCompact, spmv_body, (x: &[f64], y: &mut [f64]));
fma_dispatch!(compact_shard_dispatch, CsrCompact, shard_body, (x: &[f64], lo: usize, hi: usize, mine: &mut [f64]));
fma_dispatch!(csr_shard_dispatch, Csr, shard_body, (x: &[f64], lo: usize, hi: usize, mine: &mut [f64]));
fma_dispatch!(spgemm_dispatch, Csr, spgemm_body, (b: &Csr) -> Csr);
fma_dispatch!(spgemm_sparse_spa_dispatch, Csr, spgemm_sparse_spa_body, (b: &Csr) -> Csr);
fma_dispatch!(spmm_blocked_dispatch, Csr, spmm_blocked_body, (b: &[f64], nrhs: usize, y: &mut [f64]));

/// The `target_feature`-recompiled bodies (one per dispatcher above).
#[cfg(target_arch = "x86_64")]
mod paste_x86 {
    use super::{Bsr, Csr, CsrCompact, LdltFactor, PositiveFactorError, PositiveWhitening, Sell};

    macro_rules! fma_body {
        ($name:ident, $ty:ty, $body:ident, ($($arg:ident: $t:ty),*) $(-> $ret:ty)?) => {
            /// # Safety
            /// Requires avx2+fma, verified by the dispatcher immediately
            /// before the call. The body itself is safe code.
            #[target_feature(enable = "avx2,fma")]
            pub(super) unsafe fn $name(this: &$ty $(, $arg: $t)*) $(-> $ret)? {
                this.$body($($arg),*)
            }
        };
    }

    fma_body!(positive_apply_dispatch, PositiveWhitening<'_>, apply_body, (x: &[f64], y: &mut [f64], scratch: &mut [f64], cancelled: &dyn Fn() -> bool) -> Result<(), PositiveFactorError>);
    fma_body!(positive_transpose_dispatch, PositiveWhitening<'_>, transpose_body, (x: &[f64], y: &mut [f64], scratch: &mut [f64], cancelled: &dyn Fn() -> bool) -> Result<(), PositiveFactorError>);
    fma_body!(direct_solve_dispatch, LdltFactor, solve_body, (b: &[f64]) -> Vec<f64>);
    fma_body!(direct_solve_in_place_dispatch, LdltFactor, solve_in_place_body, (values: &mut [f64]));
    fma_body!(bsr_spmv_dispatch, Bsr, spmv_body, (x: &[f64], y: &mut [f64]));
    fma_body!(bsr_spmm_dispatch, Bsr, spmm_body, (x: &[f64], nrhs: usize, y: &mut [f64]));
    fma_body!(bsr_spmm_blocked_dispatch, Bsr, spmm_blocked_body, (x: &[f64], nrhs: usize, y: &mut [f64]));
    fma_body!(sell_spmv_dispatch, Sell, spmv_body, (x: &[f64], y: &mut [f64]));
    fma_body!(sell_spmm_dispatch, Sell, spmm_body, (x: &[f64], nrhs: usize, y: &mut [f64]));
    fma_body!(sell_spmm_blocked_dispatch, Sell, spmm_blocked_body, (x: &[f64], nrhs: usize, y: &mut [f64]));
    fma_body!(sell_spmv_chunked_dispatch, Sell, spmv_chunked_body, (x: &[f64], y: &mut [f64]));
    fma_body!(sell_shard_dispatch, Sell, shard_body, (x: &[f64], lo: usize, hi: usize) -> Vec<(usize, f64)>);
    fma_body!(compact_spmv_dispatch, CsrCompact, spmv_body, (x: &[f64], y: &mut [f64]));
    fma_body!(compact_shard_dispatch, CsrCompact, shard_body, (x: &[f64], lo: usize, hi: usize, mine: &mut [f64]));
    fma_body!(csr_shard_dispatch, Csr, shard_body, (x: &[f64], lo: usize, hi: usize, mine: &mut [f64]));
    fma_body!(spgemm_dispatch, Csr, spgemm_body, (b: &Csr) -> Csr);
    fma_body!(spgemm_sparse_spa_dispatch, Csr, spgemm_sparse_spa_body, (b: &Csr) -> Csr);
    fma_body!(spmm_blocked_dispatch, Csr, spmm_blocked_body, (b: &[f64], nrhs: usize, y: &mut [f64]));
}
