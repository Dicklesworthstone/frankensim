//! Cooperative finalization of borrowed, independently produced FEM tiles.

use crate::checked_assembly::{BuildContext, array_bytes, reserve_vec, stable_sort_indices};
use crate::{Csr, SparseBuildError, SparseBuildLimits, TripletBand};

/// Finalize row-banded tile contributions with checkpoints and local ceilings.
///
/// `band_bounds` must partition `0..nrows` in nondecreasing order; empty bands
/// are allowed. Every tile supplies exactly one [`TripletBand`] per band, with
/// equal-length arrays and indices inside that band's rows and `0..ncols`.
///
/// Rows are bucketed in tile order, then stably sorted by column. Duplicate
/// values accumulate in tile-then-insertion order, matching
/// [`crate::assemble_banded_tiles`] including IEEE values and stored zeros.
/// There is no flat COO copy or column-sized scratch. Row metadata, staged
/// buckets and indices, reusable largest-row scratch, and exact output payload
/// all count toward [`SparseBuildLimits`]. All reservations are fallible.
///
/// Finalization runs on the calling thread; tile production may remain
/// parallel. Validation, initialization, sorting and reduction poll at bounded
/// work intervals. Borrowed tiles remain unchanged on refusal or callback
/// unwinding, and a complete CSR is returned only after a final checkpoint.
/// Allocation/deallocation latency and executor or transaction authority are
/// outside this local API.
///
/// # Errors
/// Returns invalid partition/tile geometry, representability overflow, a local
/// work or storage refusal, allocation failure, or the unchanged callback error.
pub fn assemble_banded_tiles_with_checkpoint<E>(
    nrows: usize,
    ncols: usize,
    band_bounds: &[usize],
    tiles: &[&[TripletBand]],
    limits: SparseBuildLimits,
    checkpoint: impl FnMut() -> Result<(), E>,
) -> Result<Csr, SparseBuildError<E>> {
    if band_bounds.len() < 2 || band_bounds[0] != 0 || band_bounds.last().copied() != Some(nrows) {
        return Err(SparseBuildError::InvalidGeometry(
            "row bands must start at zero and end at nrows",
        ));
    }
    let overflow = || SparseBuildError::DimensionOverflow;
    let row_len = nrows.checked_add(1).ok_or_else(overflow)?;
    let row_bytes = array_bytes::<usize, E>(row_len)?;
    let num_bands = band_bounds.len() - 1;
    let tile_metadata = tiles
        .len()
        .checked_mul(num_bands)
        .and_then(|n| n.checked_add(tiles.len()))
        .ok_or_else(overflow)?;
    let metadata_work = num_bands.checked_add(tile_metadata).ok_or_else(overflow)?;
    let mut ctx = BuildContext::new(limits, checkpoint);
    ctx.check_memory(row_bytes)?;
    ctx.check_work(metadata_work)?;
    ctx.checkpoint()?;
    for bounds in band_bounds.windows(2) {
        ctx.work(1)?;
        if bounds[0] > bounds[1] {
            return Err(SparseBuildError::InvalidGeometry(
                "row band bounds must be nondecreasing",
            ));
        }
    }
    let mut staged = 0usize;
    for tile in tiles {
        ctx.work(1)?;
        if tile.len() != num_bands {
            return Err(SparseBuildError::InvalidGeometry(
                "tile band count must match the row partition",
            ));
        }
        for band in *tile {
            ctx.work(1)?;
            if band.rows.len() != band.cols.len() || band.rows.len() != band.vals.len() {
                return Err(SparseBuildError::InvalidGeometry(
                    "triplet row, column and value lengths must agree",
                ));
            }
            staged = staged.checked_add(band.rows.len()).ok_or_else(overflow)?;
        }
    }

    let bucket_bytes = array_bytes::<(usize, f64), E>(staged)?;
    let index_bytes = array_bytes::<usize, E>(staged)?;
    let workspace_bytes = row_bytes
        .checked_mul(2)
        .and_then(|n| n.checked_add(bucket_bytes))
        .and_then(|n| n.checked_add(index_bytes))
        .ok_or_else(overflow)?;
    let passes = if staged > 1 {
        (usize::BITS - (staged - 1).leading_zeros()) as usize
    } else {
        0
    };
    // Two metadata traversals, six row traversals, bucket initialization and
    // scatter, per-row merge passes (plus their possible final copy), distinct
    // counting and ordered duplicate reduction. This admits every later phase.
    let required_work = row_len
        .checked_mul(6)
        .and_then(|n| n.checked_add(staged.checked_mul(passes + 12)?))
        .and_then(|n| n.checked_add(tile_metadata.checked_mul(2)?))
        .and_then(|n| n.checked_add(ctx.work_used()))
        .ok_or_else(overflow)?;
    ctx.check_work(required_work)?;
    ctx.check_memory(workspace_bytes)?;
    let mut row_offsets = reserve_vec::<usize, E>(row_len)?;
    for _ in 0..row_len {
        ctx.work(1)?;
        row_offsets.push(0);
    }
    for tile in tiles {
        ctx.work(1)?;
        for (b, band) in tile.iter().enumerate() {
            ctx.work(1)?;
            for (&row, &column) in band.rows.iter().zip(&band.cols) {
                ctx.work(1)?;
                if row < band_bounds[b] || row >= band_bounds[b + 1] {
                    return Err(SparseBuildError::InvalidGeometry(
                        "triplet row must belong to its declared band",
                    ));
                }
                if column >= ncols {
                    return Err(SparseBuildError::InvalidGeometry(
                        "triplet column must be less than ncols",
                    ));
                }
                row_offsets[row + 1] += 1;
            }
        }
    }
    let mut largest_row = 0usize;
    for row in 0..nrows {
        ctx.work(1)?;
        largest_row = largest_row.max(row_offsets[row + 1]);
        row_offsets[row + 1] += row_offsets[row];
    }
    let scratch_len = if largest_row > 1 { largest_row } else { 0 };
    let sorting_bytes = workspace_bytes
        .checked_add(array_bytes::<usize, E>(scratch_len)?)
        .ok_or_else(overflow)?;
    ctx.check_memory(sorting_bytes)?;
    ctx.checkpoint()?;
    let mut row_ptr = reserve_vec::<usize, E>(row_len)?;
    for &offset in &row_offsets {
        ctx.work(1)?;
        row_ptr.push(offset);
    }
    let mut buckets = reserve_vec::<(usize, f64), E>(staged)?;
    let mut order = reserve_vec::<usize, E>(staged)?;
    for index in 0..staged {
        ctx.work(2)?;
        buckets.push((0, 0.0));
        order.push(index);
    }
    let mut scratch = reserve_vec::<usize, E>(scratch_len)?;
    for _ in 0..scratch_len {
        ctx.work(1)?;
        scratch.push(0);
    }
    for tile in tiles {
        ctx.work(1)?;
        for band in *tile {
            ctx.work(1)?;
            for ((&row, &column), &value) in band.rows.iter().zip(&band.cols).zip(&band.vals) {
                ctx.work(1)?;
                let next = &mut row_ptr[row];
                buckets[*next] = (column, value);
                *next += 1;
            }
        }
    }
    for row in 0..nrows {
        ctx.work(1)?;
        let (lo, hi) = (row_offsets[row], row_offsets[row + 1]);
        if hi - lo > 1 {
            stable_sort_indices(
                &mut order[lo..hi],
                &mut scratch[..hi - lo],
                |a, b| buckets[a].0.cmp(&buckets[b].0),
                &mut ctx,
            )?;
        }
    }
    drop(scratch);

    // Reuse scatter cursors as the final CSR offsets; only distinct columns
    // contribute output entries, while their original reduction order remains.
    ctx.work(1)?;
    row_ptr[0] = 0;
    let mut distinct = 0usize;
    for row in 0..nrows {
        ctx.work(1)?;
        let mut previous = None;
        for &index in &order[row_offsets[row]..row_offsets[row + 1]] {
            ctx.work(1)?;
            let column = buckets[index].0;
            if previous != Some(column) {
                distinct += 1;
                previous = Some(column);
            }
        }
        row_ptr[row + 1] = distinct;
    }
    let output_bytes = array_bytes::<usize, E>(distinct)?
        .checked_add(array_bytes::<f64, E>(distinct)?)
        .and_then(|n| n.checked_add(workspace_bytes))
        .ok_or_else(overflow)?;
    ctx.check_memory(output_bytes)?;
    ctx.checkpoint()?;
    let mut col_idx = reserve_vec::<usize, E>(distinct)?;
    let mut vals = reserve_vec::<f64, E>(distinct)?;
    for row in 0..nrows {
        ctx.work(1)?;
        let (mut i, hi) = (row_offsets[row], row_offsets[row + 1]);
        while i < hi {
            ctx.work(1)?;
            let (column, mut sum) = buckets[order[i]];
            i += 1;
            while i < hi && buckets[order[i]].0 == column {
                ctx.work(1)?;
                sum += buckets[order[i]].1;
                i += 1;
            }
            ctx.work(2)?;
            col_idx.push(column);
            vals.push(sum);
        }
    }
    ctx.checkpoint()?;
    Ok(Csr {
        nrows,
        ncols,
        row_ptr,
        col_idx,
        vals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BUILD_CHECKPOINT_WORK;

    fn assert_csr_bits(actual: &Csr, expected: &Csr) {
        assert_eq!(
            (actual.nrows, actual.ncols),
            (expected.nrows, expected.ncols)
        );
        assert_eq!(actual.row_ptr, expected.row_ptr);
        assert_eq!(actual.col_idx, expected.col_idx);
        assert_eq!(
            actual.vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected
                .vals
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    fn assert_tiles_unchanged(actual: &[Vec<TripletBand>], expected: &[Vec<TripletBand>]) {
        assert_eq!(actual.len(), expected.len());
        for (actual_tile, expected_tile) in actual.iter().zip(expected) {
            assert_eq!(actual_tile.len(), expected_tile.len());
            for (actual_band, expected_band) in actual_tile.iter().zip(expected_tile) {
                assert_eq!(actual_band.rows, expected_band.rows);
                assert_eq!(actual_band.cols, expected_band.cols);
                assert_eq!(
                    actual_band
                        .vals
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected_band
                        .vals
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn literal_rows_preserve_tile_order_ieee_bits_and_empty_bands() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut a = vec![TripletBand::default(); 4];
        let mut b = a.clone();
        let mut c = a.clone();
        a[1].push(0, usize::MAX - 1, 1e16);
        a[1].push(1, 5, -0.0);
        a[1].push(0, 2, 2.0);
        a[3].push(3, 3, nan);
        a[3].push(2, 0, f64::INFINITY);
        b[1].push(0, usize::MAX - 1, 1.0);
        b[1].push(0, 2, 3.0);
        b[3].push(3, 1, -2.0);
        c[1].push(0, usize::MAX - 1, -1e16);
        c[1].push(1, 0, 0.0);
        c[3].push(3, 1, 1.0);
        let expected = Csr::from_parts(
            4,
            usize::MAX,
            vec![0, 2, 4, 5, 7],
            vec![2, usize::MAX - 1, 0, 5, 0, 1, 3],
            vec![5.0, 0.0, 0.0, -0.0, f64::INFINITY, -1.0, nan],
        );
        let bounds = [0, 0, 2, 2, 4];
        let result = assemble_banded_tiles_with_checkpoint(
            4,
            usize::MAX,
            &bounds,
            &[&a, &b, &c],
            SparseBuildLimits::UNLIMITED,
            || Ok::<_, ()>(()),
        )
        .unwrap();
        assert_csr_bits(&result, &expected);

        // Tile order is intentional numerical input: 1e16 + 1 - 1e16 is
        // zero, whereas 1e16 - 1e16 + 1 is one.
        let reordered = assemble_banded_tiles_with_checkpoint(
            4,
            usize::MAX,
            &bounds,
            &[&a, &c, &b],
            SparseBuildLimits::UNLIMITED,
            || Ok::<_, ()>(()),
        )
        .unwrap();
        let mut reordered_expected = expected;
        reordered_expected.vals[1] = 1.0;
        assert_csr_bits(&reordered, &reordered_expected);
    }

    #[test]
    fn invalid_partitions_and_triplets_are_typed_refusals() {
        let run = |bounds: &[usize], tiles: &[&[TripletBand]]| {
            assemble_banded_tiles_with_checkpoint(
                2,
                2,
                bounds,
                tiles,
                SparseBuildLimits::UNLIMITED,
                || Ok::<_, ()>(()),
            )
        };
        for bounds in [vec![], vec![0], vec![1, 2], vec![0, 1], vec![0, 2, 1, 2]] {
            assert!(matches!(
                run(&bounds, &[]),
                Err(SparseBuildError::InvalidGeometry(_))
            ));
        }
        let short = [TripletBand::default()];
        assert!(matches!(
            run(&[0, 1, 2], &[&short]),
            Err(SparseBuildError::InvalidGeometry(_))
        ));
        for bad in [
            TripletBand {
                rows: vec![0],
                cols: vec![],
                vals: vec![1.0],
            },
            TripletBand {
                rows: vec![0],
                cols: vec![0],
                vals: vec![],
            },
            TripletBand {
                rows: vec![1],
                cols: vec![0],
                vals: vec![1.0],
            },
            TripletBand {
                rows: vec![2],
                cols: vec![0],
                vals: vec![1.0],
            },
            TripletBand {
                rows: vec![0],
                cols: vec![2],
                vals: vec![1.0],
            },
        ] {
            let tile = [bad, TripletBand::default()];
            assert!(matches!(
                run(&[0, 1, 2], &[&tile]),
                Err(SparseBuildError::InvalidGeometry(_))
            ));
        }
        let empty_band_entry = [
            TripletBand {
                rows: vec![0],
                cols: vec![0],
                vals: vec![1.0],
            },
            TripletBand::default(),
        ];
        assert!(matches!(
            run(&[0, 0, 2], &[&empty_band_entry]),
            Err(SparseBuildError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn resource_boundaries_overflow_and_empty_work_polling() {
        let mut tile = [TripletBand::default()];
        tile[0].push(0, usize::MAX - 1, -0.0);
        let row_bytes = 2 * std::mem::size_of::<usize>();
        let workspace =
            2 * row_bytes + std::mem::size_of::<(usize, f64)>() + std::mem::size_of::<usize>();
        let peak = workspace + std::mem::size_of::<usize>() + std::mem::size_of::<f64>();
        let run = |limits| {
            assemble_banded_tiles_with_checkpoint(1, usize::MAX, &[0, 1], &[&tile], limits, || {
                Ok::<_, ()>(())
            })
        };
        let exact = SparseBuildLimits {
            max_work: 31,
            max_bytes: peak,
        };
        let result = run(exact).unwrap();
        assert_eq!(result.vals[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(
            run(SparseBuildLimits {
                max_work: 30,
                ..exact
            })
            .unwrap_err(),
            SparseBuildError::WorkBudget {
                required: 31,
                limit: 30
            }
        );
        for required in [workspace, peak] {
            assert_eq!(
                run(SparseBuildLimits {
                    max_bytes: required - 1,
                    ..exact
                })
                .unwrap_err(),
                SparseBuildError::MemoryBudget {
                    required,
                    limit: required - 1
                }
            );
        }
        assert_eq!(
            assemble_banded_tiles_with_checkpoint(
                1,
                usize::MAX,
                &[0, 1],
                &[&tile],
                SparseBuildLimits {
                    max_work: 0,
                    max_bytes: usize::MAX
                },
                || -> Result<(), ()> { panic!("metadata refusal precedes callbacks") },
            )
            .unwrap_err(),
            SparseBuildError::WorkBudget {
                required: 3,
                limit: 0
            }
        );
        for nrows in [
            usize::MAX,
            isize::MAX as usize / std::mem::size_of::<usize>(),
        ] {
            assert!(matches!(
                assemble_banded_tiles_with_checkpoint(
                    nrows,
                    0,
                    &[0, nrows],
                    &[],
                    SparseBuildLimits::UNLIMITED,
                    || -> Result<(), ()> { panic!("row overflow precedes callbacks") },
                ),
                Err(SparseBuildError::DimensionOverflow)
            ));
        }
        for (nrows, bounds) in [(2048, vec![0, 2048]), (0, vec![0; 2049])] {
            let mut calls = 0;
            let result = assemble_banded_tiles_with_checkpoint(
                nrows,
                usize::MAX,
                &bounds,
                &[],
                SparseBuildLimits::UNLIMITED,
                || {
                    calls += 1;
                    Ok::<_, ()>(())
                },
            )
            .unwrap();
            assert_eq!(result.row_ptr, vec![0; nrows + 1]);
            assert_eq!(result.nnz(), 0);
            assert!(
                calls > 2048 / BUILD_CHECKPOINT_WORK,
                "empty rows and empty-band validation must keep polling"
            );
        }
    }

    #[test]
    fn every_checkpoint_and_callback_unwind_leave_tiles_unchanged() {
        let bounds = [0, 0, 33, 65, 65];
        let mut data = vec![vec![TripletBand::default(); 4]; 3];
        for (tile_index, tile) in data.iter_mut().enumerate() {
            for _ in 0..384 {
                tile[1].push(0, usize::MAX - 1, tile_index as f64 - 1.0);
            }
            for row in 1..65 {
                let band = if row < 33 { 1 } else { 2 };
                tile[band].push(row, 3 - tile_index, (row + tile_index) as f64);
            }
        }
        data[0][2].push(64, 7, f64::from_bits(0x7ff8_0000_0000_0042));
        data[2][2].push(64, 9, -0.0);
        let original = data.clone();
        let tiles: Vec<_> = data.iter().map(Vec::as_slice).collect();
        let mut checkpoints = 0;
        let expected = assemble_banded_tiles_with_checkpoint(
            65,
            usize::MAX,
            &bounds,
            &tiles,
            SparseBuildLimits::UNLIMITED,
            || {
                checkpoints += 1;
                Ok::<_, usize>(())
            },
        )
        .unwrap();
        assert!(checkpoints > 1152 / BUILD_CHECKPOINT_WORK);
        for stop in 1..=checkpoints {
            let mut calls = 0;
            let result = assemble_banded_tiles_with_checkpoint(
                65,
                usize::MAX,
                &bounds,
                &tiles,
                SparseBuildLimits::UNLIMITED,
                || {
                    calls += 1;
                    if calls == stop { Err(stop) } else { Ok(()) }
                },
            );
            assert_eq!(result.unwrap_err(), SparseBuildError::Interrupted(stop));
            assert_tiles_unchanged(&data, &original);
        }
        let mut calls = 0;
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = assemble_banded_tiles_with_checkpoint(
                65,
                usize::MAX,
                &bounds,
                &tiles,
                SparseBuildLimits::UNLIMITED,
                || {
                    calls += 1;
                    assert_ne!(
                        calls,
                        checkpoints / 2,
                        "unwinding band finalizer checkpoint"
                    );
                    Ok::<_, ()>(())
                },
            );
        }));
        assert!(panic.is_err());
        assert_tiles_unchanged(&data, &original);
        let after = assemble_banded_tiles_with_checkpoint(
            65,
            usize::MAX,
            &bounds,
            &tiles,
            SparseBuildLimits::UNLIMITED,
            || Ok::<_, ()>(()),
        )
        .unwrap();
        assert_csr_bits(&after, &expected);
    }
}
