//! Cooperative sparse construction with local work and storage ceilings.
//!
//! Limits cover this numerical operation, not executor or OS authority.
//! Allocation and deallocation have no bounded latency claim.

use crate::{Coo, Csr};
use std::cmp::Ordering;
use std::fmt;

/// Maximum local work units between cooperative construction checkpoints.
pub const BUILD_CHECKPOINT_WORK: usize = 256;

/// Local ceilings for a sparse construction or format conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseBuildLimits {
    /// Maximum charged traversal, copy, or arithmetic work. Constructors may
    /// admit a conservative upper bound before allocating their buffers.
    pub max_work: usize,
    /// Maximum simultaneously requested vector-element payload bytes, including
    /// new output and scratch. Caller input, allocator overhead, and any excess
    /// capacity supplied by the allocator are excluded.
    pub max_bytes: usize,
}

impl SparseBuildLimits {
    /// No caller ceiling; representability and allocation checks still apply.
    pub const UNLIMITED: Self = Self {
        max_work: usize::MAX,
        max_bytes: usize::MAX,
    };
}

impl Default for SparseBuildLimits {
    fn default() -> Self {
        Self::UNLIMITED
    }
}

/// Sparse construction refused without publishing a partial matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparseBuildError<E> {
    /// Dimensions, storage size, or admitted work cannot be represented.
    DimensionOverflow,
    /// The requested format geometry cannot represent this matrix.
    InvalidGeometry(&'static str),
    /// Conservative admission or the next work chunk exceeds the ceiling.
    WorkBudget {
        /// Required total local work.
        required: usize,
        /// Caller ceiling.
        limit: usize,
    },
    /// Newly requested live vector payload exceeds the caller ceiling.
    MemoryBudget {
        /// Required simultaneous payload bytes.
        required: usize,
        /// Caller ceiling.
        limit: usize,
    },
    /// A vector reservation failed.
    Allocation,
    /// The unchanged caller checkpoint error.
    Interrupted(E),
}

impl<E: fmt::Display> fmt::Display for SparseBuildError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionOverflow => {
                f.write_str("sparse construction dimensions, storage, or work overflow")
            }
            Self::InvalidGeometry(reason) => write!(f, "invalid sparse geometry: {reason}"),
            Self::WorkBudget { required, limit } => write!(
                f,
                "sparse construction requires {required} work units, limit {limit}"
            ),
            Self::MemoryBudget { required, limit } => write!(
                f,
                "sparse construction requires {required} payload bytes, limit {limit}"
            ),
            Self::Allocation => f.write_str("sparse construction could not reserve storage"),
            Self::Interrupted(error) => write!(f, "sparse construction interrupted: {error}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for SparseBuildError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Interrupted(error) => Some(error),
            _ => None,
        }
    }
}

pub(crate) struct BuildContext<F> {
    limits: SparseBuildLimits,
    checkpoint: F,
    work_used: usize,
    remaining: usize,
}

impl<E, F: FnMut() -> Result<(), E>> BuildContext<F> {
    pub(crate) fn new(limits: SparseBuildLimits, checkpoint: F) -> Self {
        Self {
            limits,
            checkpoint,
            work_used: 0,
            remaining: 0,
        }
    }

    pub(crate) fn work_used(&self) -> usize {
        self.work_used
    }

    /// Admit a total bound without charging it again at execution.
    pub(crate) fn check_work(&self, required: usize) -> Result<(), SparseBuildError<E>> {
        if required > self.limits.max_work {
            return Err(SparseBuildError::WorkBudget {
                required,
                limit: self.limits.max_work,
            });
        }
        Ok(())
    }

    pub(crate) fn check_memory(&self, required: usize) -> Result<(), SparseBuildError<E>> {
        if required > self.limits.max_bytes {
            return Err(SparseBuildError::MemoryBudget {
                required,
                limit: self.limits.max_bytes,
            });
        }
        Ok(())
    }

    /// Charge before a bounded atomic chunk. Callers split longer loops so
    /// their checkpoints cannot all occur before the work they account for.
    #[inline]
    pub(crate) fn work(&mut self, units: usize) -> Result<(), SparseBuildError<E>> {
        assert!(units <= BUILD_CHECKPOINT_WORK);
        let required = self
            .work_used
            .checked_add(units)
            .ok_or(SparseBuildError::DimensionOverflow)?;
        self.check_work(required)?;
        if units > self.remaining {
            self.checkpoint()?;
        }
        self.remaining -= units;
        self.work_used = required;
        Ok(())
    }

    pub(crate) fn checkpoint(&mut self) -> Result<(), SparseBuildError<E>> {
        (self.checkpoint)().map_err(SparseBuildError::Interrupted)?;
        self.remaining = BUILD_CHECKPOINT_WORK;
        Ok(())
    }
}

pub(crate) fn array_bytes<T, E>(len: usize) -> Result<usize, SparseBuildError<E>> {
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(SparseBuildError::DimensionOverflow)?;
    if bytes > isize::MAX as usize {
        return Err(SparseBuildError::DimensionOverflow);
    }
    Ok(bytes)
}

pub(crate) fn reserve_vec<T, E>(len: usize) -> Result<Vec<T>, SparseBuildError<E>> {
    array_bytes::<T, E>(len)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(len)
        .map_err(|_| SparseBuildError::Allocation)?;
    Ok(result)
}

/// Stable bottom-up merge sort with a checkpoint inside every bounded run.
/// Both slices are unpublished scratch; interruption may leave them unordered.
/// The comparator must take bounded work.
pub(crate) fn stable_sort_indices<E, F, K>(
    order: &mut [usize],
    scratch: &mut [usize],
    compare: K,
    ctx: &mut BuildContext<F>,
) -> Result<(), SparseBuildError<E>>
where
    F: FnMut() -> Result<(), E>,
    K: Fn(usize, usize) -> Ordering,
{
    assert_eq!(order.len(), scratch.len());
    let n = order.len();
    let (mut src, mut dst) = (order, scratch);
    let mut width = 1usize;
    let mut in_order = true;
    while width < n {
        let mut start = 0usize;
        while start < n {
            let mid = start.saturating_add(width).min(n);
            let end = mid.saturating_add(width).min(n);
            let (mut left, mut right) = (start, mid);
            for out in &mut dst[start..end] {
                ctx.work(1)?;
                if left < mid
                    && (right == end || compare(src[left], src[right]) != Ordering::Greater)
                {
                    *out = src[left];
                    left += 1;
                } else {
                    *out = src[right];
                    right += 1;
                }
            }
            start = end;
        }
        std::mem::swap(&mut src, &mut dst);
        in_order = !in_order;
        width = width.saturating_mul(2);
    }
    if !in_order {
        for (to, &from) in dst.iter_mut().zip(src.iter()) {
            ctx.work(1)?;
            *to = from;
        }
    }
    Ok(())
}

fn add<E>(a: usize, b: usize) -> Result<usize, SparseBuildError<E>> {
    a.checked_add(b).ok_or(SparseBuildError::DimensionOverflow)
}

fn mul<E>(a: usize, b: usize) -> Result<usize, SparseBuildError<E>> {
    a.checked_mul(b).ok_or(SparseBuildError::DimensionOverflow)
}

fn counting_pass<E, F: FnMut() -> Result<(), E>>(
    input: &[usize],
    output: &mut [usize],
    keys: &[usize],
    buckets: usize,
    ctx: &mut BuildContext<F>,
) -> Result<(), SparseBuildError<E>> {
    let mut next = reserve_vec::<usize, E>(add(buckets, 1)?)?;
    for _ in 0..=buckets {
        ctx.work(1)?;
        next.push(0);
    }
    for &index in input {
        ctx.work(1)?;
        next[keys[index] + 1] += 1;
    }
    for bucket in 0..buckets {
        ctx.work(1)?;
        next[bucket + 1] += next[bucket];
    }
    for &index in input {
        ctx.work(1)?;
        let slot = &mut next[keys[index]];
        output[*slot] = index;
        *slot += 1;
    }
    Ok(())
}

impl Coo {
    /// Assemble canonical CSR with cooperative cancellation and local ceilings.
    ///
    /// Stable counting passes serve densely populated index ranges; a stable
    /// bounded merge sort serves wide sparse ranges without `O(ncols)` scratch.
    /// Equal-key contributions retain insertion order and explicit zeros.
    /// The conservative sort/reduction work bound and sort payload are admitted
    /// before allocation; exact output payload is admitted after counting its
    /// distinct entries. Initialization, sorting, reduction and row construction
    /// all poll at bounded work intervals. Allocation/deallocation themselves
    /// have no bounded latency claim. The final checkpoint precedes return of
    /// the complete matrix; refusal or an unwinding callback leaves `self`
    /// unchanged. No executor or root-transaction authority is minted here.
    ///
    /// # Errors
    /// Returns shape/work overflow, a local budget refusal, reservation failure,
    /// or the unchanged caller checkpoint error.
    pub fn assemble_with_checkpoint<E>(
        &self,
        limits: SparseBuildLimits,
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<Csr, SparseBuildError<E>> {
        let n = self.vals.len();
        let row_len = add(self.nrows, 1)?;
        let row_bytes = array_bytes::<usize, E>(row_len)?;
        let index_bytes = array_bytes::<usize, E>(n)?;
        let counting = n > 1 && self.nrows <= n && self.ncols <= n;
        let scratch_bytes = if n > 1 { index_bytes } else { 0 };
        let counters = if counting {
            array_bytes::<usize, E>(add(self.nrows.max(self.ncols), 1)?)?
        } else {
            0
        };
        let sort_bytes = add(add(index_bytes, scratch_bytes)?, counters)?;
        let sort_work = if n <= 1 {
            n
        } else if counting {
            // Two index buffers, then two (zero/count/prefix/scatter) passes.
            add(add(mul(6, n)?, mul(2, add(self.nrows, self.ncols)?)?)?, 2)?
        } else {
            let passes = (usize::BITS - (n - 1).leading_zeros()) as usize;
            // Each pass writes n indices; an odd count needs a final copy.
            mul(n, add(2, add(passes, passes % 2)?)?)?
        };
        // Distinct-key scan + reduction + at most three writes per unique
        // entry + row-pointer initialization and prefix accumulation.
        let work = add(sort_work, add(mul(5, n)?, add(mul(2, self.nrows)?, 1)?)?)?;
        let mut ctx = BuildContext::new(limits, checkpoint);
        ctx.check_work(work)?;
        ctx.check_memory(sort_bytes.max(row_bytes))?;
        ctx.checkpoint()?;

        let mut order = reserve_vec::<usize, E>(n)?;
        for index in 0..n {
            ctx.work(1)?;
            order.push(index);
        }
        if n > 1 {
            let mut scratch = reserve_vec::<usize, E>(n)?;
            for _ in 0..n {
                ctx.work(1)?;
                scratch.push(0);
            }
            if counting {
                counting_pass(&order, &mut scratch, &self.cols, self.ncols, &mut ctx)?;
                counting_pass(&scratch, &mut order, &self.rows, self.nrows, &mut ctx)?;
            } else {
                stable_sort_indices(
                    &mut order,
                    &mut scratch,
                    |a, b| (self.rows[a], self.cols[a]).cmp(&(self.rows[b], self.cols[b])),
                    &mut ctx,
                )?;
            }
        }

        let mut distinct = 0usize;
        let mut previous = None;
        for &index in &order {
            ctx.work(1)?;
            let key = (self.rows[index], self.cols[index]);
            if previous != Some(key) {
                distinct += 1;
                previous = Some(key);
            }
        }
        let output_bytes = add(
            row_bytes,
            add(
                array_bytes::<usize, E>(distinct)?,
                array_bytes::<f64, E>(distinct)?,
            )?,
        )?;
        ctx.check_memory(add(index_bytes, output_bytes)?)?;
        ctx.checkpoint()?;
        let mut row_ptr = reserve_vec::<usize, E>(row_len)?;
        for _ in 0..row_len {
            ctx.work(1)?;
            row_ptr.push(0);
        }
        let mut col_idx = reserve_vec::<usize, E>(distinct)?;
        let mut vals = reserve_vec::<f64, E>(distinct)?;
        let mut i = 0usize;
        while i < n {
            ctx.work(1)?;
            let (r, c) = (self.rows[order[i]], self.cols[order[i]]);
            let mut acc = self.vals[order[i]];
            i += 1;
            while i < n && self.rows[order[i]] == r && self.cols[order[i]] == c {
                ctx.work(1)?;
                acc += self.vals[order[i]];
                i += 1;
            }
            ctx.work(3)?;
            row_ptr[r + 1] += 1;
            col_idx.push(c);
            vals.push(acc);
        }
        for r in 0..self.nrows {
            ctx.work(1)?;
            row_ptr[r + 1] += row_ptr[r];
        }
        ctx.checkpoint()?;
        Ok(Csr {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            vals,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn reference(coo: &Coo) -> Csr {
        let mut entries: Vec<_> = coo
            .rows
            .iter()
            .copied()
            .zip(coo.cols.iter().copied())
            .zip(coo.vals.iter().copied())
            .map(|((r, c), v)| (r, c, v))
            .collect();
        entries.sort_by_key(|&(r, c, _)| (r, c));
        let mut row_ptr = vec![0usize; coo.nrows + 1];
        let mut cols = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        let mut last = None;
        for (r, c, value) in entries {
            if last == Some((r, c)) {
                *vals.last_mut().unwrap() += value;
            } else {
                row_ptr[r + 1] += 1;
                cols.push(c);
                vals.push(value);
                last = Some((r, c));
            }
        }
        for r in 0..coo.nrows {
            row_ptr[r + 1] += row_ptr[r];
        }
        Csr::from_parts(coo.nrows, coo.ncols, row_ptr, cols, vals)
    }

    fn bits_equal(a: &Csr, b: &Csr) {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        assert_eq!(a.row_ptr(), b.row_ptr());
        assert_eq!(a.col_idx(), b.col_idx());
        assert_eq!(
            a.values().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.values().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    fn fixture(nrows: usize, ncols: usize, count: usize) -> Coo {
        let mut coo = Coo::new(nrows, ncols);
        let mut state = 0x7523_a92d_4444_1234u64;
        for i in 0..count {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r = state as usize % nrows;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let c = state as usize % ncols;
            let value = match i % 7 {
                0 => -0.0,
                1 => 1.0e16,
                2 => 1.0,
                3 => -1.0e16,
                4 => 0.25,
                5 => -0.125,
                _ => f64::from_bits(0x7ff8_0000_0000_0137),
            };
            coo.push(r, c, value);
        }
        coo
    }

    #[test]
    fn checked_assembly_matches_independent_stable_oracle_and_keeps_wide_shapes_sparse() {
        for coo in [
            fixture(1, 1, 601),
            fixture(17, 31, 777),
            fixture(5, 65537, 700),
            fixture(41, 7, 5),
            fixture(7, usize::MAX, 31),
            fixture(3, usize::MAX, 1),
            Coo::new(0, usize::MAX),
            Coo::new(31, usize::MAX),
        ] {
            let expected = reference(&coo);
            let checked = coo
                .assemble_with_checkpoint(
                    SparseBuildLimits {
                        max_work: 100_000,
                        max_bytes: 100_000,
                    },
                    || Ok::<(), ()>(()),
                )
                .unwrap();
            bits_equal(&checked, &expected);
            bits_equal(&coo.assemble(), &expected);
        }
        let mut coo = Coo::new(1, usize::MAX);
        coo.push(0, usize::MAX - 1, -0.0);
        coo.push(0, 5, 1.0e16);
        coo.push(0, 5, 1.0);
        coo.push(0, 5, -1.0e16);
        let result = coo.assemble();
        assert_eq!(result.col_idx(), &[5, usize::MAX - 1]);
        assert_eq!(result.values()[0].to_bits(), 0.0f64.to_bits());
        assert_eq!(result.values()[1].to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn checked_assembly_refuses_exact_work_and_memory_boundaries_and_shape_overflow() {
        let calls = Cell::new(0usize);
        let checkpoint = || {
            calls.set(calls.get() + 1);
            Ok::<(), ()>(())
        };
        for rows in [
            usize::MAX,
            isize::MAX as usize / std::mem::size_of::<usize>(),
        ] {
            assert_eq!(
                Coo::new(rows, 0)
                    .assemble_with_checkpoint(SparseBuildLimits::UNLIMITED, checkpoint),
                Err(SparseBuildError::DimensionOverflow)
            );
        }
        assert_eq!(calls.get(), 0);

        let empty = Coo::new(0, usize::MAX);
        let one_row_pointer = std::mem::size_of::<usize>();
        empty
            .assemble_with_checkpoint(
                SparseBuildLimits {
                    max_work: 1,
                    max_bytes: one_row_pointer,
                },
                checkpoint,
            )
            .unwrap();
        calls.set(0);
        assert_eq!(
            empty.assemble_with_checkpoint(
                SparseBuildLimits {
                    max_work: 0,
                    max_bytes: usize::MAX
                },
                checkpoint,
            ),
            Err(SparseBuildError::WorkBudget {
                required: 1,
                limit: 0
            })
        );
        assert_eq!(
            empty.assemble_with_checkpoint(
                SparseBuildLimits {
                    max_work: 1,
                    max_bytes: one_row_pointer - 1
                },
                checkpoint,
            ),
            Err(SparseBuildError::MemoryBudget {
                required: one_row_pointer,
                limit: one_row_pointer - 1
            })
        );
        assert_eq!(calls.get(), 0);

        let mut single = Coo::new(2, usize::MAX);
        single.push(1, usize::MAX - 1, -0.0);
        let payload = 5 * std::mem::size_of::<usize>() + std::mem::size_of::<f64>();
        let limits = SparseBuildLimits {
            max_work: 11,
            max_bytes: payload,
        };
        bits_equal(
            &single.assemble_with_checkpoint(limits, checkpoint).unwrap(),
            &reference(&single),
        );
        assert_eq!(
            single.assemble_with_checkpoint(
                SparseBuildLimits {
                    max_work: 10,
                    ..limits
                },
                checkpoint,
            ),
            Err(SparseBuildError::WorkBudget {
                required: 11,
                limit: 10
            })
        );
        assert_eq!(
            single.assemble_with_checkpoint(
                SparseBuildLimits {
                    max_bytes: payload - 1,
                    ..limits
                },
                checkpoint,
            ),
            Err(SparseBuildError::MemoryBudget {
                required: payload,
                limit: payload - 1
            })
        );
    }

    #[test]
    fn checked_assembly_cancellation_at_every_checkpoint_preserves_input() {
        for coo in [
            fixture(1, 1, 1025),
            fixture(7, usize::MAX, 1025),
            Coo::new(1025, 0),
        ] {
            let expected = reference(&coo);
            let mut calls = 0usize;
            let actual = coo
                .assemble_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
                    calls += 1;
                    Ok::<(), usize>(())
                })
                .unwrap();
            bits_equal(&actual, &expected);
            assert!(calls >= 3);
            for stop in 1..=calls {
                let mut count = 0usize;
                assert_eq!(
                    coo.assemble_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
                        count += 1;
                        if count == stop { Err(stop) } else { Ok(()) }
                    }),
                    Err(SparseBuildError::Interrupted(stop))
                );
                assert_eq!(count, stop);
            }
            let panicked = std::panic::catch_unwind(|| {
                let mut count = 0usize;
                let _ = coo.assemble_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
                    count += 1;
                    assert_ne!(count, calls, "late checkpoint panic");
                    Ok::<(), ()>(())
                });
            });
            assert!(panicked.is_err());
            bits_equal(&coo.assemble(), &expected);
        }
    }

    #[test]
    fn stable_merge_sort_polls_inside_wide_runs_and_preserves_equal_key_order() {
        let keys: Vec<_> = (0..2049).map(|i| (i * 73) % 17).collect();
        let mut order: Vec<_> = (0..keys.len()).collect();
        let mut expected = order.clone();
        expected.sort_by_key(|&i| keys[i]);
        let mut scratch = vec![0usize; keys.len()];
        let comparisons = Cell::new(0usize);
        let polls = Cell::new(0usize);
        let mut context = BuildContext::new(SparseBuildLimits::UNLIMITED, || {
            assert!(comparisons.get() <= BUILD_CHECKPOINT_WORK);
            comparisons.set(0);
            polls.set(polls.get() + 1);
            Ok::<(), ()>(())
        });
        stable_sort_indices(
            &mut order,
            &mut scratch,
            |a, b| {
                comparisons.set(comparisons.get() + 1);
                keys[a].cmp(&keys[b])
            },
            &mut context,
        )
        .unwrap();
        context.checkpoint().unwrap();
        assert!(polls.get() > 20);
        assert_eq!(order, expected);
    }
}
