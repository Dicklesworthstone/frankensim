# SAFETY: fs-phs packed Gramian AVX tile

## Invariants

The selector returns the private dispatcher only after runtime detection
confirms that the x86-64 CPU and operating system support AVX. Both leaves
use the same unfused arithmetic order and layout.

## Aliasing assumptions

Rust's shared and mutable slices enforce exclusivity. Each worker owns
disjoint mutable output rows.

## Alignment assumptions

The leaf uses the natural alignment of Rust slices. Additional alignment
requirements are absent.

## Lifetime assumptions

The leaf uses borrowed slices only during the call. It saves no references.

## Panic behavior

There is no unsafe memory access. Any slice bounds panic follows the
same scoped-worker unwind behavior as the portable tile.

## Cancellation behavior

The owning pass polls between row blocks. The leaf owns no persistent state.
The existing return status tells callers to discard partial output.

## Concurrency behavior

The dispatcher holds no shared mutable state. The owning pass controls
parallelism and disjoint output rows.

## Miri coverage

The AVX leaf is checked on real x86-64 hardware. The focused parity control
also exercises the portable leaf.

## Model-checking coverage

N/A. The leaf adds no synchronization or independent worker state.

## Fuzz/property coverage

Packed products are compared bit for bit with the ascending-order reference
on complete and partial tiles and on both sides of the pass boundary.

## Proof obligations discharged by callers

No additional safety obligations. The selector checks ISA support, and the
safe slices enforce bounds and borrow rules.
