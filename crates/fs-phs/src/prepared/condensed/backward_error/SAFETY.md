# SAFETY of the condensed Newton row

## Invariants

Only the private dispatcher calls the x86-64 FMA leaf after runtime detection
admits FMA. Both paths form each original coefficient and use the same
ascending column order, fused residual, and magnitude sum.

## Aliasing assumptions

All inputs are shared slices. The leaf writes no memory through them.

## Alignment assumptions

Rust slice alignment suffices. The leaf uses no raw loads.

## Lifetime assumptions

The dispatcher retains no references.

## Panic behavior

Only safe slice iteration and debug length assertions can affect unwinding.
The row evaluation publishes no state.

## Cancellation behavior

The owning refinement loop polls before each row and retains ownership of
all intermediate and final output.

## Concurrency behavior

The leaf has no shared mutable state.

## Miri coverage

Miri uses the portable body. Native x86-64 runs exercise the runtime check.

## Model-checking coverage

N/A because the leaf adds no synchronization or worker state.

## Fuzz/property coverage

The row regression compares residual and magnitude bits to the original loop,
including signed zero and subnormal inputs. A separate input distinguishes
fused from rounded multiply-and-add arithmetic.

## Proof obligations discharged by callers

The safe dispatcher checks the ISA. Borrowed slices and safe iteration enforce
memory safety. The owning loop supplies matching column counts.
