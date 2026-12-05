# Reciprocal Gram tile CPU dispatch

## Safety invariant

The safe entry point checks `is_x86_feature_detected!("fma")` immediately before calling the x86-64 target-feature function. Its caller supplies ordinary borrowed slices. The implementation uses safe indexing and iteration for every access. CPU feature availability is the only unsafe precondition.

## Arithmetic and execution

Both routes inline the same compensated `C64` multiplication, scaling and accumulation in the declared wave order. The specialized route emits a native instruction for the correctly rounded `f64::mul_add` operation. Portable code serves other targets and x86-64 hosts without FMA. Each tile borrows its rows exclusively while wave coefficients and scales are shared read-only. Index checks retain ordinary Rust panic behavior. The caller polls cancellation before every tile and mirrors the assembled matrix after all tiles complete.

## Verification

`runtime_tile_matches_portable_bits` compares diagonal and off-diagonal partial tiles, including signed zero, a subnormal input and near cancellation. The existing reciprocal assembly, power and cancellation tests exercise the same entry point. A native x86-64 benchmark compares every logged matrix and diagnostic bit with the portable build. The locked wasm32 check compiles the portable route.
