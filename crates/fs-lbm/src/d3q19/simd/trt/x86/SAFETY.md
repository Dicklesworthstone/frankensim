# SAFETY: fs-lbm D3Q19 general-force masked TRT AVX2 capsule

## Invariants

`kernel_256` uses x86-64 AVX2 unaligned load, store, blend, and IEEE-754
double-precision arithmetic over one fixed 64-cell D3Q19 tile. `select_kernel`
checks `avx2` and `fma` once per process before admitting `selected_kernel`,
which asserts `TILE_CELLS.is_multiple_of(4)` prior to entering unsafe code.

## Aliasing assumptions

`input` and `macros` are immutable borrows; `output` is `[&mut [f64; 64]; 19]`,
proving disjoint exclusive ownership of all 19 output fields.

## Alignment assumptions

None. `_mm256_loadu_pd` and `_mm256_storeu_pd` are unaligned-safe.

## Lifetime assumptions

All raw pointers come from live fixed-size array references covering the call;
no lifetime is erased or reconstructed.

## Panic behavior

Parameters, forces, fluid populations, densities, and velocities are validated
prior to invocation. Solid lanes are skipped or preserved verbatim via
`_mm256_blendv_pd`. Fluid outputs are validated in canonical `(lane, direction)`
order after return.

## Cancellation behavior

Bounded constant-time 64-cell tile execution with zero allocation; callers poll
cancellation outside the tile.

## Concurrency behavior

Zero global or shared mutable state; safe for concurrent execution across
disjoint tiles.

## Miri coverage

Excluded under Miri (`#[cfg(all(target_arch = "x86_64", not(miri)))]`), where
the dispatcher routes to `trt::scalar_kernel`.

## Model-checking coverage

N/A (pure data-parallel tile arithmetic without synchronization).

## Fuzz/property coverage

Seeded differential batteries in `trt::tests` and `tests/d3q19_simd_battery.rs`
verify bitwise (`to_bits()`) parity against `collide_cell3(Trt)` across arbitrary
solid masks and 3-axis forces.

## Proof obligations discharged by callers

None.
