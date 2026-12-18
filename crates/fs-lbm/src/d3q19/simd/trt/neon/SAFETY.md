# SAFETY: fs-lbm D3Q19 general-force masked TRT NEON capsule

## Invariants

`kernel_neon` executes AArch64 NEON load, store, bitwise-select, and IEEE-754
double-precision arithmetic over one fixed 64-cell D3Q19 tile. `selected_kernel`
is its sole caller and asserts `TILE_CELLS.is_multiple_of(2)` before entering
unsafe code. Offsets are `0, 2, ..., 62`, so every two-lane access stays in
bounds.

## Aliasing assumptions

`input` and `macros` are immutable borrows; `output` is `[&mut [f64; 64]; 19]`
proving disjoint exclusive ownership of all 19 output fields.

## Alignment assumptions

None. NEON loads and stores are unaligned-safe.

## Lifetime assumptions

All pointers derive from live fixed-size array references covering the call; no
lifetime is erased or extended.

## Panic behavior

Parameters, forces, fluid populations, densities, and velocities are validated
prior to invocation. Solid lanes are skipped or preserved verbatim via
`vbslq_f64`. Fluid outputs are validated in canonical `(lane, direction)` order
after return.

## Cancellation behavior

Bounded constant-time 64-cell tile execution with zero allocation; callers poll
cancellation outside the tile.

## Concurrency behavior

Zero global or shared mutable state; safe for concurrent execution on disjoint
tiles.

## Miri coverage

Excluded under Miri (`#[cfg(all(target_arch = "aarch64", not(miri)))]`), where
the dispatcher routes to the safe scalar twin `trt::scalar_kernel`.

## Model-checking coverage

N/A (pure data-parallel tile arithmetic without synchronization).

## Fuzz/property coverage

Seeded differential batteries in `trt::tests` and `tests/d3q19_simd_battery.rs`
verify bitwise (`to_bits()`) parity against `collide_cell3(Trt)` across arbitrary
solid masks and 3-axis forces.

## Proof obligations discharged by callers

None.
