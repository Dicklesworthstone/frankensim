# SAFETY: fs-lbm D3Q19 central-moment and reduced-cumulant AVX2+FMA capsule

## Invariants

`kernel_256` executes x86-64 AVX2 + hardware-FMA (`_mm256_fmadd_pd`) intrinsics
over one fixed 64-cell D3Q19 tile. `select_kernel` verifies `avx2` and `fma`
once per process before admitting `selected_kernel`, which asserts
`TILE_CELLS.is_multiple_of(4)` prior to entering unsafe code. Offsets iterate
`0, 4, ..., 60`, keeping all four-lane accesses strictly in bounds.

## Aliasing assumptions

`input` and `macros` are immutable borrows; `output` is `[&mut [f64; 64]; 19]`,
proving disjoint exclusive ownership of all 19 output fields.

## Alignment assumptions

None. `_mm256_loadu_pd` and `_mm256_storeu_pd` are unaligned-safe.

## Lifetime assumptions

All raw pointers derive from live fixed-size array references covering the call;
no lifetime is erased or reconstructed.

## Panic behavior

Model parameters, per-lane forces, fluid populations, positive densities, and
finite velocities are validated prior to entry. Solid lanes are skipped or
preserved verbatim via `_mm256_blendv_pd`. Fluid outputs are validated in
canonical `(lane, direction)` order after return.

## Cancellation behavior

Bounded constant-time 64-cell tile execution with zero heap allocation; callers
poll cancellation at tile or group boundaries outside this capsule.

## Concurrency behavior

Zero global or shared mutable state; independent tiles may run concurrently.

## Miri coverage

Excluded under Miri (`#[cfg(all(target_arch = "x86_64", not(miri)))]`), where
the dispatcher routes to `moment::scalar_kernel`.

## Model-checking coverage

N/A (pure data-parallel tile arithmetic without synchronization).

## Fuzz/property coverage

Seeded differential batteries in `moment::tests` and `tests/d3q19_simd_battery.rs`
verify bitwise (`to_bits()`) parity against `collide_cell3` across
`CentralMoment`, `CentralMomentBulk`, and `ReducedCumulant` models, mixed
zero/nonzero 3-axis forces, and arbitrary solid masks.

## Proof obligations discharged by callers

None.
