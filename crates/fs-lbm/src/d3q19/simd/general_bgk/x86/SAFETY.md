# SAFETY: fs-lbm D3Q19 general-force masked BGK AVX2 capsule

## Invariants

`kernel_256` uses x86-64 AVX2 unaligned load, store, blend, and IEEE-754
double-precision arithmetic intrinsics over one fixed 64-cell D3Q19 tile.
`select_kernel` verifies `avx2` and `fma` via `is_x86_feature_detected!` once
per process before admitting `selected_kernel`, which is the only caller of
`kernel_256`. Offsets iterate `0, 4, ..., 60`, so every four-lane load/store
stays strictly within `[f64; 64]`.

## Aliasing assumptions

`input` holds immutable Rust references to `[f64; 64]` and `output` holds
exclusive mutable references `[&mut [f64; 64]; 19]`. Rust's borrow checker
proves `input`, `macros`, and every `output[q]` are mutually non-aliasing.

## Alignment assumptions

None. `_mm256_loadu_pd` and `_mm256_storeu_pd` are explicitly unaligned.

## Lifetime assumptions

No lifetime is erased or reconstructed. All raw pointers derive from live
fixed-size array references covering the complete intrinsic call.

## Panic behavior

Model parameters, per-lane forces, incoming fluid populations, positive fluid
densities, and finite velocities are validated before entering the capsule.
Solid lanes are preserved verbatim via `_mm256_blendv_pd` on mixed chunks and
skipped on all-solid chunks. Fluid outputs are validated in canonical
`(lane, direction)` order after return. No panic path exists inside `kernel_256`.

## Cancellation behavior

One 64-cell tile runs without allocation in bounded constant time. Callers poll
cancellation gates at tile or group boundaries outside this capsule.

## Concurrency behavior

No global or shared mutable state exists inside the capsule; independent tiles
may execute concurrently across worker threads.

## Miri coverage

Miri excludes this intrinsic module via `#[cfg(all(target_arch = "x86_64", not(miri)))]`,
routing the dispatcher to the safe scalar twin `general_bgk::scalar_kernel`.

## Model-checking coverage

N/A (single-tile pure data-parallel arithmetic with no synchronization or
shared mutable state).

## Fuzz/property coverage

Seeded differential tests in `general_bgk::tests` and `tests/d3q19_simd_battery.rs`
verify bitwise (`to_bits()`) parity against `collide_cell3` across all solid mask
patterns, arbitrary 3-axis forces, and `-0.0` edge cases with poisoned outputs.

## Proof obligations discharged by callers

None. `select_kernel` gates CPU features once per process and `selected_kernel`
asserts tile divisibility before calling `kernel_256`.
