# SAFETY: fs-lbm D3Q19 general-force masked BGK NEON capsule

## Invariants

`kernel_neon` uses AArch64 NEON load, store, bitwise-select, and IEEE-754
double-precision arithmetic intrinsics over one fixed 64-cell D3Q19 tile. The
adjacent safe `selected_kernel` thunk is its only caller. NEON is architectural
on AArch64; no optional CPU feature is assumed. Offsets are `0, 2, ..., 62`, so
every two-lane load/store stays strictly within `[f64; 64]`. The safe thunk
asserts `TILE_CELLS.is_multiple_of(2)` before entering unsafe code.

## Aliasing assumptions

`input` holds immutable Rust references to `[f64; 64]` and `output` holds
exclusive mutable references `[&mut [f64; 64]; 19]`. Rust's borrow checker
proves `input`, `macros`, and every `output[q]` are mutually non-aliasing for
the duration of the call.

## Alignment assumptions

None. `vld1q_f64`, `vst1q_f64`, and `vld1q_u64` do not require alignment beyond
element alignment, and `keep_bits` is a local `[u64; 2]` array.

## Lifetime assumptions

No lifetime is erased or reconstructed. All raw pointers are derived from live
fixed-size array references whose lifetimes cover the entire intrinsic call.

## Panic behavior

Model parameters, per-lane forces, incoming fluid populations, positive fluid
densities, and finite velocities are validated before entering the capsule.
Solid lanes are never modified (blended back verbatim via `vbslq_f64` on mixed
chunks and skipped on all-solid chunks). Fluid outputs are validated in
canonical `(lane, direction)` order after the capsule returns. No panic path
exists inside `kernel_neon`.

## Cancellation behavior

One 64-cell tile executes without allocation in bounded constant time. Callers
poll `CancelGate` / `Cx` at tile or group boundaries outside this capsule.

## Concurrency behavior

The capsule holds zero global or shared mutable state and operates exclusively
on caller-owned tile borrows; independent tiles may execute concurrently across
worker threads.

## Miri coverage

Miri excludes this intrinsic module via `#[cfg(all(target_arch = "aarch64", not(miri)))]`,
routing the dispatcher to the safe scalar twin `general_bgk::scalar_kernel`.

## Model-checking coverage

N/A (single-tile pure data-parallel arithmetic with no synchronization, atomics,
or shared mutable state).

## Fuzz/property coverage

Seeded differential tests in `general_bgk::tests` and `tests/d3q19_simd_battery.rs`
verify bitwise (`to_bits()`) parity against `collide_cell3` across all solid mask
patterns, arbitrary 3-axis forces, and `-0.0` edge cases with poisoned outputs.

## Proof obligations discharged by callers

None. `selected_kernel` is private to `general_bgk` and enforces every
precondition on safe Rust types before calling `kernel_neon`.
