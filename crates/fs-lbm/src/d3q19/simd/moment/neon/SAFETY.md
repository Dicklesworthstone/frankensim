# SAFETY: fs-lbm D3Q19 central-moment and reduced-cumulant NEON capsule

## Invariants

`kernel_neon` executes AArch64 NEON + hardware-FMA (`vfmaq_f64`) intrinsics
over one fixed 64-cell D3Q19 tile. `selected_kernel` is its sole caller and
asserts `TILE_CELLS.is_multiple_of(2)` before entering unsafe code. Offsets
iterate `0, 2, ..., 62`, so every two-lane access stays strictly in bounds.

## Aliasing assumptions

`input` and `macros` are immutable borrows; `output` is `[&mut [f64; 64]; 19]`,
proving disjoint exclusive ownership of all 19 output fields.

## Alignment assumptions

None. `vld1q_f64`, `vst1q_f64`, and `vld1q_u64` are unaligned-safe.

## Lifetime assumptions

All raw pointers derive from live fixed-size array references covering the call;
no lifetime is erased or reconstructed.

## Panic behavior

Model parameters, per-lane forces, fluid populations, positive densities, and
finite velocities are validated prior to entry. Solid lanes are skipped or
preserved verbatim via `vbslq_f64`. Fluid outputs are validated in canonical
`(lane, direction)` order after return.

## Cancellation behavior

Bounded constant-time 64-cell tile execution with zero heap allocation; callers
poll cancellation at tile or group boundaries outside this capsule.

## Concurrency behavior

Zero global or shared mutable state; independent tiles may run concurrently.

## Miri coverage

Excluded under Miri (`#[cfg(all(target_arch = "aarch64", not(miri)))]`), where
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
