# SAFETY: fs-simd/src/wide4/*

> Registered deterministic FMA-off 4-wide SIMD leaf capsules (bead
> `frankensim-mujoco-robotics-k6d9k.33`, Idea E4). Enforced by
> `cargo run -p xtask -- check-unsafe` (single-line entries in
> `unsafe-capsules.json`, each module `< 300` lines, this `SAFETY.md` beside
> them).

## Modules Covered
- `avx_f64.rs` — `x86_64` AVX (256-bit `__m256d` lane ops, **no AVX2, no FMA**).
- `avx_batch.rs` — `x86_64` AVX (256-bit `__m256d` batch kernels, **no AVX2, no FMA**).
- `avx_f32.rs` — `x86_64` AVX/SSE (128-bit `__m128`, **no AVX2, no FMA**).
- `avx_dispatch.rs` — one-shot runtime `avx` feature check & private safe thunks.
- `neon_f64.rs` — `aarch64` NEON (`2 x float64x2_t`, incl. `vld3q_f64`).
- `neon_f32.rs` — `aarch64` NEON (`float32x4_t`, incl. `vld3q_f32`).
- `wasm_f64.rs` — `wasm32` `simd128` (`2 x v128` `f64x2`).
- `wasm_f32.rs` — `wasm32` `simd128` (`v128` `f32x4`).

## Invariants
1. **CPU feature proof**:
   - On `x86_64`, every `#[target_feature(enable = "avx")]` leaf is reachable
     only through a safe façade (or `select_*` table initializer) that verified
     `std::arch::is_x86_feature_detected!("avx")` on the running CPU. No AVX2
     or FMA instructions (`_mm256_fmadd_*`, `_mm_fmadd_*`) are ever emitted.
   - On `aarch64`, NEON (`advsimd`) is architecturally mandatory; no `vfmaq_*`
     fused instructions are emitted.
   - On `wasm32`, intrinsics compile only under
     `#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]`.
   - Under `cfg(miri)`, all capsules are excluded and `wide4` routes to the
     safe pure-Rust scalar reference in `crates/fs-simd/src/wide4.rs`.
2. **Bounds & pointer validity**:
   - Fixed-array entry points take `&[T; 4]`, `&[[T; 3]; 4]`, `&[[T; 4]; 4]`,
     or `&mut [T; 4]`, guaranteeing exact compile-time extents (`4 * size_of::<T>()`
     or `12 * size_of::<T>()` bytes).
   - Slice batch kernels (`sub_scaled_f64`, `sub_scaled_pair_f64`,
     `batch_recip_f64`, `batch_sqrt_f64`) assert equal lengths BEFORE any
     `unsafe` block and iterate only over `as_chunks::<4>()` /
     `as_chunks_mut::<4>()` fixed-size 4-lane arrays; remainders delegate to
     safe scalar loops.
3. **Strict FMA-off bitwise determinism**:
   - `mul_add_nofma(a, b, c)` is always `add(mul(a, b), c)` (two IEEE-754
     roundings).
   - `min(a, b)` is `if a < b { a } else { b }` and `max(a, b)` is
     `if a > b { a } else { b }` via ordered-quiet compare + bitwise select,
     guaranteeing identical bits for `-0.0`, `+0.0`, `±inf`, and `NaN` across
     AVX, NEON, `wasm_simd128`, and scalar.
   - `sum4(v)` always evaluates `(v[0] + v[2]) + (v[1] + v[3])`.
   - `add_seq4(acc, v)` always evaluates `(((acc + v[0]) + v[1]) + v[2]) + v[3]`.

## Aliasing & Alignment Assumptions
- Shared `&` inputs and exclusive `&mut` outputs satisfy Rust's borrow rules.
- Zero alignment precondition: only unaligned load/store intrinsics
  (`_mm256_loadu_pd`/`storeu_pd`, `_mm_loadu_ps`/`storeu_ps`,
  `vld1q_*`/`vst1q_*`/`vld3q_*`, `v128_load`/`v128_store`) are used.

## Lifetime, Panic, Cancellation & Concurrency
- No raw pointers escape the statement or loop iteration that creates them.
- Length assertions run before entering `unsafe`; no panics occur between a
  load and its paired store.
- Leaf operations are bounded and allocation-free; callers poll `Cx::checkpoint`
  at chunk/tile granularity.
- Pure stateless functions; zero shared mutable state or atomics.

## Verification
- `crates/fs-simd/tests/wide4.rs` verifies bitwise `to_bits()` equality between
  `wide4_ops()` (active ISA) and `scalar_wide4_ops()` across randomized values,
  `±0.0`, subnormals, `±inf`, and quiet `NaN` payloads, plus all tail lengths
  `0..19`.
