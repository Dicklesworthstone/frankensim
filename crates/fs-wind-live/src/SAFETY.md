# SAFETY: fs-wind-live/src/wasm.rs

This module exists only on `wasm32`. It allows `unsafe_code` for one reason:
the 14 `#[unsafe(no_mangle)]` attributes that keep the exported `wind_*` names.
It contains no `unsafe` block, no `unsafe fn`, no raw pointer read or write in
Rust, and no imported host function. Each export forwards to the safe function
of the same name in `instance.rs`, which owns the engine and its buffers. The
rest of the crate, `instance.rs` included, denies unsafe code.

## Invariants

- The 14 exported names are unique in the linked module. They all start with
  `wind_`.
- No export takes a pointer. Every returned pointer comes from a `Vec` or array
  owned by the thread-local `INSTANCE` or `AUDITION` in `instance.rs`, or is
  null.

## Aliasing assumptions

Rust holds no reference into the buffers between calls. The host reads them
through the instance memory. `wind_sources` returns the one buffer that the host
writes: 384 rows of outgoing flows as `f32`. The host must finish writing before
it calls `wind_field`.

## Alignment assumptions

All shared buffers are `f32`, allocated by Rust with the alignment of `f32`.

## Lifetime assumptions

A returned pointer is valid until the next `wind_*` call. `wind_init` replaces
the engine, so every older pointer from `INSTANCE` is stale after it. Growing
the wasm memory detaches JavaScript views, so the host must rebuild its view.

## Panic behavior

A panic traps the call on this target, and no unwinding crosses the boundary.
The host must discard the instance after a trap.

## Cancellation behavior

No `Cx` crosses this boundary. Each call does bounded work, and the host stops
by not making the next call.

## Concurrency behavior

State is `thread_local!` in a `RefCell`. Nothing here is shared between threads.

## Miri coverage

None. The module compiles only for `wasm32` and has no unsafe memory access.

## Model-checking coverage

N/A: no state is shared between threads.

## Fuzz/property coverage

No fuzzing. `apps/instrument-lab/tests/clarinet-live.test.mjs` calls the exports
of the distributed wasm file.

## Proof obligations discharged by callers

The host reads within the lengths that the geometry header and the channel
layout give, and writes only to the `wind_sources` array. A host that writes
elsewhere can corrupt this instance, but nothing outside its own memory.
