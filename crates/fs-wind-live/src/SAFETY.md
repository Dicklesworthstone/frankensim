# SAFETY: fs-wind-live Wasm exports

The exported symbols exist only on `wasm32`. Only the exported names use
`#[unsafe(no_mangle)]` or `#[unsafe(export_name = "...")]`. No module contains an `unsafe` block, an
`unsafe fn`, a raw pointer read or write in Rust, or an imported host
function. The rest of the crate denies unsafe code.

## Invariants

- The default module has unique `wind_*` exports. The fine-grid module
  exports `oboe_init`, `oboe_listen`, `oboe_block`, `oboe_touch`, `oboe_breath`,
  `oboe_posture`, `oboe_recovery`, `oboe_begin`, `oboe_span`, `oboe_stereo`, `duduk_open`,
  `duduk_bridle`, `duduk_rest`, `duduk_span` and `duduk_play`.
- The optional `valve-player` module replaces the fine-grid entry points
  with `valve_init`, `valve_paths`, `valve_listen`, `valve_gesture`,
  `valve_rest` and `valve_span`.
  Read at most eight header floats after a non-null init. After a
  successful span of n frames read n samples at 0, 330 probes at 128
  and n records of 34 floats at 458. Read the last 25 fields per record
  only when requested. Before the first span, a non-null result
  from `valve_paths(k)` allows writing 50 × k floats (257 ≤ k ≤ 65536).
  Once `valve_listen` succeeds, each span also permits reading n left
  samples at 4810 and n right samples at 4938. Offsets count floats.
  Each borrow expires on the next export.
- The optional `folded-player` exports are `folded_init`, `folded_pose`,
  `folded_span` and `folded_rest`. A successful init returns six floats
  (sample rate, maximum frames, cells, substeps, probes and tip fields).
  A non-null span of n frames (1 through 128) permits reading n microphone
  samples at 0, 259 final probes at 128, and n × 16 tip values at 387.
  Offsets count floats, not bytes. Copy before the next call.
- No export takes a pointer. Every returned pointer comes from a `Vec` or array
  owned by the thread-local `INSTANCE` in `instance.rs`, `PLAYER` in
  `axial_packet.rs`, `valve_packet.rs` or `profile/folded/packet.rs`,
  `LIVE` in `profile/ghamish.rs`
  or `AUDITION` in `audition.rs`,
  or is null.

## Aliasing assumptions

Rust holds no reference into the buffers between calls. The host reads them
through the instance memory. `wind_sources` allows writing 384 rows of
outgoing flows as `f32` before `wind_field`. A room path buffer is
writable only between its allocation and the next export.

## Alignment assumptions

All shared buffers are `f32`, allocated by Rust with the alignment of `f32`.

## Lifetime assumptions

A returned pointer is valid until the next export call. Each initializer replaces
the engine, so older voice pointers are stale after it. Growing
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
of the distributed default wasm file. `apps/instrument-lab/tests/oboe-live.mjs`
exercises the fine-grid module and compares its output with the audio graph.

## Proof obligations discharged by callers

The host reads within the lengths that the geometry header and the channel
layout give, and writes only to explicitly writable arrays. A host that writes
elsewhere can corrupt this instance, but nothing outside its own memory.
