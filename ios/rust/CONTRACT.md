# CONTRACT: frankensim-apple

## Purpose and layer

Small C ABI adapter between the native Apple application and `fs-wasm`. It is
an L6 interface surface and deliberately lives in an isolated workspace.

## Public types and semantics

`frankensim_apple_run` executes one bounded catalog entry and replaces the
calling thread's result packet. `frankensim_apple_result_len` and
`frankensim_apple_result_value` copy that packet without transferring Rust
ownership. `frankensim_apple_last_error` reports the calling thread's status.
`frankensim_apple_commit_byte` spells the revision the kernels were built from,
as `ios/build-rust.sh` states it, or `unknown`.

`src/layout.rs` says what the numbers of each result are: names, units, how many
there are, and which pictures show them (including subject-specific campaign
views: `curve` with optional proven `low`/`high` enclosure bands, `image`,
`plane` with optional critical-path `highlight` links, `surface`, `schedule`
decision DAG, and `map` operating-point credibility grid). `ios/Sources/ResultLayouts.json` is that
table for the app, which decodes, draws and exports results by it and holds no
other description of them. After a change to a kernel's output or to the table,
write the file again with

```bash
FRANKENSIM_WRITE_LAYOUTS=1 cargo test --manifest-path ios/rust/Cargo.toml the_app_has
```

## Invariants

1. All computations call existing `fs-wasm` functions.
2. No allocator-owned pointer crosses the ABI.
3. Every successful result has the documented six-value packet header.
4. Panics are contained and never unwind through Swift.
5. Work sizes are bounded before invoking a kernel.
6. Every result comes apart, to its last number, as its layout says. The app
   refuses one that does not.

## Error model

Error `0` is success, `1` is an unknown experiment, `2` is a caught panic, and
`3` is an invalid result. Failed runs publish an empty packet.

## Determinism class

The adapter adds no nondeterminism. Individual kernel contracts remain
authoritative.

## Cancellation behavior

A kernel call cannot be interrupted. Stop frees the screen at once and discards
the result; the call ends by itself. The test of every kernel prints how long
each one takes, and an app test checks that the processor is idle a second after
Stop. The reed sounds until it is stopped and ends at its next block of 10 ms.

## Unsafe boundary

There are no unsafe blocks or raw-memory operations. Rust 2024 nevertheless
requires the `unsafe(no_mangle)` attribute for stable C symbol names; that
linkage declaration is the only reason the crate permits the `unsafe_code`
lint.

## Feature flags

None.

## Conformance tests

Unit tests pin structured packet shapes, unknown-id refusal, thread-local
replacement, a bounded real-kernel smoke run for every public catalog ID, every
result against its layout at four settings, and the app's copy of the layouts.

## No-claim boundaries

This adapter does not upgrade scientific evidence, authenticate results, expose
the full FrankenSim API, or make a general end-user simulator claim.
