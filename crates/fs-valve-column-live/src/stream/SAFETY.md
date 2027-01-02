# SAFETY: fs-valve-column-live browser exports

Only the exported names in `host.rs` use `#[unsafe(no_mangle)]`, and only on
`wasm32`. The module contains no `unsafe` block, no `unsafe fn`, no raw pointer
read or write in Rust and no imported host function. The rest of the crate
denies unsafe code.

## Invariants

- The exports are `text`, `build`, `rows`, `run`, `frames`, `reset`, `field`,
  `body`, `drive`, `watch`, `seen` and `places`. The `intake` feature also
  exports `intake` (an f32 buffer, one value per order frame). The linked
  fs-jet-column-live library may retain its own distinct exports. It owns
  separate thread-local storage and the host does not call those exports.
- No export takes a pointer. Every returned offset comes from a `Vec` or an
  array owned by the thread-local `HOST`, or is 0.
- A row of controls or orders is checked before it is used: a length, a frame
  count or a value out of range ends `run` with 0. A watched node that does
  not exist reads as pressure 0.

## Aliasing assumptions

Rust holds no reference into the buffers between calls. The host reads them
through the instance memory. It writes to three of them: the text that `text`
sized, the numbers that `rows` sized and the node list that `watch` sized. It
must finish writing before its next call.

## Alignment assumptions

Rust allocates every buffer with the alignment of its own type: `u8` for the
text, `f64` for rows and places, `u32` for watched nodes, `f32` for the rest.

## Lifetime assumptions

An offset is valid until the next call that fills or sizes the same buffer.
Growing the wasm memory detaches JavaScript views, so the host must build its
view again after each call.

## Panic behavior

A panic traps the call on this target, and no unwinding crosses the boundary.
The host must discard the instance after a trap.

## Cancellation behavior

No `Cx` crosses this boundary. A call to `run` does the work of the rows it was
given, and the host stops by not making the next call.

## Concurrency behavior

State is `thread_local!` in a `RefCell`. Nothing is shared between threads.

## Miri coverage

None. The attributes take effect only on `wasm32`, and the module has no unsafe
memory access.

## Model-checking coverage

N/A: no state is shared between threads.

## Fuzz/property coverage

No fuzzing. The tests in `stream.rs` drive the same `Stream` without the
exports.

## Proof obligations discharged by callers

The host writes no more than the sizes it asked for, and reads no more than the
counts that `run`, `places` and the crate's constants give. A host that writes
elsewhere can corrupt this instance, but nothing outside its own memory.
