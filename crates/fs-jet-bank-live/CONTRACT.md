# fs-jet-bank-live

The binding re-exports `SupplyLine` and `slot::ValveStroke` from
`fs-duct::live_duct`. Live and offline controls use the same `StagedValve`
clock. The rack supplies the pocket dimensions, command times and
choice of shared or independent pressure.

`SupplyLine` advances an axial feed with an optional dead-end pocket. It
receives simultaneous volume demands in m³/s. A positive draw lowers
the pressure at the near junction. The far end radiates to a reservoir.
The caller samples the current pressure perturbation in Pa before
advancing the connected loads, then submits their interval mean flows
together. This is a staggered acoustic coupling.

`SlotTube` describes a pressure-driven slot discharging across a tube
opening. `discharge` solves one implicit aperture exchange between the
jet and duct. The shear-layer pressure acts on the moving plug.
The microphone receives the outward opening and termination flows.
Only the vibrating gas produces the signal. The reduced plane-wave
duct, empirical spreading and turbulence closures, compact radiation
and specular room model do not resolve 3D turbulent flow or diffraction.
`ValveStroke` is a prescribed input trajectory. Valve mechanics and
regulator dynamics are outside this model.

The browser adapter accepts the existing 13-field pipe descriptions,
48 kHz clock and 1–128 frame requests. A rack contains at most 64
pipes. `shared_wind` selects the common feed and the separately supplied
rank remains independent. `render` returns pressure samples and
simultaneous probes. Failure invalidates the block. Replay requires
identical geometry, clock, build, random stream and control schedule.

G1 checks free-space pressure and first wall images. G2 measures the
pitch and release of a tube from a fixed geometry. G3 compares two
intermittent pneumatic tool loads with one equivalent downstream draw
and checks cancellation of a balanced supply and return. Tests cover
the numerical model and make no claim of measured room or supply fidelity.

## Purpose and layer

Layer L3 standalone live-binding crate (`[workspace]`, `cdylib` + `rlib`, depends only on `fs-math`). Implements jet-excited acoustic columns (`SlotTube`) coupled to a common or independent pneumatic `SupplyLine` with staggered acoustic coupling and compact specular radiation.

## Public types and semantics

- Re-exports `SupplyLine` and `slot::ValveStroke` (matching `fs-duct::live_duct`), plus `StagedValve` and `SlotTube` (`discharge`).
- WASM/browser buffer exports (`init`, `render`, etc.) accepting 13-field pipe descriptions at 48 kHz for racks of up to 64 pipes with `shared_wind` toggle.

## Invariants

- SI units throughout (m, s, Pa, m³/s); 48 kHz sample clock; rack size 1..=64 pipes; render block size 1..=128 frames.
- Staggered coupling invariant: caller samples junction pressure perturbation before advancing connected loads and submits simultaneous interval mean volume flows together.
- Only vibrating gas contributes to microphone output; failure invalidates the entire output block.

## Error model

- Invalid rack/pipe geometry, out-of-range block sizes, nonfinite parameters, or implicit aperture solver failure fail closed and invalidate the block without exposing partial samples.

## Determinism class

- Deterministic replay given identical geometry, sample clock, build, random stream, and control schedule; no cross-ISA bit-identity claim.

## Cancellation behavior

- Bounded synchronous per-block (≤ 128 frames) stepping owned by the host caller; no background threads or unbounded loops.

## Unsafe boundary

- `#![deny(unsafe_op_in_unsafe_fn)]` in `src/lib.rs`; `unsafe` is restricted strictly to `#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]` ABI symbol export attributes for the WASM host boundary.

## Feature flags

- None (`Cargo.toml` defines no optional Cargo features).

## Conformance tests

- Integration test suite `tests/voice.rs` covering G1 (free-space pressure and first wall images), G2 (pitch and release from fixed geometry), and G3 (intermittent pneumatic tool loads vs equivalent downstream draw, balanced supply/return cancellation).

## No-claim boundaries

- Reduced 1D plane-wave duct, empirical spreading/turbulence closures, compact radiation, and specular room model only; no claim of 3D turbulent flow, diffraction, valve/regulator mechanics, or measured room/supply fidelity.
