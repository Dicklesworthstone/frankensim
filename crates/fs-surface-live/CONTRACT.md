# fs-surface-live

This standalone L6 crate exposes the `fs-vkplate` streaming solver to the
instrument lab. The browser API retains `KitPiece`. Native callers can bind
an `Instrument`, a `SurfaceImpact` and an optional actuator node without
selecting a named preset.

## Boundary

- Input lengths are metres, velocity is metres per second, temperatures
  are kelvin and actuator force is in newtons. The source material and gas
  owners admit the records and keep their thermodynamic state.
- A block returns the computed microphone pressure times the caller's
  declared sensitivity. A sensitivity of one returns pascals. The default
  page mix uses fixed monitor faders. The common-pressure view maps 200 Pa
  to full scale identically across meshes and materials. Neither sensitivity
  enters the mechanical state or its sleep test.
- `KitPiece.fromSettings(piece, scale, rows)` builds a piece from rows of
  `setting<TAB>value`, read by `kit_cards::Setup::read`. A row without a tab
  and an unknown setting are refused.
- A contact refusal in `KitPiece.render` throws a JavaScript error carrying
  the solver diagnosis. No partial output block is published. Release the
  failed piece and start from a new assembly or an earlier copy.
- The solver owns contact, friction, force programs, geometry, receiver
  delay and causal decimation. Initialization settles the physical preload
  before exposure to the user. A copied voice retains the accepted field
  and its receiver history.

## Evidence and limits

G0 and G3 checks cover force reversal on a clamped cover, stationary inputs,
independent overlapping probes, gas and material admission and source loss.
The live grids are coarser than the native reference. The original monitoring
mix and some preset mechanical parameters were fitted to recordings.
Material packs have independent loss declarations. There is no claim of
specimen accuracy, headroom for arbitrary simultaneous inputs or an error
bound outside the spatial and temporal bandwidth of the grid.

## Purpose and layer

Layer L6 standalone browser/native live-binding crate (`[workspace]`, `cdylib` + `rlib`, depends on `fs-vkplate` plus `wasm-bindgen`/`asupersync`/`getrandom` on `wasm32`). Exposes finite-difference membranes, von Kármán shells, enclosed air, contacts, and Rayleigh acoustic pressure receivers via `KitPiece` (browser/WASM) and `Instrument`/`SurfaceImpact` (native).

## Public types and semantics

- Browser WASM export `KitPiece` (`render`, copy/clone, sensitivity scaling) and native bindings `Instrument` and `SurfaceImpact` (plus optional actuator node without requiring a named preset).

## Invariants

- SI inputs (m, m/s, K, N); material and gas owners admit records and own thermodynamic state.
- Declared microphone sensitivity scales only output pressure (`1.0` yields pascals; common-pressure view maps 200 Pa to full scale) and never enters mechanical state or sleep gates.
- Initialization settles physical preload before exposure; copied voices retain accepted field and receiver history.

## Error model

- Contact refusals and invalid material/gas/geometry admissions fail closed: `KitPiece.render` throws a JavaScript error carrying the solver diagnosis without publishing a partial output block; callers release the failed piece and restart from a fresh assembly or prior copy.

## Determinism class

- Same-build deterministic replay from identical accepted geometry, material/gas cards, and ordered impact/actuator inputs; no cross-ISA bit-identity claim.

## Cancellation behavior

- Bounded synchronous per-block streaming owned by the browser AudioWorklet/host or native caller; no internal unbounded loops.

## Unsafe boundary

- `[lints.rust] unsafe_code = "forbid"` in `Cargo.toml`; zero `unsafe` code in this crate.

## Feature flags

- None (`Cargo.toml` defines no optional Cargo features; `wasm32` dependencies are target-gated).

## Conformance tests

- Crate tests covering G0 and G3 (force reversal on a clamped cover, stationary inputs, independent overlapping probes, gas and material admission, and source loss).

## No-claim boundaries

- Live grids are coarser than native references; original monitoring mix and some preset mechanical parameters were fitted to recordings; no claim of physical specimen accuracy, headroom under arbitrary simultaneous inputs, or error bounds outside the spatial and temporal bandwidth of the grid.
