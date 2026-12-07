# CONTRACT: fs-instruments

## Purpose and layer

`fs-instruments` is an **L3 (FLUX)** library crate holding the non-CLI musical instrument
engine modules extracted out of `crates/fs-couple/examples/` under bead
`frankensim-rc-1109-root-3gc12.10.1` so downstream binaries, apps, and `fs-system`
kernel migration harnesses (`.12.5`) can import them as ordinary Rust library modules
without cross-file `#[path]` inclusion and without adding symbols to `fs-couple/src`.

Slice 2 migrates `kettle` (timpani single-headed sealed chamber engine, ~2.1k lines) and
`bar_strike` (TET10 bar + Burton-Miller BEM + Helmholtz resonator + `fs-duct` tube engine,
~6.0k lines), keeping `crates/fs-couple/examples/{kettle,bar_strike}/main.rs` as thin CLI
wrappers calling `fs_instruments::{kettle,bar_strike}::run_cli` with zero arithmetic or
output changes.

## Public types and semantics

- **`kettle`:** profile-defined single-headed tensioned-disk kettle chamber engine
  (`spec`, `model`, `exterior`, `boundary`, `audio`, `tuning`, `execution`, `film_loss`,
  and `run_cli(args)`).
- **`bar_strike`:** struck-bar modal/BEM/tube engine (`bar`, `card`, `description`,
  `observer`, `radiation`, `render`, `resonator`, `tube`, `Structure`, `Strike`,
  `structure`, `strike`, and `run_cli(args)`).
- **`room`:** deterministic 3-D Allen–Berkley image-source room & spaced stereo
  microphone **audition-only** observer (`RoomSpec`, `BellDirectivity`, `MicPolar`,
  `RoomImpulse`, `RoomReceipt`, `compute_room_impulse`, `generate_late_tail`,
  `accumulate_stereo_stem`, `mix_ensemble_stereo`; bead `frankensim-brass-realism-qbn7x.2`).
- **`mutes`:** strictly passive physical brass mute geometry models & moving
  hand/plunger bell-load interpolator exporting to `fs_duct::TabulatedLoad`
  (`StraightMuteSpec`, `CupMuteSpec`, `HarmonMuteSpec`, `HandBellSpec`,
  `MovingBellLoad`; bead `frankensim-brass-realism-qbn7x.3`).
- **`valve_port`:** physical half-valve moving-port circular-lens overlap area,
  quasi-steady Borda–Carnot pressure drop, transient series inertance/resistance,
  seeded port turbulence (`ValvePortNoise`), and energy-bounded felt-stop impulse
  (`ValvePortSpec`; bead `frankensim-brass-realism-qbn7x.7`).
- **`breath_noise`:** deterministic **player-channel / audition-only** upstream
  inspiration noise (`PlayerBreathNoise`, `BreathWindow`, `BreathNoiseSpec`,
  `BreathReceipt { player_channel: true, audition_only: true }`; bead
  `frankensim-brass-realism-qbn7x.5`).

## Invariants

- All arithmetic and output schemas match the original `fs-couple` examples bit-for-bit on
  the same binary and ISA (pure module relocation; zero physics or ordering changes).
- `bar_strike::tube` delegates Doutaut-Matignon-Chaigne wall loss and Levine-Schwinger
  open-end impedance directly to `fs_duct::closed_open`.
- Zero `#[path]` attributes point outside `crates/fs-instruments/`.

## Error model

Card parsing, profile/geometry validation, film-loss pack loading, BEM quadrature bounds,
passivity refusals, and cancellation checks propagate structured `String` or
`Box<dyn std::error::Error>` diagnostics without silently fabricating defaults.

## Determinism class

`BitDeterministic` on identical ISA targets under `ExecMode::Deterministic` and explicit
`CancelGate` scopes; cross-ISA floating-point eigensolve / BEM comparisons remain subject
to documented IEEE-754 rounding tolerances.

## Cancellation behavior

All assembly, modal slicing, BEM solves, and time-stepping entry points thread `CancelGate`
or `Cx` cancellation checkpoints and abort cleanly when tripped.

## Unsafe boundary

`#![deny(unsafe_code)]` crate-wide. Zero `unsafe` blocks.

## Feature flags

- `default = []`: compiles both `kettle` and `bar_strike` against default `fs-couple`
  (`resolved-spatial`) and leaf L0–L3 owners.

## Conformance tests

- `cargo ltest -p fs-instruments --lib --offline --jobs 4`: executes the relocated unit
  tests for both `kettle` and `bar_strike` (excluding any slow BEM renders as gated).
- `cargo lbuild -p fs-couple --example kettle --example bar_strike --offline --jobs 4`:
  verifies the thin CLI entry points compile and delegate cleanly.

## No-claim boundaries

- Relocating these engines from `examples/` into a library crate does not change their
  acoustic grade, calibration status, or kernel-composition status; full replacement by
  declarative `fs-system` `Component` graphs remains tracked under `3gc12.12.5`.
- `material_strings`, `grand_piano`, and `percussion` remain pending later `.10.1` slices.
- `room` and `breath_noise` produce **audition-only** stereo/player-channel signals
  (`audition_only == true`) and MUST NOT replace calibrated anechoic physical pressure
  inside `data/instruments/grade-ledger.jsonl`.
- Nominal convenience constructors in `mutes` and `valve_port` are explicitly labelled
  `authored-estimate` textbook scales (not measured proprietary hardware scans), and
  `MovingBellLoad` convex interpolation guarantees passivity (`Re(Z) >= 0`) without claiming
  full 3-D acoustic boundary-element diffraction accuracy at arbitrary hand angles.
