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
- **`bell_strike`:** profile-defined struck church bell engine (`BellCard`,
  `BellStation`, `BellStructure`, `BellRadiation`, `BellStrikeResult`,
  `solve_bell_modes`, `build_bell_bem_surface`, `radiate_bell_modes`,
  `strike_bell`, `format_partials_tsv`, `shallow_spherical_panel_s2_frequencies`,
  `reissner_soedel_shallow_spherical_hz`, and `run_cli(args)`), composing
  `fs-plate::shell::{profile::revolve, mitc::assemble_mitc3p, modes_shell}`,
  closed double-walled `fs-bem` Burton-Miller radiation, tracked vacuum bronze
  loss (`data/matdb/`), `fs-dcontact::impact::PowerImpactor`, and
  `fs-couple::modal_acoustic_time` into a partials table and WAV files
  (bead `frankensim-rc-1109-root-3gc12.29.58`).
- **`chain`:** declarative composable instrument-chain lowerer and renderer
  (`ChainDescription`, `ChainOverrides`, `ChainRenderResult`,
  `ChainEnergyLedger`, `compile_magnetostatic_pickup`, `render_chain`,
  `write_chain_outputs`, `line_amplitude`, `run_cli(args)`), lowering
  `frankensim.instrument-chain.v1` files directly onto existing workspace
  owners (`fs-modal::pinned_span`, `fs-couple::pickup::field::MaterialPickupMap`,
  `fs-phs::circuit::CircuitDae`, `fs-phs::device::{TriodeStage, DiodeClipper}`,
  `fs-couple::speaker::TsDriver`, `fs-couple::thin_plate::certified_radiators`,
  `fs-couple::render::ReedBoreVoice`, and `fs_instruments::room`) without any
  instrument-specific physics module (bead `frankensim-rc-1109-root-3gc12.29.57`).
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

- The original WAV and report paths retain the same arithmetic and ordering. Direct
  `bar_strike` runs also write `<bar>-decay.tsv`. Each row ends at the indicated frame
  count. Pressure is RMS over the frames since the previous row. Energy is sampled
  after each frame during contact, then about every millisecond and at the end.
- A free strike saves `<bar>-force.tsv` from step zero up to separation. To compare
  a second assembly under the same load, use `bar_strike CARD.bar --force-tsv
  HISTORY.tsv OUT_DIR` or `bar_strike --instrument DESC.tsv CONFIG --force-tsv
  HISTORY.tsv OUT_DIR`. The first TSV row pairs `step_hz` with the integer solver
  rate (`rate_hz × substeps`). The header `step`, `force_n` precedes consecutive
  zero-based steps and finite nonnegative loads in newtons. Each value is held
  over one step in the card's strike direction, then the remaining steps after
  the history carry zero load. Empty, off-grid and overlong inputs are refused.
  Keep the strike location fixed when comparing responses.
- `bar_strike::render::Mallet` names `fs_dcontact::impact::PowerImpactor`.
  The direct, cavity and tube bodies use `fs_modal::time::ports::ModalPort`
  to read displacement and distribute the conjugate force through the same
  signed shape, including rigid motion. An incompatible shape returns an
  invalid scalar reading and the render refuses before stepping.
  The renderer supplies the projected surface displacement, commits the
  mass step after the bar accepts its force and ends the single stroke
  when the returning mass first clears the surface. Subsequent samples
  retain the outgoing kinetic energy and zero contact storage.
- `prescribed-force-render` records the input digest, step count and rate. It
  bypasses the mallet law and leaves mallet, contact and contact-residual cells
  empty in the direct-bar trace. This is a controlled load comparison. Replaying
  a simulated force supplies no independent measurement of the mallet or bar.
  G3 checks exact pressure replay and matching energy at 1, 2 and 4 substeps.
- The free body uses `fs_modal::transfer::rigid_body_basis` on the assembled
  mass and all xyz coordinates in node order. The card selects the strike
  station. Its downward unit load reads the negative z component of each
  field there, also used to recover displacement in the strike direction.
  The six fields remain available for normal velocity on the wetted surface.
- From rest, signed modal work equals elastic kinetic plus strain plus rigid drift
  plus integrated loss plus the reported bar residual (all J). Explicit self-radiation
  is a subset of loss. The remaining loss belongs to the card and can include air.
  Mallet kinetic energy and the contact potential Fδ/(α+1) are separate. Their sum
  plus modal work differs from initial mallet energy by the contact residual.
  G1/G3 `bar_decay_partition` checks an analytic pulse, a receiver null and time
  refinement. Receiver pressure gives no independent outward power estimate.
  Coupled cavity and tube runs omit this trace because they have additional stores.
- The strike JSON identifies PCM16 with `wav_blake3` and the separate Float32
  pressure file with `f32_wav_blake3` (domain `org.frankensim.bar-strike.pressure-f32.wav.v1`).
  Both use the recorded frame count, receiver and pascals per full scale. The
  clipped sample count applies only to PCM16.
- The CLI records the executable separately in `renderer_blake3`. On Linux it
  reads the running image through `/proc/self/exe`. Other targets hash the file
  at `current_exe()` and assume it stays in place. `inputs_blake3` identifies
  the exact card text, three wood input roles, gas, optional loss law and either
  the free mallet's contact and properties or the prescribed force file.
  Description mode also records the original description
  and selected configuration. All these hashes are ordinary BLAKE3 over the
  bytes consumed. The build fields describe the crate version, platform and
  debug assertions. They do not certify dependency features or a source commit.
  The observer identifies the main pressure WAV. The narrow comparison file
  has no such binding. These records give replay identities, with no claim of
  specimen equivalence or authenticated authorship.
- `bar_strike::tube` delegates Doutaut-Matignon-Chaigne wall loss and Levine-Schwinger
  open-end impedance directly to `fs_duct::closed_open`.
  Both sides of the mutual load start at rest and supply their previous
  endpoint velocity and acceleration before the next force change.
  `fs_modal` supplies the physical viscous rates and endpoint accelerations.
- The elastic band keeps the first passing window count. On the fourth and
  final count `fs_modal::slice_windows_refined` may spend one unused shifted
  solve per over-wide mode on projected inverse iteration. The original
  pencil, half-width limit, work and factor budgets still apply. This tests
  the discrete eigensolve only. Mesh error and physical tuning are separate.
- The load card supplies mass in kg, Rayleigh coefficients in 1/s and s,
  and an optional dimensionless whole-mode loss factor. The reader rejects
  ambiguous entries and viscosity in Pa s. `fs_material::visco` evaluates
  the modal damping. A fitted loss retains its stated measurement scope.
- Each air mode uses `fs_modal::time::linear_step::HeldMode`.
  `fs_phs::harmonic::impedance::LoadedMode` applies the reflected load
  and normalizes the mouth transfers at the isolated column frequency.
  The 19-point disk is the circular case of `fs_bem`'s
  `helmholtz::bc::incident::ellipse_points`. Its `UniformVolumePort`
  supplies the rigid scattering drive and averages the returning pressure.
  `fs_phs::mechanical::MutualLoad` applies reciprocal forces to the retained
  pairs. Positive mass and resistance forms do not certify the lagged time
  step or the nearest-mode approximation. The cavity uses `PressureQuad`
  with the existing covered fraction and whole-face mean displacement.
- The bar samples its actual structural nodes through
  `fs_bem::panel3d::SpherePanels::from_structured_grid`. Strides must divide
  cell counts. The bar and both kettle boundaries use
  `fs_phs::mechanical::TriangleTrace` for mean normal motion. The kettle
  retains its inward coordinate sign and fixed wall. Its pressure reaction
  uses `fs_phs::harmonic::impedance::surface_effort` on that same shape.
  The pressure observer converts the complete interleaved acceleration
  history at the output clock with `fs_modal::time::decimate::Decimator`.
- `fs_aeroac::room::aperture::VolumeReceiver` observes volume acceleration
  at the output rate in free space (tube) or a rigid half-space (cavity).
  The point source adds no loading, screening or finite-mouth directivity.
  The history length depends on flight time. Modal windows and radiation
  solves use at most eight workers per phase while retaining every job.
- The kettle's flat mallet uses `fs_plate::loading::uniform_disk` on the actual
  film mesh. Its four felt histories keep the +x, +y, −x, −y order and each
  site receives one quarter of the face area. Clearance is for the whole face.
- The optional kettle film loss uses `fs_material::visco::ModalLossFactor`
  to weight the measured loss tangent by the bending fraction from
  `fs_plate::modal_stiffness_shares`. The comparison assembly retains the
  actual supports and removes prestress. The tensioned film requires a share
  strictly below one.
- The kettle checks simultaneous port power and the reciprocal projection
  through `fs_phs::harmonic::impedance`. The 2% asymmetry ceiling and the
  resistance bound still apply before a sample can replace the original.
- The kettle supplies every film velocity endpoint to
  `fs_modal::time::decimate::Decimator::preview_interval_rates`. The initial
  velocity history is zero. Each accepted pressure frame retains its final
  film velocities for the next interval. The impactor is excluded.
- Both kettle pressure paths call `fs_vfit::observation::fit_interleaved`.
  Even indices include both band endpoints and supply at least 2n + 1
  samples for order n. Odd indices measure the frozen filter at 48 kHz.
  Peak and RMS complex error relative to the training peak must be at
  most 0.15 and 0.05 respectively. A silent fit requires silent audit rows.
- The optional `air_finite_tail_hz` band above the live cavity cutoff uses
  `fs_modal::residual_flexibility`. The cavity supplies the overlap integrals
  and pressure normalization. Its retained oscillators and the static inertia
  of the remaining groups share the head's coordinates. `BandResolution`
  keeps the exterior load dynamic and groups adjacent pressure frequencies
  within 0.1%. The phase and coupling limits are 0.9π rad and 0.25 per
  mechanical step. The signed coupling divided by angular frequency
  supplies each inertial row to `fs_modal::added_inertia::Projection`. Only
  after the physical modes and the remapped loads are ready does the film
  take the updated mass. One G3 check adds the 300–1200 Hz band at fixed low
  modes and tests the change in motion and total energy balance. A second
  isolates an antisymmetric pair and doubles the density at fixed sound
  speed. With no extra dynamic states, the added mass on the physical mesh
  must double. These are finite lossless bands with no estimate above the
  upper edge or validation against a measured fluid-filled vessel.
- A kettle card may repeat `mallet_force,sample,force_n` in strictly increasing
  zero-based mechanical sample order. The hand force starts at zero and holds
  until changed. Positive pushes the mallet toward the head, negative pulls it
  back. The same felt, head, air and optional edge states continue across events
  in both CSV and WAV runs. The CSV adds `mallet_force_n` for driven cards and
  reports total `supplied_work_j` per step across all external ports. The force
  is applied to the mallet, while the felt law determines the impact on the head.
  The rim and hand use `fs_modal::time::ports::HeldForce` on the same
  mechanical clock. Each adds to an immutable external load using its
  own inverse square root mass. G1 checks their combined work against
  force times travel, including the external bias on each coordinate.
  The pickup reads only the head's position pairs. A shape mismatch
  returns a nonfinite displacement.
  The two-impact G1/G3 test uses an illustrative head and prescribed hand forces.
  It makes no claim about a measured roll, bearing losses or player technique.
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
