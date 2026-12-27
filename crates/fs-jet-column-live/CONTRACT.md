# fs-jet-column-live

## Slot and duct

`JetColumn::assemble` joins a moving sheet jet to a sampled duct profile,
including its gas, termination, side branches, optional stub and elastic
wall. A `JetAperture` describes throat area, projection width, plate depth,
clearance and contraction. Each interval receives a supply pressure in
pascals, slot geometry in metres and a slice of dimensionless openings.
The caller gets mean outward volume flows in m³/s, in the order returned
by `outlets_m()`. The observer never enters the momentum solve.
`SuctionBoundary` uses the nonnegative pressure commands of
`fs_duct::live_duct::MatchedRestriction` and supplies the flow-dependent
pressure disturbance. The duct owner solves the inlet pressure and
draw together. The binding owns the noise stream and its volume record.
`SuctionLine` carries that load through a flanged duct specified by its
length, throat and nodal areas. It interpolates two pressure knots at
four substeps per sample and reports mean outward volume flow. A line
at rest gives exact zeros without drawing noise. After first drive,
zero suction still propagates waves. Applications include an extraction
hose, an aspirator and a vacuum inlet. G1/G3 check transit, integrated
volume against the orifice law and an unchanged disturbance clock when
splitting a constant-pressure interval in two.

The moving jet uses a convective history, a reduced shear-layer closure
and a lumped aperture plug. The duct resolves axial waves, with no
claim to resolve 3D turbulence, wide-angle scattering or local shocks.
The substep clock must resolve both the axial grid and the shear layer.
G0 closes local aperture work in a blind test cavity. G1 checks transit
through a suction line. G3 checks probe independence. Replay requires the
same build, feature set, clock, seed and ordered input samples.

The `shear` closure adds span-averaged transverse velocity at the nozzle
**before** convection to the edge. The existing `transport` closure
remains available for paired experiments. The inlet is separate from
the pressure fluctuations produced by impingement. Its stationary
Ornstein–Uhlenbeck process has one slot height of correlation along
the convective path at 0.4 times the jet speed. The 1% intensity is
the axial centreline value in Deo, Mi and Nathan (2008), Fig. 3b,
doi:10.1063/1.2959171. Transverse isotropy, independent spanwise
patches one height wide and a linear onset in Reynolds number from
700 to 1500 are assumptions. G1/G3 check covariance, the quiet limit
and span scaling at an air knife. The same inlet applies to a slot
diffuser or a gasket leak. No individual human turbulence measurement
or resolved turbulent spectrum is claimed.

## Play the flute

One Wasm instance represents one silver concert flute. An input frame is
pressure (Pa), jet length, slot height, width and offset (m), then the
opening fractions of 16 vents. The host writes 1–128 frames and reads
stereo pressure at 48 kHz, at 2 Pa per full scale. A failed setup or
render invalidates the output. The browser has no recording dependency.

The flat device description may append two lengths after the final
branch, a common disk radius and a nonnegative annular land width in metres.
The disk radius must exceed every port radius.
The browser writes that same pair to buffer 14 before setup. Leaving the
buffer zeroed replays the original device without the extra load.
Both routes use `BranchedDuct::set_vent_covers`. A partially lifted valve
accelerates the air between its face and seat. Each branch retains its
own port radius and uses its opening as a curtain area fraction. At
either stop the extra loading has no effect on a stationary fingering.
G3 checks this limit and a small lift on the pressurised tube. The common
disk models neither the changing tilt of individual cups nor pad leakage.

The native script and this binding include the same jet, moving duct and
wall code. Each frame advances the 128-cell bore four times. The live
player chooses two lip positions per fingering from the offline player.
It interpolates at 1 ms knots, opens the tongue, centres the jet during
the attack and moves the fingers. The articulation selector controls
the next change of pitch.

- **Auto** carries the air through overlapping notes up to a perfect
  fourth apart, except on landing at low D.
- **Legato** holds the supply for up to 60 ms after a release. A new
  pitch within a perfect fifth can share that breath. The tongue
  stays clear and the vibrato phase continues while the lips and keys
  move. A recent high note still requires preparation for low D.
- **Tongued** puts a consonant between different pitches even when
  fingers overlap. In all three modes a repeated tap can articulate
  again on unchanged keys. Repeats give the tongue 17–20 ms to interrupt
  the old oscillation. A softer stroke grazes the ridge and opens more
  slowly. Wide leaps and prepared bass attacks retain a firm closure.

On wide leaps outside the prepared bass attacks below,
the player eases the breath to at most 90% while changing fingering,
returning to the selected level by 125 ms. A faster tongue release
supports the upper register on upward crossings.

The recital and keyboard share `tools/player/touch.rs`. Once a millisecond
the host writes a requested pose (21 doubles, buffer 6). `touch()` takes
four 0.25 ms steps for the fingers and keys, limits lip velocity and
acceleration, and writes the resulting pose back. Buffer 7 holds nine
estimated contact forces in newtons (float32, left thumb through little
finger, then right index through little finger) at that knot. The audio
interpolates between knots, so the most recent forces can lead the
acoustic probes by up to 1 ms. A silent player can still hold a fingering.

Buffer 8 reports the same knot on ten lever axes, in the order of
`ACTION`. Each five-float group holds signed advance of the unloaded
pad from the open stop (m), touchpiece stroke (m), the last reaction
(N), flexor tension (N) and signed ligament resistance (N m). A positive
difference between pad advance and stroke is compression. The last
axis is the second lever under the left thumb. The right thumb is a
stationary support in the illustration and has no solved force.

Buffer 15 reports three float32 positions in touchpiece spacings.
Right middle and ring travel from 0 on the main button to 1 on the
neighbouring trill lever. Right little travels from its usual lever
at 0 to three progressively linked rollers and a fourth lever which
seats the last cup alone. Each switch waits for the finger and key
to unload, then uses bounded lateral travel before the next press.
This is a kinematic path along the row. The normal press uses the
same digit, tendon tension and contact state throughout. Tangential
friction and the mass of the extra linkages are omitted.

Buffer 9 takes the 16 doubles of a `FreeBreath` card. Buffer 11 takes
tract length (m), throat (m²) and 45 nodal areas (m²). A pair of zero
cards permits replay of previously solved inlet motion. With a body,
`breathe` follows `touch` at 1 kHz. The blade activation, pressure and lip
geometry determine contact, outlet pressure and gap. Buffer 10 returns
the 16 SI channels of `touch::airways` as floats. The host queues the
48 lip flows (m³/s, doubles) from buffer 12 into buffer 13 in step with
the playing controls for each render. An interrupted intake takes
22 ms to turn around, then 10 ms to restore the outward drive.

The body mechanics come from `fs_biomech::flexion`. The original
`actuation` types remain available as re-exports. Muscle activation
loads opposing elastic tendons. The coupled joint
angles give each digit one flexion coordinate. Compressed fingertip
tissue loads a spring-return key with inelastic stops. A slide or a
reversed gesture retains velocities, activation and tissue deformation.
The B♭, split E and F♯ linkages combine the resulting strokes. Calibration
uses key transit times. The anatomy, forces and lip motion limits are
estimates. See `data/instruments/phrases/flute-allemande.md`.

From rest D4 through E4 get 22 ms of preparation and a broad sheet
(1.72 times the attack opening) that settles between 30 and 100 ms.
A sounding D5 or E♭5 falling directly to D4 gets 50 ms. The player
remembers a previous B4 or higher for 96 ms through intervening keys.
Other drops from there to D4, or drops of at least nine semitones
to E♭4 through F♯4, get 16–18 ms allowing for preparation already
spent on a slide (22 ms without a recent upper note). For a descent of
22 semitones or more to D4 through F♯4, keep the tongue closed for
66 ms to let the old mode decay. A second tap before the tongue opens
continues the same attack. On the B foot and alternating trill levers
the player can wait longer, until the key has seated. These times are
playing choices.

Vertical drags move the breath relative to the slider. MIDI inputs
select fingerings 59–96 (B3 through C7). Velocity, breath, expression
and pressure set the player's support. CC68 requests legato in Auto.
CC92 repeats a firm or brushed consonant at up to eight strokes per
second. The player can also hold or release the blade independently.
Neither gesture restarts vibrato or resets the air column, even on
a repeated note. A firm stroke can leave pressure behind the tongue
while the outlet pressure falls to zero.
Breath can taper down to zero.
Pitch bend and MPE slide change lip reach and aim. The full uncalibrated
mapping is in `data/instruments/phrases/flute-allemande.md`.
Release waits at least 96 ms on very short taps, counted after
the preparation on these bass attacks. A new note can interrupt
immediately. Losing window focus releases held notes. Repeats of
a still-held note key cannot activate another control on return.
A quarter second of free decay precedes idle. The visual probes are
instantaneous snapshots, sampled every second block during a key
exchange, every sixth otherwise and once on the last decay block.

The direct receiver delays 18 pipe flows and the lip flow at −8 mm
separately for each microphone. Web Audio convolves four grouped sources
with reflections through order 16. The mouth and lips share a reflection
group. Differences from the recital include that grouping, omitted
atmospheric absorption and the live-noise feature's Ziggurat draws.
The default feature set retains the native Gaussian sequence for comparison.
The live performance is a separate interpretation. Pitch, register capture
and real-time headroom depend on the playing history and device.

## Build and test

From apps/instrument-lab, with the same prerequisites as the recital,
the wasm32-unknown-unknown target and a fresh output path, run

```sh
cargo test --locked --manifest-path ../../crates/fs-jet-column-live/Cargo.toml --features live-noise
RUSTFLAGS="-Ctarget-feature=+simd128" cargo build --release --locked --manifest-path ../../crates/fs-jet-column-live/Cargo.toml --target wasm32-unknown-unknown --features live-noise
export FLUTE_WASM="${CARGO_TARGET_DIR:-../../crates/fs-jet-column-live/target}/wasm32-unknown-unknown/release/fs_jet_column_live.wasm"
node --test tests/flute-live.test.mjs
node tools/build-flute-live.mjs dist/play
```

For a paired G5 replay, supply `FLUTE_REFERENCE_WASM` and `FLUTE_RECITAL`
to the same Node test. The recital directory contains `device.txt`,
`sheet.txt` and the complete 1 ms `controls.f32` trajectory. This compares
both builds' pressure, inlet flow and every 128-frame probe packet bit
for bit. Both builds must support the same live turbulent load sampler.

The recital's `build-flute.mjs --site` includes the keyboard under
`/flute/play/` and sets cross-origin isolation headers for that path.
Serve over HTTPS or localhost. A worker warms a separate voice for
16 blocks and times 48 more. If the measured portion uses at most
half the audio budget and each group of four fits in 7 ms, the
AudioWorklet can render the current block directly. Scheduling and
device latency still apply. The buffered path runs the same solver in
the worker. Isolation enables a 12-block shared queue (32 ms capacity).
The worklet signals the worker to refill every two blocks. Without
isolation a MessagePort transfers each block. Use `?audio=direct`
or `?audio=buffered` to test either path explicitly.

Run `node tests/flute-live-browser.mjs https://frankensim.org/flute/play/`
against a served build. G2 checks pitch on a scale. G3 checks observation
independence and playing through view changes. G5 compares different
block partitions and checks the worklet against a second instance of
the served engine. These tests cover digital output before the device
driver. They do not certify speaker latency or all mobile devices.

## Purpose and layer

Layer L3 standalone live-binding crate (`[workspace]`, `cdylib` + `rlib`, depends on `fs-biomech`, `fs-control`, `fs-math`, and `fs-rand` aliased as `random`). Couples a moving sheet jet, vented elastic 128-cell duct, biomechanical player touch/respiration, and retarded acoustic pressure receivers for native and WASM/browser hosts.

## Public types and semantics

- Native types `JetColumn::assemble`, `JetAperture`, `SuctionBoundary`, `SuctionLine`, `BranchedDuct::set_vent_covers`, and re-exported `fs_biomech::flexion` actuation types.
- WASM host buffer ABI (`buffers` 6–15, `touch`, `breathe`, `render`, etc.) driving one 48 kHz stereo voice (1–128 frames/block, 2 Pa full scale).

## Invariants

- All physical inputs/outputs are SI (Pa, m, s, m³/s, N); substep clock resolves both the 128-cell axial grid (4 substeps per 48 kHz sample) and shear-layer convection.
- Observer probes never enter the momentum solve; a suction line at rest produces exact zeros without drawing noise; vent cover disk radius must strictly exceed every branch port radius.
- Failed setup or render invalidates output; no recording dependency exists in the browser path.

## Error model

- Invalid aperture/duct/vent-cover geometry, nonfinite inputs, out-of-range block sizes, or biomechanical/respiratory solver refusals fail closed and invalidate the setup or audio block.

## Determinism class

- Bit-identical replay within the same build, feature set (`live-noise` vs default Gaussian sequence), clock, RNG seed, and ordered control stream (verified by paired G5 recital comparison in `tests/flute-live.test.mjs`). No cross-ISA bit-identity claim.

## Cancellation behavior

- Bounded synchronous per-block (1–128 frames) and 1 kHz touch/breath stepping owned by the host AudioWorklet/Worker or native caller.

## Unsafe boundary

- `unsafe` is restricted strictly to `#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]` ABI symbol export attributes in `src/lib.rs` for the WASM buffer interface.

## Feature flags

- `live-noise`: switches the turbulent inlet noise sampler to Ziggurat draws for real-time browser builds; default retains the native Gaussian sequence for paired offline comparison.

## Conformance tests

- Rust integration tests `tests/voice.rs` (`cargo test --locked --manifest-path crates/fs-jet-column-live/Cargo.toml --features live-noise`) plus Node/browser suites `apps/instrument-lab/tests/flute-live.test.mjs` and `flute-live-browser.mjs` covering G0 (aperture work closure), G1 (suction transit, OU covariance), G2 (scale pitch), G3 (probe independence, vent covers), and G5 (bit-exact paired replay and block-partition invariance).

## No-claim boundaries

- Reduced axial duct and convective shear-layer closures; no claim of 3D turbulence, resolved turbulent spectra, wide-angle scattering, local shocks, individual cup tilt or pad leakage, human turbulence measurements, speaker/driver latency, or universal mobile device headroom.
