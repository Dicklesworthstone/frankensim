# fs-valve-column-live

## Purpose and layer

Layer L3. A flap valve between a pressurised passage and a network of
ducts whose path is switched by sliding pistons, advanced in real time.
Standalone library and browser module. SI units throughout.

The situation is a valve that oscillates on the pressure across it while
the pipe behind it answers: a relief valve that chatters on its discharge
line, a check valve that hammers in a pump, vocal folds under a throat, or
the lips of a brass player. Nothing in the crate is named for a device.
What is built, and with which numbers, comes from a text description.

### Who owns what

| Part | Owner |
|---|---|
| Waves, steepening, wall losses, ports, open end, wall modes | `fs-duct` (`live_duct`, `finite_line`, `open_end`) |
| Flaps, contact, unsteady jet between them | `fs-duct` (`flap_valve`) |
| Overlap of a drilled piston and its casing | `fs-duct` (`valve_port`) |
| Sound of a jet that breaks up | `fs-couple` (`turbulence_noise`) |
| Finger, tongue, lungs and glottis | `fs-biomech` |
| Muscle dynamics | `fs-control` |
| Assembly, order of the step, decimation, rows, browser exports | this crate |

## Public types and semantics

### Inputs

`Description::parse` reads one record per line: gases, ducts, supply,
flaps, chain, diverters, buttons, outside gas and wall modes. It names the
first line that it cannot read. `Column::new` says which part cannot be
built. A diverter's piston is drilled with three short tubes. The gas
crosses from casing to piston at both ends of each, twice on the straight
way and four times through the loop.

`Drive` holds eleven values: reservoir pressure, glottis or inlet area,
gate area, moving mass and stiffness of the flaps, two rest positions of a
flap edge and the travel of four pistons. `Orders` holds twelve: what a
person wants of lungs, tongue, nose, glottis, flaps and fingers. `Body`
turns orders into a `Drive` with the strength, mass and delay of each
muscle. `Stream` runs rows of either. A value moves linearly to its row
over the frames of that row. A piston is ordered at once.

No input is a frequency to sound, a level to reach or a spectrum.

### Outputs

One `Frame` at 48 kHz: outlet flow and the wave that arrives there,
pressures at the inlet and in the pocket before the flaps, flow drawn from
the reservoir, positions of a flap edge, and the jet and gap of the flaps.
`network`, `chain_nodes`, `loop_nodes` and `supply_nodes` give the pressure
and flow at every node for a view. In a browser `watch` picks nodes whose
pressure is noted every few frames with the displacement of the wall modes,
and `drive` gives the controls as the body delivered them. The solve itself
runs at 48 kHz times `substeps`. The outlet is low-pass filtered before it
is thinned out.

## Invariants

- Gas that leaves one node enters another, a reservoir or the open end. The
  lungs lose what `Frame::supply_m3_s` says left them, in the next frame.
- No input is a frequency, a level or a spectrum.
- A shut piston port has no area. Straight way and loop of one piston share
  its travel, so both are partly open while it moves.
- A step does not allocate.

## Error model

`Description::parse` returns the number of the first line it cannot read.
`Column::new` and `Body::new` name the part that cannot be built. `Stream`
refuses a row that is not finite, is cut short or has no frames, and stops
with an error when a state leaves the finite numbers. Nothing is repaired
silently. In a browser a refused row ends `run` with 0.

## Determinism class

The same input gives the same bits from the same build on one target, however
the rows are cut (`src/stream.rs`). Breath noise comes from a counter-based
stream with a fixed seed.

## Cancellation behavior

The crate takes no `Cx`. Each call does the work of the rows it was given and
returns. The host stops by not making the next call.

## Unsafe boundary

`src/stream/host.rs` alone: twelve exported names on `wasm32`, without an
`unsafe` block or a raw pointer access. See `src/stream/SAFETY.md`.

## Feature flags

None.

## Conformance tests

- G0: with the tangent gas law no harmonics grow.
- G1: air is neither made nor lost between lungs, mouth and column, however
  the orders are cut into rows. The pressure stops at the strength of the
  chest. A shut mouth does not leak.
  Swept volume and pressure force of the flaps exchange equal work.
  Shutting a port on moving gas only loses energy.
- G2: a tone in a siren duct grows the Fubini harmonics. Decay in a pipe
  matches Kirchhoff's thermoviscous loss within 4 % from 250 Hz to 4 kHz
  (five lags fitted to the law itself, not to a decay). A bypass lengthens
  the path by its own length and the passage it adds. A shut outlet settles
  on the static balance of the flaps. An open one passes the orifice flow.
- G1: a loop behind shut pistons whose waves have sunk under 0.5 Pa rests
  and costs no work until a piston moves. The lines still awake stay the
  same to the last bit while it does.

The siren duct, the pipe decay and the static balance are the oracles
outside music. The tests stand beside the laws in `fs-duct` and in
`src/body.rs`.

## No-claim boundaries

Plane waves only: no higher duct modes, no bends. Each lip or flap moves in
one plane and its two edges are equal. Four pistons at most. The same input
gives the same output on one target. No bit identity is claimed between
targets.

No maturity is claimed. A chain of four ducts with three diverters and three
wall modes, solved at two steps a sample, ran 2.0 to 2.3 times faster than
real time in a desktop browser (WebAssembly with SIMD, 2026-12-24).
