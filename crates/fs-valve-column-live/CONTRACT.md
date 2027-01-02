# fs-valve-column-live

## Purpose and layer

Layer L3. A flap valve between a pressurised passage and a network of
ducts whose path can be switched by pistons or lengthened by a telescoping section.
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
| Finger, limb, tongue, lungs and glottis | `fs-biomech` |
| Muscle dynamics | `fs-control` |
| Optional suction path, matched restriction and noise | `fs-jet-column-live::SuctionLine`, `fs-duct` |
| Assembly, order of the step, decimation, rows, browser exports | this crate |

## Public types and semantics

### Inputs

`Description::parse` reads one record per line: gases, ducts, supply,
flaps, chain, diverters, buttons, outside gas and wall modes. It names the
first line that it cannot read. `Column::new` says which part cannot be
built. A diverter's piston is drilled with three short tubes. The gas
crosses from casing to piston at both ends of each, twice on the straight
way and four times through the loop.

A `slide` on an unswitched chain names an initially uniform interval,
change in gas path per metre of travel, stroke (m), moving mass (kg) and
drag (N s/m). The first piston slot of a direct drive now holds travel
in metres. Geometry, swept volume and pressure reaction are one port in
`finite_line`. Examples include a pneumatic strut, adjustable resonator
and sliding intake duct. Two ports in series through the same bend are
represented by a single elongation at twice the handle travel.

`Drive` holds eleven values: reservoir pressure, glottis or inlet area,
gate area, moving mass and stiffness of the flaps, two rest positions of a
flap edge and the travel of four pistons. `Orders` holds twelve: what a
person wants of lungs, tongue, nose, glottis, flaps and fingers. `Body`
turns orders into a `Drive` with the strength, mass and delay of each
muscle. `Stream` runs rows of either. A value moves linearly to its row
over the frames of that row. A piston is ordered at once.

For a `grip`, the last four orders interpolate target travel, velocity,
acceleration and anticipated load (m, m/s, m/s², kg). The arm's reflected
inertia and joint speed limits are evaluated at the current reach. Motor
force, viscous drag and the pressure reaction advance the hand at 4 kHz.
The column follows the resulting travel including between body updates.
The body probe appends eight numbers in place of finger traces. They
are travel, speed, exerted and reaction force, reflected mass and three
joint angles (m, m/s, N, N, kg, rad).

An optional `pinch` after `grip` gives the unloaded clearance (m),
squeeze per side (N) and three pairs of knuckle-to-pad offsets (m).
This separates the moving load from the reflected arm mass. The arm
anticipates the specified load, but only the contacts, pressure, stops
and guide drag change the carriage momentum. The fingers use
`fs_biomech::limb::opposition` with the shared force–velocity curve
and an assumed 65 mm fibre. The eight probes then describe carriage
motion, arm effort and pressure reaction, arm mass and arm angles.
Thirteen further values give palm travel (m) and, for the thumb, index
and middle fingers, normal force (N), signed indentation (mm) and two
flexor loads (N). A negative indentation is a gap. G1 checks carriage
momentum at every body step on a pneumatic load. A reach outside the
linearized grip's travel fails the stream.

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

`intake` enables a separate acoustic observer on an open filling port.
An `intake` row supplies a seed, length (m), effective restriction area
(m²) and equally spaced passage areas (m²). The inspiratory flow of the
reservoir sets the restriction pressure drop. The passage transports
waves at four steps per output frame. The `intake()` export gives one
signed outward volume velocity in m³/s per frame of the last order run.
Use its own source location for radiation. The observer has no feedback
to the valve or reservoir. It does not account for radiation from a
separate bypass such as the nose, or the shape of a moving aperture.

## Conformance tests

- G0: with the tangent gas law no harmonics grow.
- G1: air is neither made nor lost between lungs, mouth and column, however
  the orders are cut into rows. The pressure stops at the strength of the
  chest. A shut mouth does not leak.
  Swept volume and pressure force of the flaps exchange equal work.
  Shutting a port on moving gas only loses energy.
  Extending a straight tube draws its added volume from the open end.
  Changing the carriage mass under the same orders changes early travel.
  A closed extension leaves the fixed-column frame probes bit-identical.
  With `intake`, the integrated suction pulse in a straight pump inlet
  agrees with the drawn volume to 1% after propagation and decay.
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

The sliding interval is a one-dimensional moving mesh. It omits local
step scattering at the tube overlap, leaks and moving-wall boundary layers.
The hand has a fixed grasp. It uses a planar reach with a prescribed share
of motion at the shoulder and a hard end stop, without finger slip or
an impact sound model.

No maturity is claimed. A chain of four ducts with three diverters and three
wall modes, solved at two steps a sample, ran 2.0 to 2.3 times faster than
real time in a desktop browser (WebAssembly with SIMD, 2026-12-24).
