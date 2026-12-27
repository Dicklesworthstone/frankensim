# Impact assembly and pressure receiver

The assembly prepares tensioned spans and a modal support from explicit
geometry, material and contact inputs. It uses `fs_modal` for modal flow,
`fs_couple::fiber_pad` for compression and creep, and
`fs_couple::flexure_link` for driven beam motion. Signed surface velocities
feed a Rayleigh half-space receiver. `PressureStream::step_pressure` yields
pascals. Float output uses a fixed declared full-scale pressure.

The browser binding maps the piano description and controller events onto
this system. The keyboard, score and sensor choices belong to this assembly.
An independent user of the mechanical blocks needs none of them. The
published dimensions, estimated losses and extension assumptions are in
`data/instruments/descriptions/piano`. The unbound wire spectrum is an
estimate. The model omits unresolved coordinates and reports retired energy.

G0 and G3 tests cover contact force, energy, material substitutions and
pressure decimation. G5 checks replay and copying within a single build.
No cross-ISA bit identity, measured specimen accuracy, perceptual grade,
or universal real-time rate is claimed.

The playable board reader accepts at most 128 modes. For convergence
comparisons the native offline reader admits up to 1024 modes, with at
most 33,554,432 mode samples in the surface array. Both use the same
geometry, damping and port decoder. G0 tests cover the separate limits
and round trips. A larger slice alone certifies neither convergence nor
the quality of an individual instrument.

## Two listening positions

`listening_pair` observes a single board in the common frame [m] with
two independent direct Rayleigh apertures. Both consume the current
surface velocity at every sample, even on a single-channel read.
`render_pair` writes equal planes of pressure divided by the same fixed
full-scale pressure. A clipping count describes frames on which either
pressure reaches the limit. Delay reports the earliest arrival, while
the work estimate includes both receivers. This path admits a single
aperture basis (up to 128 modes), room air without atmospheric filtering
and one sample clock. It does not include a room, head or pinnae.
G3/G5 in `tests/touch.rs` compare both traces to independent observers
through silent time, key attack, odd block boundaries and a copied state.

### Enclosed surface observation

An optional `field::FieldPair` replaces both free-space integrals before
motion. The fixed geometry and boundary laws give a signed radiation
matrix in Pa per unit generalized acceleration, indexed by travel time,
mode and receiver. Generalized velocities enter on every mechanical step.
Both sums use the shared bandlimited derivative. The matrix includes the
direct rays once. Air in the enclosure does not load the surface in return.
Applications include a machine guard, duct wall or partition in a room.

The first 64 frames must be zero. Later arrivals permit exact block
partitioning in flight with no extra queue delay. Limits are 128 modes,
131072 frames and six million coefficients. The product count excludes
FFT work. Clones share the cold plans and copy the histories. The shorter
native continuation format refuses a field. Bind the source file and its
signed mode shapes together at preparation. Matching frequencies alone
cannot distinguish reflected or sign-flipped bases.

G1/G3 in `tests/touch.rs` check the two acoustic sums of three compact
pistons against direct summation across every partition boundary and
verify that changing the observation preserves mechanical energy. These
tests address the operator. The room shape, absorption, specular paths
and truncation order remain estimates. On the paired keyboard the original
per-key wire loss follows a change of tension or unison tuning as long as
the speaking lengths, wire sections and counts are unchanged.

A course's strings share one length, wire and tension card. Their pitches
differ by one even step from string to string, or by one offset in cents
per string (`Course::string_cents`, column 12 of the scale file), so a
group of nearly equal cables can be tuned as it was measured. A course
that gives both forms, an offset for a string it does not have, an offset
over 100 cents, or an offset for its only string is refused. The offset
moves the tension only.

The strings may also differ in bending rigidity (`Course::string_rigidity`,
column 6 of the scale file: the course's value, alone or followed by the
relative difference of each string, zero on average). The tension of each is set so that its first mode keeps its own
tuning, so members that agree at the first mode part at the higher ones as
the square of the mode number. A difference stands for the wire's thickness
and for the length between its supports alike; mass, length and loss law
stay the course's. G0 in `blocks/impact_strings/geometry.rs` checks three
hoist ropes on one crosshead against the pinned-beam law and the refusals.

A wire can carry a loss factor of its own (`string_loss_factor`, in
`[0, 0.1)`): each partial then loses the same part of its energy per
radian, at every frequency, beside gas drag and bending loss. It acts on
the string's motion relative to the chord between its supports. It is an
identified number whose source the caller names, and it is refused beside
RT-0425's fitted law, which already holds it. G0 in
`tests/string_damping.rs` checks the decay per cycle and the refusal.

## Continuing a native recording

`kernel::continuation::Recording` cuts at complete 2,048-sample blocks
with all impactors caught. A guide may be moving and strings may still
ring. The caller supplies a fresh assembly and the same run identity.
The native example binds this identity to the executable, prepared
description, controls and input data and checks the saved bytes on read.
Save the velocity history in the receiver's static basis before rounding.
Replaying it restores the finite pressure history including the delay
and FFT phase. This path refuses atmospheric memory and delay budgets
that cannot fit that history.

G5 in `tests/string_stretching.rs` compares continued pressure and
mechanical state with a single run across a guided release and restrike.
This is a local same-build continuation. It provides no interchange or
live audio-thread guarantee.

## Guided returns

An optional gravity follower uses metres, seconds and positive closing
acceleration in m/s². A rising driver lifts the sliding weight. On release
the weight follows a slower driver or falls freely until caught. The seat
and moving catches are perfectly inelastic. Prescribed support motion has
no reciprocal force port and the guide has no prescribed mass. Its lifting
work and impact heat are outside the vibrating system's ledger. The squared
fraction of remaining compression scales its existing passive pad drag.
The active and sympathetic coordinates share the same moving pad. The
unguided setting retains the normalized instantaneous unloading law.

`tests/guided_return.rs` checks a gravity brake against the ballistic
solution (G1), separation, release speed, recapture and ledger closure (G3),
and cloned continuation during a fall (G5). Discrete guide travel is a
reduced boundary condition. There is no prediction of guide noise, bounce,
friction, or individual regulation errors.

## Motion of a tensioned span at a moving support

Guy wires on a mast, overhead conductors on a crossarm and the two runs
of a tensioned belt all return forces to a moving support. Positive axial
motion lengthens the front span and shortens the opposing span. The same
sign acts on the returned impulse. FSLPBRD3 carries the signed projections
of both axial and sideways motion at the offset attachment. Earlier
tables retain their interpretation and cannot supply a missing direction.

An optional second transverse band (Hz, zero to disable) loads the same
structure with its own chord mass, tension stiffness and partials. It
shares isotropic wire constants, pad location and lift. The lateral to
normal viscous drag ratio defaults to one. The excitation is normal.
Only the support transfers energy across the two polarizations. Nonlinear
extension currently includes only the normal transverse slope. No torsion,
sliding at the support or measured directional loss is claimed.

G1/G3 in `tests/string_stretching.rs` compare opposing guys on a moving
mast with their symmetry prediction and independent orthogonal spans,
including partial braking and energy closure. G5 exercises continuation
through a change of active set.

At a cable's zero crossing, a low instantaneous slope alone does not
admit dormancy. The gate includes transverse kinetic energy. A dormant
cable is straight, not gone: its lengthwise stiffness, inertia and loss
are linear in the motion of its support, act at any amplitude and stay.
Only the strain that is quadratic in its slope is left out, and with it
the tension its support's lengthwise motion would add to that slope. G1
in `src/stretch.rs` shakes a straight rod at its end against the wave
equation. G0/G3 in `tests/string_stretching.rs` exercise a moving and a
statically extended guy cable. The gate is an approximation. It does not
certify inaudibility.

## Finger and lever

Live touch selects a finger arriving from rest, a mixed approach, or a
strike from above. The same muscle command acts on all three and the
resulting motion sets the launch. The arrival speed of the raised
finger is an estimate scaled from Furuya et al. (2010), Table 1.
MIDI velocity is an effort control. It is insufficient to infer the
performer's posture or a unique trajectory. G3 in `tests/touch.rs`
compares pressure at fixed effort, keeping actual release independent.
The live hand takes the nominal white and raised contact stations from
the recital's relaxed fingering plan. Each digit's station determines
its moment arm about the balance pin. A MIDI controller supplies no
measurement along the length of the key. The WASM description carries
the same station table in mm for estimating which finger can reach.
The command accelerates through a nominal dip. The nominal time ranges
from 160 to 25 ms using the playing tempos summarized by Goebl, Bresin
and Galembo (2005, p. 1154). The actual release of the jack is the
rising crossing of the escapement position. A note message timestamps
that crossing. No second approach delay is added to the audio. A release
can interrupt the subsequent finger motion. A repeat during a solved
return uses the lever's displacement and velocity at the message as an
estimate of the next finger's starting conditions. If the front has
risen less than one third of its dip, use the first reset crossing on
that return. The resting roller takes up its share of momentum there,
as in the score. An overlapping note-on without key-up, a raw strike
or a completed return supplies no such trajectory. Those strokes start
at rest. G3 checks this distinction on the moving lever, the hammer speed
and the pressure. The live clock cannot recover the precise time of
physical finger contact, the jack angle or transverse hand motion.

`finger_attack` exposes the accepted approach steps from pickup to
let-off. `finger_contact` reads the subsequent solved state, including
a release that interrupts the descent. The two phases use the same
eleven SI fields as the recital action. The press samples use the
adaptive solver's times, not successive audio ticks. G3 checks the
two-layer indentation against lever travel, jack continuity, and
unchanged pressure when both observations are read.

## Contact seating

Before the first strike or step, `seat_contacts` accepts one normal
recession per member in metres. At least one is flush. Each is finite,
nonnegative and smaller than the initial facing thickness. The head
still has one trajectory. Each contact subtracts its own gap from the
advance relative to the moving support, including on relaunch. A gap
adds no initial preload or energy. The baseline is a level face.
`tests/compression.rs` checks the independent geometric overlap, order
of first load, ledger closure, shift and zero-gap pressure identity
(G1, G3, G5). Gaps describe an installation. The model does not
infer wear, crown tilt or offsets from a recording.

## Rest and sympathetic response

Before the first launch, a transverse bank at rest with no active
courses skips mechanical work. Guide travel, the receiver clock and
retirement still advance. A strike permanently ends this shortcut.
Neither a silent key nor resetting telemetry can truncate a decay.
The embedded WebAssembly constructor accepts an undriven partial band
in [0, 600] Hz, fixed before play. Zero retains the static loading.
Held courses keep their dynamic modes. The default remains 600 Hz.
G3/G5 in `tests/silent_bank.rs` and `piano-materials-wasm.test.mjs`
check pressure after pedal travel at rest, continuity after release
and the default pressure at explicit 600 Hz. A narrower band changes
pressure and makes no guarantee about real-time playback.

## Purpose and layer

Layer L6 standalone browser/native live-binding crate (`[workspace]`, `cdylib` + `rlib`). Couples tensioned spans, reciprocal Hertz/felt impactors, modal supports, biomechanical touch (`fs-biomech`), and Rayleigh/enclosed acoustic pressure receivers (`fs-modal`, `fs-plate`, `fs-nlmodal`, `fs-couple`, `fs-fft`, and native `fs-bem` oracle).

## Public types and semantics

- `PressureStream::step_pressure`, `listening_pair` / `render_pair`, and `field::FieldPair` for direct Rayleigh half-space and enclosed radiation-matrix pressure observation in pascals (and fixed full-scale normalized float output).
- `kernel::continuation::Recording` for same-build native continuation at complete 2,048-sample blocks.
- `seat_contacts`, `finger_attack`, `finger_contact`, and the WASM keyboard/piano binding mapping controller events and `data/instruments/descriptions/piano` onto the coupled assembly.

## Invariants

- Playable board reader admits ≤ 128 modes; native offline reader admits ≤ 1024 modes and ≤ 33,554,432 mode samples; `field::FieldPair` requires first 64 frames zero and admits ≤ 128 modes, ≤ 131,072 frames, and ≤ 6,000,000 coefficients.
- Contact seating recessions must be finite, nonnegative, strictly less than initial facing thickness, with at least one contact flush; undriven partial band lies in `[0, 600]` Hz.
- Observation/listening changes preserve mechanical energy; failed rebuilds roll back without corrupting the accepted assembly.

## Error model

- Invalid board/field dimensions, mismatched run identity or unsupported atmospheric memory on continuation, out-of-range seating recessions, and invalid setup parameters return explicit errors and refuse state replacement (`tests/rebuild_rollback.rs`).

## Determinism class

- Same-build deterministic replay and clone/continuation parity (G5 across odd block boundaries, guided fall continuations, and copied states); no cross-ISA bit-identity claim.

## Cancellation behavior

- Bounded synchronous per-block execution owned by the native caller or AudioWorklet host; continuation cuts cleanly at 2,048-sample block boundaries with caught impactors.

## Unsafe boundary

- `[lints.rust] unsafe_code = "forbid"` in `Cargo.toml`; zero `unsafe` code in this crate.

## Feature flags

- `cpu-backports`: explicit comparison build feature for restored paths prior to browser qualification; native callers select paths via `Config`.

## Conformance tests

- 23 integration test suites in `tests/` (`acoustic_medium`, `audio_rate`, `axial_reduction`, `board_total_loss`, `clone`, `compression`, `felt_pack`, `guided_return`, `hammer_stiffness`, `impact_basis`, `integrator_warping`, `kernel_parts`, `pedals`, `rebuild_rollback`, `receiver_fft`, `scale_preparation`, `silent_bank`, `silent_keys`, `steinway_probes`, `string_damping`, `string_packs`, `string_stretching`, `touch`) plus browser/WASM parity (`piano-materials-wasm.test.mjs`) covering G0, G1, G3, and G5.

## No-claim boundaries

- No claim of cross-ISA bit identity, measured individual instrument/specimen accuracy, perceptual grading, universal real-time deadline headroom, room/head/pinna HRTF modeling, guide bounce/friction, wear inference, or chord/support torsion/sliding.
