# Live plucked strings (`fs-pluck-live`)

## Purpose and layer

Layer: `L3` standalone leaf (`[workspace]` root, `cdylib` + `rlib`, pure Rust).
The default build uses `std` and the shared `fs-biomech` digit and rocker.
It compiles the shared source for
`fs-modal` pinned spans, transverse mode pairs and mobile supports,
`fs-tribo` flexural detents and `fs-aeroac` cylinder loading and
compact-source reflections directly. The `description` module specifies
the packet dimensions, gas and damper assumptions, receiver coordinates
and wall reflectances for the K.208 assembly.

This standalone L3 leaf is the real-time companion to the K.208 study.
A wire takes SI construction data, a finite cantilever, a bridge load
and key gestures. Output is a stereo pressure estimate at 48 kHz. Each
key controls two separately regulated wires. State belongs to the audio
thread. The host supplies one construction before the first block.

## Public types and semantics

One thread-local audio-thread `Bank` serves the Wasm host. The six
original entries (`pluck_geometry`, `pluck_ports`, `pluck_prepare`,
`pluck_key`, `pluck_output`, `pluck_render`) retain the cam control.
Four entries allow a finger-operated construction.

- At `pluck_hand()`, supply 5 × 21 f64 digit parameters, stop allowance
  in metres, then 56 rows of balance position (m), inertia (kg m²),
  return moment (N m), drag (N m s) and follower mass (kg).
  Use `pluck_attach(count)` in place of `pluck_prepare(count)`.
- At offset 386 in the same buffer supply digit 0–9, finger arm (m),
  three link elevations, yaw, tone and roll (angles in radians).
  `pluck_gesture(key, velocity, ranks, lift, pressure)` starts a reach
  or, at zero velocity, releases it. Key zero releases all. A single
  pending repetition waits for the bar and both followers to return.
  The register determines which leaves contact the wires. Both jacks
  and dampers ride the lever even in solo operation.
- `pluck_pressure(key, pressure)` changes sustained effort. The three
  normalised controls are uncalibrated. Motion after a short tap
  completes the approach before extension. The upper rail is rigid.
  The digit linearisation holds during each stroke, and contacts on
  separate keys have independent elastic state.
- Starting at f32 offset 592 in `pluck_output()`, each key reports
  bar angle (rad), moment from both followers (N m), unloaded advance
  (m), three relative angular deflections (rad), pad indentation (m),
  normal force (N), deep and superficial tendon loads (N), ligament
  moment (N m) and digit plus one (zero after return).

The cutoff is the lower of 80 modes per wire and 16.5 kHz. Two transverse
directions use mass-normalised pinned stiff-string modes. The constant
contact force over a sample acts through the pluck-point shape. The leaf
shares its unilateral law with the offline solver. A hand commands
unloaded finger travel. Contact, return torque and reflected loads
determine key travel. The return bypasses the leaf and drops a viscous damper.
Support dissipation and the higher sheet modes are reduced at the frequency
of each wire mode. The 128 lowest plate modes advance under the combined
normal and rolling forces from all active strings. The plate coefficients are computed from the dry
mass and stiffness matrix, with diagonal loss, local air impedance and
two baffled receivers. They contain neither samples nor a performance.
See `apps/instrument-lab/tools/k208_live.py`.

## Invariants

- Audio sample rate is fixed at 48 kHz (`RATE = 48_000`), maximum render block
  is 128 frames (`BLOCK = 128`), maximum wire count is 112 (`WIRES = 112`),
  and retained plate mode count is 128 (`LOW = 128`).
- The host must copy plate data before configuring the wires, and read the two
  128-frame channels and probes after rendering.
- No memory growth, I/O, locks or allocation during audio rendering.
- The bank widens the interleaved bridge coefficients once at setup. Wasm
  SIMD advances the two transverse components together, adding their receiver
  contributions in the original order.
- Gestures split blocks at the requested sample. An empty block leaves the
  last output and probes intact.
- Quill contact and changing damper pressure use the sample loop. With zero
  drive and constant drag the solver batches each mode across the free interval
  or up to the next retirement check under a fully seated damper.

## Error model

- `pluck_prepare(count)` takes the number of f32 coefficients, excluding
  the 112 × 13 f64 construction entries. It expects six coefficients per
  plate mode, two per plate mode per support, and twelve per retained
  span mode. Short or surplus packets, nonfinite entries, active support
  mobility and inadmissible constructions return `false`. The old bank
  continues to sound with the same state, pressures and probe history.
- Invalid key indices or zero-frame render calls are bounded no-ops that leave
  previously buffered output and probes intact.

## Determinism class

Same-ISA deterministic (`G5`): identical gesture schedules and constructions
produce identical stereo output independent of render block partitioning on
the same target (`g5_pressure_independent_of_block_size`).

## Cancellation behavior

Synchronous bounded per-block audio rendering (`<= 128` frames per `pluck_render`
call); no background threads, async tasks, or blocking I/O exist inside the leaf.

## Unsafe boundary

`[lints.rust] unsafe_code = "deny"` across the crate. The Wasm exports operate
on one thread-local instance. Only the `#[unsafe(no_mangle)]` export attributes
in `mod abi` opt out of the unsafe-code lint. There are no unsafe memory
operations in Rust, and no foreign pointers enter Rust.

## Feature flags

The default bank is the K.208 instrument described above. Wasm `simd128`
vectorization is selected via
`#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]`.

The optional `soundbox` feature adds a separate `box_*` ABI for the K.146
guitar study. Six to ten strings, each with up to 48 harmonics per axis,
exchange power through a common 96-mode body. The host supplies construction,
digit and room cards plus sample-timed gestures. This feature uses the
shared `fs-biomech` digit for the loaded joints, tendons, opposing
support and deformable fingertip. Finger, nail and fret
contacts and a compliant two-patch palm edge act on the strings. The
host prescribes the unloaded trajectory. The pressure on each wire is
solved using the shared relaxing pad law and the local wave impedance.
The saddle reaction includes the slope of the straight span between its supports
in both axes, relative to the open line, as well as the travelling waves.
Changing the sounding length projects the residual motion onto the new
finite basis. This truncation can lose vibration energy. A static load
changes equilibrium but contributes no steady radiated pressure. The
opposing thumb reports support and does not drive the acoustic solve.
For a new pluck on a moving string, the pad begins on the near side of
the wire with zero initial compression. The wire can then move into or
away from the pad. A brush instead approaches across the string array.

After the five digit cards, supply strip density in kg/m³ and the
dimensionless coefficient of friction on its hard surface. Zero density
retains the massless point contact. With positive density the rounded
strip in `fs-tribo::flexural_detent` bends and recoils under a wire of
finite radius. The transverse modes supply the free displacement and
the change per newton at the contact patch, with the end motion and
axial load held fixed during this prediction. Friction turns the wire
against the torsional stiffness of the lengths on both sides. The
inferred twist neglects exchange with rolling at a fret. Checkpoints
carry strip motion, surface travel and the previous root position.
For a stroke, entries 8 and 9 of the zero-based digit section report
the predicted near face and station offset in the digit frame. Entry
11 gives signed surface travel from twist. All three are in metres.
The edge trace measures projected clearance of the two outlines.

The final five section values give the plucking digits' strip bends
in metres. On separation the observer retains the last tip bend and
velocity in the checkpoint. A free strip follows the same unloaded
implicit Euler map as the rounded contact until a new stroke. G1
compares an escaping relay blade with a roller out of reach. The same
motion applies to a feed guide and a snap latch. Decay comes from the
time step alone. The free motion is a probe and does not re-excite the
string or carry vibration into the next stroke.
The load can vanish before the outlines clear.

`box_touch` kind 6 returns a pad to a vibrating span. Use the stroke
posture, depth of 0.1 to 2 mm past the equilibrium line and duration
of 45 to 300 ms in place of the angle. The unloaded pad starts 3.5 mm
clear and takes 20 ms each way. The relaxing digit and its joint
recoil act through one 6.5 mm contact patch. As for a moving palm,
normal pressure cannot pull. Lateral drag uses relative surface speed
and the digit's friction limit. This estimate ignores longitudinal
traction during a rest. The hand reports action 9, the wire reports
contact magnitude in N, and there is no nail release. The G1 moving
nip test checks both reaction components on a driven belt cord.

Kind 8 accepts the same parameters and one extra trailing argument
to `box_touch`. Only this operation reads the new argument. The pad
approaches at an inclination in radians from the downward normal
in the plane across the wire (±π/2 at the sides). A positive angle
moves toward positive lateral displacement. Apply the impulse in
the contact frame, including the relative velocity of the two bodies,
and return the reaction to the joints in the original axes. The angle
and initial clearance survive a seek. The wire can miss the pad or
come off it before the finger lifts. This local patch has no axial
traction. A canted belt guide, cable shoe or textile gripper uses this
same law. G1 checks the sliding impulse on a warp thread at a known
slope from both directions.

Kind 9 brings a second, independent soft pad to the unpinned span.
Use finger 1–4 of the supporting hand, a zero stop number and the
absolute station in metres from the driven end, at least 10 mm from
either end. Depth and duration follow kind 6. Allow 20 ms each way
for travel to the unloaded line. Ease into and out of compression
over 30 ms each way, or half the remaining time if shorter. The
drive can still strike elsewhere. Action 10 reports this pad, with
load in N on the finger. A lift reverses the approach or starts the
withdrawal. No guide is engaged by command. A guide already
occupied, a pending lift or a second supporting digit on this span
excludes the touch. An early mute clears it.

The normal and friction impulses act through the same finite patch
as for a yarn guide, a padded belt idler or a cable brake. G1 checks
the sine integral across a patch centred on a standing wave node
of a warp thread. Simultaneous drive, moving supports, other contacts
and residual motion can still excite waves outside that family.

After the pressure paths, three groups of ten entries give torsional
rigidity GJ in N m², axial rigidity EA in N and the dimensionless
longitudinal loss factor, indexed by wire.
Zero GJ holds the guide fixed. A pressed round
wire may roll on its highest occupied crown. The near groove and
the fingertip block twist at their respective distances. The tangential
force also includes tension on both sides of the guide and the arriving
wave. The contact projection can dissipate energy. The G1 round-cord
test checks moment balance and the energy removed at a fixed stop.
This approximation neglects torsional inertia, rolling friction and
twist waves. An intentional draw hands off to the loaded sliding law
from the displaced position. A quiet lift loses the remaining local twist.

With nonzero EA the saddle has a third port along the wire. The
change in length includes both vibrating directions, the straight
legs on both sides of the stop, and the motion of the saddle toward
the far end. The resulting load acts on the modes and the saddle,
including the moment from the height of its attachment. Zero EA
selects prescribed tension. The G1 guy and hatch tests cover
extension, restoring force and the direction of the offset load.

`box_glide` moves the loaded pad along the wire toward the far end
by prescribing a target in metres (±0.006) over 1 to 48000 samples.
At the highest seated stop a new grip starts without shear. The
pad and the two lengths of wire share the deflection until the
contact slips. The G1 hauling-line test checks load division,
unloading and slip. The last two groups of ten probes give the extra
saddle tension (N) and travel of a seated pad (m). Checkpoints
retain the ramp, contact identity and slip.

Zero longitudinal loss selects the previous quasistatic treatment.
For a positive value below one, supply positive EA. Up to twelve
longitudinal modes below or at 16.5 kHz run the full length through
the smooth transverse guides. Their frequencies are multiples of
sqrt(EA/μ)/(2L). The mean strain includes both transverse slopes.
The modes carry changes in traction from the support, the sliding
grip and recoil of the striking finger. The same coefficients return
the support reaction, grip displacement and load on the joints.
The two skin shear directions share a circular friction bound in a
stroke. Checkpoints include the longitudinal coordinates and slip.
G1 checks the static load split and free axial decay of a loaded belt.
G3/G5 isolates a grip release and replays it from mid-travel and
from the middle of a quiet lift. The pad decompresses while the
released endpoint rises. Action 8 reports this phase. `box_touch`
kind 4 takes 480 samples. Kind 7 takes an integer duration in the
`a` slot from 480 to 4800 samples, including the last step that
transfers the waves. A higher pad landing on this length needs the
old fixed support until the new one engages. The controller must
allow that stroke to finish before the end of the lift.

After the ten longitudinal loss factors, supply ten surface pitches
in metres and a nonnegative running friction coefficient. Zero pitch
means smooth. For a ribbed surface, the stored shear can carry one
edge over several ribs as it breaks away. Use the last rib reachable
against sliding friction without reversing the force. Below a full
pitch retain ordinary Coulomb slip. The G1 feed belt test checks
the energy and both directions of slip.

The next eleven entries select the return path (0 or 1) and set the
near support offset of each line in metres. The installed length
includes this offset. It must leave a positive guide scale and distinct
stations. Moving the near support changes the lengths to every guide
by the same amount. G1 checks this for integer and fractional positions.

With path 1, the static return between each pair of occupied guides
contributes its excess length to the axial spring. Integrate half the
squared slope relative to the unloaded line in both directions. A
uniform jaw load changes the slope linearly across its patch. A lower
rail can take part of the normal load. Split the extra length at the
first jaw centre for the axial grip. The G1 belt check compares axial
pull and slip to the work of a clamp over a supporting rail. Path 0
uses a straight return, also used at a support change if the new
return has no equilibrium yet. Both paths neglect axial inertia on
the short legs in the static calculation.

Path 1 also admits waves into the pad while the releasing end
is moving under compression. Resolve the normal and shear velocities
at the midpoint of this contact substep. Relative to equilibrium the
energy removed is Δt times the sum of Z v² for the two impedances.
The equilibrium includes the share of a resting patch load carried at
that end, projected onto the same finite basis. Counting it twice would
excite a wire under a stationary palm. G1 checks a lined cable clamp
against the loss identity and a steady applied load against leverage.
This substep does not certify the energy balance of a change of basis.

The final two entries are the rate coefficient of the supporting pad
(0 to 3 s/m) and the initial normal gap of an individual pluck
(0 to 0.003 m). Zero rate retains quasistatic support. Positive rate
uses `Digit::support_motion` with the current load. The support
checkpoint retains depth and speed. The external normal load and
the load transmitted through the tissue need not agree in motion.
The finger begins a pluck across the specified gap or further back
if the returning wire already occupies it. A sweep has its own path.

After the palm clearance the section carries nine rows of twelve
values, one per digit other than the opposed support. These describe
the last contact for drawing free motion after a seek. In order they
give age in samples (saturated at 48000), one-based wire (zero for
none), station or inset (m), fret, direction slot, two motor travels
(m), support (fret for a stroke or axial travel in m for a stop),
three elastic angles (rad) and compression (m). They survive checkpoint
restore and have no feedback into pressure.

The moving contact uses a fixed reference station for the mode
shapes. Only the gripping jaw includes the omitted modes as a static
compliance. A catch on a winding uses a single massless edge. We do
not resolve the sliding skin within a turn, nail material damping,
spatial variation of the geometric strain drive, or identification
of the axial damping of a specific cable.

`box_reach` mounts the contact patches on a shared moving support.
Supply the wrist's axial and transverse distances from the shoulder,
the two arm lengths in metres, the translating mass in kg and the
contact and departure times in samples. Start it at the same sample
as the `box_cover` calls. Each summed normal impulse acts on the
guided arm in `fs-biomech::limb`. The section reports the actual
position relative to the seated target in metres. Seeking includes
arm velocity and motor correction. This reduction neglects changes in
orientation, swivel and gravity during the short approach. Without
a reach the backing follows the prescribed trajectory rigidly.

For a hammer (`box_touch` kind 2), the direction slot instead gives
the duration of the descending stroke in seconds, 0.003 to 0.008
(zero selects 0.004). This controls free travel. Contact and the time
of transfer to the new support depend on pad compression, joint motion
and string clearance. A lateral draw (kind 3) starts from the current
press, including extra squeeze. Further changes of squeeze affect
fingers bearing down, leaving the releasing finger free to roll off.

The stopping pad presses behind the crown. The centre stays within
68% of the distance to the following crown, at the same station from
landing through release. The patch has a half-width of at most 2.4 mm,
clipped at the crowns. For tension T and distance u along the short
leg of length L, its static compliance in m/N is
(u (1 − u/L) − half-width/3) / T. The pulp and line share the normal
approach even during a quiet lift. An intervening crown can support the
line from below. The lateral force has no such support. Only the share
1 − u/L of the pad load reaches the sliding pin on that axis.

On a draw the motor sweeps sideways and lifts on a quadratic arc.
The relative displacement of pad and wire sets the rise over the
rounded fingertip. When the normal reaction vanishes the longer span
inherits the old waves, the displaced pin and the sag of the loaded
short leg. Its sine projection includes both the distributed load and
any supporting reaction. G1 checks this against a statically loaded
cable with and without a lower rail. The short leg neglects inertia,
bending and propagating transverse waves until release. Projection
onto the retained modes can lose short-wavelength motion.

`box_pull` sets an ideal axial tensioner (0.78 to 1.28 times the
wire card load, in N) and extra fretting-pad travel (0 to 1 mm, in m).
On each load change, the same modes retain their physical displacement
and velocity. The tensioner can do work. No closed energy balance or
measured response to a player's lateral bend is claimed. A checkpoint
includes instantaneous tension and travel. The caller owns any further
motion of the two controls.

Each pressure receiver samples the same moving surface at retarded times.
The three direct rays retain two real coefficients per damped pole and
eight projections of changes in bridge force for the finite wavefront.
The two reflected fields use six independent force projections and one
delayed observation of all the poles per room. The angular cut, finite
flight time, force rank and 16 kHz quadrature for reflected paths introduce
error. The force ports, modes and direct paths stay at 48 kHz. The
quadrature takes its time from propagation, adding no delay to a stroke.
Planar walls have real admittance and angle-dependent reflection. Air
loss and dispersion act along each image path. Diffuse scattering and
feedback from the listening room into the shell are omitted.

Blocks are bounded by 128 frames at 48 kHz. Check `box_card_length`, `box_channels`,
`box_section_size` and `box_count` before reading probes or loading a
checkpoint. Score checkpoints include contact relaxation, fret transfers
and room history. Pair them with the same solver and card. Interactive
sweeps cannot be checkpointed. Displacement, contact loads and receiver
pressures are estimates. Tissue properties and posture are assumptions,
with no anatomical or absolute sound-level validation.

## Conformance tests

- `apps/instrument-lab/tools/test_modal_arrivals.py` (G1) compares a
  two-patch pressure signal to a damped oscillator with explicit delays,
  including the free decay of a pump casing after three reflected paths.
  `apps/instrument-lab/tests/guitar-play.mjs` (G3/G5) shifts a receiver,
  checks isolation from the other receivers and mechanics, and exercises
  checkpoint replay, including contact and the pending wavefronts.
  It compares the guided wrist under load with the same approach in
  free space, checks the drawn wrist against the guide, and compares
  a hammer on a ringing span with a silent start, reset and exact resume.
- `g1_damped_pole` (G1): checks pole frequency and free decay against the exact
  analytical damped harmonic oscillator.
- `g3_tap_rings_then_damps_and_can_restrike` (G3): checks pluck, return,
  damping retirement, and re-strike lifecycle.
- `g3_load_pressure_lift_and_restrike` and
  `g3_two_taps_delivered_together_still_rearm_both_followers` check
  pressure under a held finger, different lift speeds, the reaction
  of a second detent and a complete return between queued taps.
- `g5_dual_release_at_arbitrary_block_boundaries` checks the
  finger-operated assembly at 1, 37, 83 and 128 frames per block.
- `g5_empty_block_preserves_loaded_quill` (G5): verifies zero-frame render
  preserves loaded quill state and output buffers.
- `g5_pressure_independent_of_block_size` (G5): compares different block
  partitions (128 vs 37 frames) on the same target for exact equality.
- `g5_refused_construction_keeps_pressure_and_motion` follows a ringing
  bank through a rejected replacement and compares 2,048 more frames
  and all probes against the uninterrupted reference.

## No-claim boundaries

The default K.208 bank uses a weak-loading approximation. It omits high plate free transients,
sympathetic coupling back to other strings, moving ends, upper stop
flexure, axial strain, afterlengths, cavity and lid. The pressure quadrature
applies to a narrow band around each mode. The stereo receivers include
up to four wall reflections in the salon, using a monopole for the remote
images. Panel-covered wall area is approximated as fully absorbing.
Calibration is 3 Pa per full scale for all constructions. Attack transients
and output level have no accuracy guarantee. The full score remains a
different, offline solver.
