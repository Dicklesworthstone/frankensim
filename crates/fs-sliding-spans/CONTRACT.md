# Tensioned spans under moving friction contacts

The worklet connects the same physical owners available to native callers.
The terminal waves of suspended cables, belt spans and loaded fibres see
the force and velocity of an `fs-vfit` translating mount. A machine on a
flexible floor, a panel on isolators and a cable-supported platform can
use `fs-modal` wave ports. The friction law in `fs-tribo` resolves a
temperature-sensitive resin contact. Other materials require their own
evidence. The real-time host budgets four lanes with two polarizations
and up to 2,048 modes. The live violin, cello and bass use these ports.

## Playing Il Cannone live

Open the built `Play-Violin.html` in a current browser. Sound starts on the
first gesture. Hold Z for the low open G. Z X C V B N K comma plays G major.
Q starts the second octave. **Melody** plays one line. Drag across a row
for pitch and up or down for bow speed. Overlap keys to play under one bow,
then release the top key to return to the last one still held. **Play a phrase**
sends timed gestures to the same instrument on the audio clock. Play a note
to take over. Choose **Strings** or **Piano keys** for chords, or open
the page with `#strings` or `#piano`. Press Escape or All off to lift
every bow. The release rings out.
Hold Shift while pressing a note to prefer the lower of two available
strings. Try B for open D, then Shift+B for D seven semitones up G.

The page starts in **One bow**. In Strings, hold X and K together to
compare the index and middle fingers. Pin either finger and change Finger
pressure. The orange mark follows pad contact. The tendon reading is total
flexor tension. The pad reading is per contact. Hold Z B W Y for a roll
from G and D to A and E. The keys show requests, the numbered dots show
stops and the bridge inset shows the current bow command. Switch to
**Independent** for the earlier separate draws. Switching lifts all notes.

On the fingerboard, drag along a row to change the stop. Slide gives continuous
pitch control. Near the nut, vibrato narrows to fit the remaining travel.
A held piano key keeps its string when another string becomes free.
With a keyboard, hold one key while pressing another on the same
string to connect the notes in Slide mode. The last key on a string wins.
Releasing it restores a key still held underneath. A tap asks for at least
60 ms of bow travel before release or return to a held key. In One bow
the clock starts at the first audio block with the bow engaged and the
requested stop within 0.5 mm of its target at over 96% seating. An open
string needs no finger. A previous stop under the same bow does not count.
A superseded request can wait up to 400 ms for contact. A new press
or All off takes priority. While sound starts, Melody remembers the latest
tap across all strings. The other layouts remember one per string. A key
still held underneath returns after the tap. Cancelling a touch or crossing
to another row releases that finger without extending the stroke.
Pressure, dynamics and vibrato change during a note.
Drag right on the violin for speed and up for pressure. Arrow keys do the
same while playing. Sliders keep their normal keyboard behavior.

MIDI 1.0 and MPE inputs play the same held keys, all at once, on the surface
in view. They connect at load once the site holds the permission. The browser
still needs one click or tap before it allows sound. A key sets a finger and a
draw, never a sound. Velocity, or a breath controller in its place, runs from
a slow, light bow to a fast, heavy one around the slider settings. Expression
scales it. Aftertouch adds load, CC 67 removes some, CC 1 adds vibrato. Pitch
bend moves the fingertip along its string and takes the string below when it
passes an open one. CC 74 sets the contact point between 20 and 42 mm from the
bridge through `station`. Sustain and sostenuto hold keys. The newest key's
controllers set the one shared bow. Melody and Solo use the selected
stroke. CC 92 values 1 to 127 request tremolo at 5 to 13 strokes/s.
CC 68 takes priority and requests legato. A wheel change alone keeps
the active stroke. `src/violinMidi.ts` holds these choices,
which are estimates about playing and are not fitted to a recording.

## Build in apps/instrument-lab

Use a fresh output directory, the existing Chaconne shell basis and the
`beam_elements` executable used for the Concert violin. The Python step uses
the same offline assembly tools as the studio. It requires NumPy and SciPy.
Only the build needs these tools. No performance, score or microphone
recording is an input.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BEAM_ELEMENTS=/path/to/beam_elements
export CARGO_TARGET_DIR=/path/to/build
RUSTFLAGS="-C target-feature=+simd128" cargo build --manifest-path ../../crates/fs-sliding-spans/Cargo.toml --release --locked -j 2 --target wasm32-unknown-unknown
python3 -B tools/violin_live.py /path/to/cannone.bin "$CARGO_TARGET_DIR/coefficients.bin"
node tools/build-violin-live.mjs "$CARGO_TARGET_DIR/Play-Violin.html" \
    "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/fs_sliding_spans.wasm" \
    "$CARGO_TARGET_DIR/coefficients.bin"
VIOLIN_LIVE_PAGE="$CARGO_TARGET_DIR/Play-Violin.html" node --test tests/violin-live.test.mjs
```

Set `VIOLIN_REFERENCE_PAGE` to the previous self-contained page to run
the phrase through both worklets, including the release. The comparison
checks every force sample and every stereo transfer coefficient.

The page can also be served over HTTPS or localhost. Set `VIOLIN_STUDIO`
at build time to point all three return links to a companion Chaconne studio.
The page embeds its audio worklet, Wasm, model coefficients and drawing.
The SIMD build advances pairs of shell modes in double precision and sums
their bridge contributions in the original order. Omit `RUSTFLAGS` for
the scalar build. The bank is released before reinitialization so memory
growth during a restart cannot detach the worklet's mapped buffers.

## The player

The hand and arm step every eight string samples (12 kHz). Four fingers
share a longitudinal hand position. A search assigns ordered fingers,
rejects excessive spread and allows a single pad across a fifth. Positions
use the common 328 mm board projection. Compliance and vibration use the
individual 3D wire lengths. A detached move unloads the pad before travel.
During a connected slide the pad can bear on the moving stop. For a
slurred change on the same string, the first pad holds until the next
finger seats. The pad nearest the bridge reflects a fraction s according
to its seating. A second return from the lower stop or nut has weight
(1 − s)² for two passages under that pad. Both transverse planes and
twist use these paths. They approximate the handoff without sweeping
through the pitches between fingers. When crossing onto a stopped string,
the arm keeps moving but the bow waits for the incoming finger to seat.
For a slur within the hand position,
the search gives a 20 mm cost advantage to an ordered substitution.
If the same finger must move it travels under load. Slide explicitly
favours keeping that finger. A common
bow can load at most two adjacent strings. A wider chord advances after
82 ms of draw per group. While rolling from one pair to the next,
the bow pivots on the common string if the stop stays seated or the
string remains open. The final group sustains. A pair beyond reach
splits into successive stops. These are fingering and articulation choices.

Both live instruments use `fs_biomech::press::Flexor` and
`pulp::SeriesPad`. The shared [hand card](../../data/anatomy/human/press.json)
also supplies the recital player's loaded reaches and grip geometry.
The three bone lengths per finger come from the
[radiographic study, tables 1–3](https://journalmsr.com/radiological-analysis-of-finger-length-ratio-and-dimensional-profile-of-finger-anatomy-morphology/).
The deep flexor moment arms use [Franko et al., table 1](https://orrinfrankomd.com/wp-content/uploads/2016/02/Flexor-Moment-Arm-J-Biomechanics-11.pdf).
Inverse kinematics sets the lifted posture. A single flexion coordinate
then drives the three joints in the ratio 1, 0.42, 0.21. The projected
inertia and moment arms couple the bones, tension-only series tendon,
antagonist return, passive joint resistance and soft limits. The skin
and compressible pulp act in series. At force F in newtons per contact,
the indentation in metres is F/6100 + 0.004 F/(5.8 + F). String deflection
adds compliance up to the board. Two wires under a pad act in parallel.
The tangent pad stiffness times 25 ms sets the loaded stop impedance.
The pressure slider controls extra finger effort above the seating load.
Pitch, damping and the start of the draw depend on contact.

The arm uses `fs_biomech::limb::STUDY_ARM` with 302 and 255 mm links
and an assumed 85 mm hand with a fixed grip
orientation in the stroke plane. The joint Jacobians limit draw speed
and determine the effective moving mass. The drive is limited to 42 N.
Opposite tangential impulses from both hair strips on all four strings
enter the next arm step. Internal hair momentum is neglected in this
feedback. Bridge crossing is a separate rate-limited rotation. A mounted
grip can request `crossing_speed(speed, reach)` at rest. In addition to
the 58 spacings/s limit, the angular increment times the longest lever
to the thumb plus the wrist extension (0 to 0.2 m) may cover at most
`speed * dt` metres. The angle bound is the largest adjacent interval
in the admitted grip. This limits the sweep component of speed only.
Travel along the band, vertical clearance and finger motion are separate.
Without this request the original crossing rate applies.

All remaining masses, stiffnesses, limits, posture, spacing and control
parameters in `src/player.rs` are modeling assumptions. The diagrams
enlarge soft tissue and joint features. This is a planar reduction.
It omits the thumb, 3D collisions, individual muscle recruitment,
distributed tissue stresses and fatigue. It cannot certify a player's
reach or reproduce a particular performer's technique.

## What is computed

One AudioWorklet owns the Wasm instance for the entire instrument. Each
48 kHz output frame costs two 96 kHz steps. A note sets a stop in semitones
and starts the player's travel. A finger changes the propagation length.
The bow hand reverses at the ends. Light pressure takes the bow towards
the fingerboard. A heavier hand brings it closer to the bridge.
Independent also scales the contact distance with speaking length.
On the violin the centre stays between 18 and 42 mm out, with a
further lower bound of one twist round trip per sample at the near edge.
These are performance choices. The frequency, force and
phase of the vibration emerge from the coupled delay lines and bridge.

In One bow the command speed rises over 56 ms, then increases through
the middle of the hair. On a long note the arm settles over the next
second to save hair. At either end the hand reserves the braking
distance for a 54 ms deceleration from the nominal draw speed.
In Melody a fresh stroke starts against the
current speed. The player leans into a held note between 180 and 600 ms.
A slur keeps the moving arm and anticipates the next speed by 32 ms.
Strings and Piano keys use the same anticipation with a short initial
squeeze. The load depends on string impedance and the ratio of speaking
length to bow distance. The arm slows through a crossing.
As in the Concert hand plan, the violin strings share up to 2.3 N of hand load.
In Independent the nominal speed scales with the inverse square root of the number of
active draws to share the hand's kinetic energy. On two strings the player
then favours the upper voice. One moving wrist drives vibrato. In One bow
each pad begins rocking after 24 ms of contact and builds to full width
over the next 144 ms, centred slightly below pitch as in the Concert
player. In Independent the finger
approaches a fresh stop from below over 45 ms. A connected slide follows
the finger directly. These gestures are choices for the interactive player.

`articulation(kind)` selects the next fresh bow. The return is preparation
time in 48 kHz output frames after reaching contact, or −1 for an unknown
kind or uninitialized engine. Slides and slurs retain the active draw.
Explicitly selecting 0 for a new connected group ends the alternation
of tremolo or starts a new draw after a short stroke. The eight plans
are uncalibrated playing choices.

| kind | draw | preparation | hand action |
| --- | --- | --- | --- |
| 0 | Ordinary | 0 | Existing player. Use `melody` with join for a slur. |
| 1 | Détaché | 0 | Reverse if braking room permits, accelerate over 56 ms and sustain. |
| 2 | Martelé | 1152 | Set the hair for 24 ms, relax up to 0.94 N of extra grip while accelerating and stop within 155 mm. |
| 3 | Staccato | 432 | Gather up to 0.36 N extra for a 9 ms preparation and stop within 52 mm. Several bites can share one direction. |
| 4 | Portato | 864 | Check a continuing stroke, ease the load request to 55% for 18 ms and lean back in. Reverse if there is less than 160 ms of nominal hair travel plus 8 mm. |
| 5 | Tremolo | 0 | Brake and accelerate through alternating short draws under a held finger. |
| 6 | Spiccato | 0 | Drop a pivoted handle, draw into contact and catch it on the rebound. Requires `suspension`. |
| 7 | Pizzicato | 0 | A finger of the drawing hand pulls the string aside until it slips off. No band touches it. Requires `pluck_with`. |

`tremolo_rate(strokes_per_s)` accepts 5 to 13 individual strokes/s
(default 9). Changing it preserves the fraction of the stroke already
travelled in time. The arm aims to brake over three response times on
each side of a turn. Reaction, available hair, shifts and grip limit
the delivered motion. G3 checks actual direction, bearing and lift.

The two stopped strokes ease the grip over the last 15 mm and lift
the hair. The finger stays in place. Duration depends on actual travel
under the arm and frictional reaction. The preparatory squeeze is shared
across the engaged wires and the assembly's load limit still applies.
G3 checks slower travel, release and retained finger contact.

In spiccato the hand plans the drop from the elastic work of the
requested bearing load on a tensioned strip. It anticipates the two
muscle activation lags. Once the stop and crossing are ready, the arm
accelerates during the fall on the same 56 ms ramp as détaché.
The actual finger moment about the thumb, weight
and normal reactions of the two moving strips drive the handle. The
arm can reverse on the next attack while the carrier still has angular
momentum. The grip takes the load back on ascent. A bend or a held key
does not launch another stroke. Time in contact and peak force emerge.

`rebound::RockingGuide` takes two strip contacts, the distance to
their seat in m and the net pressing moment in N m. It returns their
two normal forces in N at 96 kHz. The small-angle pivot has stops at
±0.15 rad. An optional `Carrier` splits the supplied mass moments among
the strips, a uniform shaft, a point head and a mass at the pivot. One
cubic bending coordinate for the shaft and straight interpolation of
its tip displacement on the web share a diagonalized inertia with the
pivot. Local strip vibration neglects cross inertia. Deflection is
relative to the balanced shape. The two tensioned strips already supply
the normal compliance. The controller's work estimate adds no spring.
G1 checks in `tests/rebound.rs` cover a pivoted guide outside music.

Each string carries two transverse polarizations on both sides of the
contact and through the bridge to the tailpiece. Another pair of waves
carries twist.
The transverse paths approximate the low-frequency travelling root of
μω² = T k² + EI k⁴ with allpass sections. The phase matches through
cubic order. The delay lines give up the time spent in the sections.
The 55 mm G afterlength includes the Concert brass sleeve. Its 34 mm
position and 0.220154 g mass come from the fitted fixed-end setup in
`data/instruments/descriptions/violin/cannone-live.json`. The mass
scatters waves on both sides. The solver receives no tuning frequency.
Those settings have no claim to be measurements of Il Cannone.
All four afterlengths carry waves to and from one swinging tailpiece.
The rigid bar pivots at the tailgut. Its two transverse motions share
the velocity of each slot, with no roll or flexure. The 105 mm length
and 13,706.5 mm³ volume come from the drawing. Assuming uniform ebony
at 1,210 kg/m³ gives an effective head mass of one third of the total.
The restoring stiffness is the sum of tensions divided by length.

Two strips each carry half the ribbon mass. Hair properties come from
the studio's Pitteroff–Woodhouse card. Two Gauss points span the 10 mm
ribbon. In One bow each strip has 64 transverse modes shared by the
strings in contact. The loads act at their separate positions along
the bow, measured from the frog through the centre of the four strings.
The normal plane has a rigid return at the nut or seated board.
Independent uses a separate moving follower per string. In both models
the axial response uses one node per contact between two viscoelastic
elements running to frog and tip.
The player varies the pressure distribution from a linear ramp towards
the fingerboard to an even split. The normal reaction of the moving hair
can vanish during separation. The hand load in the display is the applied
force. The friction solve uses the actual normal reactions.

Each point has its own slip branch and 36 thermal states per medium.
Twist crosses the ribbon within one solver step. A coupled solve keeps
that immediate response, rejecting the block if the two tractions fail
to agree within 64 iterations. Rosin rise uses the commanded load split.
A symmetric three-tap filter and end reflection factors approximate string
losses. Tangential and normal bridge loads and velocities are simultaneous
at all four notches, using an 8 by 8 inverse and one history per mode.
A half-band filter decimates the loads. Eight unnormalized stereo Web Audio
convolvers map these loads to pressure at an ORTF pair on the high stand
1.6 m from the violin. This placement comes from the Concert microphone
trials and differs from the studio's 1.85 m front pair. The kernels are calculated
from the assembly and room reflections through order 32. Cutting the response
at one second omits less than three parts per million of its energy per channel.
Playback uses 2 Pa full scale. It has no automatic gain control.

The studio coefficient file begins with 4 by 10 little-endian doubles from
`violin.instrument(True)` and ten per assembled mode (178 for the original
body and 276 for the graduated plates). With `--seated` the mode solve
includes the estimated contact compliance at the jaw and shoulder. The
remaining data is eight stereo paths of 48 kHz floats, channel-major.
The page builder joins these coefficients to the mechanical description.
The worklet copies only the mechanical part into Wasm, checks `capacity()`
in bytes and calls `init(cardBytes)` for the reference film. A coated
substrate can instead supply `init_coated(cardBytes, effusivity)` in
W √s/(m² K). This changes the stationary side of the same finite-memory
friction law. Cooling over a lift and the idle reset use that same
layer. The first eight doubles specify count,
board travel, spacing, slope, pivot arm, volume, density and maximum load.
The next ten give band length, full width, strip mass, material density,
strip tension, fibre count per strip, Young's modulus, axial viscosity,
quality factor and retained transverse modes per strip.
Each lane adds its ten propagation coefficients, lateral offset, return
length, point mass station and mass, three boundary return factors and
spreading. A modal row gives angular frequency, viscous rate and eight
signed mass-normalized port components. Unused components must be zero.
Invalid geometry, unresolved delay lines, nonfinite data or a failed
junction solve refuse initialization. Eight output
rows have 128 force samples (N) and seven probe slots each. The first
four carry sideways forces and length fraction, draw speed (m/s), hand
load (N), hair position (m), contact distance from the bridge (m),
rosin temperature rise (K) and final sideways force (N). The last four
carry normal forces. Their first two probe slots give the mean normal
reactions (N) on the bridge and fingerboard sides of the ribbon for
that string over the rendered frames, counting lift-off as zero.
The default host clears histories after two seconds of unbowed decay.
For a longer free release, call `ring_down(frames)` while idle with a
budget of 96,000 to 576,000 frames at 48 kHz. Zero restores the default.
With this option, after all notes lift, a string with zero hand pressure
and a free stop uses its open return coefficient in both transverse planes.
The rigid normal reflection needed to support a sustained static force
otherwise retains a force offset even after the player has left. Reapplying
a load restores the supporting boundary. No taper is applied to any output.
The caller runs the solver to the admitted frame and lets the convolvers
finish their tails. The cutoff is a finite budget, not proof of silence
for every assembly. G0 checks admission and a partial final block.

After setting that budget, an idle host may call `rest_after(frames, N)`.
After this much uninterrupted rest the player settles one pad on each
span over 120 ms, seeking the given load per finger (up to 1 N). Zero
load or another `ring_down` cancels the plan. This requires enough length
for the relaxed hand. A light touch leaves part of the wave travelling
to the end support. A new stroke interrupts the rest through the usual
finger lift and travel. G3 checks partial seating without bow pressure.

An idle host with a positive rest load may call `let_go(hold, unload)`.
On the last key lift the player retains the contact plane and requests
the last finger load for `hold` frames, then eases that request to zero
over `unload` frames. The pad dynamics determine when the stop opens.
Both durations round up separately to four-frame steps at 48 kHz. The
unload must take at least one step and finish by the scheduled rest.
A successful `ring_down` or `rest_after` clears this release setting.

The same settings let a free pad quiet an open span after a Solo
crossing. An open string must have carried bow load. During the next
single sustained draw the hand waits `hold` frames, ramps the spare
pad's target up to the rest load and back down over two `unload`
intervals. The relaxed finger must be in reach, in order and at
least 11 mm from a stopped lead finger (an assumed pad clearance).
Slurred substitutions and chords take priority. This is a player
choice. The string loses energy through the resulting contact. G3
compares residual support force to a delayed reach and checks the
bow stays on the sounding span through the touch and release.

An idle host may call `trail(share, frames)`. When the hand goes on to
another span, a pad whose finger the new stop does not need stays on the
span it has just played, at `share` of its last load, rides with the hand
and lifts after `frames` at 48 kHz (rounded up to four-frame steps, one
second at most). If the new stop needs that finger, its span is left bare.
A free finger then goes to it once the new stop has settled for 60 ms,
within the reach, order and clearance above. A key still held keeps its
stop until the hand has to move. Zero frames switch this off, which is
the start. This is a player choice. The span loses energy through the
pad. G3 compares the force a span leaves on the support with and without
the trailing pad, for a next stop with another finger and with the same.

Standalone hosts start in Independent. Call `musician(1)` before the
first note to enable the player. Change effort while playing or pass
zero with all notes lifted to disable it. `pose()` exposes 48 floats.
The first eight give hand position and target in metres, shoulder,
elbow and wrist angles in radians, roll in string spacings, bow command
and requested string masks (the lowest string is bit 0). The export `bowed()` returns
the bow command mask. `landed()` gives the subset at the requested stops.
Each ten-float finger record contains the mask of strings whose vibrating
length this finger determines, position in metres, three joint angles in
radians, seating fraction, pad and tendon forces in newtons and skin and
pulp compression in metres. A second finger can exert force before taking
over the stop. The violin worklet appends the pose to 28 string probes.
Values 76 through 78 of this packet give the two edge forces
summed over the strings and averaged over the audio block, then the
mask of strings that made contact at any time during that block.
Value 79 indexes the bow trace. Values 80 through 83 give lift in m,
inclination in radians, tip flex and crossing position in m. The 84
values of `limbs()` begin at 84. Bow speed and load pairs start at 168,
the retained rebound count and pairs at 918. The last part starts at
1159 with a cursor followed by two seconds of stopping tensions, 16
per 256 audio frames. After all tensions fall below 0.01 N, this last
display holds 128 ms later. A new press resumes with the intervening
history. These sampled peaks can miss maxima between observations.

### Longer spans and separate hand controls

The browser assembly accepts boards through 1,150 mm and bands at least
500 mm long. A 690 mm board requires a shift to reach the octave. The
extended hand travels one further semitone, leaving at least 45% of the
span free including the wrist excursion. The arm leaves 85 mm at each
end of its commanded stroke and uses up to 650 mm of the band.
`station(metres)` commands the common draw position between 20 and 42 mm
times the larger of 1 and board length divided by 328 mm. Travel has a
62 ms time constant. Zero restores automatic travel. `bearing(index, effort)`
scales one lane's requested load by 0.5 to 1.5 before sharing the total
force budget. `draw(speed, vibrato, pressure)` accepts 0 to 0.60 m/s,
including a stationary loaded ribbon. All three return false on rejected
input. `controls` keeps the original 0.13 to 0.60 m/s dynamic range.

The movable boundary has 4,096 ticks of history at 96 kHz. Shorter
lines have their own masks. Admission checks the full transit and the
shortest leg at the limits of travel. A stiff span that cannot fit 24
flexural stages uses 12 if the remaining delay is causal. The sleeve
leg similarly uses four or two. This preserves the low-frequency cubic
phase approximation. No accuracy claim extends to all harmonics.

At mounting, `travel(semitones, nearest_m, clearance_m)` can extend
the default range. Recheck both flights of each lane at the shortest
speaking length with the ribbon at the limits of its allowed travel.
Reject the whole change on an unresolved return. The capped station
leaves the given distance from the centre of the ribbon to the stop.
`approach(m)` issues a new palm goal only during a rest or on open
lanes. It cancels the last hold. Pads unload at their physical rates.
The palm waits for all departing pads to clear. An early release stays
unloaded while its neighbours lift (G3 four-line damping test).
`brush(i, m_per_s, hook_m)` drives a passing pad on a free line
at the current contact section. Its reaction reaches both transverse
planes. The arm supporting the pad is prescribed. Neither contact
determines a note onset or pitch in the radiated sound.

On extended boards `auxiliary(i, m)` moves an unoccupied cable's
contact section towards the spare hand, at most 1.45 m/s. Passing zero
brings it back to the strip. A new primary press takes priority and
selects the common section. The free section obeys the moving pad's
clearance on *that cable*. The one-way histories each span half the
full 4096-step round trip. There is no new cut or pitch-setting end.
Motion of the measuring section is an approximation while the cable
is free. Prepare it before striking and let the digit go before
returning. The spare arm's approach is a player choice.

`strike(i, m/s, m, m)` turns the same yielding digit towards a free
cable with a backing guide. The unloaded distal face decelerates at
constant acceleration. Inputs are speed through the unloaded plane,
reach beyond it and the initial cable-to-guide gap. Normal force is
the output of the skin, pulp, tendon and link solve. At each step a
compressive reaction limits advance to the remaining gap divided by
the step time. For two equal sites on a line of impedance Z, the
collocated mean speed has mobility 1/(4Z). The reaction cannot pull
or add energy (G1 belt against a rigid guard). The gap is relative to
the cable as the pass starts. Only the line transmits the resulting
waves, including their reflection from the backing. No direct sound,
compliance or restitution is assigned to the guide. The guide applies
only during this pass. The recorded digit work excludes guide loss.

The optional `aim(m)` sets a preferred palm position for subsequent
stops. Feasible reach and digit order take priority. It leaves the
current motion alone. Passing `-1` clears the preference.
On an extended board `rock(m, Hz)` lets the player choose a common
wrist excursion of up to 5 mm and rate up to 9 Hz. The depth control
scales the excursion and the wrist keeps phase across speed changes.
Zero Hz restores the usual motion. A newly seated pad still takes time
to rock and an open lane has no fingertip motion.

After pickup, `retake(m, lane)` during a rest gives the unloaded arm
a return goal measured from its held end. Fractional zero-based lanes
lie between adjacent contact planes. The arm uses its ordinary velocity,
effort and crossing limits. The next press cancels the goal, even if the
arm has yet to reach it. Neither input places the contact directly.
After pickup, `reserve(m)` optionally requests enough band for a
separate draw. If the alternating direction runs short, start towards
the longer end. The hand estimates its cruising speed from the current
requested bearing per lane, with the same moment ceiling and velocity
servo. Turn within 0.5 mm of a travel limit to avoid stalling against
the braking law. Actual travel depends on traction, posture and effort.
The request persists until sleep or `reserve(-1)`, which restores
alternation with only braking room and the unit bearing estimate.
The optional `follow()` before playing keeps an existing draw moving
across a slur and lets the departing line unload against the band.
The geometrical overlap is a smoothstep from the two-contact plane
to zero at the adjacent plane. It weights residual normal pressure
but cannot command a new load. This is a player approximation to
rolling across a curved set of guides.

In the continuous native host, `record::frame` advances two mechanical
samples, exposes both sets of load, slip, velocity, temperature rise
and support probes and returns the same eight filtered forces as an
active frame of the live host. The continuous host keeps integrating
in silence, including before the first stop and across long rests.
Only the interactive host sleeps and resets at its release horizon.
It can call `pre_roll()` while asleep to step an unloaded lead-in for
up to that same horizon. The optional live `gauges()` reports the
last mechanical step of an active block. First come the 80 f32s
written by `record::Sample::meters` in the continuous host, then one
exact f32 integer containing the 16 contact-state bits. All are zero
before stepping and at sleep. The older segment means are unchanged.
`transfer_fraction()` returns the dimensionless hand travel from the
band (0) to the passing pad (1). This remains observable even when a
short span limits the contact station along the cable. G3 checks the
return journey and zero remaining travel under load.
Use one host per thread. A checkpoint owns all moving state including
flight lines and filter memory. It shares the read-only material law.
Restoring replaces the thread's engine, leaving old observations in
the display buffers until the next measurement. The example
`span_performance` exercises a bounded phrase of input, then restores
and executes its chosen controls. No trials or audio are spliced.
Its `work.f32` contains 20 signed powers in W averaged over each
complete millisecond. Multiply collocated samples before averaging.
Eight powers into the common mount are followed by four at the draw,
four friction losses and four from the passing pads. They omit the
work of the normal carrier and energy stored in the band.

Coefficients four and five of a lane are the loss factors of its tension
and its bending energy. When either is positive the long return applies
`fs_vfit::waveguide::hysteretic` with 24 pairs, one filter per transverse
plane, for the whole round trip to the present stop. The way to the stop
and back must then exceed 27 steps at 96 kHz. The loss of the lowest
mode stays in the return factors of the ends. Two zeros keep the earlier
arithmetic bit for bit. The live Castelbarco states both factors, Il
Cannone neither. G1 rings an open line and compares the decay of its
partials with the law. A
zero triple of torsional frequency, impedance and quality omits twist.
Partly specified triples are invalid.

`pad_twist(true)` loads each stopped torsional path with the pad's
tangent impedance, using the same 25 ms relaxation estimate as lateral
motion. Both impedances are referred to surface velocity. The reflected
velocity fraction is (Z_twist − Z_pad)/(Z_twist + Z_pad). During a
handoff each path uses its own contact force. No such loss is applied
at the bare anchor. The standalone default retains rigid twist reflection.
The Castelbarco enables pad loading in both materials.

`SpanNetwork::guided` and `init_rolling` let a round cable roll without
slip on the support between the active span and the anchor. Spin here
means tangential surface speed. Axis velocity equals support velocity
plus spin. Two torsional and two lateral travelling waves exchange
power with the support and a linear centring spring (N/m, zero for a
flat support). A midpoint step pays for the spring's stored energy.
G0 checks the four-wave balance on a hoist rope. The solid gold wires
use this support and the coated alloy effusivity from the offline model.
Groove clearance is assumed. Neither notch slip nor plastic contact
is resolved.

Before stepping, `resolve_twist` or `twist_cycles()` enables frequency
dependent attenuation on the long torsion return. Both live materials
use it. A constant Q gives amplitude exp(−d |ω|/(2 Q)) over d samples,
with ω in radians per sample. The symmetric approximation spends
16 samples of the flight time at 96 kHz, preserving the open fundamental.
A long or slow shaft spreads the loss over more samples and takes 31, once
16 would leave over a tenth of the series unresolved. Admission checks
that no weight is negative and that they sum to at most one at 33 trips
over the whole range. G1 checks sinusoidal propagation on a rotating shaft
and the partials of a 4.7 m drive shaft. Short spans retain
scalar loss. No broadband dispersion or moving-end passivity is claimed.
Default callers retain fixed-end twist and the original scalar loss.

### Gripping the moving band

After initialization a host may write 38 little-endian doubles to
`card()` and call `grasp(304, origin)` once before playing. Origin 0
measures from the free end and 1 from the handle. Invalid geometry,
an active instrument or a second mount returns false. The card holds
weight in N, balance distance and thumb station in m, moment limit in
N m, opposite thumb preload in N and its fraction of stopping force,
then four support inclinations in radians. Each of four six-value rows
gives reach, drop, bearing station on link two, pulp offset and signed
arm about the thumb in m, then resting load in N. Two zeros for station
and offset place the contact on the terminal pad. The final four values
are the reach and drop of each thumb in m, stopping side first.

With the player enabled, the four tendon-driven digits bear on a
handle at 1 kHz. Their moment plus the weight moment supplies the
positive normal load at the moving bearing. The opposing thumb carries
the balance. During a draw the arm estimates its own velocity 13 ms
ahead for muscle recruitment. Calling `anticipate_grip()` at rest after
mounting adds prediction of the lever arm over the same interval.
The bearing reaction always uses the present lever arm. With this
option on, for a fresh martelé the gripping fingers
prepare the squeeze while the stopping hand lands. Requested and applied
bearing loads stay at zero in flight. It slows for high line impedance and long
leverage. Staccato groups turn back after crossing halfway and shorten
the next draw in proportion to achievable speed below 0.40 m/s, keeping
at least 15 mm for release. G1 checks the handle's force balance.
G3 checks repeated separation with the stop still seated on each body.

After a grasp, while idle, `suspension(inertia, lift,
response, mass, midspan_n_m, quality)` installs a carrier. The grasp's
station may count from the handle or from the free end. The pivot, the
arm's reach and the two moving strips follow the end that is held, so a
strip described from either end lands and rebounds alike (G3 in
`tests/rebound.rs`). Units are kg m² about the thumb, m of ready clearance, s of return time, kg
including the web, N/m at the centre of a simply supported shaft and
dimensionless held Q. The study combines measurements on different
bows with choices of posture and damping documented in the live card.
It predicts neither the properties of a historical bow nor those of a
particular player's grip.

The Castelbarco worklet appends `clearance`, `inclination`, `tip_flex`
and `crossing_m` at offsets 152–155. The violin worklet places
`clearance` (m, −1 outside a throw),
`inclination` (rad), `tip_flex` (m) and `crossing_m` (m from the
frog) at offsets 80–83. Its two-second trace is followed by up to
120 pairs of clearance and summed bearing reaction, sampled at the
first solved segment end at or after each 128-frame mark during the
throw. The force averages the last segment. Peaks and time on the
string in that display are sampled estimates. G3 checks release and
reattack. G5 checks the retained readings after a delayed packet and
identical ordinary draws in one binary with the mounting on and off.

The Castelbarco uses 610 mm of hair and shares up to 6 N. Its worklet
sends the 28 probes, 48 pose values, eight mean forces ordered as two
edges per string and the first 68 values of `limbs()`. These start with
four lane offsets and four spreads in m. Six rows follow for the
stopping thumb, four gripping fingers and supporting thumb. Each gives
three joint angles in radians, indentation in m, normal force and four
tendon pulls in N. Requested and delivered bearing loads in N and four
stopping clearances in m complete the packet. The seated drawing
projects the reduced flexor onto the pad-inclusive bones while keeping
the knuckles together. This is a kinematic reconstruction. Timings and
contact forces can differ from the full-performance solve.

At rest, `recruit()` selects the four tensile paths of
`fs_biomech::press::Flexor` for each stopping digit. It survives tail
decay and refuses changes during a draw. Il Cannone uses this option.
The reduced posture still has one curl coordinate per digit. Tendons
share the required moment by minimizing squared tension before the
activation lag. The signed excursions and series springs determine
actual pulls, including extensor recoil on release. One finger covering
two strings carries both reactions. This is a study of force sharing,
without measured muscle activation or independent joint commands.

`limbs()` appends 16 tensions in N at offsets 68 through 83. For each
finger from index to little they are deep flexor, superficial flexor,
extensor and lumbrical. The old per-digit pose value is the deep flexor
tension. The default single-cable model leaves the three other channels
at zero. G3 on the live Wasm checks a fifth against a single stop, lift
and release, and passes the pulls through the drawn anatomy.

### Carrying a line aside and losing it

`passing::Passing` leads a soft pad at the end of a jointed arm past a
line: a finger that plucks a cable, a picker's tip that lifts a thread,
a sagging guide that loses the edge of a belt. The arm is an
`fs_biomech::digit::Digit`, the contact its law `Digit::pass`. A `Course`
gives the reach of the unloaded pad beyond the line at rest (m), the speed
of the arm (m/s) and the height gained per metre once the pad is over the
line. The arm starts 1.5 mm beside the line and reaches its speed in 12 ms.
The caller owns the line. It passes the velocity (m/s) of the point in
contact and applies the returned force (N). The line stays on the pad
while the force lies inside the friction cone. The size of the pull, the
time of release and the shape and motion left in the line are results.

In the network `pluck_with(bytes, reach_m)` mounts one arm and the distance
of its path from the bridge. The shared buffer holds 27 doubles, the 21
values of the digit card and the six of its pose. It is accepted at rest
after `musician` and returns false otherwise. `articulation(7)` answers −1
without it. The force enters both polarizations of the span at that point
through the same scattering junction as every other force. Without a pass
under way a network with a mounted arm gives the same samples as one
without it.

The effort of the request sets the reach below the string, 4 mm at 1 and
1.5 to 6 mm at most. The draw sets the speed, 0.25 m/s and 0.75 of the
draw. The hand travels at 0.9 m/s between the path of the band and the
place of the pluck and back, counting the distance along both. One finger
takes the strings of a pair in the direction of its pull, and a wider
chord from the lowest. It cannot take the same or a higher string again
before it has gone back over its way at the speed at which it came. These
numbers are player choices.

`pluck()` returns six floats for each string: the middle of the pad and the
displacement of the string, each along the band toward the handle and away
from the strings (m), and the force on the string in the same directions
(N). They are zero while no pad is near. `landed` includes strings that the
finger has let go.

The arm's root keeps its course and takes the reaction without moving.
Twist of the string by the pad, contact with the neighbouring strings, the
nail and the way back are not solved.

## Limits and checks

Native callers can skip the player and room through `SpanNetwork::new`
and `advance`. The band can be a wiping belt on a guide wire, a moving
fibre bundle on a textile machine or a tensioned strip crossing a cable.
Each step accepts position, sliding speed and normal drive in SI units
and reports frame loads and velocities, normal reactions, tractions and
temperature rises. The caller owns the kinematic consistency of the
prescribed motion. The G1 test in `tests/crossings.rs` checks the
first belt reaction by summing odd modes at midspan. The G3 test
removes normal force and checks for zero heating and load transfer.
The thermal law describes a resin film. Quantitative use for a different
material requires a calibrated constitutive law.

This is a separate live model for the wood violin with the solid steel E.
Independent mode permits combinations one ribbon cannot reach. The
live reduction omits distributed axial motion along the hair and
approximates broadband dispersion. A high pressure or
rapid shift can excite a different register. The outline and sound holes
come from the Il Cannone scan. The fixed body in `src/violinBody.webp`
is a franken_threed view of the Concert assembly with the G sleeve.
The stage is rotated −90° about Z and viewed from +Z, orthographic
at 4 pixels/mm over [−293, 338] × [−125, 125] mm. The wood, fittings
and afterlengths are in the image. The live drawing projects the four
speaking lengths, the bow and the fingers over it from the probes.
The interactive franken_threed views use the same probes to
place the ribbon, string contacts, stops and hands on the assembly. Neither
display reconstructs plate deformation.

The Rust tests check wave energy in the changing allpass sections and
the work balance at the tailpiece (G0), phase against the stiff-string
root (G1) and a ribbon with one lifted edge (G3). Browser tests exercise the
shipped Wasm for finite output, bow load, sympathetic
reactions, arm geometry, chord reach, tap timing, tail and restart (G0),
pressure effects on the pad, arm and waves and spectral response to finger changes
(G3) and exact repeatability under different block sizes in one runtime
(G5). The timing diagnostic covers the solver and excludes Web Audio
convolution, output buffering, hardware and display. It cannot certify
an audio deadline on another device or equivalence to the studio render.

## Purpose and layer

Layer L3 standalone live-binding crate (`[workspace]`, `cdylib` + `rlib`, depends on `fs-biomech` and `fs-math`). Couples stiff tensioned strings/spans with moving thermal-resin friction contacts, passive modal bridge termination, and biomechanical finger/arm/grip player control for native callers and real-time WASM AudioWorklets (live violin and cello).

## Public types and semantics

- Native API: `SpanNetwork::new`, `SpanNetwork::guided`, `SpanNetwork::advance`, `SpanNetwork::push`, `SpanNetwork::moving`, `rebound::RockingGuide`, `Carrier`, `passing::Passing` and `passing::Course` for non-musical and musical span-contact assemblies.
- WASM host ABI: `capacity`, `init`, `init_coated`, `init_rolling`, `musician`, `articulation`, `tremolo_rate`, `station`, `bearing`, `draw`, `controls`, `ring_down`, `rest_after`, `let_go`, `pad_twist`, `resolve_twist`, `grasp`, `anticipate_grip`, `suspension`, `recruit`, `pluck_with`, `pluck`, `pose`, `limbs`, `bowed`, `landed`, and block render exports.

## Invariants

- SI units throughout (m, s, N, Pa, K, kg, rad). Output clock 48 kHz with 96 kHz mechanical substeps and 12 kHz / 1 kHz biomechanical updates. Up to 4 lanes × 2 polarizations and ≤ 2,048 modal rows. Movable boundary keeps 4,096 ticks at 96 kHz.
- Coupled ribbon traction solve must converge within 64 iterations or reject the block; bank is released before reinitialization to avoid detaching mapped WASM buffers.
- No audio automatic gain control; 2 Pa full scale; idle-only configuration calls (`ring_down`, `rest_after`, `let_go`, `grasp`, `suspension`, `recruit`) refuse mutation while active.

## Error model

- Invalid geometry, unresolved/non-causal delay lines, partially specified torsional triples, nonfinite card bytes, failed 8×8 bridge junction or coupled friction solves, and out-of-range control inputs fail closed (returning `false`/`-1` or rejecting initialization/block output).

## Determinism class

- Same-build deterministic replay and exact block-size partition invariance (G5, including SIMD vs scalar bridge ordering within the chosen build); no cross-ISA bit-identity claim or equivalence claim to the offline studio render.

## Cancellation behavior

- Bounded synchronous per-block execution owned by the host AudioWorklet or native loop; bounded `ring_down` decay budget (96,000–576,000 frames) with no unbounded runs.

## Unsafe boundary

- `unsafe` is restricted strictly to `#[unsafe(no_mangle)]` FFI/WASM ABI export attributes in `src/lib.rs` (and minimal raw buffer pointer plumbing for the AudioWorklet linear-memory interface).

## Feature flags

- None (`Cargo.toml` defines no optional Cargo features; optional WASM SIMD is selected via `RUSTFLAGS="-C target-feature=+simd128"`).

## Conformance tests

- Rust unit/integration tests including `tests/crossings.rs` and `tests/rebound.rs` (G0 wave energy and tailpiece work balance, G1 stiff-string phase, belt reaction, pivoted guide, rotating-shaft twist, handle force balance, a side push on a cable against its wave impedance, no partial with a node at the place of the pull, G3 lifted edge, a passing pad that sounds a stopped span without the band, spiccato, rest/let-go, recruitment) plus browser/WASM suite `apps/instrument-lab/tests/violin-live.test.mjs` (G0, G3, G5).

## No-claim boundaries

- Reduced planar biomechanics and delay-line/allpass dispersion model; no claim of measured historical instrument properties, performer technique reproduction, broadband dispersion or moving-end passivity, plate deformation reconstruction, distributed axial hair motion, notch slip/plastic contact, the reaction of the hand to a pluck, a pad that touches two spans at once, audio deadline certification on arbitrary devices, or equivalence to the offline studio render.
