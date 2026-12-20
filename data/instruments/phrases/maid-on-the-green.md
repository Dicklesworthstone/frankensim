# Maid on the Green · A tin whistle in two registers

[Play the jig](https://frankensim.org/tin-whistle/) · [Start in 14K gold](https://frankensim.org/tin-whistle/?gold) · [Explore the family](https://frankensim.org/instrument-tests/#/f/tin-whistle/studio) · [Hear Mary Bergin](https://www.youtube.com/watch?v=rdJYbOkbetQ)

## Play the whistle yourself

[Open the live D whistle](https://frankensim.org/tin-whistle/?live) or
[try the gold body](https://frankensim.org/tin-whistle/?live&gold).
For E♭, select the instrument in the jig and choose **Play it yourself**.
Try **A S D F G F D S**. Hold the next key before releasing the last one
to slur, or drag a finger across the pads. On a held G, try **C** for a
finger cut and **Space** for a tongue stroke. Listen for the difference
at the attack and watch **Fingers** and **Jet** as you play.

| Control | What changes |
|---|---|
| A S D F G H J K | Low D through the next D, including F♯ and C♯ |
| Q W E R T Y | Upper D through B. The first key duplicates K for easy runs. |
| ↑ ↓ or Breath | Player pressure from 80% to 120% of the nominal effort |
| Cut | Briefly lift a finger, or close a hole on the highest fingerings and vented D |
| Tongue | Interrupt the air for seven control blocks |

The [live player](../../../apps/instrument-lab/src/tin-whistle/playable.worklet.js)
runs a continuous WebAssembly device on the audio thread. Every block of
128 samples advances the jet, the six covers and the air column. The output
is the free-field near microphone at 48 kHz with the same 2.5 Pa full scale
as the recital. Direct launch needs the solver and the head mesh for the
view. It never loads a performance to supply notes. The waveform shows
1,024 microphone samples and the readout estimates pitch from that signal.
The view uses the last simultaneous field in the block.

The player builds pressure in about 8 ms. On detached upper A and B it
holds the tongue closed longer. B begins on the A fingering for 56 ms
before the finger lifts. A quick tap gives the jet at least 64 ms to
speak (about 91 ms for that B). A new note can interrupt immediately.
Releasing the last key lets the column ring down for 640 ms. The pitch
and register can change with pressure and the preceding fingering.

## Follow one breath

Play the two opening calls. When the jig starts, choose **Long roll** and **Loop**.
The score marks one long G. Listen for the little catches in the sound. The six
tracks under **Fingers** show their cause. A finger above the sounding hole
lifts briefly, then a finger below closes. At the end G returns without a
fresh attack. Pick L3 and R1 in turn. A short movement of the cover changes
the jet's load because a different set of holes now shares the flow.

Pause. A dot in the centre of each trace refers to the instant printed beside
**Microscope**. The two sides of the dot show the recent past and the immediate
future. Use the comma and period keys to inspect consecutive stored states.
The opening portrait is a snapshot 75 milliseconds into the call. Play begins
at rest.

| Try this | Watch or listen for |
| --- | --- |
| Drag the brass tube, zoom, then reset. Turn **Labels** off and on. | The window is the slot in front of the green head. The six openings have a wall and a bore beneath them. A filled disc is a covered hole. The foot also radiates. |
| Choose **Jet**, then run silently at 1/400 speed. | Follow a bend along the jet. Pause at **Next crossing** and step back 20.83 µs. Has the net force changed sign too? The **Phase** plot pairs jet displacement with window flow. |
| Compare **Hold G** and **Roll** in **Shape a roll**. | Move the strike later and hold it longer. Follow the right index finger in the mint trace. Listen for the third pulse to shorten. Both versions play at the near microphone. |
| Choose **Bore** and move the probe along the profile. | Find a place where pressure barely swings. Move a short distance away to see the sign alternate. The blue envelope averages over 16 samples. The gold curve is one instant. Are the nodes in the same places on low and high G? |
| Step through **Power** with the jet still in view. | The air can work against the edge even while the edge is sustaining the note over a cycle. The sign of a force alone cannot tell you which way energy is going. Look for the loss that always has the same sign. |
| In **Radiation** watch a crest leave the inner circle. | The sound has already travelled a metre at the inner circle. The coloured field continues it outwards. The instrument inside is enlarged to show orientation. Compare the polar plots on two notes. The open holes and foot do not all arrive in phase. |
| Choose **High run**, loop bar 19 and open **Spectrum**. | Follow the moving fundamental with the pointer. Compare it with the spacing of the other bright lines. Change from warm E♭ to warm D at the same passage. Listen for the step down. Then compare warm and dry E♭. |
| From **Call**, choose **Next breath** and press Play. | Follow the amber band. How long after the fingered note ends does the room keep ringing? Loop bar 12 to hear the low F♯ before the break. Compare the three As in bar 44. |
| Change **Listener** after the first call. | Listen to the space before the pickup. **Near the player** gives the free-air signal. Try **Hall · left mic** and **Hall · right mic** separately, then hear the pair together. Each capsule receives a different direct wave and a different set of reflections. The scope and spectrum follow the selected microphone, using the left one for stereo. |

### Change the fingers on a single breath

[The roll workshop](../../../apps/instrument-lab/src/tin-whistle/rollExperiment.ts)
restores the air state at 1 s, before the pickup. Its two seconds span a second
checkpoint. Only the commands cross that boundary. The edited air continues
through it. The left ring finger opens hole 4, the right index finger closes
hole 3 and each pad takes time to move. The sloping edges show the solved
open areas. The microphone plot preserves both pressure extrema per 128 samples
on one shared scale. Gold is the performance and mint is the experiment.

The written version matches the original microphone and all 166 probes at
each command tick through the opening G on all six instruments. After G the
workshop holds the fingering and eases off the drive over 32 ms so that the
sound can decay. None of these experiments changes the full performance.

### What if the whole whistle were made of 14K gold?

Loop the opening roll. Switch materials without stopping. Check the
triangle under the tube and the weight above the player. The head alone
now weighs more than twice as much as the entire original instrument.
The window, labium, windway, collar and drilled tube all keep their shape.
The switch works in the warm E♭, dry E♭, full-size D and octave experiment.

| Model | Head | Drilled tube | Total | Balance from window |
| --- | ---: | ---: | ---: | ---: |
| E♭, polymer and brass | 8.30 g | 21.52 g | 29.83 g | 93.67 mm |
| E♭, all 14K | 76.83 g | 34.33 g | 111.16 g | 40.68 mm |

Try **Bore → Head**, then **Socket**, then **Tube**. Each pair of bars asks
how much the inner radius of each candidate wall would change under the
*same* local pressure. The bars share a scale within the pair. Use the
numbers in nanometres to compare different positions. The load is the
root mean square of 16 instantaneous pressure samples from the current
instrument. The gold head flexes less than the polymer. Farther along,
the thin gold tube flexes more than brass. The air is so much easier to
compress than either solid that the audible difference is small.

The [wall calculation](../../../apps/instrument-lab/tools/whistle-wall.mjs)
reads the same [PX 0314 material card](../../matdb/seed-v1/gold-14k-px0314/properties.tsv)
as the cello. Density is 13,600 kg/m³. Young’s modulus of 80 GPa and
Poisson’s ratio of 0.35 are estimates. The standard tube uses
[C26000](../../matdb/seed-v1/brass-cartridge-c26000-mil-hdbk-698a/properties.tsv).
[Unplasticised PVC](../../matdb/seed-v1/iplex-pvc-u-pipe-engineering-reference/properties.tsv)
stands in for the head plastic. The model integrates the same signed
solid used for the display on a 0.125 mm grid, subtracts the curved
intersections of all six drills from the tube, and sums axial first
moments. The decorative finish contributes no mass.

An open thick cylinder under internal pressure has fractional area
change per pascal C = 2[(b² + a²)/(b² − a²) + ν]/E for inner and outer
radii a and b. In the socket the two cylinders meet at the same radial
displacement and contact pressure. A length average over the head, socket
and exposed tube gives 4.355 × 10⁻¹⁰ Pa⁻¹ for the original and
4.755 × 10⁻¹⁰ Pa⁻¹ for gold. Inside the duct the solver uses
1/K_eff = 1/K_air + C. The air outside is unchanged. Replaying the
identical player commands produces fresh pressure and force histories,
including all microphone paths. The local bars use the three separate
compliances before averaging. These are quasi-static estimates. This
model omits structural waves, edge flexure and heat transfer to the
instrument or the hands.

### Why the same fingering can sound an octave apart

Choose **One breath, two octaves**. The player holds the same three holes
open for eight seconds. The imposed pressure rises from 170 Pa to 1,020 Pa,
holds and falls. A second of release follows. No finger, tongue or register
event cues either jump.

Choose **Rising**. At about 566.2 Pa the microphone is near 864 Hz.
Choose **Falling**. At 566.5 Pa it is near 1,657 Hz. Check the bore
profile and listen on either side. The upper mode survives on the way down
through a pressure that could not start it on the way up. This is hysteresis.
The values need not be an exact octave. The displayed pressure is the
player's current drive. The pitch estimate also needs a short span of sound.
The two measurements refer to different observables.

The sweep makes a prediction you can check against the performance.
On the descent from the high B the player can relax the pressure while the
upper register continues. Simply starting a new solve on every note would
throw away this history.

### Can two notes survive exactly the same drive?

Open the [breath lab](https://frankensim.org/tin-whistle/?breath).
Play A and B. The three open holes stay open. Both runs start from rest.
A starts gently and B firmly. After 547 ms the two players send the same
commands for the rest of the study. Try **See A** and **See B** without
moving the clock. Find the extra quiet band in the upper note. At the
same drive the air column has kept two different patterns of vibration.

| Experiment on the warm E♭ | What to listen for |
| --- | --- |
| 560 Pa, no tongue stroke | At 1.059 s the lag estimates are 863 and 1,657 Hz. Independent 200 ms microphone spectra from 1.000 s peak at 865 and 1,655 Hz on a 5 Hz grid. |
| 260 Pa, no tongue stroke | The higher note falls. By the same instant both readings are near 840 Hz. |
| 680 Pa, 32 ms, full closure | The softer approach can hang low after the interruption, then jump up. Step back from **Release** and compare the tongue command with the mouth pressure. |

The [player](../../../apps/instrument-lab/src/tin-whistle/rehearsal.ts)
uses 375 commands per second. The drive rises over 17 ticks to 230 or
1,000 Pa. Between ticks 140 and 205 it moves linearly to the chosen drive.
The optional tongue command ends at tick 225 on both paths. Even a full
command leaves a residual opening in the valve model. The player releases
the drive over ticks 506 to 530 and lets the instrument ring to tick 600.
These timings are experimental choices. The controls contain no pitch.
The displayed mouth pressure and jet speed come from the device. The
microphone trace uses the first strong autocorrelation peak over a short
window and leaves gaps when there is no reliable peak. During a transient
this describes periodicity in that window, not an instantaneous note.

### How far does a tongue stroke travel?

In [bar 26](https://frankensim.org/tin-whistle/?breath=26)
and [bar 58](https://frankensim.org/tin-whistle/?breath=58),
A restores the state one full packet before the packet containing the repeat.
It plays the original finger strike and tongue movement into the next bar.
B extends or deepens that closure up to the downbeat. A shorter, lighter
request can leave the performance unchanged. The drive and every finger command
stay fixed. The second packet supplies commands only. Both runs ease off
over 32 ms after the repeated B. These two-second excerpts start mid-phrase.

Listen for the lift through A into the repeated B. On warm E♭, 10.7 ms
into bar 27 the period estimates are 1,896 Hz in A and 1,894 Hz with
53.3 ms of full closure in B. Both reach 2,115 Hz by 107 ms. Compare
bar 59. The early readings are 1,912 and 1,905 Hz and both reach
2,116 Hz. The lab follows the selected
tube, air and material, with the near microphone at the same 2.5 Pa scale.

Select **Mic** below the comparison, then step back once. The marker
locates the first different float32 pressure. With the 53.3 ms gesture on
warm E♭, mouth, bore station 41, foot and microphone first differ after
0, 11, 32 and 72 samples respectively in bar 26. The last figure is 71 in
bar 58. These differences can be tiny. Rounding, the numerical propagation
scheme and the phase of the note all matter. They do not measure a hearing
threshold or give a precise speed of sound.

The unmodified instrument supplies every audio sample and one complete
field every eight samples. For 64 ms on each side of the centre the observer
restarts from that trial's own state. It checks the microphone at all 6,144
instants and every eighth row against all 166 native columns. The step
buttons change from 166.67 to 20.83 µs in this interval. The 3D surface
uses 25 rows spaced 166.67 µs apart and 111 physical stations. Height
and colour encode signed pressure, with height capped at ±1 kPa. Depth
is elapsed time. A missing history hides the surface. The two curves below
the tube compare RMS pressure over the same 16 readings per control tick.

## The playing

Press Play at [bar 12](https://frankensim.org/tin-whistle/?bar=12)
for the low F♯, [bar 19](https://frankensim.org/tin-whistle/?bar=19)
for the high turn, or [bar 44](https://frankensim.org/tin-whistle/?bar=44)
for the altered return. A `?bar=` link opens paused at the first note
of any bar from 1 through 64. Choose Loop to repeat just that bar.

The recording is the musical reference for the call, answer, jig and second
circuit. On the recording the first tune gives way to another tune near 57 s.
Here the player lifts from G to the last B and releases before that change.
The score uses D-whistle note
names throughout. Written G sounds A♭ on the smaller E♭ instrument.
The model makes no identification of the maker, key or dimensions of the
instrument in the video.

| Start in this take | Written music and performance decision |
| --- | --- |
| 0.000 s | Hold the first call for 171 ms. Give the pickup from 1.365 to 1.672 s. |
| 1.859 s · bar 1 | Scoop up to G from F♯. Lift a finger and strike back into the note. Reach across two holes to separate the answering Es. |
| 8.811 s · bar 9 | Repeat A with a changed G figure and a different recovery before the low F♯. |
| 15.589 s · bar 17 | Open the B strain with the octave turn. Press into the high B at bar 19. Ease the support as the run descends. |
| 22.456 s · bar 25 | Vary the pickup to the high run. Join the return to the lower register with short finger separations. |
| 29.283 s · bar 33 | Drop to D inside the opening G. Carry the low line across the bar from 35 to 36. |
| 36.136 s · bar 41 | Take air after the low F♯ in bar 44. Start the G early in bar 45 and let D sound between the two Gs. |
| 42.997 s · bar 49 | Sing the high line again with a different first group. Compare bars 17 and 49. Listen for the extra G after F♯ in bar 52. |
| 49.789 s · bar 57 | Give D space between the two Gs. Ease off the final note before the release. |

[The tune](../../../apps/instrument-lab/src/tin-whistle/jig.ts) supplies the
underlying setting. [The player](../../../apps/instrument-lab/src/tin-whistle/piper.ts)
changes pitches and repetitions before placing the eight strains on the
375 Hz command clock. There are 366 events. Their lead gestures comprise
231 slurs, 43 cuts, 20 tongues, 9 strikes, 13 rolls, 15 breath entries and
35 turns. The archived score groups two repeated attacks in bars 12 and
44 with the cuts. The studio checks the actual opening of the lower
hole during each interruption. A finger closing that hole makes a strike.
One event can contain several movements. The finger offsets reach
two command intervals either side of a beat. The covers have their own
response time in the instrument.

At 11.35 and 38.73 s in the recording the quiet low F♯ carries a strong
third harmonic near 2,360 Hz. In both phrases the downbeat sounds,
then comes the break before the three As. The five longer rests span
45 ms in bar 12, 221 ms going into 19, 192 ms in 26, 43 ms in 44
and 176 ms in 58. These are gaps between score events, rounded to the
millisecond. The low F♯ in bars 8, 16 and 24 gets just 24 ms of
separation at release, rising to 32 ms in bars 32, 40, 48, 56 and 64.
Eleven approaches to D pass through a short all-open C♯. Timing comes
from listening through the whole first tune, including the second circuit.
These are playing choices. No silent samples were inserted.

The player prepares an interval five ticks ahead. Two first-order responses,
8 and 6 ms, advance respiratory effort. A prescribed changing constriction
in series with an approximate windway divides that pressure between the
tongue and the mouth of the device. It uses the slot area, a 0.68 discharge
coefficient, estimated inlet losses and a developing-flow estimate. The
pressure split uses the D windway length and mean height for both models,
scaling the exit area for the smaller instrument. This approximate player
uses the same inlet density for both air settings so the dry comparison
holds the commands fixed. The simulated windway then evolves under the
delivered pressure. The player divides a fast constriction between support
and the separate tongue valve. The valve retains 15% at full closure, so
the command accounts for that residual when delivering the target pressure.
Starting B after a long rest with its holes already open let the lower
mode catch. The player builds support for 48 ms behind the tongue, keeps
the A fingering for the first 16 ms of the attack and lifts into B.
On the repeated high B in bars 26 and 58, the left middle finger closes
the second hole from the head to return through A. The tongue narrows
for the previous 14 and 13 command ticks respectively.

In bars 19, 21, 27, 29, 51, 53, 59 and 61 the descending line turns
back from G to high B before settling on A. Lifting two fingers at G's
pressure produced a chirp near 1,090 Hz. The player now supports the
turn as a separate note lasting 51 to 69 ms. Listen in **Spectrum** for
the short upward step and check it at the near microphone. The pitch
test covers all eight of these notes, including both returns.
No measured pitch steers the instrument.

The pauses, inequality within a group, trajectories of the fingers and tongue,
pressure relaxation and changing emphasis on the second pass are an
interpretation. We listened at the call, low answer, register change, high
run, return and ending. Several stronger separations broke the upper
register. Preparing the next pressure before releasing the tongue kept the
leap connected. Applying 1.7 and 3 times the nominal turbulence in the
exciter made the sounding notes rougher. It could not generate an intake
while the jet was off. The performance retains the nominal model. The
recorded upper attacks have more air around them. The device models
exhalation through the windway and has no separate inhaling human source.

## From the device to each ear

| Quantity | Origin and limits |
| --- | --- |
| Survey | [Clare D dimensions](../geometry/tinwhistle-clare-d-davies2006/dimensions.tsv) supply the tube, holes, taper, window and flue. The [description](../descriptions/tin-whistle/clare-d-davies2006.fsim) and [unknowns](../geometry/tinwhistle-clare-d-davies2006/unknowns.tsv) separate these from the assumed head and pocket. |
| Head geometry | [The specimen builder](../../../apps/instrument-lab/src/tin-whistle/concert.ts) lowers the D windway by 148 µm from the initial estimate. The alternative 0.203 mm edge offset is a documented geometry hypothesis. Both the cut in the head and the fluid volume move. The labium stays fixed. A geometry test checks the separating floor. |
| Size | Scale every length on the modified D by 2^(−1/12) for the E♭ experiment, including hole positions, drill sizes, wall, flue, jet path and offset. Keep angles, gas and observation points fixed. Transposition is an expectation for a similar tube. The microphone has to demonstrate it. |
| Air | For both warm tubes, air enters warm and humid at 34 °C and falls to 27 °C at the foot. The dry E♭ uses the 20 °C exterior gas throughout. Its commands match the warm E♭ byte for byte. The D has the same score and gesture times. Its slot area changes the pressure split at the mouth. |
| Excitation and bore | The same Rust/WebAssembly device as the interactive whistle lab integrates a developing windway, a convected sheet jet with edge, vortex and turbulence forces, a window air plug, and a viscothermal duct with moving side branches. There are 110 cells along the bore. The duct is one-dimensional and includes the mean area compliance of the walls. |
| Receiver | The free-air microphone sits at (−150, 410, 245) mm in instrument coordinates. The origin is at the window, with positive x towards the foot. The 17 cm horizontal stereo pair straddles that position. The tube points down 24°. The window, six finger holes and foot each have their own path and flight time. |
| Room | An illustrative 7.2 × 10.8 × 4.5 m hall. The window is at (3.1, 3.4, 1.56) m. Perforated panels cover 68% of the two side walls. Surface treatments and air propagation use [the shared room laws](../../../apps/instrument-lab/tools/room_boundary.py). The wall treatments, orientation and microphone placement are assumptions. We have no survey of the recording space. |
| Surface and light | The displayed head is sampled from the scaled solid. The drilled wall follows the dimensions of the current device. Reflections on the brass, assembly details, the backdrop and finger indicators are illustrations. |

### Work at the window

For an opening of area A and volume flow Q the plug speed is Q/A. Each
force F contributes instantaneous power FQ/A. The display averages the
products over each packet. Multiplying average force by average speed
would erase most of the exchange. A steady pressure and a rapidly changing
force can both drive a sustained tone.

The [force check](../../../apps/instrument-lab/tools/whistle-check.mjs)
reconstructs viscous drag from the opening area, thickness, density and
kinematic viscosity. At each saved state, pressure, edge, vortex, turbulence,
radiation and viscous forces sum to the stored resultant to within 5 nN.
Vortex work cannot be positive. A sealed hole cannot carry volume flow.
These are local checks at the stored instants. They do not establish global
energy closure at the integrator's internal clock.

### What reaches the microphones

[The receiver driver](../../../apps/instrument-lab/tools/whistle-performance.mjs)
steps the instrument from rest at each of twenty observation points. One
is the near listener, two are the ear positions and seventeen sample a sphere
of radius 1 m uniformly in the cosine of the angle to the bore. Each has
an independently calculated direct field. For every run the hash of all
probe rows with only the microphone column zeroed must agree. This is a
one-way measurement. The observer cannot change the playing.

[Boundary propagation](../../../apps/instrument-lab/tools/radiation_surface.py)
enumerates 27,774 image paths per capsule up to order 27. It takes each
reflected path from its nearest sampled direction. At an image distance r
in metres the pressure already measured at 1 m travels a further r−1 metres,
falls by a factor of 1/r and encounters the walls along that path. The
fractional arrival time is split between adjacent samples. Linear convolution
accumulates the wall and atmosphere response of each direction. The
zero-order path is excluded. The direct pressure at the capsule enters once.
The computation checks that the residual tail beyond the saved second of
release is below 20 µPa.

This approximation assumes axial symmetry, discrete directions and
spherical spreading outside the surface. The room sends no energy back to
the instrument. There is no model of the player's body screening the
microphones. The **Radiation** picture shows free air, interpolating
between surface samples in angle and time. It leaves the interior of the
ring clear because continuation of the exterior field cannot recover the
near field inside it.

**Head side**, **Broadside** and **Foot side** play the original 48 kHz
pressures on rays 4, 10 and 16 of the device run. The three direction
cosines along the bore are −0.75, 0 and 0.75. The outer selections sit
48.6° to either side of broadside. A white marker on the one-metre ring
identifies the active microphone. Neither the angular interpolation in the
picture nor the wall reflections enter these tracks.

### What is saved

Each performance lasts 57.576 s. Four device steps produce each 48 kHz
sample. For the octave study the device runs continuously for nine seconds.
Each instrument and gas combination has a separate original and gold solve.

| Clock | Evidence |
| --- | --- |
| 375 Hz | 21,591 control intervals per jig. The overview carries inlet pressure, six covers, microphone RMS and six signed work averages. |
| 6 kHz | 345,456 simultaneous rows of 166 floats per jig. These include 111 axial pressures, 25 jet positions, opening and flow at each hole, window forces and direct microphone pressure. The radiation view also uses 17 signed pressures at one metre. |
| 48 kHz | 2,763,648 samples per microphone. Select the pair, either capsule, the near mic or three directions in free air. Sound pressure divided by 2.5 Pa goes to unit-rate buffers. No recorded sound, equalisation, pitch adjustment, gain matching, splice or added effects enter this path. |

A 6 kHz view cannot resolve frequencies above 3 kHz unambiguously. Display
refresh can also make motion appear to run backwards. Step the view to
study the signs. Spectrum uses the full audio clock and a 2,048-sample
Hann window.

With playback paused in **Jet** and **Power**, a
[separate observer](../../../apps/instrument-lab/tools/whistle-microscope.mjs)
copies every sample before the device reuses its output slot. It requires
the pinned Wasm binary and an exact match to the expected telemetry loop.
The replay test compares its microphone bytes with the original and every
eighth field with the corresponding 6 kHz row. In reverse order, 366 pages
gave 17,445,888 full-rate rows. The browser retains one such second per
instrument and up to 192 neighbouring samples for stepping across a seam.

The cutaway shows the 25 solved centre positions. Its gold line has
symbolic thickness. The teal surface runs one Bickley half-width each way
from the centre. It starts at 0.45 times the windway exit height and grows
linearly to the exported width at the edge. The front face illustrates the
relative speed profile, sech² of offset divided by half-width. Extending
that profile to the far wall assumes uniform flow across the slot. The
fraction entering the bore uses the splitter law in
[jet_edge.rs](../../../crates/fs-aeroac/src/jet_edge.rs), evaluated on the
exported tip displacement and half-width. It is an estimate from this jet
model. There is no resolved three-dimensional turbulence field here.

### Replaying a second without losing the preceding phrase

The [worker](../../../apps/instrument-lab/src/tin-whistle/fieldWorker.ts)
restores the device's WebAssembly memory as it stood on the original
timeline. It advances the exact binary commands for the requested second.
The near microphone and all field rows must match the saved SHA-256 values
before display. The packer checks the same replay against the original
microphone and field bytes before emitting a checkpoint. Seeking does
not restart the jet. Replaying every second
in reverse page order matched all 2,180,736 rows and every near sample in
the eight solves, including the short page at each ending. The room pair
and directional measurements travel separately. The Web Audio scheduler
queues contiguous buffers by integer sample position, with at least 1.6 s
of lookahead when data is available. An underrun pauses the playhead
until the missing data arrives. A seek can start in the middle of a stored
second. The player gathers the next 48,000 frames across that boundary
and schedules the buffer at a multiple of 1/128 s. These start times stay
exact in binary so the browser has no fractional frame to interpolate.

**Loop** copies the tail of the bar from the cursor, then the head up to
the cursor, into one buffer. The browser repeats it at its native rate.
The last sample of the bar is followed immediately by the first. There
is no crossfade. A hard cut through a sustained note can be audible.

Up to two performances stay available for switching. Each retains five
seconds of full fields, seven of stereo and four of radiation. Verified
near-microphone samples stay in a continuous array for that performance.
The portrait estimates pitch from this microphone. The sound trace and
spectrum follow the selected listener. There is
one device module and one mesh download. The two material settings
share both the intact body and the cutaway. The mesh comes from
the full D solid sampled at 0.10 mm. The E♭ card scales every length in
that solid equally. The renderer checks all 52 geometry fields, including
the unchanged bevel angle, before applying the scale. Each jet bends by
its own solved displacement in millimetres. The whole view reuses
the converged 3D image while updating the measurement overlay. Moving
the camera or changing the material redraws the surface. The scene uses
three draws for all decorative bands. The spectrum reuses the FFT arrays
and caches only complete columns.

At the beak, local tangent planes locate corners within each surface
cell. A bracketed search locates crossings where different solids
meet. The two faces of a sharp edge share positions but keep separate
lighting normals. The intact D head has 677,182 vertices and 1,342,972 triangles.
The barrel uses 224 divisions around its circumference. Each drill has
192 around its lip. Eight steps round the outer corner over 36% of the
wall thickness. This polish, the engraving and the reflection pattern
are for display only. The inside opening and the section retain the
device dimensions.

At the joint, the head mesh supplies the wall of the socket and the
insertion stop. The outside of the assembled tube starts at the shoulder.
Its inside and the two cut faces extend all the way to the stop, 24.5 mm
inside the D head. This gives each contact surface a single owner.

The model and probes share a millimetre coordinate system. A single
transform converts the assembly to metres for lighting and projection.
The barrel unwraps around its circumference. A repeating pair of normal
and roughness maps lets FrankenThreeD account for fine tool marks in the
roughness of lower mip levels. The head uses surface orientation and
depth to vary the polish continuously from the milled pocket to the
outside. The close section is lit through the window so the shadow of
the roof stays clear of the jet.

FrankenThreeD renders the metal against a 1024 × 512 environment with
soft shadows and specular antialiasing. The moving view targets twice
the display resolution in each direction, up to four pixels per CSS
pixel along each axis, 4096 per side and 3.6 million pixels in all.
With the camera and geometry still, eight paired subpixel offsets
sample the outline. The display averages their premultiplied colour
and coverage. A new pose or a changing surface discards that sequence.
The overlay stays on the current sample throughout. This resolve is
independent of the renderer's idle counter, which can stay at zero
while the indirect lighting probes are updating.

The web build measured 492.3 MB across all eight performances. A cold
localhost opening requested 9.79 MB including code and geometry. The
renderer checks the transformed head bounds after each camera move.
Skipping this geometry outside the frame took Fingers from 43 to 60
animation callbacks per second in Chromium and from 20 to 44 in WebKit
in these runs. The stationary detail pass stops after the last projection.
The new camera hides the old image until the first matching frame arrives.

| Local WebGPU run | Chromium 1360 × 965 | WebKit 390 × 844 |
| --- | ---: | ---: |
| Ready, ms | 1,677 | 1,469 |
| Whistle, Fingers | 58, 60 | 48, 44 |
| Jet, Bore, Power | 47, 49, 48 | 27, 29, 28 |
| Radiation, Spectrum | 57, 56 | 49, 50 |
| First material change and two returns, ms | 379, 8, 8 | 416, 93, 56 |

The view counts are browser animation callbacks per second during play,
including overlays, measured over 1.6 s each. The moving sections cost
more than the earlier coarse mesh. The measurements do not establish
the GPU presentation rate or physical phone performance. The first Play
also opens the audio context. Subsequent plays reuse that context.

An earlier stress run cycled through the three instruments three times, switching
to gold and back on each. It then played the radiation view for 26 s.
Before mesh sharing, loading both cutaways could exceed the WebGPU
geometry budget. With the shared mesh WebGPU remained active. Chromium
reported 201.6 MiB of backing storage in the page after garbage collection.
A sample during the run reached 559.9 MiB before collection.
This measurement excludes GPU memory and the worker.
Network and physical phone performance may differ.

### Measurements and listening

A 65,536-point zero-padded Hann spectrum identifies the strongest peak
between one third and seven eighths of each event. A lower peak at a
submultiple must independently exist and reach a quarter of the stronger
peak to count. The estimator receives no score pitches. A second estimator
uses lag correlation. Only after estimating a frequency do the checks
compare it with the written note, transposition and A4 = 440 Hz.

| Measurement over 366 centres | Left | Right | Near |
| --- | ---: | ---: | ---: |
| Warm E♭, worst absolute spectral error in cents, either material | 33.33 | 33.33 | 33.33 |
| Warm D, worst absolute spectral error in cents, either material | 33.45 | 33.45 | 31.70 |
| Dry E♭, worst absolute spectral error in cents, either material | 68.30 | 73.36 | 71.67 |
| Warm E♭, raw lag estimates within 45 cents, brass / gold | 366 / 365 | 360 / 360 | 366 / 366 |
| Warm E♭, spectral estimates within 45 cents, each material | 366 | 366 | 366 |

The dry experiment drops the median by about 38 cents. A reflected
note can dominate the longer lags. In dry air, 260 left, 283 right
and 270 near spectral centres fall within 45 cents for brass.
For gold those counts are 259, 282 and 270.
The estimators cannot grade the quality of
an attack or the phrasing of a roll.

Placing the pair 64 cm broadside obscured three right-channel centres.
The closer pair on the player side gave a clearer attack. Comparing
that position with a central platform and then with more panel coverage
on the side walls exposed a strong reflection over the short D at
50.315 s. The lined hall retained the ringing upper notes and resolved
the D in both ears in that earlier take. The new warm E♭ pair peaks at
1.417 Pa in the standard build and 1.418 Pa in gold. The acoustic difference was much harder to
pick out than the change in mass. Bergin's recording has more audible
breath between notes and more variation at the onset of high notes.

## Reproduce the studio

Use the lab dependencies, WABT (wasm2wat and wat2wasm) and the sibling FrankenThreeD checkout. The
release ran with Node 26.8.1, NumPy 2.5.4 and SciPy 1.18.1. Run in
`apps/instrument-lab` using a new directory on a volume with several
GiB free. The performance is independent of the reference file. Keep
the solve and publication directories outside the checkout.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/tools"
OUT=$(mktemp -d "${BIG_SCRATCH:-${TMPDIR:-/tmp}}/whistle.XXXXXXXX")
mkdir "$OUT/solves"
for id in concert gold-concert clare gold-clare cool gold-cool sweep gold-sweep
do
  timeout -k 5s 120s node tools/whistle-performance.mjs "$OUT/solves" "$id"
  if [ "${id#gold-}" != sweep ]
  then
    timeout -k 5s 1500s node tools/whistle-performance.mjs "$OUT/solves" "$id" 0
    timeout -k 5s 180s python3 -BP tools/radiation_surface.py "$OUT/solves/$id" lined
  fi
done
CACHE="${BIG_SCRATCH:-${TMPDIR:-/tmp}}/frankensim-whistle"
mkdir -p "$CACHE"
export WHISTLE_LIBRARY="$CACHE/25595a5bce848f454518f2e159d5a3af5db201a345b62e5c2a9f74a56ba2730c"
timeout -k 5s 240s node tools/whistle-bundle.mjs pack "$OUT/solves" "$WHISTLE_LIBRARY" web
python3 -BP tests/whistle_rooms.py "$OUT/solves" "$WHISTLE_LIBRARY"
node tests/whistle-replay.mjs "$OUT/solves" "$WHISTLE_LIBRARY"
node --test tests/whistle.test.mjs tests/whistle-air.test.mjs tests/whistle-wall.test.mjs
node_modules/.bin/tsc --noEmit
node tools/build-whistle.mjs "$OUT/page"
WHISTLE_SITE="$OUT/page" node --test tests/whistle-share.test.mjs
node tests/whistle-study.mjs "$OUT/page" chromium "$OUT/desktop"
node tests/whistle-study.mjs "$OUT/page" webkit "$OUT/mobile"
node tests/whistle-study.mjs "$OUT/page" fallback "$OUT/webgl"
node --test tests/whistle-worklet.test.mjs
node tests/whistle-playable.mjs "$OUT/page" chromium "$OUT/keys"
node tests/whistle-playable.mjs "$OUT/page" webkit "$OUT/touch"
```

Serve the page over HTTPS or localhost. The tests use a local Playwright
installation or `PLAYWRIGHT_PATH`. They silence playback at the test sink.
The WebKit test uses a narrow viewport. It cannot establish physical phone
performance. To test a served version at STUDIO_URL, run the following
with the same solves. The receiver tests check 88 submitted buffers in
each engine. These include starts inside bars, both nine-second loops
and the last eight samples. The Chromium worklet records both channels
before sending silence to the output and compares every frame of each
complete E♭ jig to the stored pressure.

```sh
node tests/whistle-receivers.mjs "$STUDIO_URL" "$OUT/solves" chromium
node tests/whistle-receivers.mjs "$STUDIO_URL" "$OUT/solves" webkit
node tests/whistle-sink.mjs "$STUDIO_URL" "$OUT/solves" concert
node tests/whistle-sink.mjs "$STUDIO_URL" "$OUT/solves" gold-concert
```

The [standalone visualization](https://frankensim.org/tin-whistle/) and
the Explorer use the same builder. The standalone route has a separate
[deployment and cover rendering guide](../../../apps/instrument-lab/tin-whistle-share/README.md).
Publish both when revising the performance.

The Explorer publisher looks for the reviewed manifest in this cache by
default. Set `WHISTLE_LIBRARY` to use another location. For a second
independent run, choose a fresh output such as `"$OUT/library"` instead of
reusing the cache. The packer writes only to a new directory. The publisher
stops if it cannot find the reviewed library. Use `--control` explicitly to
build the earlier version.
For a private listening experiment, use `pack` without the trailing
`web` argument and then `node tools/whistle-bundle.mjs page LIBRARY NEW_PREVIEW`.
This file-based preview uses scripts to transport the compressed data.
The web builder accepts only the reviewed manifest. A different FFT
implementation or floating point environment may produce a different
digest. Investigate that difference before publishing.

| SHA-256 | Identity |
| --- | --- |
| Device WebAssembly | `cfaee07afe41218acefcdc3eb7202020ccbbd4443c17e03c03c0442f2d3dd5bf` |
| Warm E♭ controls | `da16b0ddb4731c59d2c53f6808d8d135b5eb1941dafe34443900852b5e636e81` |
| Warm E♭ performance | `410ece0fd667c961c55ad4a170b79fed3aad50ee9f7658ba9f42f3560b2a4343` |
| Gold E♭ performance | `f92099fe837376c66d2a7b357fb761230301caa1111bf5b9c50e9f4585429d1a` |
| Standard interleaved stereo float32, Pa / 2.5 | `68511803cfa0eac682daf9cd162bcd834f7ca3c64bfc3c6f806806a96f4994a3` |
| Gold interleaved stereo float32, Pa / 2.5 | `0e9236636d833f54c7de9df262a5bf63fc14bd1a84429e41666e662662225c9d` |
| Web library manifest | `25595a5bce848f454518f2e159d5a3af5db201a345b62e5c2a9f74a56ba2730c` |

## Earlier free-air control

The following instructions, measurements and limitations refer only to
the original 334-event D performance and its earlier three-dimensional
viewer. The controls and measurements above refer to the current studio.

Select **Low G**, then **High G**. The same three holes are open. At the second snapshot a region of compression faces one of rarefaction inside the sounding length. On low G the air moves in its first register. There is no octave switch in the command. The higher drive changes the speed of the jet and the mode that sustains it.

**Roll** stops inside the upper cut of a long G. Step one snapshot at a time to watch the extra hole close. The jet bends across the lip as pressure in the bore feeds back at the window. The dot on the jet is the transverse displacement at its downstream end. The line width is illustrative.

### Music and player

This setting of the traditional Irish double jig uses the call, pickup and two AABB turns heard at the start of Bergin’s recording. The next tune begins around 57 seconds. The reference sounds roughly a semitone higher than this setting in G. The model retains the dimensions of a D whistle. The final G closes the standalone performance. These are interpretive choices. For variants see [Henrik Norbeck's settings, hn-jig-169](https://abcnotation.com/tunePage?a=www.atrilcoral.com%2FPartituras_ABC%2Fm.zip%2Fm%2F0137) and [O’Neill, *The Dance Music of Ireland*, no. 114](https://tradtab.com/tunes/the-maid-on-the-green/).

1. The score in [jig.ts](../../../apps/instrument-lab/src/tin-whistle/jig.ts) spells out 64 bars of 6/8, plus the two opening notes. A dash holds the preceding quaver. Uppercase is the low octave. The section strip marks the first and second turns with 1 and 2 and the repeats with a prime.
2. The player starts from the card's suggested fingering and pressure for each note. A low-note boost, accent, four-bar pressure arch and short initial push give the line its shape. The descending B run leans on the first note. The repeat varies the emphasis and finger durations. The roll lifts an adjacent finger and then taps the last open hole. The player takes air in the A strain and at the end of B, carrying support across the leap to high B. These movements are authored, with register stability checked by pressure sweeps. They are not measurements of Bergin.
3. Commands are composed on the device's native 375 Hz control clock. A dotted crotchet lasts 160 ticks, giving 140.625 per minute. Each change starts at a packet boundary by construction. The device slews pressure at 22,000 Pa/s rising and 9,500 Pa/s falling. The hole transition takes 7.5 ms. There is no solver reset between notes or across breaths.

### Where the inputs come from

| Quantity | Origin and interpretation |
| --- | --- |
| Bore, holes and flue | [Davies, Pinho and English, ISVR 2006](../geometry/tinwhistle-clare-d-davies2006/dimensions.tsv). The tube has 12.2 mm inside diameter, a 0.30 mm wall and six drilled openings. The flue goes from 2 to 1.48 mm deep in 24.55 mm. The free jet crosses a 5.3 mm window. |
| Head | [Device description](../descriptions/tin-whistle/clare-d-davies2006.fsim). The pocket extends 8 mm behind the flue exit. Its estimated roof at the lower edge of the window shaft leaves about 0.62–0.71 mm of solid beneath the windway. The pocket cross section tapers to zero. The exterior beak, linear taper and 55 µm edge offset are model assumptions. See the [unmeasured features](../geometry/tinwhistle-clare-d-davies2006/unknowns.tsv). |
| Jet and duct | The existing generic Rust device couples a developing windway, convecting jet, edge dipole, vortex and turbulence model to a viscothermal 110-cell duct with moving branches. The solver samples the bore and upstream pocket from the solid description. The jet model is a reduced sheet, the duct is one-dimensional, and the shell is rigid. |
| Medium | The default interior runs from warm humid inlet air at 34 °C to 27 °C at the foot. **Dry air** substitutes the card's 20 °C exterior gas at both ends and at the jet inlet. Holding all controls fixed lowers the median pitch by about 38 cents. Low F♯ and A can fall more than 50 cents flat in that experiment. |
| Listener | An authored free-field microphone at (−150, 410, 245) mm relative to the window. Positive x points towards the foot. The retarded receiver combines the window, six holes and foot. Moving it leaves the internal pressure, flow and force probes unchanged. There is no room model in this performance. |
| Appearance | A 0.15 mm surface net samples the device's head solid, including the windway, window and pocket. The tube uses the returned bore, wall and port dimensions. Its inner and outer intersections with each drill define the chimneys. Studio lighting, surface finish, colours, occlusion and the finger symbols are illustrations. |

### Signal and checks

The [performance driver](../../../apps/instrument-lab/src/tin-whistle/take.ts) runs the same generic WebAssembly module as the interactive whistle lab. Four internal steps produce each 48 kHz microphone sample. The browser plays the pressure divided by 2.5 Pa, at unit playback rate. No recording enters the build. There is no equalisation, pitch correction, added ambience, dynamics processing, crossfade or level matching.

The default solve contains 2,756,480 mono samples including one second of release. A single SHA-256 covers the little-endian float32 geometry header, microphone and 21,535 simultaneous 166-value rows. The page checks the hash, dimensions and every microphone join before playback. Each row is the first of the 16 telemetry snapshots in a packet. It contains all 111 axial pressures, 25 jet displacements, six opening fractions, six volume flows and the exciter and receiver readings. The display samples oscillations far faster than its frame rate. Use a paused snapshot for sign and magnitude. Apparent animation frequency is not pitch.

The [tests](../../../apps/instrument-lab/tests/whistle.test.mjs) estimate frequency from the radiated pressure alone, using the first strong peak of a normalized lag correlation from one third to nine tenths of each event. Against A4 = 440 Hz, 334 of 334 warm note centres are within 40 cents. This test does not grade ornament attacks. Tests also check the plug force sum including viscous drag, the sign of vortex work at each saved instant, closed-port flow, deterministic replay, the two breath histories and corrupted exports. The force check is local to the exciter. A global energy audit and an independent measurement of the jet profile remain open.

### Reproduce

Use Node 24 or later with the lab dependencies installed and a sibling checkout of `franken_threed`. Run from `apps/instrument-lab`. The standalone builder writes only the performance page and its assets. Use a new output directory for each comparison. Serve the directory over HTTPS or localhost for Web Crypto.

```sh
node --test tests/whistle.test.mjs
node tools/build-whistle.mjs "$OUT" --control
node tests/whistle-browser.mjs "$OUT" chromium "$SHOTS/desktop"
node tests/whistle-browser.mjs "$OUT" webkit "$SHOTS/mobile"
```

The browser check uses Playwright from the local installation or `PLAYWRIGHT_PATH`. It reads the buffer sent directly to the audio destination and silences the test sink. A phone-sized browser viewport does not establish device performance.
