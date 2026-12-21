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
| I or Breathe | Release the keys first. Draw a fresh breath through the lip corners. |
| MIDI | Play the D major scale from D5 to B6, or the same keys two octaves lower. On E♭, move up a semitone. Other pitches are silent. |

When prompted, allow MIDI input to play from a connected controller. Each
port keeps its own held notes. The last key wins. Velocity shapes the attack,
release velocity the decay. CC2 controls the air supply, CC1 triggers a cut
and CC11 scales effort. Key and channel pressure, CC74, soft pedal and bend
also change effort. Sustain and sostenuto can hold a fingering. These are
uncalibrated playing choices. Pitch bend cannot retune the whistle directly.
On browsers without MIDI, the keys and touch pads still work.

The [live player](../../../apps/instrument-lab/src/tin-whistle/playable.worklet.js)
runs a continuous WebAssembly device on the audio thread. Every block of
128 samples advances the jet, the six covers and the air column. The output
is the free-field near microphone at 48 kHz with the same 2.5 Pa full scale
as the recital. Direct launch needs the solver and the head mesh for the
view. It never loads a performance to supply notes. The waveform shows
1,024 microphone samples and the readout estimates pitch from that signal.
The view uses the last simultaneous field in the block.

The keyboard effort rises with an 8 ms time constant. A detached upper B
starts on the A fingering for 24 ms before the lift command. A quick tap
gives the jet at least 64 ms to speak (about 91 ms for that B). A new note
can interrupt immediately. Releasing the last key lets the column ring for
640 ms. Below 3.5 L of usable air, the player also draws breath and the
tail lasts about 1.39 s. A manual draw takes up to 400 ms. A new key or a
nearly full chest shortens the intake. Holding one note can exhaust the
supply. Select **Lungs** to see the air you have left.

## See the player

Open [the overview](https://frankensim.org/tin-whistle/?player) and choose
**Next intake**. Try **Lips** and **Lungs** at the same instant. The lips
remain on the beak while the jaw drops and the corners open. The diaphragm
descends and air enters the two lungs. The whistle can still ring. Step
through [a tongue stroke](https://frankensim.org/tin-whistle/?player=mouth&bar=12)
and compare the pressure behind the tongue with the pressure at the windway.

In [Pad](https://frankensim.org/tin-whistle/?player=pad), select a finger,
then **Next contact**. One of twelve arcs may light up while air still
escapes. Advance by a few samples. As more of the rim seats, the opening
and the contact load change together. Switch to **Tendons** to see the
opposing pulls. In **Balance**, swap materials and compare the two thumb
loads and the force at the lips.

### What moves and what drives the sound

The [hand model](../../../crates/fs-wind-live/src/profile/player/bare.rs)
has ten fingers rooted in two palms. Flexor and extensor pulls act against
joint restraints. Curl and spread move linked bones. Soft tissue between
neighbours resists crowding. The six playing pads load the curved tube
through layered skin and pulp. The remaining gap around each hole drives
its acoustic port. The thumbs, right little finger and beak share the
support load. The instrument pose is constrained, so the model cannot
predict a dropped instrument or hand slip.

The [airway](../../../crates/fs-biomech/src/airway.rs) responds to the
requested effort and tongue movement. The actual aperture, gas and taper
determine the pressure loss. A closed tongue can isolate the instrument.
The jet draws from a finite chest. Inspiration encounters both the corner
and tongue openings. [Air moving through the narrow opening](../../../crates/fs-wind-live/src/intake.rs)
also radiates a fluctuating pressure with a separate delay to each receiver.

The [adult dimensions](../../anatomy/human/airway.json) describe a model
player. Tissue properties draw on [fingertip indentation](https://doi.org/10.1371/journal.pone.0269722)
and [lip measurements](https://pubmed.ncbi.nlm.nih.gov/25186433/).
The [anatomical drawing](../../../apps/instrument-lab/src/windAnatomy.ts)
follows the simulation. It illustrates the tooth rows, airway, ribs,
ligaments and fat compartments. Joint angles share a curl coordinate,
the tongue has a moving blade, and the lungs are two compliant volumes.
The surfaces, musculature, timing, airway turbulence and loads have no
individual scan, motion capture or measurement of this performer behind them.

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

Choose **Rising**. At about 558.4 Pa the microphone is near 862 Hz.
Choose **Falling**. At 559.3 Pa it is near 1,657 Hz. Check the bore
profile and listen on either side. The upper mode survives on the way down
through a pressure that could not start it on the way up. This is hysteresis.
The values need not be an exact octave. The displayed pressure is the
pressure reaching the windway. The pitch estimate also needs a short span of sound.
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
| 560 Pa, no tongue stroke | At 1.059 s both windway pressures read 552.74 Pa. The lag estimates are 863 and 1,656 Hz. |
| 260 Pa, no tongue stroke | The higher note falls. By the same instant both readings are near 840 Hz. |
| 680 Pa, 32 ms, full closure | At the release command the tongue is still in contact. One tick later the gap is about 57 mm². At 0.853 s the estimates are 871 and 1,664 Hz. By 1.059 s both are high. |

The [player](../../../apps/instrument-lab/src/tin-whistle/rehearsal.ts)
uses 375 commands per second. The drive rises over 17 ticks to 230 or
1,000 Pa. Between ticks 140 and 205 it moves linearly to the chosen drive.
The optional tongue command ends at tick 225 on both paths. The tongue
can seal against the palate and takes time to lift off again. The player releases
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
into bar 27 the period estimates are 1,994 Hz in A and 2,243 Hz with
53.3 ms of full closure in B. Both reach 2,115 Hz by 107 ms. Compare
bar 59. The early readings are 1,993 and 2,254 Hz. At 107 ms the
readings are 2,116 and 2,115 Hz. The lab follows the selected
tube, air and material, with the near microphone at the same 2.5 Pa scale.

Select **Mic** below the comparison, then step back once. The marker
locates the first different float32 pressure. With the 53.3 ms gesture on
warm E♭ in brass, mouth, bore station 41, foot and microphone first differ
after 8, 19, 40 and 78 samples respectively in bar 26, measured from the
first changed command. In bar 58 the delays are 4, 16, 37 and 76 samples.
In gold that second set changes to 4, 15, 36 and 78.
These differences can be tiny. Rounding, the numerical propagation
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
| 8.811 s · bar 9 | Take air between the two high Gs and listen for the shorter second group. |
| 15.589 s · bar 17 | Rise through G to the all-open C♯ in bar 18. Take air after A. Press into the high B at bar 19. |
| 22.456 s · bar 25 | Vary the pickup to the high run. Join the return to the lower register with short finger separations. |
| 29.283 s · bar 33 | Catch another breath between high Gs. Carry the low line across the bar from 35 to 36. |
| 36.136 s · bar 41 | Shorten the first G before the catch. Take air after the low F♯ in bar 44. Start the G early in bar 45 and let D sound between the two Gs. |
| 42.997 s · bar 49 | Sing the high line again with a different first group. Compare bars 17 and 49. Listen for the extra G after F♯ in bar 52. |
| 49.789 s · bar 57 | Give D space between the two Gs. Ease off the final note before the release. |

[The tune](../../../apps/instrument-lab/src/tin-whistle/jig.ts) supplies the
underlying setting. [The player](../../../apps/instrument-lab/src/tin-whistle/piper.ts)
changes pitches and repetitions before placing the eight strains on the
375 Hz command clock. There are 370 events. The displayed lead gestures
comprise 232 slurs, 42 cuts, 23 tongues, 10 strikes, 12 rolls, 19 breath
entries and 32 turns. The studio checks the actual opening of the lower
hole during a repeated attack. A finger closing that hole makes a strike.
One event can contain several movements. The finger offsets reach
two command intervals either side of a beat. The covers have their own
response time in the instrument.

At 11.35 and 38.73 s in the recording the quiet low F♯ carries a strong
third harmonic near 2,360 Hz. In both phrases the downbeat sounds,
then comes the break before the three As. The sixteen gaps reached with
**Next breath** after the pickup give the player time to draw air.

| Bar | 8 | 9 | 12 | 16 | 19 | 24 | 26 | 32 | 33 | 40 | 41 | 44 | 48 | 51 | 56 | 58 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gap between events, ms | 85 | 171 | 93 | 85 | 221 | 85 | 192 | 93 | 184 | 93 | 187 | 91 | 93 | 184 | 93 | 176 |

Including the two opening calls gives eighteen intakes. The first event
starts with air already in the lungs. **Next intake** seeks the peak of
each inward flow. **Next tongue contact** finds the peak palate load
of each stroke. Step back to see suction build before the corners admit
appreciable air. The breath indicator switches at 1 mL/s.

Eleven approaches to D pass through a short all-open C♯. Timing comes
from listening through the whole first tune, including the second circuit.
These are playing choices. No silent samples were inserted.

The player prepares the fingers and interval five ticks ahead and the
tongue one tick ahead. Two first-order responses, 8 and 6 ms, advance
respiratory effort. The mechanical player runs at 4 kHz. At the 48 kHz
audio clock the device receives the interpolated opening of each hole
and the delivered pressure. It returns the actual jet flux to the chest.
The D player starts some draws sooner to supply the larger windway.
The player asks for 1,350 Pa of suction on short catches after low F♯
in bars 8, 16, 32, 40 and 48. A longer draw follows each of them.
The strongest draws ask for 3,000 Pa. The jaw, tongue and volume
remaining in each lung determine how much air actually enters.

At 16.72 s the first high reply rises above B. In **Fingers**, watch
the upper hand lift ring, middle and index in succession. The final
fingering also gives the low passing C♯. Lifting all three together
on the previous G's breath left the instrument an octave low in rehearsal.
The player now builds support before the lift, sustains it through the
all-open C♯7 and sets the fingers for A under the tongue stroke.

Starting B after a long rest with its holes already open let the lower
mode catch. The player prepares support behind the tongue and starts on
the A fingering. In bars 19 and 58 the middle finger lifts into B.
In bars 26 and 51 the index also lifts briefly, then lands first.
The two repeated Bs start bars 27 and 59. Each follows a strike
through A, then a cut from above. The tongue narrows the passage for
18 and 16 command ticks respectively. The command relaxes six ticks
(16 ms) before the beat. At the beat the openings are 109.82 and
109.84 mm². Compare the lab's extended closure, which still seals then.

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
while the jet was off. The performance retains the nominal jet turbulence.
You can hear the draw through the corners between the two calls and
the catches between high Gs. Compare bar 18 with bar 50. Only the
first of these replies leaps to the all-open crest.

## From the device to each ear

| Quantity | Origin and limits |
| --- | --- |
| Survey | [Clare D dimensions](../geometry/tinwhistle-clare-d-davies2006/dimensions.tsv) supply the tube, holes, taper, window and flue. The [description](../descriptions/tin-whistle/clare-d-davies2006.fsim) and [unknowns](../geometry/tinwhistle-clare-d-davies2006/unknowns.tsv) separate these from the assumed head and pocket. |
| Head geometry | [The specimen builder](../../../apps/instrument-lab/src/tin-whistle/concert.ts) lowers the D windway by 148 µm from the initial estimate. The alternative 0.203 mm edge offset is a documented geometry hypothesis. Both the cut in the head and the fluid volume move. The labium stays fixed. A geometry test checks the separating floor. |
| Size | Scale every length on the modified D by 2^(−1/12) for the E♭ experiment, including hole positions, drill sizes, wall, flue, jet path and offset. Keep angles, gas and observation points fixed. Transposition is an expectation for a similar tube. The microphone has to demonstrate it. |
| Air | For both warm tubes, air enters warm and humid at 34 °C and falls to 27 °C at the foot. The dry E♭ uses the 20 °C exterior gas throughout. Its commands match the warm E♭ byte for byte. The D has the same notes and a different intake lead. Its slot area changes the pressure split at the mouth. |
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
| 6 kHz | 345,456 simultaneous rows per jig. Each has 166 acoustic values and 144 player values. These include 111 axial pressures, 25 jet positions, opening and flow at each hole, window forces, direct microphone pressure, joint motion, pad seating, mouth forces and chest volumes. The radiation view also uses 17 signed pressures at one metre. |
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
restores both the device and player WebAssembly memories from the original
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

The full library and app occupy 508,096,334 bytes across eight performances.
The browser fetches the selected performance a page at a time. On localhost
the player edition opened in 1,622 ms in Chromium 159 at 1360 × 965
and 1,876 ms in WebKit 27.2 at 390 × 844. Resource bodies totalled
10.01 MB in each case, excluding the HTML document.

While a frame is drawing, the renderer saves the newest requested pose.
It presents the completed frame unless the visitor has changed the view,
whistle or material. On a loop of bar 19 after a material change, the
overview presented at 24 distinct score positions in 1.431 seconds in
Chromium and 18 in 1.419 seconds in WebKit. Pausing let the eight projections finish.
These are individual observations on a Mac, including a narrow browser.

In an earlier edition without the body, a cold localhost opening requested
9.79 MB including code and geometry. The following timings describe that
earlier edition. The renderer checks the transformed head bounds after each camera move.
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

| Measurement over 370 centres | Left | Right | Near |
| --- | ---: | ---: | ---: |
| Warm E♭, worst absolute spectral error in cents, either material | 36.63 | 34.98 | 33.33 |
| Warm D, worst absolute spectral error in cents, either material | 33.45 | 33.45 | 31.70 |
| Dry E♭, worst absolute spectral error in cents, either material | 71.67 | 73.36 | 69.99 |
| Warm E♭, raw lag estimates within 45 cents, brass / gold | 369 / 369 | 369 / 369 | 370 / 370 |
| Warm E♭, spectral estimates within 45 cents, each material | 370 | 370 | 370 |

The dry experiment drops the median by about 38 cents. A reflected
note can dominate the longer lags. In dry air, 264 left and 281 near
spectral centres fall within 45 cents for each material. On the right
the counts are 289 for the standard whistle and 288 for gold.
The estimators cannot grade the quality of
an attack or the phrasing of a roll.

Placing the pair 64 cm broadside obscured three right-channel centres.
The closer pair on the player side gave a clearer attack. Comparing
that position with a central platform and then with more panel coverage
on the side walls exposed a strong reflection over the short D at
50.315 s. The lined hall retained the ringing upper notes and resolved
the D in both ears in that earlier take. The new warm E♭ pair peaks at
1.593 Pa in the standard build and 1.592 Pa in gold. The acoustic difference
was much harder to pick out than the change in mass.

The note comparison paired 284 of 317 detected entries in the recording
with the same pitch at the same point in the solo. The median difference
between successive onset intervals was 20 ms and the 90th percentile
was 40 ms across 236 comparisons. These counts depend on the detector.
The recording carries other sounds during the catches at 29.4 and
36.3 s, and continues into another tune. Listen to the breaths and
the releases as well as the note centres.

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
  timeout -k 5s 180s node tools/whistle-performance.mjs "$OUT/solves" "$id"
  if [ "${id#gold-}" != sweep ]
  then
    timeout -k 5s 1500s node tools/whistle-performance.mjs "$OUT/solves" "$id" 0
    timeout -k 5s 180s python3 -BP tools/radiation_surface.py "$OUT/solves/$id" lined
  fi
done
CACHE="${BIG_SCRATCH:-${TMPDIR:-/tmp}}/frankensim-whistle"
mkdir -p "$CACHE"
export WHISTLE_LIBRARY="$CACHE/2139ea18f470ac6f90eae088ba9a0e138794780afd91e2d53bd1433fed9fa58c"
timeout -k 5s 890s node tools/whistle-bundle.mjs pack "$OUT/solves" "$WHISTLE_LIBRARY" web
timeout -k 5s 380s python3 -BP tests/whistle_rooms.py "$OUT/solves" "$WHISTLE_LIBRARY"
timeout -k 5s 620s node tests/whistle-replay.mjs "$OUT/solves" "$WHISTLE_LIBRARY"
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
The Explorer is a separate publication and can carry an earlier edition.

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

The [link step](../../../apps/instrument-lab/tools/flue-boundary.mjs)
accepts one pinned acoustic binary. It replaces the original valve inputs
with the linked player's solved openings and pressure, returns the duct
flux to the chest, and includes the intake contribution at the microphone.
The separate observer reads this same device. To reproduce the checked-in
player in a fresh external output directory, use the Rust sources at
`cbb7d5225e`, rustc `3659db0d3` and Binaryen 125. From the repository root
with `OUT` set as above, run

```sh
R="$PWD"
(
  cd crates/fs-wind-live
  export CARGO_TARGET_DIR="$OUT/target"
  export RUSTFLAGS="--remap-path-prefix=$R=/frankensim --remap-path-prefix=$HOME=/home/user"
  timeout -k 5s 300s cargo build --locked -j 1 --target wasm32-unknown-unknown --lib \
    --features direct-contact -Z unstable-options --artifact-dir "$OUT/export"
  wasm-opt --all-features -O3 --strip-debug --strip-producers \
    "$OUT/export/fs_wind_live.wasm" -o "$OUT/windContact.wasm"
)
cmp "$OUT/windContact.wasm" apps/instrument-lab/src/windContact.wasm
```

| SHA-256 | Identity |
| --- | --- |
| Acoustic WebAssembly before linking | `cfaee07afe41218acefcdc3eb7202020ccbbd4443c17e03c03c0442f2d3dd5bf` |
| Player WebAssembly | `d673f9cb41e8b16907b744baa81724fbc5e56a9cfa84a992b534d35b2be3c79b` |
| Linked device | `f2367e5e74843c883003d6402626079d898e75e113753cf140e1130db4b4ed7a` |
| Warm E♭ controls | `bcc4335d3d162b37b5f4ea34d090e0a418c5f33ea2894979c8be9aa3ec75173d` |
| Warm E♭ performance | `052ae72e486f39863e2ed2eb6a52f4b55ab8a15e43431a707b7694eec42bd462` |
| Gold E♭ performance | `d20d89679542888a4cd5657b85ff398b58744887380e4255bfff780e92a1d859` |
| Standard interleaved stereo float32, Pa / 2.5 | `339bbe9d432963952cb29efc7e14a32d47f7fc77c15378f0b318064c517a1bfe` |
| Gold interleaved stereo float32, Pa / 2.5 | `97b5f693e090beac4b1b1de21fff661f2faa0a34013fa46b30571cdd5ecd2abe` |
| Web library manifest | `2139ea18f470ac6f90eae088ba9a0e138794780afd91e2d53bd1433fed9fa58c` |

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
