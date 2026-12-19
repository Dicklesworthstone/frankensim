# Maid on the Green · A tin whistle in two registers

[Play the jig](https://frankensim.org/instrument-tests/tin-whistle/) · [Explore the family](https://frankensim.org/instrument-tests/#/f/tin-whistle/studio) · [Hear Mary Bergin](https://www.youtube.com/watch?v=rdJYbOkbetQ)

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
| Choose **Jet**, then run silently at 1/200 speed. | Watch a disturbance convect along the thin sheet of air. At the edge it changes how much flow goes into the bore. A plot of jet displacement against window flow makes the delay visible as a loop. The moving line shows displacement at 25 stored positions. Its thickness is illustrative. |
| Choose **Bore** and move the probe along the profile. | Find a place where pressure barely swings. Move a short distance away to see the sign alternate. The blue envelope averages over 16 samples. The gold curve is one instant. Are the nodes in the same places on low and high G? |
| Step through **Power** with the jet still in view. | The air can work against the edge even while the edge is sustaining the note over a cycle. The sign of a force alone cannot tell you which way energy is going. Look for the loss that always has the same sign. |
| In **Radiation** watch a crest leave the inner circle. | The sound has already travelled a metre at the inner circle. The coloured field continues it outwards. The instrument inside is enlarged to show orientation. Compare the polar plots on two notes. The open holes and foot do not all arrive in phase. |
| Choose **High run**, loop bar 19 and open **Spectrum**. | Follow the moving fundamental with the pointer. Compare it with the spacing of the other bright lines. Change from warm E♭ to warm D at the same passage. Listen for the step down. Then compare warm and dry E♭. |
| Change **Listener** between the timber hall and the near microphone. | Listen to the space between the first call and the pickup. The near microphone is in free air. The hall computes a different direct pressure at each capsule as well as paths via the walls. |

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

## The playing

The recording is the musical reference for the call, answer, jig and second
circuit. On the recording the first tune gives way to another tune near 57 s.
Here the player settles on G and releases. The score uses D-whistle note
names throughout. Written G sounds A♭ on the smaller E♭ instrument.
The model makes no identification of the maker, key or dimensions of the
instrument in the video.

| Start in this take | Written music and performance decision |
| --- | --- |
| 0.000 s | Clip the first call at 160 ms. Leave space for the pickup at 1.307 s. |
| 1.859 s · bar 1 | Give the long G a cut and a strike. Divide the answering E with a finger. Let the lower notes speak across the following groups. |
| 8.701 s · bar 9 | Repeat A with a changed G figure and a different recovery before the low F♯. |
| 15.520 s · bar 17 | Open the B strain with the octave turn. Press into the high B at bar 19. Ease the support as the run descends. |
| 22.344 s · bar 25 | Vary the pickup to the high run. Join the return to the lower register with short finger separations. |
| 29.181 s · bar 33 | Return to A with different bar lengths. Break at the end of bar 35. |
| 35.960 s · bar 41 | Change the timing of the long notes. Take air in bar 43. |
| 42.781 s · bar 49 | Sing the high line again with a different first group. Compare bars 17 and 49. |
| 49.584 s · bar 57 | Last B. Broaden the last two bars, easing off the final note before the release. |

[The tune](../../../apps/instrument-lab/src/tin-whistle/jig.ts) supplies the
underlying setting. [The player](../../../apps/instrument-lab/src/tin-whistle/piper.ts)
changes pitches and repetitions before placing the eight strains on the
375 Hz command clock. There are 347 events. Their lead gestures comprise
216 slurs, 52 cuts, 28 tongues, 20 strikes, 15 rolls, 11 breath entries and
5 turns. One event can contain several movements. The finger offsets reach
two command intervals either side of a beat. The covers have their own
response time in the instrument.

The player prepares an interval five ticks ahead. Two first-order responses,
8 and 6 ms, advance respiratory effort. A prescribed changing constriction
in series with an approximate windway divides that pressure between the
tongue and the mouth of the device. It uses the slot area, a 0.68 discharge
coefficient, estimated inlet losses and a developing-flow estimate. These
are playing assumptions. The simulated windway then evolves under the
delivered pressure. Only the six-hole mask and inlet pressure vary. The
separate tongue input stays zero. No measured pitch steers the instrument.

The pauses, inequality within a group, trajectories of the fingers and tongue,
pressure relaxation and changing emphasis on the second pass are an
interpretation. We listened at the call, low answer, register change, high
run, return and ending. Several stronger separations broke the upper
register. Preparing the next pressure before releasing the tongue kept the
leap connected. The recorded upper attacks still have more air around them.

## From the device to each ear

| Quantity | Origin and limits |
| --- | --- |
| Survey | [Clare D dimensions](../geometry/tinwhistle-clare-d-davies2006/dimensions.tsv) supply the tube, holes, taper, window and flue. The [description](../descriptions/tin-whistle/clare-d-davies2006.fsim) and [unknowns](../geometry/tinwhistle-clare-d-davies2006/unknowns.tsv) separate these from the assumed head and pocket. |
| Head geometry | [The specimen builder](../../../apps/instrument-lab/src/tin-whistle/concert.ts) lowers the D windway by 148 µm from the initial estimate. The alternative 0.203 mm edge offset is a documented geometry hypothesis. Both the cut in the head and the fluid volume move. The labium stays fixed. A geometry test checks the separating floor. |
| Size | Scale every length on the modified D by 2^(−1/12) for the E♭ experiment, including hole positions, drill sizes, wall, flue, jet path and offset. Keep angles, gas and observation points fixed. Transposition is an expectation for a similar tube. The microphone has to demonstrate it. |
| Air | For both warm tubes, air enters warm and humid at 34 °C and falls to 27 °C at the foot. The dry E♭ uses the 20 °C exterior gas throughout. Its commands match the warm E♭ byte for byte. The D has the same score and gesture times. Its slot area changes the pressure split at the mouth. |
| Excitation and bore | The same Rust/WebAssembly device as the interactive whistle lab integrates a developing windway, a convected sheet jet with edge, vortex and turbulence forces, a window air plug, and a viscothermal duct with moving side branches. There are 110 cells along the bore. The duct is one-dimensional and the shell is rigid. |
| Receiver | The free-air microphone sits at (−150, 410, 245) mm in instrument coordinates. The origin is at the window, with positive x towards the foot. The 17 cm horizontal stereo pair straddles that position. The tube points down 24°. The window, six finger holes and foot each have their own path and flight time. |
| Room | An illustrative 7.2 × 10.8 × 4.5 m hall. The window is at (3.1, 3.4, 1.56) m. Surface treatments and air propagation use [the shared room laws](../../../apps/instrument-lab/tools/room_boundary.py). The wall treatments, orientation and microphone placement are assumptions. We have no survey of the recording space. |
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

### What is saved

Each full performance lasts 57.576 s. The simulation takes four internal
steps per 48 kHz sample. The browser replays the solved performance. Moving
the camera, changing tabs and choosing probes do not rerun the physics.
The octave exercise is a separate continuous solve.

| Clock | Stored evidence |
| --- | --- |
| 375 Hz | 21,591 control intervals per jig. The summary includes the first complete row of every interval, axial RMS pressures, signed power averages and directional RMS pressures. |
| 6 kHz | 345,456 simultaneous rows of 166 floats per jig, including 111 axial pressures, 25 jet positions, the opening and flow at each hole, the window forces and the direct microphone. Pages also carry the signed pressure on the 17 rays. The overview carries every edge-force sample. |
| 48 kHz | 2,763,648 samples per microphone. The stereo tracks and free-air track are alternatives. Sound pressure divided by 2.5 Pa goes to a unit-rate audio buffer. No recording, equalisation, pitch adjustment, gain matching, splice or added effects enter this path. |

A 6 kHz view cannot resolve frequencies above 3 kHz unambiguously. A
display refreshing a few dozen times per second can also make the motion
appear to run backwards. Step the view to study the signs. The spectrum
uses the full audio clock. Its Hann window contains 2,048 samples.

For a normal play-through in **Whistle** the page uses the command clock
for the portrait and the full edge and pressure traces for the scopes.
Pausing or asking for a detailed view brings in the relevant one-second
pages. A five-page cache bounds the microscope history. The opening set
of compressed performance data is about 63.5 MB. Following every page of
one performance uses about 287 MB. SHA-256 checks cover every decompressed
file. Each bears the performance digest. A stale force, microphone or
geometry must fail verification.

### Measurements and listening

A 65,536-point zero-padded Hann spectrum identifies the strongest peak
between one third and seven eighths of each event. A lower peak at a
submultiple must independently exist and reach a quarter of the stronger
peak to count. The estimator receives no score pitches. A second estimator
uses lag correlation. Only after estimating a frequency do the checks
compare it with the written note, transposition and A4 = 440 Hz.

| Measurement over 347 centres | Left | Right | Near |
| --- | ---: | ---: | ---: |
| Warm E♭, worst absolute spectral error in cents | 23.46 | 23.46 | 23.46 |
| Warm D, worst absolute spectral error in cents | 24.73 | 23.00 | 23.00 |
| Dry E♭, worst absolute spectral error in cents | 61.59 | 59.91 | 59.91 |
| Warm E♭, lag estimates within 45 cents | 345 | 341 | 347 |
| Warm E♭, spectral estimates within 45 cents | 347 | 347 | 347 |

The dry experiment drops the median by about 38 cents. The two estimators
disagree on some short notes in the hall. A reflected note can dominate
the longer lags. Neither measure grades the onset, the ornament or how
much a performance moves a listener.

The opening stereo placement 64 cm broadside made three right-channel
centres hard to resolve. Moving the pair to the player side restored the
attacks without changing the internal fields. Two shuffled listening
comparisons used the 11.5 seconds from 14.9 s. A constant gain per excerpt
matched loudness for comparison only. The full performances were also
heard at fixed scale. The published take uses the closer pair. Its maximum
absolute pressure is 1.481 Pa.

## Reproduce the studio

Use the lab dependencies and the sibling FrankenThreeD checkout. The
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
for id in concert clare cool sweep
do
  timeout -k 5s 120s node tools/whistle-performance.mjs "$OUT/solves" "$id"
  if [ "$id" != sweep ]
  then
    timeout -k 5s 1500s node tools/whistle-performance.mjs "$OUT/solves" "$id" 0
    timeout -k 5s 180s python3 -BP tools/radiation_surface.py "$OUT/solves/$id" timber
  fi
done
CACHE="${BIG_SCRATCH:-${TMPDIR:-/tmp}}/frankensim-whistle"
mkdir -p "$CACHE"
export WHISTLE_LIBRARY="$CACHE/3a305023ea2de6ae75f7c3b9866fefb2fa087fe4b175cf27deb4ffc324a409cf"
timeout -k 5s 240s node tools/whistle-bundle.mjs pack "$OUT/solves" "$WHISTLE_LIBRARY" web
python3 -BP tests/whistle_rooms.py "$OUT/solves" "$WHISTLE_LIBRARY"
node --test tests/whistle.test.mjs tests/whistle-air.test.mjs
node_modules/.bin/tsc --noEmit
node tools/build-whistle.mjs "$OUT/page"
node tests/whistle-study.mjs "$OUT/page" chromium "$OUT/desktop"
node tests/whistle-study.mjs "$OUT/page" webkit "$OUT/mobile"
node tests/whistle-study.mjs "$OUT/page" fallback "$OUT/webgl"
```

Serve the page over HTTPS or localhost. The tests use a local Playwright
installation or `PLAYWRIGHT_PATH`. They silence playback at the test sink.
The WebKit test uses a narrow viewport. It cannot establish physical phone
performance.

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
| Warm E♭ controls | `e0c490a81fda9b387f38263b670af21d90addbc1d0f1391b29bdee2f2f220a5b` |
| Warm E♭ performance | `abfe038f37f3b5a90766a523f8c3f9625cb534434cd6f1f8cea670db67d8daa1` |
| Interleaved stereo float32, Pa / 2.5 | `b67e81a35637affacd5fca2575fd233e5aac4b758ce3891816e2edd7be0fb9be` |
| Web library manifest | `3a305023ea2de6ae75f7c3b9866fefb2fa087fe4b175cf27deb4ffc324a409cf` |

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
