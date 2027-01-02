# Mercutio on a curved B♭ soprano

[Open the studio](https://frankensim.org/saxophone/)

Listen to the two groups of three strokes at the start. A quick,
light A♭ slips in between two Cs. The next group opens on a longer
C and this time the A♭ answers with an accent. Jump ahead to
[The long line](https://frankensim.org/saxophone/#figure-J/portrait)
for the other extreme. After the climb, listen
for the change of colour between two high Bs on the same fingering.

## The solo

Sergei Prokofiev, *Romeo and Juliet*, Op. 64, No. 15a. The reference
was the [Andreas Mader arrangement for saxophone and piano](https://www.youtube.com/watch?v=c52Uii1Ne8o)
on *Walking the Dog*. This is a transcription by ear of the saxophone
in the supplied recording. All the audio here is a new calculation.
We keep the spaces where the piano answers. The studio clock starts
5.040 s into the track, a fraction of a second before the first entry.
The last second lets the room die away.

Mader's [programme for the suite](https://www.andreas-mader.net/_files/ugd/118eb2_c90ca1ed1e514ae7a7a91c58dc035f08.pdf)
specifies soprano. The curved shape is our own design. Neither an
identification of his particular horn nor measurements of his gestures
are available. The 140 entries in `saxophone-mercutio.tsv` give start
and release in milliseconds on the recording clock, concert MIDI note,
stroke, starting and finishing effort and a figure letter. Listen to
the solo and look at groups of harmonics together to separate the two
instruments. A single pitch tracker often follows the piano, misses a
short stroke or jumps to a harmonic. The voice assignment and durations
in the overlapping passages are readings subject to that uncertainty.

| Figure | Listen for | Try this |
|---|---|---|
| [A](https://frankensim.org/saxophone/#figure-A) | Two groups of dry strokes | Inspect an attack and step the reed forward |
| [B–F](https://frankensim.org/saxophone/#figure-B/player/written) | Two climbs, with different turns at the top | Watch the thumb hand the lift from one vent to the other |
| [G–I](https://frankensim.org/saxophone/#figure-G/bore) | High calls, a fast leap, then the dry strokes again | Compare normal and sealed vents |
| [J](https://frankensim.org/saxophone/#figure-J/reed/concert) | A long arch, then two separate high Bs | Look at the pressure and the distance from reed to facing |
| [K–L](https://frankensim.org/saxophone/#figure-K/spectrum) | Two answers and a wide slur | Compare the keys and the back of the room |
| [M](https://frankensim.org/saxophone/#figure-M/portrait/written) | A descent through the big pads to the bottom of the horn | Frame the bell and watch the lower cups |
| [N–O](https://frankensim.org/saxophone/#figure-N/air) | Light repeated notes and a final climb | Follow the articulation in the time trace |

Select the letter above the waveform to jump to any figure. Press
**Loop** twice to repeat it. Choose a different letter to carry the
loop to the next passage you want to hear. The loop borrows up to
85 ms before and 100 ms after a figure from neighbouring rests,
sharing short gaps equally. At the slur from G into H both meet at
the same score sample. The room can still carry sound over that point.

Use the music notes above the waveform to follow the part. In J,
for example, the first B5 sounds while the saxophonist reads C♯6.
Choose **Written for B♭** or **Concert pitch**, then tap a note to
cue its attack or use the previous and next buttons. Changing the
notation keeps your place. The strip under the staff still seeks
through the full performance.

This is a listening transcription. The recording supplies pitches,
timing and articulation by ear. We leave metre and bar numbers open.
The vertical lines mark the lettered figures. Accidentals apply to
that octave until cancelled or until the next figure. A dot means
a short stroke, a diamond the dry tongue action in A and I, and
an arc a slur. Space between notes makes room for accidentals and
shortens long waits. The line after a head indicates the fraction
of the interval held. The waveform gives the time scale.
The score and both note labels describe the intended line. Spectrum
measures what sounded at the chosen seat. Try **Vents shut** to hear
where they diverge.

## From breath to sound

1. The player requests a pressure, resting aperture, lower-lip support,
   tract posture, tongue effort and combination of keys every 2 ms.
   The entries in `STOPS` in `tools/saxophone.py` are rehearsal choices
   based on whether the column speaks and stays in register. An effort
   number is a relative instruction to the player. It has no direct
   conversion to a sound level. The hand leads a slur, spring returns
   take time and the lip starts to move before a difficult leap.
   The attacks in the two runs and the repeated As were rehearsed by
   varying pressure across the onset threshold, first alone and then in
   context. A lower pressure can sustain a note once it has started.
   In the quietest strokes the reed barely touches the facing.
   The dry strokes in A and I have 55 to 95 ms on the score. In A
   the player begins to ease the tongue load 9 ms before pulling
   away. More load remains for the lower replies. The breath carries
   the Cs through the middle of each note, then falls away. The mark
   `slap` in the player means a quick tongue stroke. The contact is
   compressive, with no suction model or assumption about how Mader
   produced the attack. In the return at 16.76 s the player gives
   the two short Bs a second push of air and partly opens the palm
   D key while holding the side C key. Both the lifts and the pressure
   settle over time. Look for them in **Player** and **Bore**.
2. The shared respiratory model uses the two lung volumes, recoil,
   glottal flow, yielding tract and jaw. It starts with a full breath.
   The two bite loads on the touch card use group averages from
   Clemente et al. The upper incisor bears on the mouthpiece, the
   lower lip on the loaded mode of the blade. The tongue can seal the
   aperture. In **Reed**, contact with the facing and contact with the
   tongue are separate loads. Below zero travel the facing is compressed.
   The drawing enlarges the opening so that the movement is visible.
   The player changes between nine vocal tract postures and takes five
   breaths through the corners of the mouth. The pressure and the
   opening are commands. The air drawn depends on available lung
   volume, the resistance of the opening and the time before closure.
3. The air pressure acts on the reed. The single vibrating mode changes
   the slit area, the flow of the separating jet and the volume swept by
   the blade. The pressure returning from the bore acts back on that
   same mode. Rest gap, effective area, participating mass, damping,
   impact, tip skew and lip support are estimates on the description
   card. The blade loaded by tissue has a nominal frequency of 1,950 Hz.
   On the highest note, written F♯, the player moves the support
   point almost 1.7 mm toward the tip beyond the firm bite. The
   estimated extra travel ends at 1.8 mm. Shortening the free span
   changes both the bending stiffness and the area exposed to pressure.
   The changing pitch of the instrument comes from this interaction with
   the air column. No desired frequency reaches the solver.
4. The acoustic path is 714.45 mm long, including a 44 mm chamber of
   2.25 cm³. A piecewise conical line of 304 cells advances six times per
   48 kHz output frame. Along it are 24 finite branches, a rolled bell,
   viscothermal losses and a radial wall response. The wave travels
   along arc length. Exterior sound starts at the actual curved outlet
   positions. This approximation misses bend scattering, transverse
   modes and the full elastic modes of the metalwork.
5. Six main finger contacts, two low-key contacts and the thumb have
   separate tendon and spring dynamics. The thumb's stroke splits
   between the neck and body vents as the left G key moves. A common
   bar stops when the first linked lever reaches it. Remaining palm
   and side keys use the pressure solver's finite pad travel. Hinge
   compliance and incidental clatter are omitted. Guards, engraving
   and pearl inlays are visual details.
   In the high calls the player opens the last palm key a little late,
   then shades the high E key on the third call. In I the player adds
   the side C key on the two short written C♯s.
   Fingers can rise clear of the pearl between notes. The last descent
   uses partial strokes of the two low keys. On the way back to E♭
   the right middle finger shades the open E key to ease the pitch
   down. The 3D hands follow the physical touches. Knuckles, joint
   angles, skin, tendons and the standing pose are reconstructed
   around them. The sounding boundary
   uses fingertip loads and jaw and tongue contact.
6. Twenty-four port flows, the bell and intake excite a one-way room
   calculation. Each source has separate direct and reflected paths to
   each ear, up to seven reflections. The room is an authored salon
   8.6 × 12.7 × 5.7 m with a calculated Eyring time of 0.83 s. The
   receiver pair is 17 cm apart. The dry front row retains only direct
   paths. Stereo FLAC stores pressure at **5 Pa full scale** for all
   materials and seats. There is no added recording, sample library,
   equaliser, compressor or per-take loudness match.

## Reading the fields

* Choose **Reed tip** in the **Instrument** camera menu, then **Next
  tip closure**. Each jump stops where the centre first shuts. One
  edge leads the other by 60 µm in this model. The strip shows the
  open width in green, at 1 mm per tick, with a gap reading at
  each end. At zero centre height a triangular opening of 0.075 mm²
  can pass air. Step through the next few samples to see it narrow or
  reopen. The tip area excludes the side channels. The 3D reed uses
  the calculated displacement at the edge and a cantilever shape
  back to the clamp. The visible taper and grain are illustrative.
* In **Reed**, stop on an attack and use the sample arrows. The gap and
  jet share the last two scales shown below their plot. In **Contact**,
  the two traces are tongue and facing load. The pressure loop plots tip
  displacement against the instantaneous pressure drop in the 12 ms
  window. Gold marks the recent past. The dot is the current sample.
  The contact buttons step to the next crossing of 1 mN in the selected
  load at 48 kHz.
* In **Bore** choose **Follow a wave**. Each jump finds the instant
  inlet pressure first reaches 100 Pa in magnitude after at least
  10 ms below that threshold. Step a few samples or press **Slow
  motion**. Drag along the strip from reed to bell to place a probe.
  The ring marks that point. The 6 ms trace centres on the current
  sample. At the first pulse, the air by the reed is already moving
  while the pressure at the bell is still close to zero.
* Pressure is sampled at 77 stations. Flow and wall motion are
  sampled halfway between them. Flow averages the two adjacent
  faces of the staggered grid and trails pressure by half an internal
  step. Near a side branch the two faces can carry different flows.
  The power estimate multiplies that mean flow by mean pressure at
  the two ends of the section. The signed peak has the largest
  magnitude in the snapshot. Colours and arrow lengths use a
  logarithmic scale. Wall arrows enlarge radial motion.
* **Air** sums direct monopole pressures at retarded times in the
  plane of the bend. It uses a three-sample aperture at 16 kHz and
  limits the inverse distance at 46 mm. This gives a view of interference
  away from the sources. Reflections and outlet directivity belong to
  the stereo room calculation. Select **Breath** and **Find an intake**
  to move to a point 64 ms into the next draw through the open lips.
  The intake map uses ±2 mPa where the other maps use ±2 Pa.
  This change of scale applies only to the display.
* **Spectrum** uses a 2,048-sample Hann window on the left microphone.
  Select a range for a closer look and drag on the waterfall or the
  current spectrum to measure a frequency. The marker follows the
  strongest peak by default. The selected band changes only the plot.

## Two experiments

**14K gold** changes the sheet and moving key stock and replaces the
cane with a hypothetical hollow blade. A solid leaf of the same gauge
would have very different stiffness. Here the outside gauge is 60% of
the cane gauge, with 2% of the width in longitudinal webs. If the
outer and inner gauges in units of the original are H and h, the
bending inertia ratio is H³ − 0.98 h³. Set that to the ratio of the wet
cane and alloy moduli. Mass instead follows H − 0.98 h. The projected
difference in inertia and loss acts on the loaded reed. The denser
action gets a 4 ms earlier start. The room, seats, scale and score
stay fixed. This is an acoustic thought experiment. A practical method
of manufacturing and playing such a blade has yet to be established.

**Vents shut** holds both small octave openings at zero with the
ordinary breath, body and reed. Several high notes can start in a
different register. The figure names still tell you where you are in
the written line.

## What the views measure

The 3D model and room use the same curved centreline, bore stations and
outlet card. The tube has a separate inside surface with openings under
the chimneys. Cup angles follow the calculated open fractions. The
player controls the articulation even if the selected view is far from
the keys.

The mechanism overview is sampled every 8 ms. During audible playback
**Bore** uses these snapshots. They cannot resolve pitch or wave speed.
Paused or running in silent slow motion, it loads the solved column at
48 kHz in 50 ms sections. The label changes from 8 ms to 48 kHz when
the detailed readings arrive. The display rounds each pressure, flow
and displacement to the nearest 1/4095 of that station's peak magnitude
over the performance. This affects only the picture.
In **Reed**, compare the opening and jet with
the pressure loop and contact forces, one audio sample at a time.
**Air** shows the sum of delayed waves on the instrument's middle
plane, from outlet flows at 16 kHz. It leaves out reflections and the
local three-dimensional jet. Select **Breath** then **Find an intake**
to see the much smaller pressure from the corners of the mouth on
its own scale. **Spectrum** works on the audio at the
chosen seat. At 1/25 and 1/400 speed the sound pauses. The step arrows
move by one 48 kHz frame.

## Playing a new phrase

**Play live** starts a fresh player. Use the two rows of letter keys,
touch the keyboard or plug in a MIDI controller. Hold the first key
while pressing a second to slur. Release the second to return. Shift
adds weight. Escape releases the keys. The input is concert pitch,
A♭3 to E6. The labels above the lift indicators give the requested note
and its equal-tempered frequency. Spectrum measures the microphone.

The WebAssembly build uses 152 cells, three internal steps per 48 kHz
frame, a rigid wall and a finite breath. Each stroke starts
from the current air, finger and reed state. The geometry and fingertip
contacts are those of the standing player. The live player cannot know
the next note. Its preparation times, pressure, lip support and
partial key strokes in `liveDriver.ts` are separate playing choices.
For high written F♯ from rest or after a detached note, the tongue
lets go just before the last palm key opens. A leap back down to the
bell gives the pads time to return as the pressure falls. A quick
tap gets at least 32 ms after the tongue lifts unless another attack
interrupts it. Neither reed receives pitch feedback.
There is no guarantee that every gesture will start a note or produce
the indicated register. Try taking the breath down or closing the
octave vents. Both affect the oscillation itself.

Above the keys, **Direct** uses one microphone 1.38 m in front of
the inlet and 11 cm below it. **Stereo room** puts two listeners
170 mm apart in the same room as the recital, 2.30 m forward of
the inlet. They receive the 24 chimney flows and bell separately.
Each of the 50 paths includes the direct wave and wall reflections.
The player continues solving after release so these paths can ring.
The browser downloads the paths only when selected. Both receivers
time a practice note before opening the keyboard. Faster devices
solve in the audio callback. Others use a worker and a short queue.
For the lowest delay choose Direct. Switching receivers starts a fresh player. Spectrum
measures the direct or left microphone.

All MIDI inputs are available after the browser grants access.
The most recent key takes the air. The breath strip (CC2), velocity,
expression and aftertouch affect blowing pressure. The wheel changes
lip load and rest opening and can move to a neighbouring fingering.
CC74 changes the bite. CC1 adds jaw and pressure vibrato.
The recorded WAV is a local copy of the worklet output, mono or stereo
IEEE float at 48 kHz, up to 90 seconds at the same 5 Pa full scale.
The browser asks for no microphone. The live Air plot uses 25 outlets
and omits inhalation at the corners of the mouth.

## Evidence and limits

[Design dimensions, measurements and impedance comparison](https://github.com/Dicklesworthstone/frankensim/blob/main/data/instruments/geometry/saxophone-soprano-curved-v1/README.md)
include the measured straight soprano of Chen et al. and the McGill WIAT
layout used for the starting dimensions. The six passive peaks check
the length, compliance and lower resonances. They cannot establish
playing intonation or perceptual equivalence. Other tests in
`crates/fs-wind-live` check the work done on the reed, decay after a
pulse, vent travel, changes of stock, unforced sound and deterministic
replay. Listening comparisons use the supplied recording, including
the first and last gestures and the intervals between phrases.

At 13 seconds in the recital, listen for the dip in the D before the
turn in G. It comes from the breath. The tongue stays clear of the
reed. At 14.1 seconds the fingers start back from E to C with the
jaw following close behind. Compare the two answers in K at 27.4
and 29.6 seconds. The first G gives way to a very soft slurred E.
The next G holds its strength and the new E has its own attack.

The pressure, support and jaw in J carry vibrato across the finger
changes. The jaw leads, the air follows and the depth of the motion
builds toward the D. The second B starts with a strong accent, then
the pressure falls by about 500 Pa and the jaw keeps moving through
the quiet tail. Compare with the last climb in O. There the player
opens the jaw wider to let the air through on the three accents.

The recording's piano, hall, microphone placement and mastering affect
the comparison. Listen for the bite of the palm E and the balance of
the last E flats in particular.

## Reproducing the studio

Run from the top level of FrankenSim with its pinned siblings and
the instrument lab's build tools. Use an empty output location. The
standalone Rust examples calculate the performance and the room. The
Python tools describe the player and package the fields for the web.
NumPy and the FLAC encoder are needed for export only. For the live
player, install the Rust `wasm32-unknown-unknown` target and Binaryen.

```sh
set -eu
out="$PWD/recital-output"
app="$PWD/apps/instrument-lab"
export CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CARGO_TARGET_DIR="$out/target"
(cd crates/fs-wind-live && timeout 600 cargo build --locked --features fine-grid --example valve_performance --example valve_room)
bin="$CARGO_TARGET_DIR/debug/examples"
for k in brass gold shut
do
  case "$k" in
    brass) set -- ;;
    gold) set -- --gold ;;
    shut) set -- --no-vents ;;
  esac
  timeout 480 python3 "$app/tools/saxophone.py" "$bin/valve_performance" "$out/$k" --column "$@"
  for seat in front keys bell house direct
  do
    timeout 90 "$bin/valve_room" salon "$seat" "$out/$k/flux.f32" "$out/$k/salon-$seat.f32"
  done
done
timeout 780 python3 "$app/tools/saxophone-pack.py" "$out/packed" "$out/brass" "$out/gold" "$out/shut"
(cd crates/fs-wind-live && RUSTFLAGS="-C target-feature=+simd128 -C debug-assertions=off -C overflow-checks=off -Zthreads=2" timeout 330 cargo build --locked --lib --target wasm32-unknown-unknown --features valve-interactive)
BINARYEN_CORES=1 timeout 190 wasm-opt --all-features -O3 --strip-debug --strip-producers "$CARGO_TARGET_DIR/wasm32-unknown-unknown/debug/fs_wind_live.wasm" -o "$out/live.wasm"
timeout 90 "$bin/valve_room" salon stalls --paths "$out/stalls.f32"
timeout 180 node "$app/tools/saxophone-build.mjs" "$out/site/saxophone" "$out/packed" "$out/live.wasm" "$out/stalls.f32"
```

The packer checks the drive against the score and rejects overloads.
The builder checks the files against the manifests. Omit the paths
for direct live sound only or omit both paths and Wasm for a
recital-only build. Serve the page on localhost or
HTTPS so Web Audio, MIDI and content verification are available.
