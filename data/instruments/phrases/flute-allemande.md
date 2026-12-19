# Bach, BWV 1013 · I. Allemande for solo flute

Open the built `Allemande.html` beside its `local/` directory or serve
the output folder on localhost and open `index.html`. Add `?gold=1` to
start in gold. Choose **Concert view** for a guided pass
through the piece. Escape returns to the lab. All sound comes from offline
solutions. The browser plays the original lossless tracks at unity.

## Four ways in

1. **One fingering, two notes** starts a separate experiment. Listen to
   the two 1.5 s holds, then the uninterrupted sweep. The 16 key openings,
   jet length, height, span, aim and 700 Pa pressure are identical during
   the holds. Approached from below the mouth flow peaks near 439 Hz.
   Approached from above it peaks near 879 Hz. Find the extra pressure
   minimum about 155 mm down the tube. Only the history distinguishes
   these two playing conditions. Frequencies come from 80 ms Hann
   windows of mouth flow every 100 ms. Zero padding gives 1 Hz bins.
2. Click **Jet split** or select a note on the staff and open **Jet**.
   Freeze the motion and advance one sample at a time. The disturbance
   at the exit and the disturbance at the edge can have opposite signs.
   Compare the integrated fraction above the edge with the signed mouth
   flow. In **Power**, follow the alternating work and the mean over
   that capture. Positive net delivery into the bore sustains the tone.
3. At the long E in bar 19 select **Radiation**, then move the crosshair.
   Compare the signed contributions at the same instant. Large terms can
   nearly cancel. Select one of the 16 openings or isolate the mouth.
   Play to hear the same passage with reflections. Switch to cold air to
   hear a complete new solve under identical gestures. **Direct** keeps
   both stereo capsules where they are and excludes every reflected path.
4. Try **What if the entire flute were made of 14K gold?** while playing.
   Compare a loop in the low register, then the last note. **Compare walls**
   puts both flutes on the same scale. Select cover 4 and **Find peak
   flexure**. The vertical line above locates that vent on the tube.
   Switch metals at the frozen instant. An open vent transfers no pressure
   to its cover in this model. The foot stays open throughout.

## From a material card to the air column

The silver reference uses `silver-pure-smith-fickett-nist1995`. The other
instrument uses the cello's `gold-14k-px0314` via `cello_alloy.py`. Geometry
and 0.40 mm stock are assumptions for both. The player, prescribed key
travel, jet model, turbulence seed, room, reception paths and microphone
calibration are held fixed within each pair. No retuning was necessary.

| Quantity | Pure silver | 14K yellow gold |
| --- | ---: | ---: |
| Density (kg/m³) | 10,492 | 13,600 |
| Young's modulus (GPa) | 82.5 | 80 (estimate) |
| Poisson ratio | 0.364 | 0.35 (estimate) |
| Uncut tube blank (g) | 166.66 | 216.02 |
| Free hoop frequency at the foot (kHz, analytic) | 46.98 | 40.63 |
| Largest sampled radial displacement (nm, warm) | 2.32 | 2.38 |
| Largest sampled mean cover flexure (nm, warm) | 17.30 | 18.29 |
| Stereo pressure RMS (Pa, warm salon) | 0.144460 | 0.144456 |

The mass includes the blind stub and follows the bore taper. It excludes
drilling and keywork. The hoop estimate is sqrt(E/ρ)/(2πr). These high
frequencies describe independent free rings. The plot samples motion at
120 Hz and cannot resolve their oscillations. The audible tone comes
primarily from the air. Listen at the same gain. Small changes in pressure
phase need not imply a perceptible change in timbre.

`BranchedDuct::elastic` adds pressure work at each substep. For a tube
of radius r and thickness t, surface mass is ρt and hoop stiffness per
area is Et/r². For a clamped circular cover use the mean displacement
of the shape 3(1−s²)² at fractional radius s. Its effective surface mass
is 1.8ρt and stiffness per area is 192D/r⁴ with D = Et³/[12(1−ν²)].
The uncovered fraction goes to the port law. Its complement multiplies
both pressure force and swept volume. The implicit midpoint exchange
returns volume to the gas and dissipates only the specified modal damping
(assumed Q = 1,000 in both). G0 tests that local energy identity with
changing coverage. The split step has no global conservation certificate.

The tube, upstream stub, blind end, chimneys and sixteen covers share
the stock. All visible fittings change finish. The model prescribes key
travel and ideal seals. It omits key inertia, spring loads, frame bending,
direct radiation by the walls, plasticity and failure. The largest
sampled hoop or cover-edge stress in warm gold was 0.161 MPa rounded up,
below the cold-worked card's proof stress. This checks acoustic motion at
the saved instants only. It cannot assess fabrication or loads from fingers.

## Sources and assumptions

- [Mutopia 1528](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=1528),
  Jacob Shapiro's public-domain engraving. Use movement I of `bwv1013.tsv`
  in concert pitch, or set `BWV1013_LY` to the original 2017-10-31 LilyPond
  source. The latter reader is restricted to the pinned edition. Both yield
  the same 735 written events. Play bars 1–19, 1–18 and 20–47, retaining
  the initial rest, both endings and the final fermata. 1,022 attacks.
- [Emmanuel Pahud](https://www.youtube.com/watch?v=BQE9_Sb24io) was the
  listening reference. The opening, descent to D4, first ending and repeat,
  running line in bars 33–34 and final ascent are the comparison points.
  No reference recording, tone sample or microphone feedback enters the player.
- Start from the PF-661 C5 opening-losses performance card. The 642.5 mm
  length, 17.5 mm stub, vent radii and 13 outlet positions come from the
  network. Approximate the head taper by axial interpolation. The three
  upstream vent positions, 90 mm² effective throat, 5 mm riser and inner
  correction of 0.43 times the square root of area are estimates. Recover
  the closed chimney depths from the D4 network by subtracting the matching
  volume correction that the moving branch adds back. Use the last closed
  chimney as the template for the foot. This reconstruction omits
  the duplicate G-sharp chimney. The high register uses cross fingerings
  ([UNSW charts](https://www.phys.unsw.edu.au/music/flute/modernB/D6.html))
  and split E, closing the lower G cup. The rods, arms, screws, lip plate
  ornament, finish and pad hinges are illustrative. The 16 pad openings,
  positions, radii and sampled bore come from the solve.
- Interpolate lip dimensions from the de la Cuadra Fig. 3.4 readings under
  `data/instruments/descriptions/players`. The G6 extension is an estimate.
  The player chooses supply pressure and reach for approximate quadrature
  of jet transit, delays the drive near the second-register break, overblows
  upward skips there and narrows the slot up high. The pressure bounds,
  48 ms lip and 13 ms pad transitions, tongue, air pulses, lip aim, breaths,
  phrase arches and tempo map are performance choices. The pressure
  fluctuation for the long holds uses Vauthrin Fig. 8.10. Its associated
  reach and angle changes are hypotheses. The recorded flautists and
  instruments differ. The score sets the pitch objective for the player.
  Stronger support for 94 ms at the register crossing, a 6 ms tongue
  release into E5 from below and a forward lip motion for the last A
  were rehearsed against register capture in this model. The breathing
  gaps are time off the edge. Neither inhalation nor key noise is modelled.
  Each audio sample interpolates the gestures from 1 ms knots.
- The offline Rust tool composes the existing `fs-duct` moving-branch
  viscothermal solver, `fs-couple` Auvray jet law and turbulence source.
  One 128-cell bore, four substeps per sample, 48 kHz, seed 14. The jet
  senses transverse velocity across the exposed strip. Finite incidence
  replaces the small-angle slope by the transverse direction cosine.
  The distribution of convection speeds between 0.3 and 0.5 times jet
  speed is a hypothesis. The hyperbolic tangent is the integrated Bickley
  velocity profile across the edge, upstream of the mouth momentum balance.
  It acts on the displaced jet. The same uncovered strip, capped by the
  throat area, sets the loss at the vena contracta and the moving radiation
  load. The riser retains its physical area. The `lip` run uses the
  volume drive, with the span times reach as the source area. The
  optional momentum term and rigid face image are separate trials,
  excluded from this take. Verge's recorder turbulence law runs inside
  the loop. There is no measured broadband flute noise claim.
- The midpoint work balance checks pressure work from bore and jet against
  aperture inertia, radiation and separation. It covers the inlet only.
  No global passivity or spatial convergence claim. An ideal mixture at
  26.15 °C and dry air at 5 °C give different density, viscosity and
  sound speed throughout the column. The exterior stays at 20 °C.
- A 1.524 m free-field receiver provides a diagnostic. For listening,
  four omnidirectional capsules on a 1 m arc receive volume acceleration
  from the mouth, foot and each vent. The central pair at ±5° is stereo.
  The two side seats at ±45° are mono. The `salon` model sums image sources
  through order 32 in an assumed 7.2 × 10.8 × 4.5 m box. Wall absorption,
  floor absorption and humidity are .30, .10 and .50. The wall admittance
  and atmospheric kernels come from `room_boundary.py`. This is a one-way
  exterior calculation with no return to the bore. No effect is added to
  a dry recording. The other spaces and cardioid are observer experiments.
  The Direct pair repeats the propagation calculation at image order
  zero. Each PCM channel has 2 Pa full scale, unity gain, 16-bit lossless FLAC.
  Peak overflow or a silent export fails. No EQ, normalisation, pitch
  correction, editing or sample-rate conversion.

## Replay

Use a fresh directory outside Git. Needs nightly Cargo with script support,
Python 3.11+ with NumPy and SciPy, ffmpeg, the instrument-lab dependencies,
Node with TypeScript stripping and the sibling `franken_threed` checkout.
Set `LAB` to an existing empty directory outside Git. The score defaults
to the shared TSV. Optionally set `BWV1013_LY` to the original source
as an independent check. Start at the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 CARGO_BUILD_JOBS=2
export JET_PIPE=$(timeout 100 cargo -Zscript build --release --manifest-path tools/jet_pipe.rs --message-format=json | jq -r 'select(.executable!=null) | .executable')
cd apps/instrument-lab
TMPDIR="$LAB" timeout 180 python3 tools/test_flute.py -v
render_flute() {
  timeout 540 python3 tools/flute_allemande.py "$LAB/$1" --binary "$JET_PIPE" --metal "$2" ${3:+"$3"} &&
  timeout 180 python3 tools/flute_room.py "$LAB/$1" salon "$LAB/$1-out"
}
render_flute warm silver
render_flute cold silver --cold
render_flute study silver --study
render_flute gold gold
render_flute ice gold --cold
render_flute sweep gold --study
timeout 110 node tools/build-flute.mjs "$LAB/warm-out" "$LAB/cold-out" "$LAB/study-out" \
  "$LAB/gold-out" "$LAB/ice-out" "$LAB/sweep-out" "$LAB/page"
FLUTE_PERFORMANCE_DIR="$LAB/page" timeout 40 node --test tests/flute.test.mjs
```

A `STOP` file in the solve directory requests cancellation at the next
100 ms boundary. The G0, G1, G2, G3 and G5 Python cases exercise the compiled binary,
including a silent negative control, radiation delay, pitch, cooling,
two histories and bitwise replay. The standalone Cargo script imports
leaf files by path. Its `cargo -Zscript test` cannot compile the Auvray
module's parent-network tests outside `fs-couple`.

## What is measured on the page

Each solve binds the controls, device, capture schedule, ports and fields
by SHA-256. JET3 includes the material, shell motion, uncompressed PCM and FLAC
digests. The static build verifies every asset and the browser verifies
each binary before decoding it. The film camera and score follow audio
time. Motion of the camera and illustrative metalwork has no effect on
the pressure computation.

| View | Origin and limits |
| --- | --- |
| Flute and keys | Interpolated player controls and 16 actual vent positions. Mechanism and pad angles illustrate the commanded openings. At musical speed the selected vent carries the largest RMS flow among the vents in automatic mode. |
| Jet | Auvray growth and transport evaluated at 13 stations inside the solve, with the last checked against the labium probe. In the section, brightness illustrates the Bickley profile. The fraction uses its integral. The musical-speed ribbon only spans the range of measured edge excursions. |
| Bore | 129 axial samples in real time. Radius grows with the square root of pressure RMS over 8.33 ms, or absolute instantaneous pressure in the microscope. Radius is a visual scale. See Walls for actual displacement. |
| Radiation | Retarded monopoles from signed aperture flows. The map omits wall and air losses. Grey means the required emission time precedes the window. The crosshair is a direct-field probe. It does not move a microphone in the recording. |
| Power | Five signed inlet work rates integrated over four solver substeps each. Aperture inertia and the radiation load can return stored energy. Separation dissipates energy. The plotted means sample every other output interval. |
| Spectrum | 2,048-point Hann transforms of the selected decoded channel. Bin spacing is 23.44 Hz. L and R only change analysis. |
| Walls | Signed displacement at 33 bore stations and 16 key covers on the first sample of each exposure. Dashed silver and solid gold share an axis. The peak search uses those samples only. |
| Air and listener switches | Four independent whole-piece runs, each through the same four microphone positions. Both register studies use warm air. |

The 120 Hz stream uses per-channel signed 16-bit scales. The live jet,
flow and drive graphs show 80 samples per exposure at 9.6 kHz. Fast
harmonics can alias. Attack and mid-note each have 576 signed instants
at 24 kHz for every note. These include 33 bore stations, 13 jet stations,
five power terms, 18 volume flows, drive and turbulence. The 71 channels
use signed square-root coding in groups with one scale per group and
capture. The bound on sample error from that coding is 0.79% of the group
peak. The microscope is silent. Play resumes at the selected instant.

## Playback and cost

Keep `local/` with the double-click launcher. The hosted page uses
`index.html`, `assets/`, the six take directories and the licence files.
Only use the optional `--portable` build flag if a single large HTML
file is necessary. The default local launcher is 4.1 MiB and reads its
data on demand. The full build including both local and hosted assets
is about 1.2 GiB. No reference audio is part of either build.

The player shares outstanding loads and caches three traces, two decoded
recordings and two close-up pages per trace. It warms the matching metal
after the stage loads, except with a coarse pointer or Data Saver. During
a swap the outgoing source plays until the replacement and its probes
are ready. Stop and start use one AudioContext timestamp. In a stereo
Chrome capture the switches fell at samples 131,840 and 260,608.
Across 413,696 frames the largest absolute error from the corresponding
decoded FLAC samples was 8.74 × 10⁻⁶ of full scale at zero lag.

On an Apple M5 Ultra, headless Chrome, WebGPU Cinematic, 1440 × 960,
the following are medians of three local launches per build. Compare
the previous rigid performance at `3fb4d6f8a1` to the paired version.
The run starts playback at first availability, watches 2.2 seconds
per view and alternates gases four times. The paired run also alternates
metals six times. The interval measures browser animation callbacks.

| Observation | Rigid | Paired |
| --- | ---: | ---: |
| Play enabled, ms | 1,225 | 524 |
| Concert enabled, ms | 1,992 | 1,281 |
| Flute view p95 frame interval, ms | 18.3 | 18.3 |
| Flute view longest interval, ms | 19.3 | 34.7 |
| Spectrum longest interval, ms | 60.1 | 19.4 |
| Peak resident set reported by time, MB | 1,220 | 1,485 |
| V8 used heap plus backing storage after collection, MB | 202 | 179 |

The median preloaded metal change took 50 ms including two animation
frames. Reading another performance costs transient memory and can
interrupt a frame. Mesh batches, light-map resolution, render scale and
the 2,048-point spectrum are preserved. Adjacent spectrum windows share
a sliding bitmap. The bound on still refinement is 16 samples. The room
probes need time to converge before refinement becomes available. A
short pause can end while they are still updating. These observations do
not establish hardware phone performance or GPU memory consumption.

## Listening status

Experimental, 2026-12-19. The low D and E sag, some upward slurs catch
briefly in a lower register, and the long notes are cleaner and steadier
than the reference. A shorter lip-to-edge path and a crisper tongue release
at the high A removed a sustained 1.35 kHz precursor. Applying a similar
reach change across all upper leaps caused register errors elsewhere.

In the earlier rigid-wall warm performance the strongest spectral line over the last 60%
of each event was within 75 cents of the written pitch in 1,022/1,022
mouth and 1,022/1,022 free-field windows. With a 5 ms allowance for
flight the room pair gives 1,015 left and 867 right. Summing the two
power spectra gives 1,021. In the remaining window, D♯5 in bar 42,
the target region is 0.92 dB below the peak. These counts describe
spectral dominance only. They miss transitions and do not establish
realism. Shorter 45 ms snapshots catch brief competing modes during
119 attacks. The cold take deliberately keeps the same playing gestures.

Rigid warm stereo PCM SHA-256
`233fcd5199954b5d5b5cdb413d019258e0ac88120c7d66cd0ac6e87cc21fdd04`.
Rigid cold stereo PCM SHA-256
`95de11f844c4cbe724a7de3828ec35708ed5222e8c6d56a6bf2b5f73684544b7`.
Both are 10,434,240 frames at 48 kHz. No claim of a measured match
to Pahud, his flute or the recording space. Owner listening is pending.

Warm silver and 14K gold both gave 1,021/1,022 in the combined stereo
test. The separate left and right counts were 1,015 and 865 in silver,
1,015 and 866 in gold. Both held 439 and 879 Hz with the same keys.
The repeated listening passages did not yield a reliable distinction
between the metals. The reference still breathes more clearly, especially
on the return from the first ending.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `541d7eb19b961cf8cf7571cf71a877948ece666e76da448fb3a4e3143fa1a165` |
| Warm 14K | `97b3d0feba4153c6cd102aad650a479b588f04cdcd72b65eb8537665e8f06b4b` |
| Cold silver | `0eb2342d8327eb15b81448cc8e6839dc357ee5f3bfef43efa570e01e8d9b13ce` |
| Cold 14K | `52be1da9656f7011def9af6c2c632b7e495b464607cb2707ea4b1def81fed578` |
