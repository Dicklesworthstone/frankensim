# Bach, BWV 1013 · I. Allemande for solo flute

Open the built `Allemande.html` directly or serve the output folder on
localhost and open `index.html`. Choose **Concert view** for a guided pass
through the piece. Escape returns to the lab. All sound comes from offline
solutions. The browser plays the original lossless tracks at unity.

## Three ways in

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
   hear a complete new solve under identical gestures.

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
  Each PCM channel has 2 Pa full scale, unity gain, 16-bit lossless FLAC.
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
timeout 540 python3 tools/flute_allemande.py "$LAB/warm" --binary "$JET_PIPE"
timeout 540 python3 tools/flute_allemande.py "$LAB/cold" --binary "$JET_PIPE" --cold
timeout 120 python3 tools/flute_allemande.py "$LAB/holds" --binary "$JET_PIPE" --study
timeout 180 python3 tools/flute_room.py "$LAB/warm" salon "$LAB/a"
timeout 180 python3 tools/flute_room.py "$LAB/cold" salon "$LAB/b"
timeout 180 python3 tools/flute_room.py "$LAB/holds" salon "$LAB/c"
timeout 110 node tools/build-flute.mjs "$LAB/a" "$LAB/b" "$LAB/c" "$LAB/page"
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
by SHA-256. JET2 binds those traces to the uncompressed PCM and FLAC
digests. The static build verifies every asset and the browser verifies
each binary before decoding it. The film camera and score follow audio
time. Motion of the camera and illustrative metalwork has no effect on
the pressure computation.

| View | Origin and limits |
| --- | --- |
| Flute and keys | Interpolated player controls and 16 actual vent positions. Mechanism and pad angles illustrate the commanded openings. At musical speed the selected vent carries the largest RMS flow among the vents in automatic mode. |
| Jet | Auvray growth and transport evaluated at 13 stations inside the solve, with the last checked against the labium probe. In the section, brightness illustrates the Bickley profile. The fraction uses its integral. The musical-speed ribbon only spans the range of measured edge excursions. |
| Bore | 129 axial samples in real time. Radius grows with the square root of pressure RMS over 8.33 ms, or absolute instantaneous pressure in the microscope. Radius is a visual scale. The tube wall stays fixed. |
| Radiation | Retarded monopoles from signed aperture flows. The map omits wall and air losses. Grey means the required emission time precedes the window. The crosshair is a direct-field probe. It does not move a microphone in the recording. |
| Power | Five signed inlet work rates integrated over four solver substeps each. Aperture inertia and the radiation load can return stored energy. Separation dissipates energy. The plotted means sample every other output interval. |
| Spectrum | 2,048-point Hann transforms of the selected decoded channel. Bin spacing is 23.44 Hz. L and R only change analysis. |
| Air and listener switches | Two independent whole-piece runs, each through the same four microphone positions. The register study uses the warm instrument and the same room. |

The 120 Hz stream uses per-channel signed 16-bit scales. The live jet,
flow and drive graphs show 80 samples per exposure at 9.6 kHz. Fast
harmonics can alias. Attack and mid-note each have 576 signed instants
at 24 kHz for every note. These include 33 bore stations, 13 jet stations,
five power terms, 18 volume flows, drive and turbulence. The 71 channels
use signed square-root coding in groups with one scale per group and
capture. The bound on sample error from that coding is 0.79% of the group
peak. The microscope is silent. Play resumes at the selected instant.

## Listening status

Experimental, 2026-12-19. The low D and E sag, some upward slurs catch
briefly in a lower register, and the long notes are cleaner and steadier
than the reference. A shorter lip-to-edge path and a crisper tongue release
at the high A removed a sustained 1.35 kHz precursor. Applying a similar
reach change across all upper leaps caused register errors elsewhere.

In the warm performance the strongest spectral line over the last 60%
of each event was within 75 cents of the written pitch in 1,022/1,022
mouth and 1,022/1,022 free-field windows. With a 5 ms allowance for
flight the room pair gives 1,015 left and 867 right. Summing the two
power spectra gives 1,021. In the remaining window, D♯5 in bar 42,
the target region is 0.92 dB below the peak. These counts describe
spectral dominance only. They miss transitions and do not establish
realism. Shorter 45 ms snapshots catch brief competing modes during
119 attacks. The cold take deliberately keeps the same playing gestures.

Warm stereo PCM SHA-256
`233fcd5199954b5d5b5cdb413d019258e0ac88120c7d66cd0ac6e87cc21fdd04`.
Cold stereo PCM SHA-256
`95de11f844c4cbe724a7de3828ec35708ed5222e8c6d56a6bf2b5f73684544b7`.
Both are 10,434,240 frames at 48 kHz. No claim of a measured match
to Pahud, his flute or the recording space. Owner listening is pending.
