# Bach, BWV 1013 · I. Allemande for solo flute

Open the built `Allemande.html` locally, or serve the output directory on
localhost and open `index.html`. The player decodes two continuous, offline
simulations. In **Air column**, jump to Final ascent and step note by note.
The E6 to A6 change moves pressure nodes and uncovers the small register vent.
Switch air at the same instant to compare two solutions of the same gesture.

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
  upstream vent positions, 3 mm chimneys, 90 mm² throat and effective neck
  and rim corrections are estimates. This single-bore reconstruction omits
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
  48 ms lip and 12 ms pad transitions, tongue, air pulses, lip aim, breaths,
  phrase arches and tempo map are performance choices. The pitch objective
  is confined to this control layer. Every audio sample interpolates the
  gestures from 1 ms knots. There is no oscillator tracking the score.
- The offline Rust tool composes the existing `fs-duct` moving-branch
  viscothermal solver, `fs-couple` Auvray jet law and turbulence source.
  One 128-cell bore, four substeps per sample, 48 kHz, seed 14. The jet
  senses transverse velocity across the exposed strip. Finite incidence
  replaces the small-angle slope by the transverse direction cosine.
  The distribution of convection speeds between 0.3 and 0.5 times jet
  speed is a hypothesis. The hyperbolic tangent is the integrated Bickley
  velocity profile across the edge, upstream of the mouth momentum balance.
  It acts on the displaced jet, never on recorded sound.
- The midpoint work balance checks pressure work from bore and jet against
  aperture inertia, radiation and separation. It covers the inlet only.
  No global passivity or spatial convergence claim. An ideal mixture at
  26.15 °C and dry air at 5 °C give different density, viscosity and
  sound speed throughout the column. The exterior stays at 20 °C.
- A 1.524 m omnidirectional receiver observes volume acceleration from
  the mouth, foot and each vent. The `recital` model sums image sources
  through order 36 in an assumed 8.6 × 12.7 × 5.7 m box. Wall absorption,
  floor absorption and humidity are .19, .10 and .50. The wall admittance
  and atmospheric kernels come from `room_boundary.py`. This is a one-way
  exterior calculation with no return to the bore. No effect is added to
  a dry recording. The other spaces and cardioid are observer experiments.
  Mono PCM is always 2 Pa full scale, unity gain, 16-bit lossless FLAC.
  Peak overflow or a silent export fails. No EQ, normalisation, pitch
  correction, editing or sample-rate conversion.

## Replay

Use a fresh directory outside Git. Needs nightly Cargo with script support,
Python 3.11+ with NumPy and SciPy, ffmpeg, the instrument-lab dependencies,
Node with TypeScript stripping and the sibling `franken_threed` checkout.
For example, with `LAB` set to an existing empty directory and
`BWV1013_LY` pointing to the downloaded score, from the repository root

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 CARGO_BUILD_JOBS=2
export JET_PIPE=$(timeout 100 cargo -Zscript build --release --manifest-path tools/jet_pipe.rs --message-format=json | jq -r 'select(.executable!=null) | .executable')
cd apps/instrument-lab
TMPDIR="$LAB" timeout 180 python3 tools/test_flute.py -v
timeout 540 python3 tools/flute_allemande.py "$LAB/warm" --binary "$JET_PIPE"
timeout 540 python3 tools/flute_allemande.py "$LAB/cold" --binary "$JET_PIPE" --cold
timeout 180 python3 tools/flute_room.py "$LAB/warm" recital "$LAB/a"
timeout 180 python3 tools/flute_room.py "$LAB/cold" recital "$LAB/b"
timeout 110 node tools/build-flute.mjs "$LAB/a" "$LAB/b" "$LAB/page"
FLUTE_PERFORMANCE_DIR="$LAB/page" timeout 40 node --test tests/flute.test.mjs
```

A `STOP` file in the solve directory requests cancellation at the next
100 ms boundary. The G0–G5 Python cases exercise the compiled binary,
including a silent negative control, radiation delay, pitch, cooling,
two histories and bitwise replay. The standalone Cargo script imports
leaf files by path. Its `cargo -Zscript test` cannot compile the Auvray
module's parent-network tests outside `fs-couple`.

Each completed solve binds the device, controls, ports and fields by digest.
JET1 stores the uncompressed PCM digest and the FLAC digest, 120 exposures
per second, a per-channel signed 16-bit scale, player controls, instantaneous
bore pressures, pressure RMS, aperture flow RMS and 80 jet displacement
samples per exposure. The ribbon illustrates the span from the commanded
lips to the sampled displacement range. The pressure surface uses a fixed
square-root radius scale. It is a graph, not the physical wall. The slider
reports score pitch and uses the audio clock for both field and score time.

## Listening status

Experimental. The low end runs flat, the upper E is prominent and the
slurs sound more regular than a human performance. In the 2026-12-18
warm take the strongest frequency in the last 60% of each event was within
75 cents of the score in 1,022/1,022 mouth-flow windows and 1,003/1,022
free-field pressure windows. Including the room and 5 ms flight time gives
639/1,022 dominant peaks and 998/1,022 windows with target energy within
12 dB of the strongest peak. Partial dominance and overlap make this a
diagnostic, not a count of perceived wrong notes. The room and player have
no measured match to the recording session. Public release remains open.
