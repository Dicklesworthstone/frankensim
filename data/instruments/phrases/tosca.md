# Puccini · E lucevan le stelle

The clarinet plays the Act III introduction through rehearsal 12. The concert pitches come from the [NYO-USA 2015 part, p. 2](https://www.tampabaysymphony.org/wp-content/uploads/2021/01/clarinet_excerpts.pdf#page=2). The comparison is [TOSCA – Clarinet Solo](https://www.youtube.com/watch?v=z5YllOleAcA). No recording enters the build.

## Performance and origins

| Layer | Source and interpretation |
| --- | --- |
| Part | `tosca.tsv` has 75 events including a tie and four grace notes. Read the A part down three semitones and choose the matching concert row of the B♭ fingering charts. For example, written A4 sounds F♯4. This is a transposition onto the available B♭ instrument. |
| Interpretation | Hand-timed rubato, subdivisions, breaths and reattacks against the score and listening landmarks. The 82.4 seconds include the lead-in and decay. The line at 17.95 s starts on a fresh breath. Pressure arcs interpret the written dynamics. Sustains aim to stay above the reed's extinction pressure and maintain a single regime. |
| Player | [MIPCAT](https://doi.org/10.5281/zenodo.7042528), Almeida, Li, Schubert, Smith and Wolfe, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptation of the 40 Hz pressures in `descriptions/clarinet/performances/mozart-blowing.tsv`. Subtract a centered 21-sample mean in steady passages above 1800 Pa. Use the variations in table order on arcs from 2000 Pa up. They are other performers' gestures. The absolute Tosca arcs are estimates. |
| Articulation | 26 ms tongue preparation for repeated or separated notes, 180 ms for breaths. The card unloads 0.2 N over 5 ms. Fingers lead by half the 10 ms travel on a slur. The loaded opening is held at 0.40 mm. The upstream tract uses the Aw load. No pitch signal reaches the player. |
| Construction | Taillard 2016 Prestige 1981 survey in `geometry/clarinet-buffet-prestige-1981-taillard2016`. Seated barrel, estimated tapered 4C chamber, Forestone beam, nonlinear lay contact and changing pad apertures. See [the wind contract](../../../crates/fs-wind-live/CONTRACT.md) for dimensions and limits. Shell, levers, screws, seat angles and finishes are illustrative. |
| Air | Warm, nonuniform gas stations from the clarinet performance card. The counterfactual substitutes dry 20 °C gas throughout the bore and at the reed. All dependent dynamics run again. Cooler gas should flatten the opening note. At the first sustained F♯, the radiated fundamental moves from about 371 to 367 Hz. |
| Listening position | Omnidirectional pressure at 0.45 m in front of the bell plane, perpendicular to the bore. The other native receiver sits 0.50 m on axis. One scale everywhere, 20 Pa per unit amplitude. The player page divides by 20 once. No equalization, pitch shifts, samples, splicing or gain matching. |
| Room | Estimated 8.6 × 12.7 × 5.7 m timber recital room. Vertical bell at (3.65, 2.55, 1.00) m. 8,472 images of each of the 25 emitting ports, through order 18. Reflections use compact sources, fractional flight time, 50% humidity relaxation and locally reacting boundaries with diffuse absorptions 0.16, 0.10 and 0.22 for walls, floor and ceiling. The direct cell uses the native directional bell once. No diffuse scattering, feedback from the room or measured venue response. |

The offline driver passes only time, key masks, tongue force, pressure and opening into the existing wind module. The 152-cell bore and 24 side branches retain their history over all 3,955,200 frames. The reed couples the jet and swept volume to the upstream and downstream air. Each output sample takes three internal steps. No state reset occurs at a note or packet boundary.

## What the page draws

The geometry digest is checked against the browser module. The approved take digest binds the score, clock, control schedule, engine, direct receivers, port flows and probes. The room receipt refers to the exact parent take. The browser verifies the field, sweep and pressure bytes before enabling a combination.

Regular snapshots retain all 495 scalar probes every 1,000 output frames. Six 180-sample windows retain consecutive probes at 6 kHz for silent 1/200 speed playback. The bore shows signed pressure with a ±1,800 Pa palette. The longitudinal section unfolds the branches onto two sides. The reed close-up magnifies movement sixfold. Disk area in Flow represents instantaneous absolute volume flow. Cyan is inward, gold outward. The jet plot reads mouth minus inlet pressure against jet flow.

## Checks and listening

- G0/G1/G3/G5 tests cover the opening fifth, silence, wrong octave, two different lead-ins to one note, colder gas, sample-clock articulation, replay and mismatched parents.
- Both final renders covered 75 events in 798 overlapping 100 ms windows per receiver. The screen searches a broad harmonic range, then checks within 50 cents. It excludes attacks, breath pauses and releases below 1,620 Pa. It does not judge phrasing.
- For each take, 5,036 frames match the trace and full-rate outlet samples. Over the six warm excerpts, sampled mouth work was 32.717 mJ, of which 4.323 mJ crossed into the bore, 28.002 mJ went into the jet and 0.393 mJ into the reed. The reverse-sign control fails. This checks sampled interface work only. It does not close a complete energy budget for the column and radiated field.
- The first tract choice overblew the 19.75 s entrance and later repeats. The hybrid bore alone left that defect. The bending cane trial whistled. Increasing the lip opening with pressure produced an unwanted second oscillation on the high note. Holding the opening fixed resolved it. Softer phrase starts and a longer final breath gave the line more shape.
- I compared channel zero at 2, 18, 42, 54 and 72 s and heard the full takes. I chose the recital room over the carpeted studio for the connection between notes and the falling tail. The upper repeats are still more even than the reference. The model supplies neither a recorded inhalation nor impact sounds from keywork. No claim of a perceptual match.

## Reproduce from the repository root

Use a new external directory for each run. These are development tools. The solver is the same Rust WebAssembly module used by the live laboratory. Python with NumPy and SciPy is used only for offline propagation and checks. The build requires the sibling FrankenThreeD checkout and the Instrument Lab's installed JS dependencies.

```sh
A=apps/instrument-lab
D=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=3 GOMAXPROCS=2
timeout 240 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm"
timeout 240 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/dry" 103064584
timeout 280 python3 -B "$A/tools/tosca_room.py" "$D/warm" recital studio
timeout 280 python3 -B "$A/tools/tosca_room.py" "$D/dry" recital
timeout 75 python3 -B "$A/tests/tosca_take.py" "$D/warm" "$D/dry"
timeout 215 node --test --test-concurrency=1 "$A/tests/clarinet-live.test.mjs" "$A/tests/tosca.test.mjs"
timeout 120 node "$A/tools/tosca-build.mjs" "$D/warm" "$D/dry" "$D/site"
timeout 1800 python3 -m http.server --bind 127.0.0.1 --directory "$D/site" 8090
```

The builder pins the two heard takes. A different module, numerical platform or room calculation can produce a refusal and requires fresh listening before changing the pins. Use a fresh staging destination. For an Explorer build, supply `--tosca "$D/warm" "$D/dry"` to `apps/instrument-explorer/tools/publish.py`. Without the two inputs the build omits this optional studio.
