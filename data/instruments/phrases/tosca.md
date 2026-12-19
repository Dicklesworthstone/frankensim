# Puccini · E lucevan le stelle

The clarinet plays the Act III introduction through rehearsal 12. The concert pitches come from the [NYO-USA 2015 part, p. 2](https://www.tampabaysymphony.org/wp-content/uploads/2021/01/clarinet_excerpts.pdf#page=2). The comparison is [TOSCA – Clarinet Solo](https://www.youtube.com/watch?v=z5YllOleAcA). No recording enters the build.

The default performance uses warm breath and a stereo pair in a modelled salon. **Guided performance** follows 18 score cues. **Resonance** plays the same leap on two instruments and holds the display on the second note. Lift the register pad and the bore oscillates near 560 Hz. Seal it and the same player gets roughly 186 Hz.

## Performance and origins

| Layer | Source and interpretation |
| --- | --- |
| Part | `tosca.tsv` has 75 events including a tie and four grace notes. Read the A part down three semitones and choose the matching concert row of the B♭ fingering charts. For example, written A4 sounds F♯4. This is a transposition onto the available B♭ instrument. |
| Interpretation | Hand-timed rubato, subdivisions, breaths and reattacks against the score and listening landmarks. The 82.4 seconds include the lead-in and decay. The line at 17.95 s starts on a fresh breath. Pressure arcs interpret the written dynamics. Sustains aim to stay above the reed's extinction pressure and maintain a single regime. |
| Player | [MIPCAT](https://doi.org/10.5281/zenodo.7042528), Almeida, Li, Schubert, Smith and Wolfe, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptation of the 40 Hz pressures in `descriptions/clarinet/performances/mozart-blowing.tsv`. Subtract a centered 21-sample mean in steady passages above 1800 Pa. Use the variations in table order on arcs from 2000 Pa up. They are other performers' gestures. The absolute Tosca arcs are estimates. |
| Jaw | Use the deviations of the MIPCAT lip estimates from their local 17-point means while all 17 pressures exceed 1800 Pa. Start at 400 µm. Engage up to 10 µm of extra room plus the local deviation over the first 1800 Pa. Above 2500 Pa let the jaw yield by the Firm reference compliance of 1 µm per 12.4 Pa in the MIPCAT table. Limit the extra opening to 0–250 µm. The compliance transfer to the synthetic reed and the player's response are assumptions. |
| Articulation | Repeated notes use 23–44 ms contact lengths from the P5/P6 tongue observations. The player brushes the reed with a squared sine force profile at 1 ms intervals, peaking at 10 mN. Other tenuto touches last 17 ms and peak at 15 mN. A full 0.2 N prepares the first attack of each breath for 180 ms or a firm separation for 35 ms, allowing 5 ms for release. Forces, early preparation and the brush shape are interpretive choices. Key leads are 100 ms on a breath, 12 ms for articulated changes and 5 ms otherwise. The tract uses the Aw load. No pitch signal reaches the player. |
| Construction | Taillard 2016 Prestige 1981 survey in `geometry/clarinet-buffet-prestige-1981-taillard2016`. Seated barrel, estimated tapered 4C chamber, Forestone beam, nonlinear lay contact and changing pad apertures. See [the wind contract](../../../crates/fs-wind-live/CONTRACT.md) for dimensions and limits. Shell, levers, screws, seat angles and finishes are illustrative. |
| Air | Warm, nonuniform gas stations from the clarinet performance card. The counterfactual substitutes dry 20 °C gas throughout the bore and at the reed. All dependent dynamics run again. Cooler gas should flatten the opening note. At the first sustained F♯, the radiated fundamental moves from about 371 to 367 Hz. |
| Listening positions | A native side receiver 0.45 m in front of the bell, an axial receiver 0.50 m downstream and a stationary stand in the player's moving frame. The latter uses P6 positions from `mozart-stand.tsv`, joined over one second with cosine easing and retraced on the return. Only this direct observer uses motion. Isolate the bell or the remaining hole contributions at the side receiver. Playback converts 20 Pa to unit amplitude once. The optional lower speeds lower pitch too. No equalization, samples, splicing, tuning or gain matching in the player. |
| Room | Estimated 7.8 × 11.2 × 5.1 m salon. Vertical bell at (3.65, 2.55, 1.00) m. The capsules are 29 cm forward, 30 cm up and ±9 cm across. Each hears 45,824 image paths per outlet through order 32 with fractional flight times, relaxation at 50% humidity and locally reacting boundaries. Assumed diffuse absorption is 0.12 for walls, 0.09 for floor and 0.18 for ceiling. Direct paths combine the native directional bell once with 24 compact sources at the chimney rims. Reflected paths use compact sources. No diffuse scattering, feedback from the room or measured venue response. |

The offline driver passes time, key masks, tongue force, pressure, opening and receiver positions into the existing wind module. The 152-cell bore and 24 side branches retain their history over all 3,955,200 frames. The reed couples the jet and swept volume to the upstream and downstream air. Each output sample takes three internal steps. No state reset occurs at a note or packet boundary.

## Entire clarinet in 14K yellow gold

The model exchanges the body, mouthpiece, keys, pads, trim and blade. The air stays warm. The finger and tongue commands, bore dimensions, microphones and pressure conversion are common. The mechanism has prescribed motion and perfect seals. Holding effort, key inertia, leaking metal pads and body radiation are outside the solve. The hypothetical solid joints, seals and mountings are idealizations.

The [PX 0314 card](../../matdb/seed-v1/gold-14k-px0314/properties.tsv) supplies 13,600 kg/m³, an estimated 80 GPa modulus and Poisson ratio 0.35, and assumed internal loss 0.001. The free first bending mode sets the Kelvin–Voigt coefficient. External drag per wetted length and the original lip support stay fixed. The reference beam has modulus 5.5 GPa and density 1,140 kg/m³. For a rectangular section the flexural rigidity scales as E times thickness cubed. Subtract longitudinal voids about the same neutral axis for the hollow cut. With a void width fraction of 0.96 and height fraction of 0.84, multiply area by 1 − 0.96 × 0.84 and second moment by 1 − 0.96 × 0.84³. Divide reference rigidity by that of this section at full thickness and take the cube root to get the thickness scale.

| Cut | Tip (µm) | Free mass (g) | Unloaded mode (Hz) | Whole stereo RMS relative to warm | Result around 22 s |
| --- | ---: | ---: | ---: | ---: | --- |
| Forestone | 95 | 0.412 | 725 | 0 dB | 874 Hz |
| Original thickness in gold | 95 | 4.919 | 800 | −55.13 dB | Air and attacks, no sustained high A |
| Thinner solid gold | 38.9 | 2.015 | 328 | −3.66 dB | 306 Hz |
| Gold skins and ribs | 51.5 | 0.516 | 647 | −0.10 dB | 870 Hz |

Only the full-thickness blade needs a change of player. Below 425 µm its static branch folds, so the command stops at this admissible gap. Even so, sampled lip force reaches about 60 N. Treat this as an ideal imposed load. The other two cuts keep the original gap commands. The first gold selection is the hollow cut because it can carry the whole line. All three are full independent solves from rest. The first mode in the table concerns a free cantilever, distinct from both the blowing frequency and the pressure resonances.

At each pressure tap the wall observer uses the open-ended thick cylinder solution. With radii a and b = a + 7 mm, inner radial response per Pa is a/E × ((b²+a²)/(b²−a²) + ν). The nominal wall thickness is approximate. The acoustic solve uses the rigid-wall limit. Even at a = 36 mm the quasi-static area compliance is below 25 parts per million of the air compliance at a 150 kPa bulk modulus. This bound does not cover flexural resonances. Pressure drives the displacement display in one direction. The maximum over the 153 taps updates with each snapshot.

The sampled beam surface stresses, estimated from the discrete curvature including clamp reflection, reach 110, 59 and 78 MPa respectively for the original, thin and hollow gold sections. Those values are below the card's 900 MPa cold-worked proof stress. Perfect bonding is assumed. The snapshots could miss peaks. The card does not establish the strength of microscopic skins, buckling resistance, fatigue life or feasibility of manufacture.

The two high flag bits select the three cuts in `wind-alloy.wasm`. Its zero-material control reproduces all 3,955,200 axial samples and 25 outlet histories of the original warm take byte for byte. The browser checks the complete geometry, including the gold observer extension, against the corresponding engine. The original live module remains available for the three earlier takes.

## Playback and rendering

Pages end at 5 s, 8 s, then every 8 s through 82.4 s. Only graph history and lookahead overlap. The player schedules adjacent pressure buffers on the 48 kHz audio clock and reads ahead one page. Changing material or microphone leaves the current take playing until the new page and geometry verify. The player holds a bounded cache across the six takes. Every page includes enough context for the FFT, probe traces, tongue contacts and the four work integrals from rest. Deflate on the probes is lossless. The overview reads peak pressures in 40 ms bins. The full-rate microphone signal supplies the spectrogram and listener meter.

The rendering path shares geometry and shader programs across the metal finishes. The solver supplies the actual blade thickness profile. Pressure colours stay independent of the material. While the keys hold still, the full-instrument view can reuse a frame for less than a quarter physical pixel of tip movement. Close-up reed and air-column views always use the current probe. The frame buffer is capped at 2.85 million pixels, following the cello studio. The stage requests frames on input, data arrival or playback. It retains the full lighting map and shadow resolution.

## What the page draws

The geometry digest is checked against the browser module. The pinned take digest binds the score, clock, control schedule, engine, direct receivers, port flows and probes. The room receipt refers to the exact parent take. The browser verifies each page and radiation packet before using its bytes.

Regular snapshots retain all 495 scalar probes every 1,000 output frames. Six 180-sample windows retain consecutive probes at 6 kHz for silent 1/200 speed playback. The bore shows signed pressure with a ±1,800 Pa palette. The longitudinal section unfolds the branches onto two sides. The reed close-up magnifies movement sixfold. Disk area in Outlets represents instantaneous absolute volume flow. Cyan is inward, gold outward. The jet plot reads mouth minus inlet pressure against jet flow.

The Aw view follows 44 oral sections, including the pocket beyond the reed. Its instantaneous bore power uses inlet pressure times the sum of jet and swept flows. A separate WebAssembly instance projects the 25 outlet flows plus incident bell history onto a two-metre plane. Each 384-frame history ends 49 frames past the display time to compensate the receiver delay. The map samples at 12 Hz or 6 kHz under the microscope. It excludes walls and each source within 4 cm. The colour scale compresses magnitudes above 80 mPa and saturates at ±1.5 Pa. This is the low band through 1.4 kHz.

For a held fingering the page sends a unit impulse into two silent copies of the column at 144 kHz, changing only the register bit. Their impedance peaks describe passive resonances. The sounding estimate independently measures periodicity of the played inlet over 32 ms at 6 kHz. During the slur at 68.84 s two lines near 441 and 701 Hz briefly suggest a common period. To avoid labelling a missing fundamental, the display requires a Hann estimate of at least 5% of inlet mean square at the proposed frequency. This is a display heuristic. Transients can still give unreliable readings. Neither analysis drives audio. The 3D model uses FrankenThreeD with a WebGL 2 fallback. Its shell, gold inlay, lighting and defocused theatre are illustrative.

## Follow a reattack

Choose the Power lesson and go forward one touch. At 47.020 s on the warm instrument the tongue force has just become nonzero. The first contact on this repeat comes before the scored attack at 47.050 s. Step by one probe, or follow at 1/200 speed. The four graphs span the same 24 ms. The right-hand plots end at the cursor. Contact navigation reads the first nonzero sample of each continuous tongue loading from the solver. It locates all 29 gestures even though some are too light to stop oscillation.

Call the mouth and inlet pressures P and B, the jet flow Q and the signed swept volume rate S. The player supplies P(Q+S). The bore receives B(Q+S), the jet (P−B)Q and the reed (P−B)S. Blue marks a reversal. On this touch, the instantaneous bore power is −10.46 mW. Over the preceding 24 ms the mean is +54.16 mW. Averaging the pressure and the flow separately would lose their correlation. Each plotted power comes from a simultaneous pair of readings before averaging.

The page sums these products at 6 kHz, including the cursor sample. The warm take gives 13.3378 J at the mouth, 2.6652 J at the inlet, 10.3113 J into the jet and 0.3614 J into the reed. The 494,400 samples sub-sample the nonlinear solve. They can miss fast contact motion. This is a work estimate at a single interface. The six shorter windows also check the reed term against the independent pressure force and effective area.

## Checks and listening

- G0/G1/G3/G5 tests cover the opening fifth, silence, wrong octave, two different lead-ins to one note, colder gas, sample-clock articulation, replay and mismatched parents.
- Warm and dry cover 75 events in 796 overlapping 100 ms windows per receiver at the side and both stereo capsules. The check searches a broad harmonic range and requires agreement within 50 cents. It skips breaths, attacks and releases below 1620 Pa. The sealed take intentionally departs from the score. The opening is identical before the vent command and the next period grows by about a factor of three. Replay matched all 3,955,200 frames at all 25 outlets and both stereo channels on this build.
- For each take, 5,036 frames match the trace and full-rate outlet samples. Over the six warm excerpts, sampled mouth work was 35.681 mJ, of which 4.724 mJ crossed into the bore, 30.337 mJ went into the jet and 0.620 mJ into the reed. The reverse-sign control fails. This checks sampled interface work only. It does not close a complete energy budget for the column and radiated field.
- Greater jaw relief let a second oscillation through at the high A. Staggering key groups led to a short squeal on the return at 10.63 s. An Ee tract at the crests changed register on the first climb. The curved portato touches and earlier final breath support kept the repeated notes connected.
- Backing off during the final descent let the preceding pitch dominate both room microphones at 68.81 s. Supporting the landing while easing the crest fixed that slip but lost some of the high note's weight. The original crest remains.
- The full performance and passages at 2, 18, 42, 54 and 72 s were compared by ear with the previous render and Granero recording. The crescendos and softer repeats informed the choice. The exposed transitions still have a hard edge, especially on the descent around 69 s. The model omits inhalation and key impacts. Pitch checks do not establish realism.

## Reproduce from the repository root

Use a new external directory for each run. These are development tools. The solver is the same Rust WebAssembly module used by the live laboratory. Python with NumPy and SciPy is used only for offline propagation and checks. The build requires the sibling FrankenThreeD checkout and the Instrument Lab's installed JS dependencies.

```sh
A=apps/instrument-lab
D=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=3 GOMAXPROCS=2
timeout 240 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm"
timeout 240 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/dry" 103064584
timeout 240 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm/sealed" 103064576 sealed
timeout 240 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm/cell" 3324290048
timeout 240 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm/plate" 1176806400
timeout 240 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm/foil" 2250548224
for take in "$D/warm" "$D/dry" "$D/warm/sealed" "$D/warm/cell" "$D/warm/plate" "$D/warm/foil"; do
  timeout 220 python3 -B "$A/tools/tosca_room.py" "$take" salon
done
timeout 75 python3 -B "$A/tests/tosca_take.py" "$D/warm" "$D/dry" "$D/warm/sealed" "$D/warm/cell" "$D/warm/plate" "$D/warm/foil"
timeout 215 node --test --test-concurrency=1 "$A/tests/clarinet-live.test.mjs" "$A/tests/tosca.test.mjs"
timeout 120 node "$A/tools/tosca-build.mjs" "$D/warm" "$D/dry" "$D/site"
timeout 1800 python3 -m http.server --bind 127.0.0.1 --directory "$D/site" 8090
```

On the development Mac the six solves took 54–58 seconds each and propagation took 20–21 seconds each. The builder pins all six renders. A different module, numerical platform or room calculation can produce a refusal and requires fresh listening before changing the pins. Use a fresh staging destination. For an Explorer build, supply `--tosca "$D/warm" "$D/dry"` to `apps/instrument-explorer/tools/publish.py`. Without the two inputs the build omits this optional studio.
