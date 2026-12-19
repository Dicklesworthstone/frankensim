# Puccini · E lucevan le stelle

The clarinet plays the Act III introduction through rehearsal 12. The concert pitches come from the [NYO-USA 2015 part, p. 2](https://www.tampabaysymphony.org/wp-content/uploads/2021/01/clarinet_excerpts.pdf#page=2). The comparison is [TOSCA – Clarinet Solo](https://www.youtube.com/watch?v=z5YllOleAcA). No recording enters the build.

The default performance uses warm breath and a stereo pair in a modelled salon. **Guided performance** follows 18 score cues. **Resonance** plays the same leap on two instruments and holds the display on the second note. Lift the register pad and the bore oscillates near 555 Hz. Seal it and the same player gets roughly 184 Hz.

## Performance and origins

| Layer | Source and interpretation |
| --- | --- |
| Part | `tosca.tsv` has 75 events including a tie and four grace notes. Read the A part down three semitones and choose the matching concert row of the B♭ fingering charts. For example, written A4 sounds F♯4. This is a transposition onto the available B♭ instrument. |
| Interpretation | Hand-timed rubato, subdivisions, breaths and reattacks against the score and listening landmarks. The 82.4 seconds include the lead-in and decay. The line at 17.95 s starts on a fresh breath. Pressure arcs interpret the written dynamics. Sustains aim to stay above the reed's extinction pressure and maintain a single regime. |
| Player | [MIPCAT](https://doi.org/10.5281/zenodo.7042528), Almeida, Li, Schubert, Smith and Wolfe, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptation of the 40 Hz pressures in `descriptions/clarinet/performances/mozart-blowing.tsv`. Subtract a centered 21-sample mean in steady passages above 1800 Pa. Blend the variations in table order from zero weight at 1800 Pa to full weight at 2300 Pa. They are other performers' gestures. The absolute Tosca arcs are estimates. |
| Jaw | The player rehearses each fingering on the warm clarinet. The gap follows that fingering and the current breath pressure. Smaller movements come from the phrasing and local deviations in MIPCAT lip estimates. The transfer of measured jaw compliance to a synthetic reed and the amount of expressive motion are assumptions. |
| Articulation | Repeated notes use 23–44 ms contact lengths from the P5/P6 tongue observations. The player brushes the reed with a squared sine force profile at 1 ms intervals, peaking at 5 mN in the upper G group and 8 mN on the other repeats. Other tenuto touches last 17 ms and peak at 13 mN. The tongue prepares 180 ms before a fresh breath attack. At 19.75, 46.05 and 54.85 seconds it uses 20 mN and clears 32 ms before the attack. Elsewhere the breath preparation or a 35 ms firm separation uses 0.2 N, allowing 5 ms for release. Forces, early preparation and the brush shape are interpretive choices. Key leads are 100 ms on a breath, 12 ms for articulated changes and 5 ms otherwise. The tract uses the Aw load. No pitch signal reaches the player. |
| Construction | Taillard 2016 Prestige 1981 survey in `geometry/clarinet-buffet-prestige-1981-taillard2016`. Seated barrel, estimated tapered 4C chamber, Forestone beam, nonlinear lay contact and changing pad apertures. See [the wind contract](../../../crates/fs-wind-live/CONTRACT.md) for dimensions and limits. Shell, levers, screws, seat angles and finishes are illustrative. |
| Air | Warm, nonuniform gas stations from the clarinet performance card. The counterfactual substitutes dry 20 °C gas throughout the bore and at the reed. All dependent dynamics run again. Cooler gas should flatten the opening note. At the first sustained F♯, the radiated fundamental moves from about 370 to 366 Hz. |
| Listening positions | A native side receiver 0.45 m in front of the bell, an axial receiver 0.50 m downstream and a stationary stand in the player's moving frame. The latter uses P6 positions from `mozart-stand.tsv`, joined over one second with cosine easing and retraced on the return. Only this direct observer uses motion. Isolate the bell or the remaining hole contributions at the side receiver. Playback converts 20 Pa to unit amplitude once. The optional lower speeds lower pitch too. No equalization, samples, splicing, tuning or gain matching in the player. |
| Room | Estimated 7.8 × 11.2 × 5.1 m salon. Vertical bell at (3.65, 2.55, 1.00) m. The capsules are 29 cm forward, 30 cm up and ±9 cm across. Each hears 45,824 image paths per outlet through order 32 with fractional flight times, relaxation at 50% humidity and locally reacting boundaries. Assumed diffuse absorption is 0.12 for walls, 0.09 for floor and 0.18 for ceiling. Direct paths combine the native directional bell once with 24 compact sources at the chimney rims. Reflected paths use compact sources. No diffuse scattering, feedback from the room or measured venue response. |

The offline driver passes time, key masks, tongue force, pressure, opening and receiver positions into the existing wind module. The 152-cell bore and 24 side branches retain their history over all 3,955,200 frames. The reed couples the jet and swept volume to the upstream and downstream air. Each output sample takes three internal steps. No state reset occurs at a note or packet boundary.

### Conducting the line

Before playing the piece, the player tries each of the twelve fingerings at 1900, 2350 and 3000 Pa. Each exercise starts from rest on the warm synthetic reed, with the lip 11.5 mm from the tip. Sweep unloaded gaps from 400 to 650 µm in 25 µm steps. Raise pressure linearly over 64 ms with 0.20 N of tongue force, then release the tongue and hold pressure to 384 ms. In the last 160 ms, time the reed gap’s upward crossings of its own mean at 6 kHz. Interpolate between samples and divide the number of complete cycles by their elapsed time.

Reject settings with less than 50 Pa RMS at the inlet or an error of half a semitone or more at any of the three pressures. Reserve the upper 50 µm for phrasing. At each pressure choose the smallest absolute error in whole cents against concert A = 440 Hz in equal temperament, breaking ties toward the smaller gap. The resulting `seats` table describes a rehearsed player. The room microphones and recording play no part in that choice. The same commands drive every experiment, subject to the solid blade’s limit below.

Interpolate each row linearly in pressure and hold the endpoints outside this range. Move between fingerings with a half cosine from 50 ms before the change to 50 ms after. The tables in `tools/tosca.mjs` are the player's part. Each time refers to the same unbroken performance, including the opening silence. Pressure in `breath` is in Pa, with cubic joins. The `give` table sets a requested gap excursion in µm, with half-cosine joins. A larger opening relaxes the lower lip. On thirteen sustained spans, `inflect` gives a player motion with a slowly changing rate and a squared-sine onset and withdrawal. For duration D seconds and elapsed time t, its phase in cycles is t(f₀ + Δf t / (2D)). The rate, depth and duration are interpretive choices. Add the two excursions to the deviation from a local 17-point mean of lip estimates (only when all 17 pressures exceed 1800 Pa) and allow 1 µm per 12.4 Pa above 2500 Pa for jaw compliance. The rehearsed posture already follows breath, so keep one quarter of this sum relative to a 25 µm step. Engage the result from 400 µm at rest to full motion at 1800 Pa and constrain it to 400–650 µm. These motions enter the gap command at 40 Hz before the reed is solved. They do not prescribe vibrato in the radiated note.

| Listen at | Player's intention | Test on the page |
| --- | --- | --- |
| Opening, bars 1–3 | Let the line gather through the break. Save the larger jaw movement for the crest. | The written pitch heads show attacks by bar, starting at rehearsal 11. The timeline shows actual durations. Jump to the second note. Seal the vent and compare the sounding frequency with the unchanged staff. |
| Ascent, bars 4–5 | Keep the second F♯ moving through 28 s. Only release the breath near the end of the long note. | Watch the listener and lip gauges. The inlet can lose oscillation even though mean airflow continues. |
| Return, bars 6–8 | Quicker pickup, lighter turn and a longer approach to fortissimo. | Compare the same written note on either side of the rest. Bar navigation follows the first fresh attack, including after a tie. |
| Stentate, bars 9–10 | Prepare the re-entry lightly. Connect three brushed repeats on the same fingering. | In the microscope compare After the breath with Under the tongue. Check the tongue load against the tip reaction. Contact with the facing and tongue loading are different events. |
| Piano, bars 11–12 | A fresh attack with less support than the preceding group. | The valve flow almost vanishes during part of a cycle. Look for tapering pressure as the player releases. |
| Last ascent, bars 13–15 | Ease the jaw into the high note, support the crossing at 68.76 s, then let the last B swell only once. | Compare warm, dry and hollow gold on the same score. Pitch depends on the gas and moving reed even when fingerings match. |

## Entire clarinet in 14K yellow gold

The model exchanges the body, mouthpiece, keys, pads, trim and blade. The air stays warm. The finger and tongue commands, bore dimensions, microphones and pressure conversion are common. The mechanism has prescribed motion and perfect seals. Holding effort, key inertia, leaking metal pads and body radiation are outside the solve. The hypothetical solid joints, seals and mountings are idealizations.

The [PX 0314 card](../../matdb/seed-v1/gold-14k-px0314/properties.tsv) supplies 13,600 kg/m³, an estimated 80 GPa modulus and Poisson ratio 0.35, and assumed internal loss 0.001. The free first bending mode sets the Kelvin–Voigt coefficient. External drag per wetted length and the original lip support stay fixed. The reference beam has modulus 5.5 GPa and density 1,140 kg/m³. For a rectangular section the flexural rigidity scales as E times thickness cubed. Subtract longitudinal voids about the same neutral axis for the hollow cut. With a void width fraction of 0.96 and height fraction of 0.84, multiply area by 1 − 0.96 × 0.84 and second moment by 1 − 0.96 × 0.84³. Divide reference rigidity by that of this section at full thickness and take the cube root to get the thickness scale.

| Cut | Tip (µm) | Free mass (g) | Unloaded mode (Hz) | Whole stereo RMS relative to warm | Strongest left-channel line, 22–23 s (Hann) |
| --- | ---: | ---: | ---: | ---: | --- |
| Forestone | 95 | 0.412 | 725 | 0 dB | 877 Hz |
| Original thickness in gold | 95 | 4.919 | 800 | −55.09 dB | Air and attacks, no sustained high A |
| Thinner solid gold | 38.9 | 2.015 | 328 | −5.09 dB | 309 Hz |
| Gold skins and ribs | 51.5 | 0.516 | 647 | −0.36 dB | 874 Hz |

Only the full-thickness blade needs a change of player. Below 425 µm its static branch folds, so the command stops at this admissible gap. Even so, sampled lip force reaches about 60 N. Treat this as an ideal imposed load. The other two cuts keep the original gap commands. The first gold selection is the hollow cut because it can carry the whole line. All three are full independent solves from rest. Listen around 22 s. The hollow cut still carries the high note, with a rougher edge underneath. The thin blade starts the ascent then slips into the lower register. The uncut blade is barely audible on the same scale. The first mode in the table concerns a free cantilever, distinct from both the blowing frequency and the pressure resonances.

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

For a held fingering the page sends a unit impulse into two silent copies of the column at 144 kHz, changing only the register bit. Their impedance peaks describe passive resonances. The sounding estimate independently measures periodicity of the played inlet over 32 ms at 6 kHz. During a slur two strong lines can briefly suggest a common period. To avoid labelling a missing fundamental, the display requires a Hann estimate of at least 5% of inlet mean square at the proposed frequency. This is a display heuristic. Transients can still give unreliable readings. Neither analysis drives audio. The 3D model uses FrankenThreeD with a WebGL 2 fallback. Its shell, gold inlay, lighting and defocused theatre are illustrative.

### Reading a wave

In the bore section, the bright edge follows the 153 pressures. The rail marks zero. The arrows below the cut show signed volume flow on 19 finite-volume edges. Amber points toward the bell and cyan toward the mouth. The length follows the square root of magnitude, capped at 32 mm in the drawing. In the reed view pink arrows point away from the facing at each loaded station. Their lengths scale with the square root of the reaction. The amber or cyan arrow at the tip represents the net jet. None of these arrows tracks an air particle.

Choose High A and freeze the sweep. Unroll the 30 ms strip and magnify a 5 ms interval. The surface maps ±2.6 kPa to height and colour. The cursor keeps time from the beginning of the sweep. The RMS readout uses all 180 samples or just the 30 in the magnified interval. Compare a spot that stays quiet with a point that only crosses zero. The loop shows the selected pressure against flow at the nearest sampled edge, whose position is printed separately. These are different locations. The loop area is not a work measurement.

In Wavefront, the clarinet floats above its footprint to clear the crests. Tap the relief or search for opposing contributions outside the source corridor. For pressures H from the holes and B from the bell, the cancellation fraction is 1 − |H+B|/(|H|+|B|). The search ranks opposite signs by the smaller magnitude times the eighth power of that fraction. It favours a strong pair near a null. The percentage compares instantaneous pressures in this low band. It says nothing about sustained loudness or silence in the room. Isolating either surface leaves the two contributions and their sum available at the same point.

The dark grain, clear coat, engraved rings, grip detail and theatre reflections illustrate the exterior. They do not change the bore or the reed. The WebGPU stage requests at most 16 further frames after motion stops. The renderer label exposes its actual pass count, scale and refinement state on hover. Indirect lighting may still be updating at the limit.

### A single collision

Reed microscope loads one of ten separately compressed 90 ms exposures on demand. Each contains 4,320 frames of 82 float32 values. We ask the existing engine to write the next single audio frame into slot zero of the output block. The pressure ramp offset, instrument state and stand time still advance continuously. The ordinary probe export and audio streams can therefore be compared directly with this run.

Each exposure retains the first thirteen probe values, mouth pressure, 34 gaps and 34 unprojected reaction forces, ordered from free end to clamp. A strike crosses from zero tip reaction to positive. Last touch finds a positive reading followed by zero in this exposure. A held load at either boundary does not count as a crossing. The beam uses a midpoint gap and an end-of-substep contact reaction. Their zero crossings can differ. The load bars scale with square root of force. The phase trace retains the latest 360 samples where available.

The ruled surface interpolates the solved sections, with thickness from nine transverse readings per half-section. The strain estimate is centreline curvature times half the centre thickness. Its colour is extended across the width and assigned to the interval immediately toward the tip. It does not resolve torsion. The fixed end uses the reflected ghost, and there is no tip strain readout. The fourfold gap scale affects only the drawing.

Relief projects the signed exterior pressure samples as height with the same inverse hyperbolic sine scale as the flat map. Height is a display scale, not air displacement. The cursor reads the individual sources and their signed sum. The spectrum labels multiples of measured inlet periodicity. Its optional Q = 6 bandpass is in the listening path only while selected. Switching views removes it. The graphs and raw microphone buffers never run through it.

### Catch the instant of release

Open Reed microscope, select High A, then choose Last touch. A pink bar at the free end means the facing is still pushing against the blade. Advance one sample. The bar is gone. The warm instrument releases three times during this 90 ms capture. The first release after the centre has its last contact at frame 1,061,516. Compare First breath. The tip comes within about 1.45 µm of the facing in that exposure but stays clear. The clarinet can sing without the tip striking the mouthpiece. Hear the phrase uses the selected microphone at normal speed. The strip shows peak absolute pressure in the left or mono channel on a square root scale up to 20 Pa. Gold marks the 90 ms capture against the output clock. Propagation delays remain in the sound.

## Follow a reattack

Choose the Power lesson and go forward one touch. At 47.020 s on the warm instrument the tongue force has just become nonzero. The first contact on this repeat comes before the scored attack at 47.050 s. Step by one probe, or follow at 1/200 speed. The four graphs span the same 24 ms. The right-hand plots end at the cursor. Contact navigation reads the first nonzero sample of each continuous tongue loading from the solver. It locates all 29 gestures even though some are too light to stop oscillation.

Call the mouth and inlet pressures P and B, the jet flow Q and the signed swept volume rate S. The player supplies P(Q+S). The bore receives B(Q+S), the jet (P−B)Q and the reed (P−B)S. Blue marks a reversal. At the touch the instantaneous bore power is −41.22 mW. Advance four probes, just two thirds of a millisecond. It has swung to +104.13 mW. Choose the 24 ms mean at that same point and it reads +48.25 mW. The column gives energy back for part of the cycle while receiving energy overall. Averaging the pressure and the flow separately would lose their correlation. Each plotted power comes from a simultaneous pair of readings before averaging.

For work and for the 1 and 24 ms means the solver records all 48,000 pressure times flow products per second, averaged in blocks of eight. The display includes the block starting at the cursor. Instant shows just its first sample. The warm take gives 14.6336 J at the mouth, 2.2867 J at the inlet, 11.8816 J into the jet and 0.4652 J into the reed. The integral includes 3,955,200 audio samples. It does not resolve the three internal substeps individually. This is a work estimate at a single interface. The six shorter windows also check the reed term against the independent pressure force and effective area.

## Checks and listening

- G0/G1/G3/G5 tests cover the opening fifth, silence, wrong octave, two different lead-ins to one note, colder gas, sample-clock articulation, replay and mismatched parents.
- Warm, dry and hollow gold cover 75 events in 801 overlapping 100 ms windows per receiver at the side and both stereo capsules. The check searches a broad harmonic range and requires agreement within 50 cents. It skips breaths, attacks and releases below 1620 Pa. The warm performance must also stay within 5 cents at the median, 10 at the 90th percentile and 25 at worst. At both capsules the measured absolute errors are 1.98, 5.10 and 14.41 cents respectively, using a 1 Hz frequency grid. Of 801 windows, 780 on the left and 779 on the right fall within 10 cents, up from 288 and 292 with a single resting posture. These overlap and exclude transitions. The sealed take intentionally departs from the score. The opening is identical before the vent command and the next period grows by about a factor of three. An independent replay through the alloy engine with the material change disabled checks all 15 warm source arrays, including all 25 outlets.
- For each take, 5,036 frames match the trace and full-rate outlet samples. Over the six warm excerpts, sampled mouth work was 38.602 mJ, of which 4.873 mJ crossed into the bore, 32.952 mJ went into the jet and 0.778 mJ into the reed. The reverse-sign control fails. This checks sampled interface work only. It does not close a complete energy budget for the column and radiated field.
- Greater jaw relief let a second oscillation through at the high A. Staggering key groups led to a short squeal on the return at 10.63 s. An Ee tract at the crests changed register on the first climb. The curved portato touches and earlier final breath support kept the repeated notes connected.
- Backing off during the final descent let the preceding pitch dominate both room microphones at 68.81 s. Holding air through the descent kept the landing clear. Too much lip motion at the crest left the dry reed at 854 Hz. Moving the jaw peak early fixed it in dry air but the hollow blade fell to 309 Hz. The delayed 14 µm inflection from that trial now enters the smaller expressive term above.
- One fixed lip setting per fingering still left a third partial dominant in the left microphone around 2.875 s. The pressure-dependent settings let the player sustain the opening fifth. Moving the lip support to 10 mm made the opening F♯ more sensitive to breath pressure, so the player retained the original support.
- The full performance and passages at 2, 18, 42, 54, 65 and 72 s were compared by ear with the previous render and Granero recording. The crescendos and softer repeats informed the choice. The exposed transitions still have a hard edge, especially on the descent around 69 s. Listen also for the lower sound just before the re-entry at 46 s. The recording has a wider swell and more colour on the long high notes. The model omits inhalation and key impacts. Pitch checks do not establish realism.

## Reproduce from the repository root

Use a new external directory for each run. These are development tools. The solver is the same Rust WebAssembly module used by the live laboratory. Python with NumPy and SciPy is used only for offline propagation and checks. The build requires the sibling FrankenThreeD checkout and the Instrument Lab's installed JS dependencies.

```sh
A=apps/instrument-lab
D=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=3 GOMAXPROCS=2
timeout 960 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm"
timeout 960 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/dry" 103064584
timeout 960 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm/sealed" 103064576 sealed
timeout 960 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm/cell" 3324290048
timeout 960 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm/plate" 1176806400
timeout 960 node --v8-pool-size=2 "$A/tools/tosca.mjs" "$D/warm/foil" 2250548224
for take in "$D/warm" "$D/dry" "$D/warm/sealed" "$D/warm/cell" "$D/warm/plate" "$D/warm/foil"; do
  timeout 220 python3 -B "$A/tools/tosca_room.py" "$take" salon
done
timeout 1000 python3 -B "$A/tests/tosca_take.py" "$D/warm" "$D/dry" "$D/warm/sealed" "$D/warm/cell" "$D/warm/plate" "$D/warm/foil"
timeout 215 node --test --test-concurrency=1 "$A/tests/clarinet-live.test.mjs" "$A/tests/tosca.test.mjs"
timeout 1500 node "$A/tools/tosca-build.mjs" "$D/warm" "$D/dry" "$D/site"
timeout 1800 python3 -m http.server --bind 127.0.0.1 --directory "$D/site" 8090
```

The builder pins all six renders. A different module, numerical platform or room calculation can produce a refusal and requires fresh listening before changing the pins. Use a fresh staging destination. For an Explorer build, supply `--tosca "$D/warm" "$D/dry"` to `apps/instrument-explorer/tools/publish.py`. Without the two inputs the build omits this optional studio.
