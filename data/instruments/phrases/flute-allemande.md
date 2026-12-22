# Bach, BWV 1013 · I. Allemande for solo flute

Open the built `Allemande.html` beside its `local/` directory or serve
the output folder on localhost and open `index.html`. Add `?gold=1` to
start in gold. Choose **Concert view** for a guided pass
through the piece. Escape returns to the lab. All sound comes from offline
solutions. The browser plays the original lossless tracks at unity.

## Five ways in

1. **One fingering, two notes** starts a separate experiment. Listen to
   the two 1.5 s holds, then the uninterrupted sweep. The 16 key openings,
   jet length, height, span, aim and 700 Pa pressure are identical during
   the holds. Approached from below the mouth flow peaks near 439 Hz.
   Approached from above it peaks near 880 Hz. Find the extra pressure
   minimum about 155 mm down the tube. Only the history distinguishes
   these two playing conditions. Frequencies come from 80 ms Hann
   windows of mouth flow every 100 ms. Zero padding gives 1 Hz bins.
   Try **Move lips back**. At 11 s the gap grows from 5.60 to 5.85 mm
   over 400 ms. The upper mode gives way to the lower one even though
   the keys and supply pressure stay put. Compare the time of the
   movement with the time the register changes.
2. Click **Jet split** or select a note on the staff and open **Jet**.
   If the music is playing, choose **Slow motion**.
   Freeze the motion and advance one sample at a time. The disturbance
   at the exit and the disturbance at the edge can have opposite signs.
   Compare the integrated fraction above the edge with the signed mouth
   flow. In **Power**, follow the alternating work and the mean over
   that capture. Positive net delivery into the bore sustains the tone.
   Use **Next split** in Jet to go straight to the first tick on the
   other side of the edge. Try one tick back, then **Hear note**.
   A crossing is of the jet centre. Air can flow on both sides at once.
3. At the long E in bar 19 select **Radiation**, then click a ridge.
   Compare the signed contributions at the same instant. Large terms can
   nearly cancel. **Flat map** keeps the same point and shows the terms
   individually on a wide screen. Pick a vent or isolate the mouth.
   Play to hear the same passage with reflections. Switch to cold air to
   hear a complete new solve under identical gestures. **Direct** keeps
   both stereo capsules where they are and excludes every reflected path.
4. Try **What if the entire flute were made of 14K gold?** while playing.
   Compare a loop in the low register, then the last note. **Compare walls**
   puts both flutes on the same scale. Select cover 4 and **Find peak
   flexure**. The vertical line above locates that vent on the tube.
   **3D covers** shows both metals at this instant. Sight across the
   rims, then use **Wall traces** to compare the mean displacements.
   Switch metals at the frozen instant. An open vent transfers no pressure
   to its cover in this model. The foot stays open throughout.
5. Choose **Two voices, one player** and play the opening. In **Player**,
   follow the first arc over A–G♯–A. Watch the pressure as the
   fingers change notes, then listen for the low A. Choose **Hear repeat**.
   The first C gets a brush, the returning C a full stop. Try the turn yourself
   in [the playable flute](https://frankensim.org/flute/play/). In **High**,
   tap **G T G** close together in **Legato**, then try **Tongued**.

For a close look, go back to **Flute**. Choose **Mouth**, then
**Next stroke**. At contact the reservoir behind the tongue can stay
pressurised while the air at the lips runs out. Choose **Release** to
find the first millisecond when the jet flows again. Compare the two
pressures and choose **Hear stroke** to listen without losing your place.
**Lips** follows the sheet to the blowing edge. **Lungs** changes the
same controls to **Next breath** and **Hear breath**. Follow the change
in diaphragm height and the two air volumes through the intake. Switch
back to **Lips**. The player draws air through the open corners of the
mouth while keeping the central slit narrow.

## Playing from a controller

Open [Play the flute](https://frankensim.org/flute/play/). Allow access
with **MIDI**. If already allowed, click **Enable MIDI sound** or play
a key to start audio. A prior grant opens all connected inputs without
a prompt. You can play with keys or touch even if MIDI is unavailable.
Hold A5 on a controller, press G sharp and lift that finger. In Auto the
player connects the three notes on one breath. In Tongued you hear the
two new attacks. Escape releases every key.

These live mappings are **uncalibrated** playing choices. The MIDI 1.0
and MPE messages describe gestures. They never set a frequency or scale
the sound leaving the instrument.

| Input | Movement of the player |
| --- | --- |
| Note on, 59–96 (B3–C7) | Choose the fingering and lip targets. The last press wins, including touch and typing. Return to the most recent held finger on release. Repeat the same note to tongue it. |
| Velocity, CC 2/34 breath | Velocity asks for 86–110% support. A breath controller takes over that range and tapers the pressure to zero in the lowest eighth of its travel. Below 65% of full strike speed the tongue progressively lightens, even under breath control. |
| Channel or key pressure, CC 11/43 expression, CC 67 soft | Pressure adds up to eight percentage points to support. Expression can take off 16 points and the soft pedal 12. Keep the resulting support between 86% and 110% before the breath taper. Pressure in pascals scales with the square of the speed request. |
| CC 1/33 modulation | Depth of the player’s pulse in pressure, lip reach and jet aim. |
| Pitch bend, RPN 0 | Shorten the lip-to-edge distance for upward travel, lengthen it for downward travel. Use tanh of half the bend in semitones. The limits are 4.3% below B♭4 and 6.5% above that boundary, including B♭4. The resulting bend can be just a few cents. |
| CC 74, MPE slide | Shift the aim by up to 14% of slot height to change how much of the jet falls on each side of the edge. |
| CC 68 legato | In Auto let a gap up to 60 ms and an interval up to a fifth share the breath. Tongued overrides the pedal. Repetitions still take a new consonant. |
| CC 92 tremolo | Zero stops the repeated consonants. A positive value requests 2 + 6 × value/127 strokes per second. The strongest request from the member, zone and attached pedals wins. Each stroke moves the blade of the tongue while the fingers stay down. |
| Note off, CC 64 sustain, CC 66 sostenuto | A fast release asks for a 24 ms withdrawal, a slow one 44 ms. The blade approaches the ridge in the first 55% of that time. Half-pedal travel progressively slows the gesture. From 64 upwards sustain holds the fingering. Sostenuto catches just the keys held as the pedal goes down. |
| CC 120, 123, 121 | The first two clear the channel’s keys, even under the pedal. On a zone manager they also clear that zone’s members. The third releases the channel’s pedals and returns controls to rest. |

CC pairs use 14 bits when the fine value arrives. RPN 6 configures the
MPE zones. The default lower zone uses channel 1 for common gestures
and channels 2–16 for individual notes, with bend ranges of 2 and 48
semitones respectively. A separate pedalboard or breath box can supply
controls until it starts sending notes of its own. On disconnect the
player lets go of that input’s keys and pedals. A player with only a
breath controller can finger notes on the screen or typing keys. Those
keys take the most recent CC 2, reverting to the preceding controller
on unplug. A MIDI note keeps its own channel and zone.

On the screen and typing keyboard, **Hold note** keeps one local
fingering until another press or a release. **Escape** also drops
the hold. **Shape a note** gives a player without a controller the
same lip reach and aim ranges. The percentages refer to the current
lip-to-edge distance and slot height. These adjustments add to the
controller requests within the same limits. The air control multiplies
the requested jet speed from zero to one before the pressure solve.
Release sets the local withdrawal from 24 to 44 ms. Compare pressing the
same key twice with and without **Soft tongue · da**. This changes the
movement of the tongue even on a typing keyboard.

**Foot**, **Low**, **High** and **Top** start on B3, D4, D5 and C6.
Use the brackets to change rows. In **Foot** try A S E. The right
little finger moves from the B roller to C and C♯. In **Top** try
U J K. The middle finger reaches for the D trill lever on B♭6, the
ring finger takes the D♯ trill lever on B6 and the little finger
closes just the B cup for C7. The
[key diagram](https://www.wfg.woodwind.org/flute/fl_fing.html),
[first octave](https://www.wfg.woodwind.org/flute/fl_bas_1.html) and
[third octave](https://www.wfg.woodwind.org/flute/fl_bas_3.html)
in the Woodwind Fingering Guide describe these positions.

The finger unloads before crossing. The normal motion uses the same
muscle, tendon, joint and pad at both ends. Lateral motion follows
a bounded path between touchpieces, with estimated spacings of
14 mm to the trill levers and 10 mm along the foot. The tongue
waits for the new contact. On a C7 from rest that can take about
100 ms. These are estimated movements on this layout. The extended
registers use an extrapolation of the player's pressure and reach.
Below D4 the player slows the jet at fixed reach. Above A6 the player
shortens the reach and reduces the opening at fixed pressure.
The air column determines whether the desired mode speaks.

Try **Hold note**, G, **Mouth**, then hold **V** or **Tongue**. The
tongue presses against the ridge behind the upper teeth. Watch the
pressure fall in front of the tongue and persist behind it. Let go
and listen to the new attack. With **Soft tongue** a narrow air path
remains. **Repeat** uses the same gesture on the audio clock, up to
eight times per second. A manual stroke or an intake interrupts it.
The declared minimum gesture is 18 ms, followed by an 8 ms release.
For a brush the peak activation increases from 0.978 to 0.9867 as
the lip slot narrows up the scale. A longer brush relaxes over 18 ms
so the weak stream has less time to start a lower mode.

At each 1 ms knot, a repeated key allows 17–20 ms to interrupt the
oscillation. Blade activation falls from 1 (0.978 for the lightest
brush) to 0.63 over 8–13 ms. A wide jump still requires a firm seal.
The player eases in support over 58–181 ms after preparation, applying
1.68 times the fractional change below neutral. The pressure request
scales with the square of this factor. The slot widens a little more
at forte. The bend takes effect from 112 to 207 ms, with accompanying
jet-speed excursions up to 1.9% below B♭4, 5.6% below D5 and 9% higher
up. These are playing choices. The actual gap, pressure and pitch
depend on the player's state, previous notes and acoustic feedback.

In the Flute or Keys view, **Hands** and **Anatomy** follow that same
mechanism. The recital replays the ten lever histories at 1 kHz and
checks the resulting 21 control channels against the take before
attaching the trace. The two metals and both air states use the same
player. The fixed-fingering study has no moving hand. The keyboard
reads the lever state directly from the running Wasm player. The same
clock carries the pressure, gap, tongue contact, jaw angle, breathing
flows, lung volumes, diaphragm excursion and lip compression. A
section through the median plane shows half of the mouth. Colours
and surface contours are illustrations. The sheet is drawn inclined
33° to the plate, an orientation estimate informed by the mechanical
D5 configuration in [Yoshikawa, Sakamoto and Bamberger, §2](https://dael.euracoustics.org/confs/acoustics2008/data/fa2005-budapest/paper/424-0.pdf#page=1).
The solve supplies the path length, opening, offset and motion along it.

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
| Largest sampled radial displacement (nm, warm) | 2.02 | 2.08 |
| Largest sampled mean cover flexure (nm, warm) | 17.17 | 17.89 |
| Stereo pressure standard deviation (Pa, warm gallery) | 0.089490757 | 0.089452495 |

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

As a pad leaves its seat, the stream has to turn and run under the pad.
For each vent of radius b, an exposed fraction F describes a side gap
of height Fb/2 by equal area. The moving disk in `fs-duct` adds the
excess acoustic length over the fully open position (Dalmont and
Nederveen, Eq. 48). Newly entrained air starts at rest. A seated
pad seals the branch. The common 8.52 mm face radius approximates
the largest cup, including 0.82 mm overhang. The rolled seat is
0.45 mm wide. Both dimensions are estimates. This change particularly
affects the first instant of the F pad lift on the way from E6 to C6.

The tube, upstream stub, blind end, chimneys and sixteen covers share
the stock. All visible fittings change finish. The model prescribes key
travel and ideal seals. It omits feedback of key loads, frame bending,
direct radiation by the walls, plasticity and failure. The largest
sampled hoop or cover-edge stress in warm gold was 0.156 MPa rounded up,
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
  The authored `flute-allemande-clock.tsv` reads his timing to 10 ms,
  including separate repeat timing and places to breathe. Ambiguous
  boundaries are editorial. There is no sound, frequency curve, level
  envelope or timbre from the recording in the player.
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
  48 ms lip transitions, tongue, air pulses, lip aim, breaths,
  phrase arches and tempo map are performance choices. The pressure
  fluctuation for the long holds uses Vauthrin Fig. 8.10. In both
  players the three developed A5 cycles run between descending zero
  crossings at 464.07 and 1051.76 ms. Their equivalent sinusoidal
  amplitude is 35.91 Pa. The live wheel sets a fractional pressure
  excursion of up to 10% times this normalized trace. The associated
  reach and angle changes are hypotheses. The recorded flautists and
  instruments differ. The score sets the pitch objective for the player.
  Stronger support for 94 ms at the register crossing, a 6 ms tongue
  release into E5 from below (3 ms on a quick wide leap) and a forward
  lip motion for the last A were rehearsed against register capture. Each audio
  sample interpolates the gestures from 1 ms knots.
  Across a breath the player shapes one longer arc. Above C5 after the attack,
  pressure moves partway towards the measured scale. Lip dimensions
  scale with the square root of pressure to preserve flight time and
  aspect ratio. The weighting and attack holds are performance choices.
  On large drops to bottom D the player keeps the long reach, eases
  jet speed by up to 9% and reduces the opening dimensions and offset
  by up to 18%. Shortening the reach excited a whistle near 1,770 Hz
  in the continuous take even when a short trial sounded the low D.
  On leaps up to E6 the extra advance is 4% from C6 and 8% on wider
  leaps. It releases within 110 ms.
  The rehearsal below describes the subsequent support of the bass and
  the timing of the larger leaps. The bore is the same in every rehearsal.
- Each phrase has a pattern of crisp tongue, light tongue and slur.
  Interval, position, register, length and repeat modify the release.
  A 43 Hz D4 pressure trace supplies the running fluctuations about
  its median. The player varies reach and pressure together to retain
  transit time, brings the lips forward for high D and E, and releases
  the last A with a turn away from the edge. The player crosses between
  descending zeroes of the long pressure gesture during the fermata.
  In the two cadences the F♯ air setting continues while vents 9 and 12
  open and close five and three times respectively. These are additional
  key movements within a written note. No pad percussion is added.
- The recital and keyboard share `tools/player/touch.rs`. In the recital
  `tools/key_touch.rs` runs once on the continuous gesture before the
  acoustic solve. It starts recruitment 20 ms before the note, 25 ms on
  quick climbs from the bass to E5, with further anticipation by phrase.
  Individual press commands lag by 0–4 ms and releases by 4–9 ms. Live
  input skips this scheduling and runs the same mechanical steps in Wasm.
- A B♭ need not cost a new left thumb roll every time. The linked cup
  can also close under the left middle or right index finger. The
  recital searches the two thumb positions between required rolls.
  Minimise travel first and holding time second. Keeping the roll saves
  two strokes if the intervening fingerings keep the main thumb down
  and that cup shut. An open cup or a lifted thumb breaks the run.
  Compare [Herszbaum on the three B♭ fingerings](https://www.herszbaum.com/index.php/blog/131-the-3-b-flat-fingerings).
  Live gestures have no lookahead. The player has no independent
  right-hand B♭ lever and makes no claim to solve every alternate
  fingering.
- Each finger flexes around a curved resting pose. The three phalanges
  contribute inertia and leverage about the knuckle and two finger joints.
  Their angles move in a fixed ratio. The index lengths and flexor and
  extensor moment arms follow [Pollard & Gilbert, figures 8–9](https://graphics.cs.cmu.edu/nsp/papers/icra02.hands.pdf#page=7).
  Other sizes, masses, posture and the two-link thumb are approximations.
  The left thumb also rocks onto the B♭ lever. The right thumb is a fixed
  support. The shared hand view reconstructs the chains between fixed
  knuckles and the moving contact points using the adult link lengths
  in `data/anatomy/human/hand.json`. It checks reach and keeps the
  nails short on both hands. The resistance and tension come from the
  reduced flexion model. The distribution of bend over the visible
  joints and the arm positions are illustrative. Compare the grip with
  [Collins on hand positions](https://collins.co.uk/blogs/collins-schools/how-to-teach-flute-technique-2-hand-positions)
  and this [playing photograph](https://www.udk-berlin.de/public/1_zentral/Bilder/Fakultaet_3/Julius-Stern-Institut/Querfloete_Finger.jpg).
  The drawing does not determine fingering or infer a motion capture
  of the recorded performer.
- At 4 kHz, `fs-control` muscle activation changes the pull of two elastic
  tendons against passive ligament torque. Compressed pulp has an elastic
  and a relaxing component. Skin adds a cubic restoring force. Contact
  ends when the force would become tensile. [Finger pad compression
  experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC5332579/) motivate
  nonlinear contact. The tissue law, coefficients, 0.3 mm clearance,
  3 mm stroke, key inertia, damping and inelastic stops are assumptions.
  The B♭, split E and F♯ linkages combine strokes without reflecting the
  extra loads back to the digits.
- Activation time and spring preload are fitted to the press and return
  times in [Almeida et al., Table I](https://newt.phys.unsw.edu.au/jw/reprints/AlmeidaetalJASA09.pdf#page=6).
  The effective time is 2.5 times the interval between 30% and 70%
  travel. The left little finger uses the right as a proxy. These data
  constrain timing. They do not identify the forces or tissue properties.
- The lips track jet length, half-height, half-width and centre at 1 kHz.
  Assumed speed ceilings are 0.32, 0.065, 0.20 and 0.075 m/s respectively.
  Acceleration limits are 60, 12, 38 and 15 m/s². Each coordinate reserves
  room to brake before its travel limit. This is a kinematic constraint.
  We have no measurement of Pahud’s individual finger forces or lip paths.
- In the recital, the integral of the Bickley jet at an assumed supply
  density of 1.18 kg/m³ draws from the two lung compartments of
  `fs-biomech`. The player starts 4 L above residual with a 5 L capacity.
  The 29 breaths vary with the available pause and the direction of
  the next leap. Peak inspiratory effort reaches 1.77 kPa. At the
  repeat the player takes two pulls within 920 ms. The jaw opens
  and the tongue lowers. Flow depends on the losses at the corners of
  the mouth, tongue and glottis and in the two bronchial paths. The
  player can carry a deficit across pauses. Insufficient reserve stops
  the run. Effort and timing are playing choices. Across this reading
  21.21 L enter and 23.22 L leave. The minimum reserve is 1.55 L.
- The fixed glottal area of 221 mm² comes from rapid inhalation in
  [Scheinherr et al., Table 3, M-all](https://orbi.uliege.be/bitstream/2268/312778/1/Scheinherr2015.pdf#page=7).
  The discharge coefficient of 0.65 is assumed. The velocity head of
  that flow drives a separate 44-cell acoustic tract. Story's 2008
  [ɑ] profile supplies the 170.72 mm length and the interior areas.
  Assume a pharynx at least as open as the glottis. Taper the last
  three cells to the two corners of the mouth at 0.105 radians of
  jaw opening, 239 mm² together. This acoustic outlet stays fixed.
  The respiratory calculation uses the moving gaps. A continuing
  impedance and Bernoulli loss load
  the upstream end. The flanged mouth radiates 8 mm upstream of the
  embouchure. It interacts with the flute through the exterior alone.
  Acoustic fluctuations do not feed back into the chest.
- The offline Rust tool composes the existing `fs-duct` moving-branch
  viscothermal solver, `fs-couple` Auvray jet law and turbulence source.
  One 128-cell bore, four substeps per sample, 48 kHz, seed 14. The jet
  senses transverse velocity across the exposed strip. Finite incidence
  replaces the small-angle slope by the transverse direction cosine.
  In the `transport` solve, the distance travelled in lip-to-edge spans
  accumulates as U Δt / W on every substep. The moving span is assumed
  to stretch uniformly. For each convection fraction γ the displacement
  at fractional station s uses the velocity from s/γ spans ago, linearly
  interpolated in distance. A slowing jet therefore keeps disturbances
  in order. Closing the tongue clears this history while the bore rings on.
  The distribution of convection speeds between 0.3 and 0.5 times jet
  speed is a hypothesis. The hyperbolic tangent is the integrated Bickley
  velocity profile across the edge, upstream of the mouth momentum balance.
  It acts on the displaced jet. The same uncovered strip, capped by the
  throat area, sets the loss at the vena contracta and the moving radiation
  load. The riser retains its physical area. The `lip` run uses the
  volume drive, with the span times reach as the source area. The
  optional momentum term and rigid face image are separate trials,
  excluded from this take. Both `transport` and the `footprint` control use a Stevens–Shadle
  speech turbulence law in the mouth balance. With b = 0.4 times the
  slot height it averages the incident speed across a strip of width
  2b centred on the edge. Integrating sech² over this strip lets the
  turbulence fall when the jet swings clear. Using the entire jet made
  the sound harsh. The inhalation source uses the mean Bernoulli flow
  at the narrowing. Transferring speech laws to both sites is an
  assumption. There is no measured broadband flute noise claim.
- The midpoint work balance checks pressure work from bore and jet against
  aperture inertia, radiation and separation. It covers the inlet only.
  No global passivity or spatial convergence claim. An ideal mixture at
  26.15 °C and dry air at 5 °C give different density, viscosity and
  sound speed throughout the column. The exterior stays at 20 °C.
- A 1.524 m free-field receiver provides a diagnostic. For listening,
  four cardioids face the lip plate on a 1.524 m arc. The stereo pair
  sits at 28° and 34° towards the foot, about 16 cm apart. This position
  better exposes the low vents in the running line. The two seats at
  ±45° are mono. The gallery sums specular images through order 50 in
  an assumed 11.6 × 16.7 × 7.8 m room. The source origin is (4.8, 4.6,
  1.56) m. Wall absorption, floor absorption and relative humidity are
  .12, .10 and .50. The wall admittance and atmospheric propagation
  come from `room_boundary.py`. The receiver axes reflect with their
  positions. Each path keeps its own fractional delay. Atmospheric loss
  and dispersion are shared in 2 m distance bins.
  The sources are the signed volume accelerations at the 18 flute
  outlets and the breathing aperture. Propagation is one way.
  **Direct** repeats the same observation at image order zero. At
  release the solver runs another 2.6 s for the room decay. Each PCM
  channel has 2 Pa full scale, unity gain, 16-bit lossless FLAC.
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
  timeout 1050 python3 tools/flute_allemande.py "$LAB/$1" --binary "$JET_PIPE" --metal "$2" ${3:+"$3"} &&
  timeout 600 python3 tools/flute_room.py "$LAB/$1" gallery "$LAB/$1-out"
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

For hosting, append `--web-only` to the build command with a fresh output
directory. It emits the relative paths of the public files as a JSON array
and skips the offline copies. The Explorer publisher accepts `--flute`
followed by the same six observer directories in the same order. It adds
the Allemande to the flute family and embeds the studio at
`/instrument-tests/#/f/flute/studio`.

A `STOP` file in the solve directory requests cancellation at the next
100 ms boundary. The G0, G1, G2, G3 and G5 Python cases exercise the compiled binary,
including a silent negative control, radiation delay, pitch, cooling,
two histories and bitwise replay. The standalone Cargo script imports
leaf files by path. Its `cargo -Zscript test` cannot compile the Auvray
module's parent-network tests outside `fs-couple`.

## What is measured on the page

Each solve binds the controls, device, capture schedule, ports and fields
by SHA-256. JET5 includes the material, shell motion, airway, axial flow,
jet histories, uncompressed PCM and FLAC
digests. The static build verifies every asset and the browser verifies
each binary before decoding it. The film camera and score follow audio
time. Motion of the camera and illustrative metalwork has no effect on
the pressure computation.

| View | Origin and limits |
| --- | --- |
| Flute and keys | Interpolated player controls and 16 actual vent positions. Mechanism and pad angles illustrate the commanded openings. At musical speed the selected vent carries the largest RMS flow among the vents in automatic mode. |
| Jet | Auvray growth and transport evaluated at 13 stations inside the solve, with the last checked against the labium probe. The transverse section shows the Bickley profile. The split fraction uses its integral. At musical speed the lines fan out from the lip slot to the minimum, midpoint and maximum of the recorded edge positions. The bar averages 80 fractions using the exposure's slot. **Show lip plate** restores the exterior. |
| Bore | Longitudinal section, height ×3. The same axial pressure colours the entire section at each station. Real time shows 129 RMS values over 8.33 ms. A capture uses 33 signed stations with linear interpolation between them. At the nearest station the power estimate is pressure times velocity times local area, positive towards the foot. **Pressure envelope** uses a separate radius proportional to the square root of pressure magnitude plus a fixed baseline. See Walls for actual displacement. |
| Radiation | The relief and flat map share 288 × 172 retarded monopole samples from signed aperture flows. The calculation omits wall and air losses and excludes a source closer than 23 mm. Grey means the required emission time precedes the window. The crosshair is a direct-field probe. It does not move a microphone in the recording. |
| Power | Five signed inlet work rates integrated over four solver substeps each. Aperture inertia and the radiation load can return stored energy. Separation dissipates energy. The bars average the current 400 audio intervals in playback or all 1,152 intervals in a capture. |
| Waves | Local forward and backward pressure estimates (p ± ρcu)/2. The maps show 8.33 ms RMS by direction in playback and signed pressure in a capture. Inspect an axial position in the space-time map. A taper or a branch complicates this local plane-wave interpretation. These are bore waves, not separately recorded sound tracks. |
| Player | Compare the phrasing of a repeated bar or find the next intake. The pressure and key movements are input gestures. Outward lip flow during inspiration comes from the separate airway. |
| Spectrum | 2,048-point Hann transforms of the selected decoded channel. Bin spacing is 23.44 Hz. L and R only change analysis. |
| Walls | Signed displacement at 33 bore stations and 16 key covers on the first sample of each exposure. Dashed silver and solid gold share an axis. The peak search uses those samples only. The 3D view multiplies mean cover flexure by the clamped plate shape 3(1 − ρ²)² from fs-duct, where ρ is distance from the centre divided by radius. Both plates magnify displacement by 100,000. |
| Air and listener switches | Four independent whole-piece runs, each through the same four microphone positions. Both register studies use warm air. |

All ten views read the same playback clock. The live Power and Waves
maps span one second. Radiation samples the direct field 30 times per
second. Each map uses 84 filtered flow differences per opening at
9.6 kHz with signed 8-bit square-root coding. These snapshots omit high
frequencies and cannot resolve the motion of individual wavefronts.
The explicit 24 ms close-ups retain the 48 kHz flow history.

The 120 Hz stream uses per-channel signed 16-bit scales. The live jet,
flow and drive graphs show 80 samples per exposure at 9.6 kHz. Fast
harmonics can alias. For every written attack and note centre we keep
24 ms at 48 kHz, or 1,152 instants. Jet retains 4,608 consecutive ticks
at each of the thirteen stations. Pressure and velocity at 33 bore
stations use the last substep of each audio interval. Pressure averages
the two adjacent times and velocity the neighbouring axial fluxes
divided by the local area. At the endpoints a single adjacent flux is
used. This reconstruction is approximate near steps and side branches.

Each close-up record has 143 channels. There are 33 pressures, 13 jet
displacements, five power terms, 18 signed flows, drive, turbulence,
33 axial velocities and the 39 intermediate jet displacements. Codes are
signed 8-bit square roots. The maximum absolute rounding error is less
than 0.79% of the peak of the group in that window. All four phases of
the jet share a scale. Timing an edge crossing to one saved tick does
not imply physical accuracy to 5.2 μs. Near tangency quantization alone
can move the apparent split. For controls the page interpolates 25
unquantized float32 knots just as the solver does. Slow motion runs at
1/250 speed with the sound paused. One step in Jet is a 192 kHz tick.
One step elsewhere is a 48 kHz sample.


## Reading the 3D views

At playing speed, a round-ended stem represents RMS volume flow.
Inside a capture, each arrow points with the signed volume flow.
The mouth and vents use the local vertical axis. The foot uses the
tube axis. Length follows a square root for visibility. The symbols sit
above the hardware and indicate port quantities. The solver does not
resolve exterior streamlines. White arrows along the bore show particle
velocity, which can point against the direction of acoustic power.

In Radiation the height above the display plane and the colour both
use the square root of absolute direct pressure, saturating at 0.6 Pa.
The plane is drawn 25 cm below the flute so the instrument stays visible.
The microphone position, sample delays and probe calculations stay in
the physical plane through the axis. The two bars sum positive and
negative terms separately, before colour mapping. Add their signed
readings to recover the probe pressure up to rounding.

In Jet the plate and chimney meet at a shared rim. A single face fills
the exposed wall in section. Where the two bounds narrow to the centre
trace, only the width of the drawn strokes changes. The recorded jet
coordinates and air split stay the same.

The scene uses the local FrankenThreeD WebGPU renderer and Cinematic preset.
Warm and cool strips in the HDR environment reflect along the bore and
rolled keys. One directional light casts shadows and three provide fill.
The chimney has a satin finish inside the polished plate. Changing the
metal reuses the meshes. The stage supersamples fine edges up to 2× per
axis. During playback the adaptive governor uses GPU timestamps when
available, targeting 22 ms per frame. Pausing restores full resolution.
**Refine still** asks the renderer to finish lighting the paused scene
and accumulate 16 samples. Camera motion or playback cancels that work.
Ordinary pauses have a shorter limit. The labelled WebGL fallback uses
the same geometry and field samples without the WebGPU refinement pass.

## Playback and cost

Keep `local/` with the 4.2 MiB double-click launcher. The hosted page uses
`index.html`, `assets/`, the six take directories and the licence files.
The local and web builds together use about 2.1 GiB. For the explorer
use `/instrument-tests/flute/?embed` and its family studio entry. The
same-origin frame resizes to the score and laboratory. Starting flute
playback stops a family clip, and starting a clip pauses the flute.
A direct link to `?gold=1` works outside an embed as well.

The default silver stereo FLAC and trace occupy 42,658,289 bytes together.
The browser verifies two trace parts (each at most 16 MiB) against the
whole digest. It fetches close-ups in compressed groups of 32 only when
needed. A movement has 64 pages of these, a study six. It caches three
traces, two decoded recordings and two pages per trace. It shares in-flight
requests and starts preparing the companion metal after startup except on
a coarse pointer or with Data Saver. The stage batches the fittings, uses
analytic normals on the moving bore and caps still refinement at 16
samples. The spectrum reuses adjacent columns. The two travelling-wave
images are computed once per open capture.

A switch schedules stop and start on the same audio clock 256 samples
ahead. While a replacement loads, the old player keeps going. No
crossfade is inserted. In a stereo Web Audio capture of the earlier
`2848e57afa` performance, gold began at sample 131,840 and silver returned at
260,096. Against the matching decoded FLAC samples over all 413,696
frames, the maximum difference was 9.90 × 10⁻⁶ of full scale at zero lag.

Local observations for `2848e57afa`, Apple M5 Ultra, headless Chrome with Metal WebGPU,
FrankenThreeD Cinematic, 2.2 s of browser animation callbacks per view.
Each column is one launch. The narrow case is a touch viewport at 2×
on the same Mac. Both start playback as soon as enabled and switch
metals six times and gases four times. Both use the standalone launcher
with 3D radiation enabled. The retained memory below follows collection.
Before collection V8 reported 637 and 875 MB respectively.

| Observation | 1440 × 960 | 390 × 844 |
| --- | ---: | ---: |
| Play enabled, ms | 510 | 521 |
| Stage ready, ms | 1,567 | 1,516 |
| Flute p95 callback interval, ms | 17.1 | 18.9 |
| Flute longest interval, ms | 37.6 | 19.5 |
| Spectrum p95 callback interval, ms | 17.0 | 19.0 |
| Field p95 callback interval, ms | 19.6 | 18.6 |
| Field longest interval, ms | 61.4 | 50.8 |
| First metal switch including two frames, ms | 67 | 264 |
| First gas switch including two frames, ms | 264 | 270 |
| V8 used heap plus backing store after collection, MB | 189 | 189 |

These observations measure browser callbacks. They cannot establish GPU
frame presentation time, physical phone performance, remote loading time
or total memory. Forcing WebGPU device loss in Chrome switched to the
labelled WebGL renderer and still allowed the next metal change. Chrome
and WebKit were exercised offline and the explorer on loopback.

## Listening and controls

### Earlier player and browser controls at `2848e57afa`

On 2026-12-19 the agent heard Pahud and two whole warm silver observer
versions in consecutive seven-second clips at native 48 kHz, left
channel at unity. Fixed comparisons included the previous player and
both warm metals. Listen to the first high reply at 17 s, the release
of low D around 36 s, the trills at 59 and 121 s, the intake at 184 s,
the little pips in the low changes at 203 s and the last high A.
The low responses carry farther at the foot-side pair. The late catch
breath still sounds hissy. The upper notes sound glassier than Pahud's,
and his sustained A pulses more freely. The metal changes are much
easier to see in the cover plot than to recognise by ear.

Rehearsal exposed a high precursor on the last A, register slips from C
into E, a missed breath and an overly bright high E. Earlier reach and
lip-height trials that supported D also lost low E. Moving the slot
forward on the upper launch, renewing pressure at the break and
restricting the extra focus to D6 and E6 kept the line together.
A second calculation with the new jet law exposed an upper note that
fell halfway through the register study. The chosen 5.60 mm reach keeps
both holds steady. Each produced 15 consecutive 80 ms measurements
about an octave apart in each metal before the retreat.

For a spectral diagnostic, take the last 60% of each written event,
starting 5 ms later for the gallery channels. Apply a Hann window and
use a power-of-two FFT of at least 16,384 samples, long enough for
the **whole** window. A fixed 16,384-point transform cut short the
fermata and other holds in an early diagnostic. Combine left and right
powers before selecting the peak. The table counts the strongest line
within 75 cents. The final column counts a target-region peak within
12 dB of the strongest line. Every denominator is 1,022.

| Run | Mouth flow | Left | Right | Stereo | Stereo within 12 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm silver | 1,020 | 987 | 999 | 1,002 | 1,022 |
| Warm 14K | 1,020 | 987 | 999 | 1,002 | 1,022 |
| Cold silver | 852 | 821 | 818 | 824 | 1,020 |
| Cold 14K | 852 | 821 | 819 | 823 | 1,020 |

Both warm mouth exceptions are the added upper turns on F♯. Median
mouth peaks on low D and E are about 39 and 23 cents flat. In cold air
the same player is deliberately left unadjusted. Listen for two E5s
around 69.35 and 127.89 s that fall about an octave. These counts say
nothing about brief attack errors, realism or listener preference.

Each movement has 10,520,640 stereo frames. All 24 FLAC tracks
including the studies were decoded and checked against their PCM
digests. The warm silver solve and subsequent observation were repeated
in full. All saved input and probe hashes and every output file matched.
The absolute inlet work residuals were 1.07 × 10⁻¹² J in warm silver and
1.74 × 10⁻¹² J in warm gold. They exclude the supply, tract, column and room.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `629244797abe358674c1888bd5f3c5c556333fbabccf0b28c0e9954eaa3808b9` |
| Warm 14K | `83f7b3a3b2e76fe6dadcf8502ed7b3c000261fc9953dfc92bef18ba3e2e84b6d` |
| Cold silver | `45c2ed157f72676ba76ba45b6967886fd3cbe2a59160cd258ebed7f9fef93f40` |
| Cold 14K | `7cc8c223edb9d9dac1a384b18b14f57e360b4c0ea6b6bccefd7822cee7dc1684` |

### Transport player at `d069a814d2`

The parent revision was `e2b0a7a6ebfae3f6b44ef0b28e7481c1729e05df`.
For the jet comparison, the same binary built at
`d069a814d27b99c06d567bfc2d48b65a082dd102` ran both laws against
the same seven seconds of warm silver controls. The transport probes
matched the first 29,568,000 bytes of the continuous run, across all
22 channels. These are SHA-256 digests of the raw little-endian floats.

| Seven-second control | SHA-256 |
| --- | --- |
| Player, both runs | `706314ef76852bdc6163d9b7a6d60b4bbcaa4bafd2f84756ef9bf082726f426f` |
| Ports, footprint | `7215065c301bcf61e47457b718cfd791c53d8537106a2c7ef076ae67c39820fd` |
| Ports, transport | `f98c3a2606fba3a7ef19787080d034fbc45dbc49b6ce1063b8d8eb3548610ee8` |

The four complete performances share one player trace. Each runs for
219.18 s. Applying the same spectral diagnostic as above to the 1,022
events in each performance gives the following counts.

| Run | Mouth flow | Left | Right | Stereo | Stereo within 12 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm silver | 1,018 | 990 | 1,008 | 1,005 | 1,021 |
| Warm 14K | 1,019 | 990 | 1,009 | 1,005 | 1,021 |
| Cold silver | 857 | 821 | 820 | 829 | 1,019 |
| Cold 14K | 858 | 821 | 820 | 829 | 1,019 |

The stronger competing line on warm silver B♭5 at 30.745 s is 678
cents above the target in mouth flow. The E4 at 68.065 s is thin on
both warm takes, with a dominant partial about two octaves high.
The other two warm mouth exceptions are the F♯ ornaments. The descent
to D4 at 204.305 s now sounds near 287 Hz. The final A still sounds
glassy and regular. The earlier warm takes had more dominant
target peaks. With the player unchanged in cold air, low D and E have
median mouth peaks 93 and 87 cents flat respectively.

All four absolute inlet work residuals were below 1.22 × 10⁻¹² J. The 24 decoded recordings, including
the two register studies, matched their PCM digests. These checks
do not establish perceptual equivalence to a recording.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `09e98f234c0cf091fd0f34cae9a1d4a656d7386283db6cb7d4d597e79651fe6e` |
| Warm 14K | `00b13880a2573220c602d78d2aba37295555ce0bf5a66c3bfed928f6363791c8` |
| Cold silver | `51b79723bcfa480507b366c418c37d5fc5677c28ced7c6ef230dd33ae2663997` |
| Cold 14K | `5d458a5e8126a6c22216aa56f01471e2f3db0b13f50017e2d27957b617f60a42` |

### Listening through the repeat at `2993735dbd`

Compare the two descents after the opening, then the last low answers
before the ascent. In Pahud's performance the bass carries across the
leaps. On the earlier silver take an upper partial all but hid the E4
at 68.065 s. Its target region was 23.8 dB below the strongest stereo
line. A second difference is easiest to hear in bar 39. There are two
quick catches of breath around the leaps. The player now releases B4
90 ms before the C6 at 186.875 s, keeping the other onsets in place.
The first catch lasts 190 ms. Limiting intake speed leaves some air to
replace on the next breath. These timings are an interpretation by ear.

The following gestures were rehearsed on the simulated flute. The
recording supplies no pressure, pitch correction or dynamic envelope.

* The tongue interrupts the air for the return from E6 to B♭5 with a
  35 ms lead. On short wide leaps into E5 the keys seat 5 ms earlier.
  Advancing the lip alone left the lower mode sounding at 108.315 s.
  On climbs of eight semitones or more to F5 the player brings the lips
  forward by 11% for the attack. Without this preparation the lower
  mode won at 69.855 s on the cold instrument.
* On drops of at least nine semitones into E4 or D5 within a breath,
  the hands and lips prepare 24 or 20 ms early respectively. On E4
  the stream starts gently through a wider, shallower slot. On D5
  the player centres the stream while the upper mode catches.
* From F5 through C♯6 the player eases jet speed and lip dimensions
  together by up to 17% after the attack. Below B♭4 the player waits
  15 ms, then builds support over 65 ms. Jet speed rises by up to 30%,
  slot height by 18%, and the lips move forward by up to 4% of the
  reach. More aggressive support flipped E4 and F4 up an octave.
* On the final high A, aim follows the independent pressure gesture
  through a slow roll. The player steadies the jet near release and
  ends the air over 110 ms. A deeper roll lost contact twice.

Start tests of the low D at 204.305 s from the preceding breath.
Starting a silent pipe during the F4 at 203.470 s excited a mode
about 3,100 cents high on that D. The browser always seeks within
the continuous solve. It never restarts the pipe at a seek point.

The Mutopia and TSV readers produced the same 219,181 player knots,
including the endpoint. Both metals at both temperatures used that one
trace. A seven-second replay matched the first 336,000 samples of the
warm silver solve across all 22 port channels.

| Input or replay | SHA-256 |
| --- | --- |
| Full controls | `90f105317d4ca1d9f01095f0ecc162bb1726e47f16a9f74895bfdff12960d004` |
| First seven seconds of ports | `f100e645e85f820e121648c7d2f99b2a128127c0295eda97779b0a0f308f22b8` |

The same 75-cent test on the 1,022 events gives these counts.

| Run | Mouth flow | Left | Right | Stereo | Stereo within 12 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm silver | 1,020 | 996 | 1,012 | 1,011 | 1,022 |
| Warm 14K | 1,020 | 996 | 1,012 | 1,011 | 1,022 |
| Cold silver | 975 | 875 | 865 | 875 | 1,022 |
| Cold 14K | 975 | 875 | 864 | 875 | 1,022 |

The warm mouth exceptions are the two F♯–G ornaments. At the stereo
pair a harmonic or a preceding note can dominate even with the correct
register at the mouth. At 12.905 s the fourth harmonic of C5 now leads
by 0.2 dB on silver. The E4 at 68.065 s now leads in its own right.
For a finer look at bass intonation, zero-pad the same mouth windows to
131,072 points for both the previous release and this one. The median
D4 moved from 35 to 19 cents below equal temperament and E4 from 29
to 15 cents below. These are differences from A440, independent of
Pahud's tuning. The column cools without player compensation in the
cold-air experiment. Its lower pitch is audible.

The absolute inlet work residual was below 2.5 × 10⁻¹³ J for every
movement in that release. All 24 tracks decoded to their declared
PCM hashes.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `11376b25896be16da8f8e4580bb4205b42e9a1694254b2656fb8cfb77fa23594` |
| Warm 14K | `ad80109d82093f25d2237358fce1b78d6288421e4d715c7c5e3bf61a7cc9eeba` |
| Cold silver | `a9b594cd7a16889b6f94de37b57890e850c86bb109c0bf0848dd48bce53a21b5` |
| Cold 14K | `d992a07c59b2885d4f349bb3b3354c464bc58931408bc4c5a7356016825baf0f` |

### Hearing the start of each note

The previous check discarded the first 40% of each note. A low note
could arrive late, even start an octave high, and pass. Compare the E4
at 9.435 s to Pahud's first descent. Between 30 and 100 ms its component
at the written frequency in the mouth flow was 25.5 dB weaker than
in the 70 ms ending 15 ms before release. At 11.385 s the D5 difference
was 17.9 dB. The register tests now check the attack as well as the
body, including the F4 after the intake at 20.555 s.

For a separate listening check, slide a 64 ms Hann window in 10 ms
steps over both gallery microphones. Take the largest summed power
in each semitone from 230 to 2,200 Hz with a 16,384-point transform.
Listen again wherever another band beats the written note by over
7 dB for more than 46% of the frames after the first 25 ms. This
flags six entries on the earlier warm silver take at 9.435, 11.385,
172.355, 203.885, 207.845 and 209.995 s. A harmonic can also trigger
this check, including in the recording. Listen to the interval and
inspect the signed mouth flow before calling it a missed note.

The revised player prepares the hands and lip opening together on
leaps. The tongue releases a broad, shallow jet into the long tube
after a breath. On short climbs to E5 the player moves forward only
partway, between the lower and higher competing modes. A more centred
jet softens repeated C5s. A light tongue separates the high arpeggios
while the player keeps air moving across the vented D and E flat.
In each ending, G now takes time from the preceding C and the taps
get shorter. The return has two fewer taps. These are interpretive
changes to the inputs. The written pitches, solver, microphones and
pressure scale stay fixed.

### Resolving the phrase before the breath at `31223e2680`

The earlier player sometimes broke a phrase one note early. In bar 9
listen for the F resolving to E around 26.4 s and again at 88.2 s.
Pahud plays the E before taking air. Both passes now end on E there
and on D♯ in bar 15. The second pass through bar 13 ends the breath
group on C. The same correction puts the intake after G♯ in bars
34 and 42 and after C in bar 41. The return through bar 18 gives
G an extra 40 ms before F♯.

An independent melody comparison on the first gallery channel and
the recording (MIDI 60–96) paired 968 of 1,030 detected reference
notes. The detector reported 36 missing notes and 13 octave changes.
For example, it labelled the three F♯5s at 146.835, 148.305 and
149.355 s an octave low. The strongest stereo peak in each note
is at F♯5 on both recordings. The detector also split the sustained
final A into several events. Listen to the flagged passages with
the recording before interpreting the counts.

On warm silver the early E4 and D5 differences are now 3.9 and
11.1 dB. Neither warm recording triggers the sliding-window check.
Listen for the two short E5s after C5 in the repeat, especially at
67.595 s. Giving the E up to 20 ms from the preceding C lets it
speak before the next leap. The final E4 entrance moves to 209.925 s.
The 75-cent test on the body of each note gives these results.

| Run | Mouth flow | Left | Right | Stereo | Stereo within 12 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm silver | 1,022 | 998 | 996 | 1,010 | 1,022 |
| Warm 14K | 1,022 | 998 | 995 | 1,010 | 1,022 |
| Cold silver | 920 | 802 | 854 | 837 | 1,021 |
| Cold 14K | 919 | 802 | 854 | 837 | 1,021 |

The uncompensated cold experiment shifts the median mouth peak to
62 cents below the written pitch. The sliding-window check flags
140.535, 142.555 and 204.305 s on both cold takes. The counts describe
spectral peaks. They cannot establish resemblance to Pahud.

Both score readers produced the same 1,022 events. The four runs used
the same 219,181 control samples. A second warm silver run reproduced
the first 1,536,000 frames across all 22 channels byte for byte.

| Input or replay | SHA-256 |
| --- | --- |
| Full controls | `20b7b5669e3c59f6fd9fa302836f03c55fdd4018d4395e5dfecf35471263c503` |
| First 32 seconds of ports | `eaed06cd4d34868d4b1854b84e063612eeb30e18510098ac443be18afb18f301` |

The absolute inlet work residual was below 2.4 × 10⁻¹³ J for every
movement. All 24 FLAC tracks including the studies decoded to their
declared PCM hashes. There is no gain matching, filtering or correction
of the recorded performances. The room and the microphone positions
are unchanged.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `68b4b949925aee50b4f00b2d8aa32d10a83c2f8521ede2173dece16df3a70b01` |
| Warm 14K | `13e3370f22458402a2c03d3e0ef32213d4413f04f3f5b704be1c1b6e5e24db12` |
| Cold silver | `b18ebcc13e21a995af890613e1e56c09390d63eea493c79613d80a352668643a` |
| Cold 14K | `52740e30322fba3f89eb3592f302fd64171f233a2aed5b10d557eb183a4d70ac` |

### Timing the sounding line at `0d4526ba34`

The score gives a beat to aim for. A key change, a release of the tongue
and a clear note at the listener are three different events. The previous
player started every change 25 ms before the beat. For example, when E5
spoke late and the following F5 spoke promptly, both notes passed the pitch
check but the E sounded rushed.

* Listen at 24, 66, 99 and 188 s. Let the E run another 30 ms before
  opening F. Coming down from F♯ or higher, prepare the E 22 ms earlier,
  or 45 ms earlier coming out of the two turns. The other leads depend
  on fingering, the preceding note and whether the player just inhaled.
  Allow up to 78 ms extra on bottom D.
* Read each pass separately. End a syllable with a lift, a firm tongue,
  a brush or a join. The first three normally begin 76, 46 or 25 ms
  before the next release. Limit the time taken from quick notes.
  A second pressure dip used to interrupt even a written join. Only the
  tongue now makes that closure. Lip motion still shapes each departure.
* Hear the catches after D♯5 in bar 13 on the first pass, after D♯5
  in bar 17 and after B4 in bar 18 on both passes. The gaps are 110,
  170/180 and 120/140 ms. The pickups in bars 26 and 29 wait for the
  intake. The two breaks into and within bar 39 last 240 and 90 ms.
* In bars 34 and 46 the upper note could cover the attack below. On
  large drops to G♯4 and E5, open the slot 18% wider and 18% shallower
  and reduce the offset by 70% at the peak of the gesture.
* Narrow the slot briefly by 14% entering vented D5 and D♯5. Bring the
  lips forward by 2.5% on the E4 to G5 leap before the low D at 204 s.
  A larger advance jumped register in the cold run. The same player
  commands drive all four solves.

These timings and gestures are interpretations from listening and
rehearsal. The 735 written notes, additional 287 notes on the repeat,
jet and bore equations, gallery, microphones and 2 Pa full scale are
unchanged. No audio edits, time stretches or added attacks.

I compared the old release and six complete warm silver performances
with Pahud, in consecutive 14 s passages, reference first, without
level adjustment. To check the pulse, measure the rise in the first
four partials around each written attack on the stereo mean (60 ms
Hann, 5 ms steps, 30 ms difference, downweight partials shared with
the previous note). Use the same reference landmarks for both takes.
Keep rises above 0.28 of the local scale and within 90 ms of the
nominal 30 ms delay on the original clock. This leaves 982 attacks
and 943 adjacent pairs. No stretching or aligning individual notes.

| Timing against Pahud | Previous | Revised |
| --- | ---: | ---: |
| Mean absolute error in the interval between attacks | 35.05 ms | 27.42 ms |
| Intervals off by at least 60 ms, out of 943 | 174 | 90 |
| Attacks at least 50 ms late, out of 982 | 171 | 33 |
| Attacks at least 50 ms early, out of 982 | 13 | 27 |

These are estimates on the recording used for rehearsal. The separate
single-channel melody comparison paired 958 of 1,030 detections, down
from 968. It can split the final A or hear a lower partial through a
leap. At 18.2 s it reports A4 where the written E6 is the strongest
stereo line. Both warm gallery runs have 1,004 of 1,022 dominant
note centres within 75 cents and no sliding-window flags. The cold
runs have eight flags each against the unshifted scale. The mouth
peaks are within 75 cents on all 1,022 warm notes and 946 cold notes
(median cold shift −62 cents). None of these checks establishes
an exact performance match.

Both score readers give the same events. All four runs use control
SHA-256 `4b89f54c0a34aec550ddc4373bbc1d1979417db45b3456c368a2f94bf7f1e76d`.
The first 1,536,000 samples of all 22 warm silver columns replayed
bit for bit on the same binary. All 24 microphone tracks decoded
to their declared PCM hashes.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `45882d75b211453a6bb3d364b74c5cb5ad14a2abe429796399b6cf1833199d70` |
| Warm 14K | `d63fd40e3097f8ce7f0fae968414b7d3546472991dbf8d2e8070e209347993a7` |
| Cold silver | `60bbffa45ff73e7042e1669a6de6fac87225c0236aa506a3316d5e93ff05011b` |
| Cold 14K | `010218a0340eb7baa66649fb9f12b362f5cb7d9619eb769809601d8b19e82282` |

### Coordinating the keys and tongue

Listen for the D6 to F5 return at 88 s and the bass replies at
144–149 s. A light tongue now clears over 13 ms. The hand prepares
the short F earlier and gives the A between D5 and low D time to speak.
At 159 s the climb from G4 to F5 uses a single forward lip motion.
Advancing twice could excite the third mode in the cold instrument.

In both warm takes all 1,022 note centres were within 75 cents at
the mouth and 1,006 at the gallery pair, previously 1,004 there.
The median cold shift was −62 cents. In the cold gallery the second
harmonic of the A at 20.05 s still dominates by about 13 dB.
Against the same recording the single-channel melody check matched
973 of 1,035 detections, previously 960. Median interval error stayed
at 20 ms. It flagged 172 of 907 joins by at least 50 ms, previously
154 of 884. Detection counts are sensitive to room tails and ornaments.

All four runs use controls SHA-256
`260e849ee273bb95745a9f97308b00c037980e00901bb22e92e31bf37363826f`.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `a4c9394829f979bb8acce735d936e6ba9d5b8af357d9421f6392989b150bc7bc` |
| Warm 14K | `c78d9505774fb7c38b0e7faaf874e020aa1ccec60f7734b89e6409452a9e0dfa` |
| Cold silver | `9d310f8a2ac688a7786ad83d7ece709c8adacbd0c3714fbe223c2ac3730b0504` |
| Cold 14K | `8d212c6b66ce3673cedb26f66e39be687b42c859365cde82f2ffe194a7c0294e` |

### Fingertip contact and lip travel

Listen to the low E at 9.425 s and the answering E an octave higher at
70.542 s. A fast landing can let a high partial cover the first E.
The hand now borrows 8 ms from the preceding upper voice, 7 ms in the
quicker repeat. Both warm takes have all 1,022 note bodies within
75 cents at the mouth, and 1,003 at the gallery pair (previously 1,006).
The gallery still carries the preceding G into the D at 154.529 s.
In both cold versions the median shift is −62 cents. Seven early windows
per cold take have a dominant component over 250 cents from the written
note between 45 and 95 ms. Neither warm take shows that deviation.

The single-channel melody comparison with Pahud matched 974 of 1,035
detections. The median interval difference was 20 ms, with 171 of 909
joins differing by at least 50 ms. It detected 178 brief changes to
another pitch, down from 206, against 109 in the recording. These counts
include ornaments and harmonics. The simulated articulation still sounds
more even, especially in the alternating registers around 144–162 s.

All four continuous runs use controls SHA-256
`74c5c9c35f94e49d247f75cc2e4114cb70b9c04fa9d481fda9a3d87035864f14`.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `d95d88eb08212c09f1b26a0ead0143696802450fa2c1443bead980d5d4b4c12e` |
| Warm 14K | `1c86cde6243dc340098c1028d658a23e8936bf61d47633cc804c550660173208` |
| Cold silver | `796d4c604cc9124169118a0c415dc5df4344a3bfe87609c3a355e1098c9b17e2` |
| Cold 14K | `6799737cc5c58bc465c63dfab23575bc71100a6fab5dd4633efa559e5ee02db4` |

### Short G4 to D5 jumps

At 44.689 and 154.529 s the player prepares the fingers 9 ms earlier
and moves the lips forward while centring the jet. The timing test used
to read the end of the final fermata instead of the end of the current D.
The three longer jumps keep their original timing.

At 154.529 s the D is now stronger than the preceding G in the warm
gallery note window. Both warm takes have 1,004 of 1,022 note bodies
within 75 cents there and all 1,022 at the mouth. The extra G attack
at 154.62 s disappeared from the melody comparison. It still matches
974 of 1,035 detections, with 170 of 910 joins differing by at least
50 ms. The alternating registers still sound more even than Pahud's.

All four runs use controls SHA-256
`ca3eef063669aaf6d2d8e87522cc1ed965cfffedf7e7c211544ebefc909156ae`.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `cdd4ea94a065f34d37aeb413bf6b832f0c535fde42d899ce5712c69f967673d6` |
| Warm 14K | `c2e18703d57f57328470eaa4342b3035ec68bfd3e815fef27f638f1368531d32` |
| Cold silver | `d60fd0f23b56fc198d0f5506d8dc4bad2dee4f618da74b4c205b806617fe586d` |
| Cold 14K | `5aa96e0257826bc32d4cc66a0cc578a8016426d5f7a32d06e485710447181a95` |

### Following two voices through the leaps

At 2:23 listen for the four upper answers over the low D. The first
F is quiet, the second leans forward, and the two F sharps carry
further. From 2:33 the high Bs sound against a moving G and D.
On the repeat of the opening, the second call has more weight than
the first. The Player view shows where the breath goes.

The marks in `counterpoint` are my reading of the phrases after
listening to Emmanuel Pahud. Each gives a relative change in intended
jet speed at a note within the bar. Between those points the player
changes pressure and moves the lips together to preserve the jet's
flight time. Where the existing gesture already reaches 1,500 Pa,
the extra opening comes from the corners of the lips. The contact
and lip model still determines the motion. Neither the recording
nor a microphone level goes into the solve.

The tongue, lip opening and keys also need to arrive in sequence.
The longer B flats after E start their preparation 25 ms earlier.
The A after D gets a different lead depending on whether the next
note is low D, high G or another destination. In bar 30 the lips
move forward on D without moving the fingers any earlier. Moving
both made the long jumps use the short jumps' finger timing.

I compared six new full warm silver performances with the recording,
in consecutive passages of up to 14 seconds, reference first. One
rehearsal gave the A too much time before D sharp at 196.387 s and
lost the register in the cold run. Another brought A forward even
before high G and the G at 173.970 s whistled a fifth high.
Neither gesture survived. The G2 tests check early and sustained
pitches, the two bass entries and the growth of the four answers in
solved mouth flow.

For an independent check after the solve, I measured the fundamental
in 60 ms Hann windows at the gallery pair, every 10 ms from 50 ms
into a note to the earlier of 180 ms or 10 ms before its end.
The contrast between the last and first groups above D (performed
notes 701–708 and 678–684, zero based) grew from 2.1 to 5.1 dB.
For the high Bs against F sharp in bar 29 it grew from 2.1 to 5.7 dB.
These are ratios of mean note amplitudes within each performance.
The comparison uses the previous short-D release and the same solver.

The warm mouth peaks stayed within 75 cents on 1,022 of 1,022
note bodies on each metal. The gallery pair gave 1,003 of 1,022.
Cold air shifted the median by −62 cents. In two quiet starts after
breaths (62.960 and 98.475 s) the lower mode led the first 45–95 ms
window in the cold runs. Both settled into the upper octave.

The melody tracker matched 976 of 1,035 detections against 974 before.
The median difference between successive attacks stayed at 20 ms.
185 of 909 intervals differed by at least 50 ms, previously 170 of
910. The tracker splits the pulsing final A into repeated notes and
picks up room noise after the recording ends. These counts measure
neither score errors nor the quality of the phrasing.

All four runs use controls SHA-256
`0b86d65306b78eb0874495ab259a53db2b3171773987b4688e1df23cec6e9625`.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `e30f83f2d2d4d407c7e0c18d696f6ab5a13b73705b30923e717be7b258cd37e8` |
| Warm 14K | `5b91a9477cbc92a832008181177244b14fd5861df2a3d4bd8207644fb7e1038d` |
| Cold silver | `01d2c2437e1769370af9bffbe45238d771f62dfb499be073ba79f1da8d9bc083` |
| Cold 14K | `aa2380fa70dbb5d6d43a035d581446c0f284743aca764e9f86278151e9c77923` |

### Playing through a turn on one breath

The pitches, timing and breaths of the previous 1,022 notes are unchanged.
The player now gives a slurred group one breath accent and one roll of the
lips. The accents of the metre still run through it. At 2.410 s the left
ring finger starts closing the G cups 9 ms earlier. Holding the jet open
alone left a hole in the sound on the way from A to E. The low A at
2.630 s gets a separate attack. Listen again from 62.960 s for the
shorter first slur on the return.

These are playing choices after listening to Emmanuel Pahud. In
`flute_allemande.syllables` each sign describes how to leave a note.
The player resolves rests, repetitions and changes of register before
sending the attack on each arriving note to the plot. There are 517
legato changes (`-`) in 228 groups, 131 brushes (`d`), 254 tongue
strokes (`t`, including starts) and 120 lifts (`s`). A blue arc turns
white as the player reaches it. The curve below shows the pressure
from the solve. The room, microphones and solver are unchanged.

For a G3 comparison with the previous performance, I measured supply
pressure from 65 ms before to 15 ms after each change of pitch without
a rest. It stayed positive through 622 of 990 changes, up from 356.
At the 517 marked slurs it stayed positive through all 517, up from
268. To check what sounded, I divided the 80 ms centred on each change
into eight 10 ms windows and compared the smallest and largest standard
deviations of mouth flow. In warm silver the median ratio was 0.521
under a slur and 0.096 for a tongue stroke. On A–G♯–A the two ratios
rose from 0.104 and 0.070 to 0.627 and 0.617. The low A stayed distinct
(0.059 before and 0.056 after).

For G2, the strongest peak in the last 60% of all 1,022 note bodies
at the mouth was within 75 cents of the score in both warm runs.
Cold air lowered the median by 61 cents in both metals. In each cold
run 86 notes fell outside 75 cents and all were within 115 cents.
At the warm gallery pair, 1,004 of 1,022 were within 75 cents on each
metal, against 1,010 in the previous warm silver run measured the same
way. This comparison averages the two channels' Hann spectrum magnitudes
before picking the peak. An overtone or a reflection can win the window.
Warm silver in **Direct** gave 1,022 of 1,022.

I listened through all 16 passages beside the recording and the previous
performance. The melody tracker matched 965 of 1,035 detections, down
from 976. The median difference between successive attacks held at 20 ms.
150 of 884 intervals differed by at least 50 ms, down from 185 of 909.
The tracker divides some slurs and the single sustained final A
differently between performances.

All four runs use controls SHA-256
`4189d9d655e50ab617d07fbe825da50f8b8c3a5ed7f160c92af6f73d1001e88f`.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `ce3b6c5e4473aa5ec6aaf767b4a094a7cf5c07e3d16137701041bac4fa249416` |
| Warm 14K | `f5c481bc22f4e2f7d139b97063d0f8297ba21208dd8ca9dcbcc5a22b80009edf` |
| Cold silver | `605488420298be67d0328fc5729152f76a6c71b428d582b4d7bbc13735661dda` |
| Cold 14K | `c7889c7f825d6bf460850bdf68f8691b51528c479b2603854d2e3454355bb755` |

## Carrying a phrase through the trill (Fiato)

In both statements of the cadence the turning finger lands on E in
the current breath. The tongue distinguishes the next E. On the faster
return through bar 3 the fingers lead the tongue by another 8 ms.
This gives the pads time to seal. Earlier air briefly excited the
third mode of the cold tube. In bar 33 the player takes 60 ms from A
for the F sharp below G sharp and keeps the tongue clear across the
bar. The high C inside an A–C–A turn gets a small outward roll. These
are playing choices. There are 520 changes under 229 slurs, 131
brushes, 253 full tongue strokes and 118 lifts. Pressure stays above
233 Pa from 65 ms before to 15 ms after each slurred change.

The longer E and A notes use the varying cycle and onset of
[Vauthrin's independent pressure trace](https://www.lam.jussieu.fr/Publications/Theses/these-camille-vauthrin.pdf#page=185).
I took the equivalent sinusoidal amplitude over three developed
cycles and used a tenth of the local mean supply pressure as the
corresponding amplitude in the gesture. This is the scale reported
by [Fletcher, 1975, §V](https://newt.phys.unsw.edu.au/music/people/publications/Fletcher1975.pdf#page=4).
The time of the swell, roll direction and release are interpretive
choices. These motions enter before the lip and air solves. They are
not measurements of Pahud's pressure or of his embouchure.

In G2 all 1,022 warm note bodies on each metal stay within 75 cents
at the aperture. The cold median falls 61 cents. In cold silver 85
and in cold gold 86 lie outside 75 cents, all within 115 cents. No
note longer than 110 ms starts over 250 cents away in the 45–95 ms
window. At the warm silver gallery pair, 1,006 of 1,022 body peaks
fall within 75 cents, and 1,022 in Direct. The tracker matches
967 of 1,028 detections in the reference with a 20 ms median interval
difference and 60 ms at the 90th percentile. Listening through the
16 passages, the F sharp speaks and both Es are distinct. High calls
still ring out over the lower line. The breath in the long break
and the changes of colour on the final A remain subtle.

Controls SHA-256 for all four runs is
`0fa4ff7eb8676368174eeb897daeff129255d38a7afeac3f1e5537ede2d5246e`.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `3344fddd0ff0b13be83777431a440eb46cf88b6b32a1a58ae05659cdca9820e4` |
| Warm 14K | `160f6d88245f37dd06cc398568a862490504b72c2dd8064e05daf7df130c51a7` |
| Cold silver | `e1d5a83827cd6035b9fbd807fa03cb70990270e0eb22a8853db8b4d0c3698276` |
| Cold 14K | `cab51dd7e9e5d525317fce197c2c21c3f1b29ecb4ca91b5ac909f5406f0739a2` |

## Drawing air between phrases (Respire)

The same control stream spends 22.07 L over the recital. The 29 breaths
restore 20.42 L. The minimum reserve is 1.57 L above residual. The
90 ms catch in bar 39 replaces 54 mL while the breath before the repeat
replaces 1.45 L. Integrating the radiated lip flow over each rest gives
the corresponding chest intake to within 0.13%. The first statement
ends with a clear intake before E comes back. Both the low notes and
the quiet entrance after bar 29 remain audible.

The four sets of playing controls, aperture and vent signals and
moving walls agree with the preceding performance. The intake and its
radiation change. The independently sampled diagnostic microphone in
the native tool differs by at most 4.66 × 10⁻¹⁰ Pa after the separation
of the solver and receiver in `61380c1a1c`. It does not feed the gallery.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `2624ab4e25381b9950152890428101a846ce0c66b0dfe133eeee6fe3cf6c6c56` |
| Warm 14K | `29344087b5bbfaed3e9b6cbeac835f52c34e6298731b0016c3a04d4d1315da67` |
| Cold silver | `5270dcb64fc11f3f36332c93828233c8c46d07d095d246b4035e53f703426106` |
| Cold 14K | `597f55823eb2c98307e4c32deca3bb3ff26f4edc3df0d21d800c959db7704057` |

## Bringing out the answering voice (Onda)

Listen from 140 s for the successive high answers over a moving bass.
The player increases support through the F and F sharp and lets the
lower voice recede on the return. In bar 28, off F sharp, the left
index starts to lift 37 ms before E and returns 10 ms after the beat.
The lips draw back as the tongue lifts. Without that coordination the
new note could start in the wrong register and still finish in tune.
The movements are interpretive choices. The key opening, onset and
resulting pitches come from the solve.

The 520 slurred changes in 229 groups now carry the breath through
pressure changes as well as finger changes. There are 134 brushes,
252 full strokes and 116 lifts. At 201.68 s listen for the swell in
the held A before the descent to D. The player spends 22.82 L from
4 L above residual, takes in 20.42 L in 29 breaths and retains at
least 1.07 L. These are estimates under the stated airway assumptions.

G2, warm silver. In the direct sound the strongest peak over the body
of each of the 1,022 notes lies within 75 cents of its written pitch.
In the gallery an overtone or the preceding note still dominates at
45.59, 69.07, 70.32, 89.95 and 107.73 s. The same gallery check
passes on 1,017 notes in each warm metal. The two readings of the
piece share the acoustics, including the room and microphone geometry.

| Stereo PCM, 48 kHz | SHA-256 |
| --- | --- |
| Warm silver | `a0f98125e4efbc583beb32b3f697a63e7c9c90e204eed5528761c4974041e461` |
| Warm 14K | `7c4ec33148943626a956263a358696a78615f78cc923af03b3ce6dcc4a5ecb2a` |
| Cold silver | `3d93ef92dd1de194bd6f6ff7ffbc07ce1a7ac3e18ad6d206f8097f6f2b982146` |
| Cold 14K | `5998464288a149a3007f6eeeb3fc4d1c8b4c77a698605d8e431f5d89c37a59b8` |
