# Instrument Explorer

A web dashboard for FrankenSim's instrument program, public at
<https://frankensim.org/instrument-tests/>. It plays what the simulated instruments can play
(scales, double stops, melodies, grooves, rows of notes) with their spectrograms and the measured
pitch of every note. For every family it puts our renders next to real recordings, shows how far
apart they are, and follows how each family was built and qualified.

**No audio is committed to this repository, and none ever should be.** The audio and maps live
under `~/.local/share/instrument-explorer/` and in the ignored `dist-cf/`. The public build plays
every recording whose licence allows it, credited next to the clip: University of Iowa MIS (free
to use without restriction), CC0, CC BY, CC BY-SA, YouTube Creative Commons and GPL FreePats. The
49 YouTube clips under the standard licence (all rights reserved) were used only to grade. They are
listed with their source link but never published.

## Where the sound comes from

| Part | Origin | Where |
|---|---|---|
| Planned notes | `music_render` (fs-couple) runs one performance per note or continuous gesture. Repeated whistle notes share a run until the fingering changes. | `tools/phrases/phrases.py` |
| Bow and pressure changes | One uninterrupted simulation per side. Switch between a preceding note and a rest at the same gain. The map follows the first side. | `tools/phrases/phrases.py`, `tools/phrases/phrasekit.py` |
| Trumpet phrases | Continuous performances vary mouth pressure and lip pre-stress during the run. Other examples join separate holds. | `tools/phrases/phrasekit.py` |
| Piano controls | The reduced Instrument Lab piano plays the score continuously. Splice fades between takes. Restart cuts to a fresh piano. | [`apps/instrument-lab`](../instrument-lab/README.md), `tools/phrases/piano.mjs`, `js/audio.js` |
| Drum kit | The two-bar groove mixes separately simulated strokes. | The groove’s analysis page lists the individual renders. |
| Joins between notes rendered separately (detaché, tongued, cut, legato) | scripted: the renders are placed at their note times with 30 to 80 ms fades or crossfades. A detaché note is a string shortened rigidly, with no finger on it | `tools/phrases/phrasekit.py` (`HOW`) |
| Phrase level | Each phrase or matched pair is scaled to a shared −1 dBFS peak. | `tools/phrases/phrasekit.py` |
| Measured pitch, spectrograms, grades, badges | measured on the rendered audio and on the recordings | `tools/phrases/pitchlib.py`, `tools/build.py` |

In a phrase plan, specify either a `native` performance path or a `join` method.
In the gallery data, only `native: true` without a `join` marks a continuous performance.
A `join` or `native: false` marks a montage. Clips without either declaration remain
available for listening. A single audio file tells us nothing about continuity.
For a joined phrase, the note table and playhead show “same render” or “new render”
where the builder recorded whether the beat continues the previous run.

## Running it

```sh
apps/instrument-explorer/tools/sync.sh          # mirror renders, grades and recordings from the hosts
python3 apps/instrument-explorer/tools/build.py # turn the newest mirror into the site data
python3 apps/instrument-explorer/tools/serve.py --open   # http://localhost:8742
```

`sync.sh` and `build.py` are only needed when the program has moved; `serve.py` alone serves the
last build. Reload the page after a rebuild.

The phrases come from the newest `phrases-<UTC>/` directory next to the mirrors (`build.py
--phrases`). Each holds `phrases.json` plus a WAV and a spectrogram per phrase. They are made on
a render host from the committed instrument descriptions:

1. `tools/phrases/phrases.py` writes a job per distinct performance and a plan. Use `--gas-packs DIR` to add clarinet and Pearl flute comparisons and `--whistle-jet` for the experimental spreading jet.
2. The jobs run.
3. `tools/phrases/phrasekit.py` joins the renders (detaché, tongued, legato or held, depending on
   the instrument), draws the spectrograms and measures each note's pitch on the joined audio
   (`pitchlib.py`).

To play the four piano scores in `data/instruments/phrases/`, use Node and the
Lab's built `public/live/piano/engine.js` and `engine_bg.wasm`. To try a different
build, set `FRANKENSIM_PIANO_BINDING_DIR` to the directory containing both files.
From the repository root, choose a fresh output directory on the render host.

```sh
python3 -IB apps/instrument-explorer/tools/phrases/phrasekit.py --piano OUT
python3 -IB apps/instrument-explorer/tools/phrases/analyze.py OUT
python3 apps/instrument-explorer/tools/build.py --phrases OUT
```

Use `--piano-board BOARD.bin` in place of `--piano` to render the same scores
on a [Lab soundboard](../instrument-lab/README.md) produced by `gen_board`.
The file supplies the complete board. The renderer records its SHA-256 and
the engine's coordinate count for each comparison. On the scale, press 1
for the supplied board and 2 for the embedded board. A different board can
also change the bridge map or the underlying modes.

For a combined gallery, append `--piano` to the four-argument `phrasekit.py`
command and run the usual analysis with reference directories. Each piano clip
starts at frame zero and retains the state across all events. Switch with 1 and 2
to hear E4 after A3 or after a rest at three pedal positions, or to hear what
changes when a chord is held silently above a short bass note. The middle
pedal catches A3 while E4 still damps normally. On the three A3 strikes,
una corda shifts the hammer by one string while keeping its speed. The
model uses the same felt law in both positions. Both sides share
one gain. The energy panel reads the solver just before E4 or the silent keys'
release. It shows energy in microjoules, including the dampers' share of the
total loss. The scale and repeated strikes each use one gain across all notes.
These are simulations from the reduced engine. Matched recordings and checks
against the offline grand piano remain open.

On the Pearl PF-661, use 1 and 2 during D4, G4 or A5 to compare the
card's changing breath with a steady hold. Both runs use the same bore,
opening losses, jet, noise seed, initial attack and final pressure release.
Each pair sets the forced jet's fixed Reynolds number using the independent
steady pressure on the note's card (332, 438 and 628 Pa respectively).
After the attack reaches that pressure the control holds there. The other
breath continues to vary. These cards require a renderer that reads
`reference-pa` on the `jet_response` row. The phrase builder rejects pairs
whose audio differs before the commands diverge.
The pressure plot shows the command in pascals. The microphone trace includes
the response of the jet and bore. G4 borrows a scaled D4 attack. A5 uses
a 50 ms ramp. The cards extend the published pressure readings with modeled
fluctuations. With gas packs the jet-angle comparisons reuse each note's
moving breath as its fixed-angle control. This lets you hear how the same
turn affects three pitches. The turns are prescribed gestures.

Add `--flute-mics` with `--gas-packs` to hear the same D4, G4 and A5 holds
from overhead and 30° toward either end of the flute. Each microphone stays
1.524 m from the mouth. Use keys 1 and 2 to switch within a pair at one
playback gain. Only the receiver moves. The infinite-baffle model omits
the room and the player's body.

For a recording through the rigid flute shell, point `phrasekit.py` at
the output directory of `reobserve_apertures replay` using the PF-661
body and three receivers in `data/instruments/descriptions/flute/exterior`.

```sh
python3 -IB apps/instrument-explorer/tools/phrases/phrasekit.py --flute-replay "G octave" REPLAY_DIR OUT
python3 -IB apps/instrument-explorer/tools/phrases/analyze.py OUT
```

The two microphone pairs share the same overhead audio, gain and delay.
Use **1** for the head or foot end and **2** for overhead. Repeat the
option with a distinct title for each performance. The exterior calculation
uses the original aperture flows. It cannot change which register the
jet excites. The coarse cylinder omits the player, lip plate and keywork.

To hear what the exterior changes at a fixed microphone, use the two
PF-661 replays of one signed flow file and the shell's harmonic table.
For example, from a PF-661 listening archive rooted at `$PF` you can run

```sh
python3 -IB apps/instrument-explorer/tools/phrases/phrasekit.py \
  --flute-exteriors A5 "$PF/replay/a5" "$PF/replay/body-a5" "$PF/checks/a5-fine.tsv" OUT
python3 -IB apps/instrument-explorer/tools/phrases/analyze.py OUT
```

Supply the flat baffle first and the rigid shell second. Repeat the option
for D4 and G4. Use the same PF-661 receivers on both runs and include
overhead, head and foot in the shell's `reobserve_apertures harmonics --contributions`
output. The files identify the flow by path. Keep that file unchanged and
confirm the receiver coordinates at render time.

Each note gets three pairs at one gain. Switch between the shell (1) and
baffle (2) without moving the microphone. Only filter latency is aligned.
The analysis page measures RMS pressure and relative phase in the table's
Hann window before playback gain. It shows shell cancellation from the
separate harmonic solve, which can use a finer mesh than the audio.
Only listed partials within the shared 2.8 kHz band are compared. These
predictions still need matched directional measurements.

With `--gas-packs`, use `--flute-drive` for two jet momentum models and
`--flute-loss` for two areas used to compute flow separation. Each tests
D4, G4, C5 and A5. The loss comparison keeps the coefficient at the recorder
estimate on both sides. It needs a renderer that accepts
`jet_forcing_area open-strip source contraction`. Check the sounding register
on each side before comparing brightness.

`--flute-release` uses the end of the A5 pressure trace in
[de la Cuadra (2005), Fig. 3.4](https://www.dalembert.upmc.fr/lelam/Publications/Theses/these-patricio-de-la-cuadra.pdf#page=77).
The two A5 takes share the same attack and pressure history up to 1.027 s.
One follows the four remaining pressure readings. The other uses the
card's 10.5 ms release at the same instant. Both sample pressure at 48 kHz.
Use `--flute-audio-rate` to use that clock for the other PF-661 pairs too.
The source figure resolves only about 23 ms per column.

The A4 pair borrows the D4 rise and the last four A5 readings, scaling
each to join a 478 Pa hold. Listen from 1.256 s for the difference between
that 93 ms ending and the same short ramp. The mouth stays at the A4
setting. This cross-note experiment uses a 24 kHz control clock by default.
The Iowa buttons on the analysis page play separate recordings of the
same pitches. Their timing and dynamics are independent of the simulation.

Use `--flute-motion` with `--gas-packs` to hear the A4 segment of
[the same scale](https://www.dalembert.upmc.fr/lelam/Publications/Theses/these-patricio-de-la-cuadra.pdf#page=77).
From 0.279 to 0.698 s, 18 columns play once at the figure's 43 Hz pace.
First compare moving breath against 478 Pa with the lips still. Then
compare moving and fixed lips on the same changing breath. The lip
distance and opening area each span only one pixel, about 0.21 mm and
0.41 mm². The width comes from that area at a fixed 0.98 mm height.
Treat the lip comparison as a sensitivity test at the figure's resolution.
One more column returns the controls to their starting values. Both pairs
borrow the D4 rise and A5 release described above.
Listen through the end. With the card's 0.29 mm offset, both moving
takes can rise an octave as pressure peaks. For the two **height-scaled
offset** comparisons, the jet passes outside the edge by 24% of the
0.98 mm slit height (0.2352 mm). This transfers the reference ratio in
[Onogi et al., Table 1](https://doi.org/10.1051/aacus/2021003) from a
different player on an isolated head joint. The angle is already in the
offset. In `flute__motion-a4-scaled-lips` listen around 0.70 s and switch
between moving and fixed lips. Both play the same pressure peak and full
release. This is a geometry sensitivity test on one fingering.

In `flute__motion-a4-distance-lips`, listen to the same pressure
peak with a longer jet. Both takes keep the 0.29 mm offset and start
at 6.57 mm from the edge. This distance is the median from
[Fletcher (1975), Eq. 2](https://newt.phys.unsw.edu.au/music/people/publications/Fletcher1975.pdf#page=2)
at A4. The moving lips still travel 0.21 mm, now reaching 6.78 mm.
The fixed lips use the same jet domain throughout. These are the
original changes in position applied to another group's median.

The pitch plot uses 43 ms windows every 10 ms without
anchoring the octave to the whole note. It searches from 70.3 Hz
(three periods per window). This only affects the frame measurements.

Use `--flute-vibrato` with `--gas-packs` for D4, G4, A4, C5 and A5. In
`flute__vibrato-a4`, switch takes with **1** and **2** after 0.4 s.
Both use the 6.57 mm jet, the scaled D4 rise and the full A5 ending.
On each note one player holds steady. The other varies blowing pressure
by ±10% at 5 Hz, following the scale of
[Fletcher’s measurements](https://newt.phys.unsw.edu.au/music/people/publications/Fletcher1975.pdf#page=5).
The modeled sine uses 20 linear ramps per cycle and returns to the
original pressure before release. Both control tracks run at 48 kHz.
The lips stay fixed. Listen for changes in the sound and compare the
pressure trace to the pitch and harmonic balance. Only labeled Iowa
vibrato recordings appear alongside these pairs, on their own clock.
For `flute__vibrato-c5`, listen for the pulse in the upper harmonics.
[Fletcher's Table I](https://newt.phys.unsw.edu.au/music/people/publications/Fletcher1975.pdf#page=4)
reports the first four on this note. The PF-661
uses its own 452 Pa hold, station cut and lumped momentum drive.

**A5 · the breath pulse from Léonore** (`flute__leonore-a5`) uses
the oscillating mouth pressure in [Vauthrin (2015), Fig. 8.10](https://www.lam.jussieu.fr/Publications/Theses/these-camille-vauthrin.pdf#page=185).
The pressure swing builds and subsides during one note. From 0.40 to
1.75 s, listen for how much of that motion reaches the pitch and the
upper harmonics. The two takes share the PF-661’s 628 Pa plateau,
attack, fixed lips and release. The player’s mean pressure and lip
motion are unavailable here. Only the pressure fluctuations enter the
model. The pitch curve in the study is an independent observation.

Combine `--flute-vibrato` and `--flute-offset` to hear the same pressure
cycles with a changing jet direction. In `flute__vibrato-g4-in`, rising
pressure turns the jet inward. In `flute__vibrato-g4-out` it turns outward.
Both use the same fixed-aim comparison. The jet travels equally far
either way, up to the nearer limit of the Onogi range below. The phase
and depth are experimental inputs. No player was measured making these turns.

Use `--flute-offset` with `--gas-packs` for a continuous turn of the jet on
D4, G4, C5 and A5. Both sides sample the same breath at 48 kHz. At 0.40 s
the jet starts to turn. It holds outside from 0.60 to 0.90 s, just inside
from 1.20 to 1.50 s, then returns by 1.70 s. Use keys 1 and 2 to switch
between the moving and fixed jet. The analysis plots the aim in units of
lip height alongside the supply pressure. The harmonic balance plot shows
the level of the second harmonic minus the third in dB. Each measurement
uses the detected pitch in a 10 ms frame step. Gaps include frames whose
peak search would extend past the receiver band. The note name identifies
the fingering. The pitch plot tracks each frame without forcing a single
register on the entire gesture. Compare the initial and returning pitches
to hear whether the note stayed in the new register.

[Onogi, Yokoyama and Iida (2021), Fig. 2 and Table 1](https://acta-acustica.edpsciences.org/articles/aacus/pdf/2021/01/aacus200035.pdf#page=5)
give a reference offset of 0.24 ± 0.25 lip heights for one player. We
apply those endpoints to each card's lip height and distance to the edge.
The timing is prescribed. The offset describes the undeflected jet.
The paper's absolute blowing angle uses a different reference plane.

Use `--flute-octaves` with `--gas-packs` to try G4 → G5 → G4 and
A5 → A4 → A5 on the PF-661. Each pair shares one fingering
([G](https://phys.unsw.edu.au/music/flute/modernB/G4.html),
[A](https://phys.unsw.edu.au/music/flute/modernB/A5.html)).
The mouth pressure and distance from lips to edge come from separate
notes in [de la Cuadra (2005), Fig. 3.4](https://www.dalembert.upmc.fr/lelam/Publications/Theses/these-patricio-de-la-cuadra.pdf#page=77).
We prescribe two 100 ms moves at 0.65 and 1.55 s, keeping lip opening,
coverage and angle fixed. Switch between the coordinated take and one
with the lips moving 200 ms early or late. All three cover the same
distance range so the jet solver prepares the same response. The pitch
plot and five listening cues show what actually sounded. The interval
readout compares the middle and final holds to the first one in semitones.
The note names describe the intended slur, which the simulation can miss.
With the Iowa flute runs available to `analyze.py`, play each recorded
note separately above the plots. The recordings keep their own timing
and peak levels are normalized separately for listening. Without a run,
the page offers any available recording from the family's Compare page.

**G4 to G5 · lip travel** uses the pressure and lip distance
from the same gesture in [de la Cuadra et al. (2008), Fig. 6](https://doi.org/10.3813/AAA.918091).
The 36 readings cover 6.378 to 8.405 seconds on the printed curves.
The native solver interpolates the two tracks on the 48 kHz audio clock
and lets the tube ring after cutoff. Switch to **Fixed distance** to
hear the same breath with the lips held 7.10 mm from the edge.
Try this at the G4 card's 0.98 mm opening and at 0.78 mm, the median
of 16 readings from the lower G in the figure's height panel.
Each pair holds the height constant throughout, including on G5.
All four takes share the same coverage and 438 Pa jet reference.
The recording buttons play independent Iowa notes.
The published pitch switches between the 0.990 and 1.047 s readings.
Use **Player reaches G5** to hear whether either simulation has
already changed register. The pitch trace is never a solver input.

**G4 to G5 · two lip openings** switches between the two moving takes.
Compare the attacks, then jump to **200 ms later** at 1.25 s to hear
which opening has reached the upper register. The figure resolves
height in roughly 0.08 mm steps. Neither take follows the full height curve.

**G4 to G5 · breath detail** keeps the lip motion and varies how much
detail survives in the pressure command. The paper reports 17 video
frames per second and a 100 Hz cutoff for mouth pressure. **Frame average**
uses the pressure averaged over about 58 ms at each lip reading.
**4 ms** reads the pressure trace on its own time grid. Both use the
same breath boundaries. These are readings from the graph, with limited
precision around attacks and fast fluctuations. The player shows one
pressure value every 10 ms. The native render uses every ramp.

**G4 to G5 · lip area** uses the opening between the lips from the
same player's octave series in [de la Cuadra (2005), Fig. 3.6](https://www.dalembert.upmc.fr/lelam/Publications/Theses/these-patricio-de-la-cuadra.pdf#page=80).
Pressure and lip distance follow the 4 ms and video tracks above.
Switch between the moving opening and its lower-G median of 4.54 mm².
The player narrows the opening before the register change. One pixel
of the area plot represents about 0.41 mm². The last narrow reading
is held through cutoff, where the trace turns sharply upward.

**G4 to G5 · same area, different slit shapes** compares the two
moving takes. Both follow the same observed area. Dividing by the
constant height of 0.78 or 0.98 mm gives the width of a rectangular
sheet. The measured area curves overlap while the width curves diverge.
The covered part of the flute window and the jet offset stay fixed.
The solver samples all three gestures at 24 kHz to fit the control
budget. These two takes use fixed heights throughout.

Use `--flute-height` with `--gas-packs` for two more comparisons.
In `flute__sheet-measured` one take follows the slit height read from
[de la Cuadra et al. (2008), Fig. 6](https://doi.org/10.3813/AAA.918091)
and one holds its low-G median of 0.778 mm. Both use the same opening
area from Fig. 3.6 of the thesis. In `flute__sheet-fixed` both takes
hold the area at 4.54 mm². Each pair shares pressure, lip distance,
fingering and the acoustic window. The two width traces diverge because
width equals area divided by height. The height readings resolve about
0.08 mm and hold the last sounding value through cutoff.

The four controls run at 24 kHz. Dividing each video interval into ten
ramps keeps the interpolated areas within 0.001 mm² of each other. The
jet responds to the changing height and retains the air already in flight.
Its stability calculation keeps the Reynolds number of the reference
0.98 mm slit at 438 Pa. The lip contour, coverage changes and work of the
moving lips remain unknown. The Iowa recordings are separate notes.

Use `--flute-aim` with `--gas-packs` to hear the same G octave with three
jet positions. Each compares a fixed fraction of the moving slit height
against a fixed 0.29 mm outside offset. All five controls run at 16 kHz.
The other four tracks match the measured-height and measured-area take
above. Look at **Jet position** during the first note, then switch with
1 and 2 as the jet shortens. Check both the attack and the upper register.

[Onogi et al. (2021), Table 1 and discussion of Fig. 18](https://doi.org/10.1051/aacus/2021003)
give the player reference line (+0.24 heights), and estimate the deflected
jet on an artificial headjoint rig at 39° (+0.34) and 50° (−0.26).
Positive means outside. These are separate experiments. The aim of the
player in the octave recording is unknown. The model turns the jet relative
to its original axis to reach each offset. It still uses a symmetric
velocity profile and a straight edge across the entire jet.

Use `--flute-repeat` with `--gas-packs` to compare the next attack after a
sounding octave or silence. The two **Restart** buttons play each attack
from 2.075 s. Both takes use the same lip motion, a 12 kHz control
clock and sample-indexed noise. One blows the G octave twice and leaves
48 ms at zero pressure between them. The other starts blowing only on
the second pass. No part of the column is reset. The gap approximates
the pressure drop in Fig. 6 between 6.330 and 6.378 s. The experiment
keeps the G fingering throughout. FA's preceding upper note was F5.

In **G4 to G5 · trailing breath or closed gap**, both takes play the
first octave. They follow the last 100 ms of FA's pressure fall before
G in Fig. 6. **Trailing air** keeps the final eleven readings, which
touch the plot floor and may overstate the remaining pressure.
**Closed gap** reaches zero 44 ms before the second attack. Use
**Before the break** to hear the release into the next note or
**Restart** to hear just the attack. The fingering stays on G here too.

Use `--flute-coupling` with `--gas-packs` to hear six comparisons on
the same moving G octave. The six renders share the 24 kHz gesture
tracks from `flute__sheet-measured`. Two pairs compare momentum from
the integrated velocity profile against the single-speed approximation.
Two more compare separation at the exposed strip of the window
against separation at the initial jet opening. Each pair changes one
law at a time. The contraction coefficient still comes from a recorder.

**Curved or straight edge** compares the original straight split with
a projected ellipse in the 10 × 12 mm mouth rectangle. Listen once
with contraction at the jet opening and once at the exposed strip.
Each comparison holds that area fixed between the two takes.
The 39° incidence comes from [Onogi et al., Table 1](https://doi.org/10.1051/aacus/2021003).
The ellipse is an estimate of the rim. The sides of the sheet meet it
at a different offset from the centre. The acoustic window, centre
offset, travel time model and lumped momentum law stay the same.

Use both `--flute-repeat` and `--flute-coupling` to try **Trailing air**
and **Closed gap** on that curved edge with contraction at the exposed
strip. Both takes use the 12 kHz repeat gestures. Listen to the second
attack and whether the jump to G5 still comes through. The low and
high hold rows compare the A-weighted level of each repeated note
to its first pass. A pitch estimate alone can hide a failed attack.
Leave the volume where it was on the first octave. A quiet repeat
can still lead into a full-strength high note.

The two **Jet feedback** comparisons hold the pause fixed, one with
trailing air and one with a closed gap. **Full flow** lets all the
mouth velocity deflect the jet. **Acoustic flow** subtracts an estimate
of steady flow from that velocity. It averages twice over the sound
travel time to the first open vent and back, including the chimney.
The bore still carries the full flow. This is an experimental estimate
for a fixed fingering. Use **Restart** on both sides and compare the
second low note with the first before listening for the octave jump.

On the PF-661 G fingering at 288 kHz, the full-flow takes lose about
39 dB on the repeated G4. With acoustic feedback the two G4 holds
agree within 0.01 dB for either pause (unweighted microphone RMS over
0.45–0.85 s after each start). The first sustained upper peak arrives
about 50 ms later, and the second harmonic of low G gets weaker.
Listen for the short high whistle at the attack, too.

The **Curved rim momentum** pairs keep acoustic feedback on and change
only how the jet pushes air into the bore. **Profile** integrates the
speed squared over each part of the jet that crosses the rim. **Lumped**
uses the centre speed times the total flow. Each subtracts its own
resting value. Use **First attack** and **Restart** in each column.
The 10 ms analysis grid samples the first peak at 100 ms and the
repeat at 55 and 95 ms because the repeat starts at 2.075 s.
Check whether the low note lasts until the lips
move closer to the edge. These are two models of the same gesture.

The octave option also plays return pairs starting on A4 and G4.
Both sides move to the upper note, then ease to 332 Pa from 1.55 to
1.65 s. One extends the jet to 7.50 mm. The other moves straight to
the original distance. After 200 ms both return to the initial settings
by 1.95 s. Listen at the pressure dip and again at 2.05 s. Pressure and
width are identical in each pair. The three tracks use a common 24 kHz
clock and the same jet domain. The pressure and longer distance come
from the player's D4. The timing is experimental. The tube keeps its
state throughout, with no register command.

In `flute__return-g4-soft` the pressure dip instead goes to 234.9 Pa
on both sides. This is the D4 median from
[Fletcher (1975), Eq. 1](https://newt.phys.unsw.edu.au/music/people/publications/Fletcher1975.pdf#page=1)
at 293.66 Hz, converted from mbar to Pa. The G fingering, lip paths and
timing are identical to `flute__return-g4`. Compare the two lip paths at
2.05 s, after both are back at 438 Pa. The pressure comes from another
group of players. The descent itself is prescribed.

Use `--flute-width` with `--gas-packs` to compare the same octave attempts
with a fixed or changing lip opening. Both takes move pressure and distance
together. Only the exit width along the edge varies, using the area divided
by the height read from Fig. 3.4. G narrows from 5.89 to 4.40 mm, A widens
from 4.21 to 5.05 mm, and both return. The sheet keeps its starting height,
so this isolates width even on G, where the figure also shows a small change
of height. The three tracks use a common 24 kHz clock to fit the native
control budget, even with `--flute-audio-rate`. Audio stays at 48 kHz.
Each comparison declares the same `jet_length_domain` on both takes,
spanning the full range of lip distances in the pair.
Keep that row on a held or truncated control, too. Without it a longer
gesture can change the spreading boundary even during the opening attack.

The A4 start uses the A5 fingering. It begins at 478 Pa with the jet
6.04 mm from the edge and 5.05 mm wide. Both takes keep this initial
contraction geometry and leave 5.2742 mm of the hole open. The A5 start
leaves 4.3065 mm open. These widths follow the cards' interpolation of
Coltman's estimates between C4 and G6. The player's changing coverage
was not measured. Listen for whether the note stays low before the
first change and whether it returns after the second.

For the recorder
and the experimental whistle (`--whistle-jet`), the first breath moves
and the second always starts at 1.75 s.
The short and long breaks share a single rest control. Breath noise stays on
and the separate onset disturbance is off. The clarinet comparisons keep the
tongue motion, even during the opening rest. The trumpet comparison changes
the first pressure pulse while keeping the lip motion. Differences include
any retained model state and do not establish realism.

The other flue pressure pairs use the network renderer’s `sample-clock`
option. Both runs advance the onset stream through quiet samples. A
renderer predating this option cannot play those new input cards.

On a `forced-bickley` card, zero jet speed freezes the convective clock.
The labium displacement reads zero during the pause, but the next attack
can inherit the last moving jet. To isolate this on the experimental F#5,
render all three pressure inputs with `--aperture-flows FILE --labium`.
At the first moving sample of the shared attack, the rested run has no
prior jet motion. With the onset seed off and no swing limiter, multiply
its displacement by the ratio of played to rested mouth flow to get the
current-flow contribution. Subtract that from the played displacement
to get the retained contribution. This requires the same nonzero starting
speed, jet geometry, clock and a nonzero rested mouth flow.

Pass `--cello-motion` to `tools/phrases/phrases.py` to compare two captured
strokes on open A3 and D3. Use **1** and **2** in **Bow motion** to switch
between simulations at the same gain. Follow the signed bow speed and distance
from the bridge above the audio measurements. The instrument uses its usual
normal force and one body resonance. The string choice and force are assumptions.

The default comparison holds both inputs steady in the middle of the stroke.
`--cello-motion speed` or `station` holds just one. The 150 ms blends preserve
the endpoints, signed travel and mean position. `constant` uses the stroke
means from the start and changes the attack. `lag` pairs speed with the bridge
distance measured 36 frames earlier, changing the initial and average distance
as well as the timing. `--cello-motion all` produces 20 pairs from 24 renders.

For the coupled shell comparison, start with a four-string material performance
whose first string is the KS510 D3, its v4 body profile and matching packs.
Run Instrument Lab's `tools/render_material_strings.py` twice on those inputs
with `--string-index 0 --bow-mean-station`. Use the two `--bow-card` files
`cello/D3-1897-neither.performance` and `cello/D3-1897-speed.performance`
from `--cello-motion speed` (or the pair starting at 2404). Keep the same
48 kHz clock and pressure scale. Then run
`python3 tools/phrases/phrasekit.py --cello-shell CAPTURED_DIR STEADY_DIR OUT_DIR`
and `python3 tools/phrases/analyze.py OUT_DIR`. The plot uses the fixed stroke
mean in both clips. Only speed changes between them. These are two simulations
of an assumed D3, without a matching recorded performance.

The panel reports the standard deviation of ten 50 ms Hann-windowed RMS levels
in dB from 0.30 to 0.80 s after removing a linear trend. The result can depend
on the bow update rate. For the first A3 stroke the steady control showed less
variation at 1,920 Hz and more at 6,000 Hz. These are listening experiments.
There is no matching sound recording or force trace in the input.

The 240 Hz marker data come from Pamies-Vila, Mayer, Matusiak and Chatziioannou
([2024 dataset](https://doi.org/10.5281/zenodo.10696680),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The two excerpts use frames 1897–2165 and 2404–2688 of the
[derived motion](../../data/instruments/descriptions/players/derive_cello_bow_kinematics.py).

`--recorder-cycles` adds four fixed fingerings with rising and falling pressure.
Choose a pressure to compare estimated frequency and relative level on
both ramps, then press **Rising** or **Falling** to hear each passage.
The pitch trace follows the sound through both ramps. The labels identify
fingerings, so the site gives no single pitch grade for a sweep.

For just these four sweeps, use fresh directories on the render host.
The job list puts the output path first. The native renderer takes the
performance first. Run one card at a time with the same binary.

```sh
tools=apps/instrument-explorer/tools/phrases
python3 -IB "$tools/phrases.py" data/instruments/descriptions JOBS --recorder-cycles-only
for card in JOBS/recorder/*-cycle.performance; do
  RAYON_NUM_THREADS=2 timeout 350s music_render wind "$card" "${card%.performance}.wav" || exit 1
done
python3 -IB "$tools/phrasekit.py" JOBS JOBS/plan.json JOBS/extra.json OUT
python3 -IB "$tools/analyze.py" OUT
```

The optional `extra.json` and a reference bank can both be absent.
The pressure trace follows the command from the start of
the rise through the end of the return. It includes the hold. Play a row
to hear a stretch of at least 100 ms in one pitch band. The first two
bands extend three semitones either side of the nominal pitch at A = 409 Hz
and its octave. The peak column tracks the strongest spectral bin within
the receiver band. A mixed tone can have a much lower estimated pitch.

The **Artificial mouth** buttons play the simulation at the jump pressures
read from [Terrien et al., Figure 10](https://arxiv.org/pdf/1403.7487v1#page=8)
for ramps of ±100 Pa/s. The [five fingerings](../../data/instruments/descriptions/recorder/validation/register-thresholds.tsv)
include G4, which has no two-way sweep here. The model uses a different
alto and ramps at 99.5 Pa/s. The ±5 Pa allowance covers reading the plot.
Neither the supply pressure at a microphone frame nor the pitch band
identifies a physical switching threshold. No measured pressure selects
a simulated pitch or alters a gesture.

In **Jet angle**, switch between the moving and fixed jet with keys 1 and 2.
Each flute and pan pipe pair uses the same breath on both sides. The turns
begin at 0.4 s, after the pressure rise. They reuse the prescribed angles
from `flue-embouchure.performance`. The player applies one gain to the pair.
The spectrogram follows the moving jet. On the analysis page the curves
show both simulations, with one common peak for the loudness comparison.

For the whistle, `--clare-holes wall` uses the measured 0.3 mm tube wall.
`--clare-holes corrected` also applies the solver's matching volume and series
length to closed holes. Both use the open chimney's inner length. Either
choice works independently of `--whistle-jet`, which already uses the wall
by default. To hear the effect on one fingering, pass the same option to
`flue_instrument_description.py` with `--config tin-whistle-fs5` and render
each resulting card with `music_render wind`.

## Publishing

```sh
python3 apps/instrument-explorer/tools/publish.py   # dist-cf/instrument-tests/: AAC audio, licence filter
npx wrangler deploy --config apps/instrument-explorer/cloudflare/wrangler.jsonc
```

The share cards (`share/og.png` 1200x630, `share/twitter.png` 1200x600) show the spectrograms of the
trumpet fanfare, simulated above and recorded below. `node tools/share/render.mjs` draws both beside
itself (it needs ImageMagick 7 and the `next` package); copy them to `share/`. The spectrograms are
packed in the script: after a phrase re-render, `node tools/share/render.mjs --check-site <built site>`
says whether they are still the page's. `publish.py` refuses to run without both images.
`tools/share/card.py` photographs the earlier design, `og.html`, for any other phrase.

`publish.py` converts every FLAC the data points at to AAC (`.m4a`, Apple's encoder, 160 kbit/s).
It drops the audio of recordings that may not be redistributed, rewrites licence texts to say what
each licence allows, and strips build-host paths. It refuses to finish if any text names the
private product. The names are regular expressions in `~/.config/instrument-explorer/private-names`, one per line, kept
out of this repository, and it refuses to start without that file. Only files the data points at are copied, and outputs newer than their source
are reused. Files an earlier build left behind are never deleted; they are listed in
`dist-cf/.assetsignore` so they are not uploaded. The assets-only Worker `frankensim-instrument-tests` serves
`frankensim.org/instrument-tests/*`; everything else on the domain is untouched. New assets can
take about 30 s to appear after a deploy.

## What is in it

- **Listen** (home): a featured player and every phrase as a card you can play in place, filtered
  by scales, chords, melodies and grooves, or rows of notes. Each phrase page has the spectrogram
  with the notes it asked for drawn on it (dashed where asked, solid where it actually sounds when
  more than 50 cents off), a note strip with the measured pitch, and how it was made.
- **Instruments**: one card per family, with an honest badge. A measure is *inside* when our gap to
  the recording is no larger than the spread between real recordings of the same note. *Close*
  means every measure is inside, *mixed* at least half, and *off* less than half. The badge shows
  the weaker of the loose and same-note rulers.
- Family pages:
  - **Hear it**: the family's phrases.
  - **Compare**: the simulation and the recording play in lock-step, and switching between them
    (keys 1 and 2) keeps the playhead. It has a blind test, the grader's spectrogram and scalogram
    maps with a difference map, and the provenance of both clips.
  - **Grades**, **History**, **Qualification**, **Timeline** and **References**.
    Under **Violin → Qualification → Bow force on a monochord**, tap a strip
    or use the arrow keys on the slider. Each step compares the same force
    across three bow positions on D and on two models of E. The E models
    share a tuning but differ in bending stiffness.

    Each mark comes from one of the [441 archived simulations](../../data/instruments/grades/violin/bowed-card-sweep-monochord-6f2e42ec7.jsonl).
    Green requires both a playable result and a slip fraction within 25% of
    the bow position β. Amber means playable without that match. Open
    **Compare force limits** to see the first and last matches alongside
    the [bowing-machine fits](../../data/instruments/descriptions/violin/schoonderwaldt2008-monochord-limits.tsv).
    The lower and upper limits scale as 1/β² and 1/β respectively, as do
    their [coefficient standard errors](../../data/instruments/descriptions/violin/schoonderwaldt2008-monochord-sources.tsv).
    The experiment and simulation use different motion detectors. These
    comparisons carry no violin grade.
  - In the qualification ladder, expand **Missing measurement** to see
    which physical quantity a gate still needs and why the available
    experiment cannot set its tolerance.
  - Under **Clarinet → Qualification**, choose a lip position and tap the
    flow chart or move its pressure slider. The four reeds share a pressure
    grid. Gaps in the [M30 readings](../../data/instruments/descriptions/clarinet/validation/taillard2018-exciter-static.tsv)
    stay blank. The peaks are sampled maxima of static flow. At the same
    settings, channel area and tip displacements show averages across a
    separate group of 40 broken-in reeds. The separate
    [BD4 measurements](../../data/instruments/descriptions/players/reed-lip-force-gaillard-2024.tsv)
    compare repeatability on one reed with variation across 50 reeds.
    Neither experiment measures the onset of oscillation.
  - **Alto saxophone → Qualification** includes a clearly separate tenor
    reference. The [TL5 data](../../data/vv-corpus/acoustic/acoustic-v1.tsv)
    from [Gazengel et al.](https://doi.org/10.1051/aacus/2024082) show
    how much pressure one newton of lip force adds for each reed type.
    These measurements do not grade the alto.
- **How we grade**: the gate ladder with where each family stands and how one note is graded (a
  real example). It also shows every measure with how often the simulations pass it, the rulers
  checked against a second library, the score over time, and the measured pitch of every note
  each family can play.
- **Decisions**: the owner decisions, rulings, findings and grading-method changes that steer the
  program, from `decisions.json` (hand-written), plus the owner-decision beads.
- **Activity**: commits and closes per day, and the milestone matrix across families.

## Layout

| Path | What |
|---|---|
| `index.html`, `css/`, `js/` | the app: plain ES modules, no build step, no external libraries |
| `tools/sync.sh` | mirrors the hosts into a fresh `mirror-<UTC>/`, hard-linking files that did not change |
| `decisions.json` | the decision log shown on the Decisions page; edit by hand |
| `tools/build.py` | stdlib Python plus `ffmpeg`: writes `site/{index,process,provenance,decisions,phrases}.json`, `site/family/*.json`, and FLAC audio and webp maps |
| `tools/serve.py` | a local server with byte ranges for seeking; the app at `/`, the data at `/data/` |
| `tools/publish.py`, `cloudflare/` | the public build and its Worker config |

Hosts default to `trj-ts` (grading tree and recordings) and `ts1` (lane renders); override them
with `IE_TRJ` and `IE_TS1`. The work-in-progress render paths are listed at the top of `sync.sh`.
Status, grades history, claims and milestones are read from `origin/main` (`build.py --ref`).

## Credits

University of Iowa Electronic Music Studios, Musical Instrument Samples. The kit groove recording
is the Salamander Drumkit by Alexander Holm (CC BY-SA 3.0). The other sources' credits and
licences are shown next to each clip on the References tab.
