# The two Ds in Marcello’s A minor sonata

[Listen to the four movements](https://frankensim.org/trombone/) · [Play live](https://frankensim.org/trombone/?play=1)

Eight seconds into the Adagio, listen to the E coming down to D.
The player brings the slide almost home. Four seconds later the C goes
up to the very same D, this time with the slide about 30 cm out. How
can drawing out a tube make a higher note?

Choose [**Two positions**](https://frankensim.org/trombone/?view=study&t=8.22#studio). The first D uses the fifth resonance of a short
tube. The next uses the sixth of a longer one. Look below the slide.
Start with the pressure peak at the mouthpiece. Follow the line to
the dot at the bell. Count five humps the first time and six the
next. Switch to **Bore** to see them inside the horn.
Compare the spacing between harmonics at the bell in
**Spectrum**. Then play the change yourself. Hold a key, select
**Same lips** and draw the slide out. The change of air column can pull
the lips along, stop them or make them jump to another resonance.

## A listening score

[Benedetto Marcello, Sonata III in A minor](https://imslp.org/wiki/6_Cello_Sonatas,_Op.1_(Marcello,_Benedetto))
comes from the collection for cello and continuo. This reading follows
[Hakan Kilman, trombone, and Thomas Preuss, piano](https://www.youtube.com/watch?v=img8duUBFpc).
I transcribed the solo line from the supplied stereo recording. The
pianist gives valuable clues to the beat during a breath. At unisons
I followed the sustained stack of brass harmonics across the decay of a
piano attack. An ear and a spectrum can disagree about the instant of
a change, especially at a lip trill. The written times are my reading
of those boundaries.

| Recording clock | Listen for | Try this view |
|---|---|---|
| 0:00 · I. Adagio | A single A, held for nearly four seconds before the C | Watch the [right wrist](https://frankensim.org/trombone/?view=person&focus=slideHand&t=2.8#studio), then the two Ds at 8.04 and 12.27 s |
| 1:31 · II. Allegro | The answering bass at 1:38 and again at 2:27 | Follow [thumb and fingertips](https://frankensim.org/trombone/?view=person&focus=pads&t=98.42#studio) through the long reaches, then watch the [lip shake](https://frankensim.org/trombone/?view=mouth&focus=contact&t=133.10#studio) near 2:13 |
| 2:55 · III. Largo | Repeated notes within a single long breath | Slow down [the tongue](https://frankensim.org/trombone/?view=mouth&focus=tongue&t=176.965#studio). It can brush the stream without closing the passage |
| 3:50 · IV. Allegro | The turn around 4:30 and the final descent | Compare a change of resonance against a change of length. Follow the [air remaining in both lungs](https://frankensim.org/trombone/?view=breath&focus=diaphragm&t=270.1#studio) |

The reference is 44.1 kHz stereo. The simulation starts at zero on
the same clock and runs for 293.895 s. The score contains 741 pitched
events from A2 to A4, 49 rest marks and 35 phrases. Bars are local
rehearsal numbers. The word *onset* in the score means the intended
musical instant. The player can prepare before it and the sound can
arrive later. The piano, microphone signal and room of the recording
are absent from the solve. There is no background track.

Under `data/instruments/phrases/`, read `marcello-sonata.tsv` for
pitches, times, slurs (~), marked attacks (!), separations (.) and
breaths (−). An optional `@` selects the harmonic, so `E3.@4` means
a detached E3 on the fourth resonance, far out on the slide.
On a rest, the dynamic sets inspiratory effort. Two faint sounds
just before the first Allegro suggest taking air in two short
draws. Read `-mp/89.963-90.206/90.510-90.752` as opening the
corners twice during that rest. The second draw depends on how
much air the first took in. Before the Largo, `n` on the first
interval asks for a quiet nasal recovery before preparing at the
lips. These are interpretive choices. Movement breaks in the
recording include edits and we cannot tell who took each breath.

A slash introduces a note’s opening, crest, ending and
fractional time of maximum effort. Otherwise it follows the phrase
in `marcello-reading.tsv`, which also gives the words in the listening
guide. Both tables are human-readable inputs to `score.ts`. Pitch
and phrasing are independent. The tuning standard is A4 = 440 Hz,
including in the live keyboard.

## What makes a sound

Each run starts with still air. There is one continuous solution for
the brass instrument and another for gold. A score sends the same
orders to each, including the arm’s expectation of the brass load.
The solver accepts respiratory effort, tongue and airway commands,
soft-tissue settings, hand targets and anticipated load. It never
receives the desired acoustic frequency. The loop can be tested by
turning the live breath down until the note fails to start.

1. Two lungs supply a vocal tract. A moving jaw opens the corners
   on an intake. The tongue can close the airway against resistance.
   Air left in front of the tongue is still free to ring or escape.
2. Two opposed lip edges move both downstream and apart. Pressure
   drives them and they displace the gas. A viscous slit and the
   accelerating jet set flow through the opening. Even when the jet
   falls to zero there can be flow due to the motion of the lips.
3. The cup, throat, slide and flare send waves back to the lips.
   Pressure lives on nodes of a one-dimensional staggered grid,
   volume flow on edges. A compressed fraction s gives excess pressure
   `P₀ ((1 − s)^−γ − 1)`. Thermoviscous losses act at the walls. A
   quadratic viscosity spreads steep fronts. The gas model leaves
   out mean convection and transverse flow around bends.
4. The arm moves the palm. The thumb pushes one side of the hand
   brace. The index and middle fingers push the other side. Contact
   can unload completely. Their resultant, gas pressure and guide
   drag accelerate a separate slide mass. Stops bound its travel.
5. Motion of the bell wall exchanges volume and work with the bore.
   The open end sends energy into the room. A second source at the
   mouth carries the sound of drawing breath through the corners.

### The slide is two pipes

If the hand brace moves out by x metres, the acoustic path increases
by 2x. The nominal path here is 2.719 m in first position and 3.929 m
at the far stop. The effective length at a resonance differs because
of the cup, the varying cross section and the radiation load.

`fs-duct/src/finite_line.rs` gives an interior interval of uniform pipe
a length port. Each edge’s inertance and each node’s stored volume
change with that length. The resize preserves inertance times flow
and compressed volume before applying swept volume. An added length
ΔL takes A ΔL of gas, where A is cross-sectional area. The end nodes
own half a moving cell each. Those same weights give the mean pressure
for the return force. The two-to-one length ratio multiplies this
force by two at the brace. The body sees the mean reaction of the
preceding frame.

The laws also apply to an expansion joint, a pneumatic strut and a
telescoping inlet. Checks include area times stroke, the extra acoustic
transit time ΔL/c and unchanged signals for an idle extension. The
opposed grip in `fs-biomech/src/limb/opposition.rs` can hold a carriage
on either slope of an inclined rail. The steady forces must balance
the imposed load, and the sign must reverse. In the coupled check the
slide’s momentum change is accounted for by the contacts, gas and
guide. There is no spring tether to the target position.

In a 14.4 s rehearsal of the opening I replayed the same player
orders twice in one binary, first with the slide carried rigidly,
then with the three yielding pads. On brass, the two paths differed
by up to 2.37 mm and the arm effort by up to 2.97 N. Cup pressure
was 2584 Pa RMS in each case to the nearest pascal. The RMS of
their sample-by-sample difference was 210 Pa. A small shift of
phase can contribute to this difference. It is not a loudness
measurement. Turning on spatial probe capture left the raw acoustic
samples of the second run unchanged.

### A body behind the pressure

The browser and the recital use the same Rust engine,
`crates/fs-valve-column-live`. The body steps every 250 µs, with
interpolated orders. The shared adult airway and limb data live in
`data/anatomy/human/`. The trunk uses `Thorax`, the tongue and corners
use `OralSeal`, and the palm load uses the arm’s local Jacobian.
Each opposed digit has its own activated tendons, restraint, inertia
and relaxing pad. The controller supplies a steady squeeze. It cannot
put a particular force trace into the handle.

**Player → Finger pads** shows projected forces on the rod. The
amber arrow is the thumb, green the index and blue the middle finger.
Arrow lengths in the instrument frame are 1.8 mm per newton. An empty
ring indicates no pressure. The force strip compares the thumb with
the sum of the fingers. In **Grip** choose a pad depth. Below zero
is clearance, above zero is indentation. **Tendons** and **Bones**
use the same palm, brace and pad positions. The arm’s load and elbow
angle come from the dynamics. The 3D elbow swivel, shoulder placement,
skin, left support and remaining fingers are anatomical illustrations.
The player is an original study figure.

| Physical input | Value | Basis |
|---|---|---|
| Maximum effort at full lungs | 22.8 kPa | Shared player assumption using the brass-player pressure scale of Fiz et al., Chest 104 (1993), 1203 |
| Inspiratory acceleration | 45 ms to the flow of a 1500 Pa draw with a 10 mm jaw drop | Assumption for the rise of a breath |
| Nasal passage | 200 mm², 250 kPa s/m³ | Estimates. These breaths refill the lungs silently |
| Tongue bias beyond closure | At least 1.5%, with force allowance for a 35 mm² blade and 0.15 N margin at 1.5% per 0.35 N | Heuristic in `body.rs` |
| Blowing passage | Seven radii over 165 mm, tongue port, 5 mm supply length | Assumed tract in `recital.json`, separate from the inspiration profile |
| Intake passage | 44 sections giving 45 area stations | Story (2008), table I, open [ɑ] profile. For quick breaths use a 262 mm² floor. One standard deviation above the male group mean of 221 mm² in the rapid breathing task of [Scheinherr et al. (2015)](https://lab3sr.gricad-pages.univ-grenoble-alpes.fr/people/bailly/pdf/Scheinherr_etal_MEP2015.pdf#page=6), table 3. Assumed open throat, no measurement of this performer |
| Inspiratory jet | 223.4 mm² effective area | Divide the glottal area by √1.375 to give the pressure loss of a rounded entrance. The [classical glottal coefficient](https://pmc.ncbi.nlm.nih.gov/articles/PMC3078031/) is a phonation estimate borrowed for this direction of flow. The choice was made by ear against a sharper contraction. The intake observes the flow through the corners, with no second subtraction of air from the lungs |
| Corner outlet | Last centimetre tapers to the two corners at 0.105 rad jaw opening | Fixed acoustic approximation in `wind_phrase.open_tract`. The changing flow still comes from the jaw and lungs |
| Lip slit | Width 12 mm, edge thickness 1.5 mm, hinge at 0 and 5 mm, parabolic sag 0.64 mm | Model assumptions. The width has an artificial-lip precedent in Cullen (2000), table A.2. The human posture here is unknown |
| Open and closed lip Q, contact | 7.5 and 0.5, contact multiplier 3 | Assumptions in the two-direction flap model, following the approach of [Adachi and Sato](https://doi.org/10.1121/1.414601) with curved edges as motivated by [Bromage et al.](https://hal.science/hal-00474644) |
| Wrist at home, projection and hand angle | (105, 145) mm, 0.70, 0.40 rad | Estimated reduced arm geometry. Some of the stroke is taken up at the shoulder |
| Hand mass and joint speed limits | 340 g, (18, 24, 26) rad/s | Assumptions for a rapid reach |
| Arm force limit and response | 146 N, 9 ms | Assumed available effort and servo time scale |
| Grasp | 16 mm available travel, 8 N static squeeze per side | Player choice. Index and middle share the load at preparation |
| Thumb, index and middle reach | (70.3, 19.1), (74.8, 7.4), (77.5, 15.6) mm | Projections of the illustrated knuckle-to-pad geometry |
| Muscle shortening speed | 65 mm characteristic fibre length | Estimate for the shared force–velocity law in `fs-control` |

Intake sound uses the shared `SuctionLine` and `MatchedRestriction`.
That observation path is one way. It takes the already credited
inspiratory flux and computes the wave that escapes from the mouth.
It neither fills the chest a second time nor feeds acoustic pressure
back to the lips. Turbulence uses fixed streams 1973 for the blowing
jet and 7211 for the intake.

## What changes when the instrument turns to gold

The acoustic geometry is deliberately held fixed. The bore comes
from the Conn 88H template in A. C. P. Braden’s Edinburgh thesis
(2006), table 5.1 and figure 5.3. See
`data/instruments/descriptions/trombone/tenor-trombone.head`. Only
its bore stations enter this recital. The earlier held-note example
in that directory has its own lip, clock and microphone. The interior
of the first 261.45 mm was digitized from a figure. The adjacent
`braden2006-fig5-3-leadpipe.tsv` explains how. The main bore is
13.90 mm in diameter and the bell opens to 217.2 mm.

The visual instrument is a straight B♭ tenor, like the
[Conn 8H](https://connselmer.com/instruments/trombones/conn-symphony-tenor-trombone-in-bb-8h).
This is a study design. The recording does not identify a measured
specimen for comparison. The wrap is constrained to close on the
acoustic path. From the joint at 119 mm and a 43 mm radius slide bow
one obtains an 819.87 mm straight run to the start of the bow. A
70 mm tuning bow turns the return leg towards a bell 424.19 mm in
front of the mouth. There is no F attachment. The water key stays
shut. The study leaves out leakage, condensate and rattling fittings.

The independent variable in the experiment is the material card for
the metalwork. The moving tubes have an assumed 7.69 mm outside
radius and 0.26 mm wall. The hand brace is a 5.8 mm radius tube
with a 0.55 mm wall. Add 4.6 cm³ for the fittings. The guide has
a linear drag of 0.26 N s/m. The same estimates apply in both runs.

| Quantity | Brass | 14K gold |
|---|---:|---:|
| Card in `data/matdb/seed-v1` | brass-cartridge-c26000-mil-hdbk-698a | gold-14k-px0314 |
| Density, kg/m³ | 8525.4 | 13600 |
| Young’s modulus, GPa | 110.316 | 80 |
| Poisson ratio | 0.333 | 0.35 |
| Moving slide, g | 200.73 | 320.22 |
| Modelled flare including wire, g | 430.36 | 686.52 |
| Axisymmetric modes below 8 kHz | 9 | 15 |
| First mode, Hz | 166.11 | 112.00 |
| Second mode, Hz | 1839.76 | 1241.60 |

The gold card uses elastic proxies. The brass Poisson ratio is
derived. This experiment predicts the behaviour of these cards
with identical geometry, with no allowance for different fabrication
or heat treatment. In particular, a normal player would adapt to
a heavier slide. Here the arm anticipates the brass slide’s 200.73 g
in both cases, even in live playing. The real load in the equations
changes. Try the same pressure, position and timing first.

To see the effect on the hand, open [**Finger pads at 97.028 s**](https://frankensim.org/trombone/?view=person&focus=pads&t=97.028#studio)
and choose **Thumb pushes**. The thumb is carrying the load. Switch
to gold while paused, then choose **Fingers brake**. Just 50 ms
have passed. The slide is still moving out, but the force on the
brace points back towards the player.

| Net force on the brace, N | Brass | 14K gold |
|---|---:|---:|
| Thumb pushes, 97.028 s | +14.8 | +34.0 |
| Fingers brake, 97.078 s | −16.2 | −32.4 |

### Where the metal enters the sound

The bell from the rear bow to the wire is a shell of revolution.
`tools/revolved.py` forms the stiffness, mass and volume ports of
conical elements with axial and radial motion and rotation at each
end. The wall is assumed to be 0.48 mm thick with a 2.8 mm wire.
The bow and two braces 352 and 481 mm from the rim give elastic
supports. The assumed loss factors are 0.001 for the metal and 0.1
for the mounts, weighted by the share of modal strain energy in
the supports.

The offline reduction keeps all axisymmetric modes through 8 kHz.
Pressure on 448 axial bands produces modal forces. Modal velocity
changes gas volume through the transpose of the same map. The Rust
gas solver advances those modes. Switching metal can therefore change
sound even after the slide has come to rest. The sound radiates through
the air ports. There is no added recording of a ringing bell. Oval
modes, higher circumferential modes and sound radiated directly
by the metal are outside the model.

The reduction tests check a pressurised open pipe, thrust of a
nozzle, axial resonance and a round plate. Increasing resolution
from 420 to 640 stations left the mode counts unchanged. The largest
frequency differences relative to the finer grid were 0.12% for
brass and 0.23% for gold. This compares discretisations with the same
assumed supports. It cannot determine the stiffness of a real mount.

## Four places to listen

For **Radiation**, choose a frequency and turn the instrument end
on. The distance to the coloured surface represents relative pressure
amplitude in that direction. The level beside the listener uses
the strongest sector at that frequency as its reference. Watch the
difference between 120 Hz and 4 kHz as you walk around to the
player’s side.

| Pair of ears | Distance from bell | Angle to axis | Directivity near 4 kHz |
|---|---:|---:|---:|
| Stalls | 2.52 m | 6° | −0.7 dB |
| Beside the bell | 1.50 m | 56° | −16 dB |
| Player | 0.56 m | 160° | −40 dB |
| Balcony | 9.95 m | 23° | −3 dB |

The last column compares directions at equal distance, before the
room. Each pair has 18 cm spacing. The player’s pair faces outwards.
The other listeners face the bell. The nearest seat to the bell
can miss most of its direct high frequencies and still hear them
in the reflections.

* `mouth_field.py` launches a pulse down the final section and
  solves the axisymmetric linear wave field outside the mouth.
  It extrapolates from 64 and 96 cells per radius, integrates over
  a closed surface and normalises angular power to the open-end
  load. The result has 30 sectors and 61 frequencies, 60 Hz to
  14 kHz. The radiation calculation assumes a rigid flare of
  identical shape in both takes. It gives far-field magnitude.
  Near-field phase and the player’s head shadow are omitted.
* `trombone-room.py` uses the shared room solver with 30,000 rays,
  seed 7241, up to 18 hits and 680 m reach. The study room measures
  10 × 16 × 6.4 m, with brick, occupied seats, plaster on lath and
  a wooden stage. The bell centre is (4.73, 4.08, 1.57) m. The
  slightly downward aim is the same for every listener. The corner
  intake has its own location and an isotropic response. This room
  was designed for the study.
* At each ear, sum the convolution of each volume-flow derivative
  with its causal room response. Propagation time is retained. All
  eight stereo tracks share 16 Pa full scale. No pitch correction,
  dynamic compression, gain matching between seats or edits between
  notes enter the signal. Audio is rounded once to 16-bit PCM.
  Four-second FLAC blocks are cut after convolution. The live
  instrument applies the same impulse responses in Web Audio.

## Playing the score

The measured input from the performance is the sound of the mixed
recording. Its timing, pitch names, overlaps, stresses, slurs and
places to draw breath are transcriptions or listening judgements.
The following numbers specify this virtual player. They make no
claim about the performer’s lung pressure, tissues or fingering.
The sources are `apps/instrument-lab/src/trombone/player.ts`,
`positions.ts`, `score.ts` and the two tables mentioned above.

### Choosing the air and lips

The settings came from blowing this model in isolation, moving the
slide through a resonance, varying the air, stiffness and amount of
free edge, and listening to attacks in their phrases. I compared cup
pressure against equal temperament. All the numbers in this subsection
are playing heuristics. A second player could use a different
combination. Only the player’s posture and effort change
as a function of the score.

Write m for the MIDI key number, f for `440 × 2^((m − 69)/12)`
in Hz and B for the frequency of key 58. Read each list left to
right. A pair such as 48 → 16.2 applies through key 48 inclusive.
The next pair starts at 49. S is the clamped smooth step
`S(u) = z²(3 − 2z)` with z clipped to [0, 1].

| Setting | Playing heuristic |
|---|---|
| Nominal effort, Pa per Hz | 48 → 16.2, 53 → 15.6, 60 → 15.1, 62 → 14.4, 64 → 13.2, 67 → 11.9, higher → 12.2 |
| Register support | Multiply effort by 1.28 × [1.155 − 0.16 S((m − 51)/7) − 0.09 S((m − 60)/9)] |
| Glottal opening, mm² | 53 → 47, 58 → 38, 68 → 32, higher → 45 |
| Lip roll fraction r | 48 → 0.67, 60 → 0.77, 62 → 0.735, 65 → 0.78, higher → 0.81 |
| Effective edge mass | 294 r B/f milligrams |
| Free resonance ratio b | 45 → 1.083, 51 → 1.070, 53 → 1.043, 56 → 1.030, 59 → 1.012, 62 → 0.990, 65 → 0.963, 67 → 0.948, higher → 0.955 |
| Stiffness | Mass in kg × (2π b f)², in N/m |
| Resting projection | 1.25 + 0.085 (m − 58) mm |
| Resting half-opening | 0.17 (B/f)¹·⁵ mm |
| Through B♭2 | Free mass and proportional stiffness at 65% on 40, 41 and 45, 80% on 42 and 46. Other keys retain full mass |
| Low lip tension | Through 46, scale b by 0.955, except 0.93 on 45 and 0.98 on 46 |
| Low projection | 0.95 mm through 44, 1.20 mm on 45, 0.65 mm on 46 |
| Long positions in the bottom register | Narrow the resting opening by 8% on 40 and 41 to stabilise attacks. These two keys occur only in live playing |
| Top two keys | Double the opening, raise b another 3% on 72 |
| Short lower note in a lip shake | Scale b by 0.965 for a slurred return of at most 135 ms |
| Change of posture | 85 ms after more than 170 ms rest, 23 ms within a slur, otherwise 38 ms |
| Anticipation | Put 60% of that transition before the lead point. Lead by 66 ms after rest, 23 ms into the lower shake, 14 ms into another slur or 36 ms on a tongue stroke |

### Effort, articulation and breathing

The indications pp to ff have ranks 0 to 5. Dynamics and the position
of each crest in the score are player choices. Interpolate smoothly
on both sides of each crest. The table gives the heuristic translation
to physical orders. Times are relative to the written attack. A
negative time means the gesture is already underway.

| Gesture | Setting |
|---|---|
| Phrase and local arches | Effort scale A = 0.972 + 0.093 (rank − 3) over a phrase, replaced by 0.56 + 0.134 rank for a local hairpin |
| Scaled aperture | 0.72 + 0.28 S((A − 0.54)/0.55) |
| Weight on entry | Add 8.5% marked, 4.4% detached, subtract 3% slurred. Release the weight after 40 ms over up to 270 ms |
| Shape without a written hairpin | Over 420 ms, add 8% of a half sine less 4.8%. Shorter strokes fall linearly from +4.7% to −4.7% in the Allegros, ±3.4% elsewhere |
| Breath drift | Sinusoids at 9.4 and 5.7 rad/s, weights 1.4 and 0.8%, second phase advanced by note index k in radians |
| Developing vibrato | 4.86 Hz plus phase terms 0.037 and 0.064 cycles at 7.8 and 2.6 rad/s, second phase advanced by k. Depth grows between durations 320 and 920 ms and between ages 110 and 580 ms |
| Vibrato depth | 3.9% effort, 2.9% stiffness. On long notes grow both by up to 54%, with the product of two smooth steps over durations 2.1–2.9 s and ages 0.84–1.92 s. Add 0.5% stiffness drift at 12.1 rad/s |
| Fresh attack | Add 12.5% marked, 18% after at least 100 ms rest or 10% ordinary. Rise from −45 to −5 ms, fall from +1 to +56 ms. Omit on slurs |
| Short joins | Below 80 ms pause, ease pressure 25% from −67 to −40 ms then restore over 51 ms. On both sides of the note change, let effort dip by 38% from up to 84 ms before −62 ms, scaled to 34% of the previous duration, recovering by −22 ms |
| Descending lip slur | Give up to 46% of effort as posture changes at 1.4 times the normalised transition rate, restore from −9 to +22 ms |
| Drawing the slide in on that slur | When the gap is under 20 ms, set I = S((inward travel in mm − 30)/68) × S((previous duration in ms − 180)/100). Lead posture by another 6I ms and reduce the 46% dip to (46 − 16I)% |
| Preparation for that inward shift | Lower support 32I%, narrow the lip gap 112I µm and reduce the lip’s free frequency by 1.2I%. Ease in from −100 to −57 ms, release from −13 to +8 ms. Renew support by 17.5I%, rising from −12 to 0 ms and falling from +27 to +75 ms |
| Starting and ending a breath group | From an 80 ms pause, raise support over 30 ms starting 62 ms early. Taper the last 31% of a note, at most 180 ms, continuing 41 ms past the mark |
| Tongue motion | Rise and fall in 19 ms each. In both Allegros, rise in 14 ms and fall in 13 ms |
| Blade release | Lead by 39 ms below key 54, 24 ms from 63 up, 29 ms between, up to another 2 ms for a running bass |
| Blade hold | 12 ms under a same-register slur, 27 ms for a slurred repeat, 41 ms on other repeats, 52 ms on a leap of at least seven semitones, otherwise 27 ms fast or 37 ms slow |
| Articulation choice | Add up to 48 ms or 13% of the preceding detached stroke. Wait 5 ms after the last attack or 17 ms into a rest. Omit across a slurred change of partial |
| Gentle attacks | On a slurred repeat ease from 97.2% to 96.8% depth as the preceding duration grows from 1.35 to 2.75 s. On a slur to another pitch on the same partial, ease from full closure to 96.2% over 0.5 to 1 s of preceding duration |
| End | Raise the blade 20 ms into the last rest, taking 34 ms. End the release over 14 ms |
| Narrowing before the blade seals | Centre 95 ms before a change from a detached stroke, 71 ms fast or 77 ms slow, at most half the available note |
| Width of that gesture | Approach over at most 43 ms detached, 40 ms otherwise and 62% of the lead. Finish by 36% of the lead or 32 ms before the change, whichever is shorter |
| Depth of that gesture | Full after detached, 76% fast, 56% slow. Decrease effort by up to 84% and half-opening by up to 250 µm, 52 µm less at speed |
| Running bass weight R | In the Allegros, S((270 − duration in ms)/70) × S((60 − m)/3) |
| Running bass pulse | Rise over 32 ms starting −44 ms, fall over 25 ms ending 44 ms before release. Scale by R |
| Pulse strength | Add 14.5% + 4.5% S((1.06 − strength)/0.25), 12% more of that increment through key 54 |
| Pulse posture | Widen the throat up to 10% and increase lip half-opening 4% |
| Inhalation on a rest | Above 140 ms, allow 3 ms to finish the release plus up to 170 ms more as the rest grows from 700 to 1290 ms. Leave 62 ms to charge the passage. Ease in and out over 22 ms |
| Breath marks | Inward effort 680, 935, 1290, 1800, 2490 or 3400 Pa for pp, p, mp, mf, f or ff |
| Shape of a draw | By mouth, start at 88% for intervals through 430 ms. Reduce that floor smoothly to 58% by 680 ms and fill the rest of the effort with a half sine. Unless marked, use the duration of the rest and switch to the nose for rests over 1.8 s. Only flow through the mouth feeds the intake sound |

### Finding a route

A player can take the same note in several places. Try the
[descending G, F, E](https://frankensim.org/trombone/?view=study&t=99.1#studio). Take the F on
the fourth harmonic in sixth position. That lets the hand move
out through all three notes. Coming in to first for F pulled the
G sharp as it ended. In the score, `@4` after the touch marks this
choice. In the [second descent](https://frankensim.org/trombone/?view=study&t=143.28#studio),
the low E and the leap to D use harmonics four and seven.

The score player works backwards from the cost of the complete
line through those three choices. In live playing
there is no lookahead. Both start with `x = 1.48 (h f₃₄ / f − 1)`
metres for harmonic h and key-34 frequency f₃₄. The position label
rounds the corresponding number of semitones down from first
position to the nearest integer. The hand is free to move between
labels.

The following small corrections are **player choices** made after
isolated blows. Units are millimetres. A positive correction lengthens
the tube. End stops apply after the correction.

| Partial | Correction by MIDI key |
|---|---|
| 2 | −21 below 46, otherwise 0 |
| 3 | −18 through 48, −10 on 49 and 50, +5 on 53, otherwise −1 |
| 4 | 0 through 55, +5 on 56, +8 on 58, otherwise +4 |
| 5 | +1 through 57, +8 through 60, +14 on 61, otherwise +19 |
| 6 | +20 through 62, +15, +25 and +32 on 63–65, otherwise +30 |
| 7 | +12 through 63, +20 on 64, +31 on 65, otherwise +22 |
| Higher | +8 from 69 up, otherwise +21 |

The path costs and time allowances below are **heuristics**.
They act on proposed movements. Actual position, velocity, pressure
reaction and pad loads can all be inspected separately.

| Planning decision | Setting |
|---|---|
| Candidate range | Partials 2–10, length ratio 0.98–1.422, corrected stops from −24 to 631 mm before clipping to 0–605 mm |
| Time to move distance d | Minimum-jerk quintic. Reserve at least 41 ms, with peak terms 1.875 d/T and 5.774 d/T². Plan for 3.75 m/s and 59 m/s² |
| Down a harmonic on a quick reversal | After an outward stroke lasting one note of up to 170 ms, with gaps below 20 ms, a tongued return of over 210 mm can pull the short note sharp. Aim up to 16 mm farther out. Allow 79 m/s² on both strokes, delaying approach 4 ms, return 12 ms and blade stroke 8 ms. Choices made by playing the two G–F turns |
| Feasibility cost | Squared excess of the quickest accelerate–coast–brake time over the budget, in increments of 18 ms |
| Budget | Pause plus half of up to 230 ms of the previous note and 40% of up to 160 ms of the following note |
| Position preferences | Add 0.14 per alternate, 0.23 times squared fractional reach, up to 0.20 within 40 to 10 mm of the far stop and 0.18 per partial above 8 |
| Travel cost | In metres and seconds, d/(0.05 + budget capped at 0.24). Multiply by 1.8 within a slur, add 6d for same-register slurs. Across a pause over 270 ms use just 0.06d |
| Change of register | Add 0.1 per harmonic step, another 2 if changing partial on a repeated pitch |
| Lip trills | Three or more same-position slurred notes with gaps up to 20 ms and inner notes below 180 ms. Take 30% of each correction about the first pair’s midpoint |
| Extra travel time | Up to 23% more when both neighbours last 200–520 ms or longer. Add half the pause up to 240 ms |
| Placement | Begin 53% of the stroke plus a lead before the note, also using 39% of a rest up to 180 ms |
| Lead | 43 ms normally. Shorten by up to 21 ms as previous durations fall from 235 to 155 ms, retaining another 10 ms below key 60 across three semitones. Lead a slur by 22 ms or 12 ms on return from a short lower note |
| When two reaches overlap | Borrow up to half the overlap, 24 ms at most, from space before the previous stroke. Let the later stroke finish late when necessary |
| Wrist vibrato | For notes longer than 480 ms, build over the next 680 ms of duration to at most 8.2 mm each way. Add up to 2.6 mm over durations 2.1 to 2.9 s. Limit the whole gesture by the nearer stop |
| Wrist timing | Exclude the first 105 and last 120 ms. Rise over 45% of the remainder, capped at 720 ms. Fall over 43%, capped at 260 ms |
| Wrist frequency | 4.81 + 0.24 sin(1.3 k) Hz, 0.18 Hz slower in the Largo. Phase varies by 0.066 cycles at 6.91 rad/s with k radians offset |

## Playing live

Start with **Auto slide** and touch a key. Overlap the next key to
slur. Releasing the top note of a held chord returns to the previous
key. With a note sustained, move the hand control. Try the same
gesture with and without **Same lips**. Also try lowering the breath
until you hear a gap in the buzz and then raising it again.

In [**Slide → Side**](https://frankensim.org/trombone/?play=1&view=slide#studio)
choose **Hold note**. Drag the double arrow on the brace. The green
ring shows the commanded motion, the amber dot the measured motion.
Each rail gains the distance shown by one arrow below the slide.
The length of the air path grows by twice that distance. The guide
disappears when you turn the instrument. Choose **Side** to restore it.
The slider above the keys accepts the same input from the keyboard.

A controller can join by Web MIDI in browsers that support it. The
mapping is in `data/instruments/descriptions/trombone/recital-midi.tsv`.
It includes press and release velocity, channel and note pressure,
pitch wheel and bend range, MPE, breath, modulation, expression, sustain,
sostenuto, soft, legato, brightness, tremolo and controller resets.
One air column plays one note at a time. A second input can supply
breath for the first. The physical response still has limits.
The tuner listens to the oscillation at the cup.

The following **uncalibrated playing heuristics** are in
`improvise.ts`. They are provided so a player can reproduce a gesture
or try an alternative in the code.

| Gesture | Action |
|---|---|
| Key range | 40–72, E2 to C5. Default touch velocity 0.63 |
| Nearest position | Minimise distance from the last reach in metres + 0.24 times extension + 0.028 times harmonic number. An explicit partial takes precedence |
| Live position corrections | +31 mm on 72, +8 on 69–71, −13 on 40, +13 on partial 3 below 52. End stops still apply |
| Reach | Up to 3.6 m/s and 34 m/s² in the intention. Anticipate stopping distance, then average the last 22 ms of that continuous motion, including any reversals |
| Bend | Scale the effective half-length by the frequency ratio. Allow another position when a bend runs out of slide, changing lip posture for excursions beyond 2.5 semitones |
| Lead | Hold the blade for 78% of the expected reach less 17 ms, at least 17 ms on a fresh entry or 38 ms between notes. Zero on a slur |
| Repeated key | Reserve 61 ms after the lead between attacks. Give even a tap 31 ms after its lead. Allow 43 ms of release for legato |
| Posture | Begin up to 31 ms before the blade opens, taking 29 ms articulated or 24 ms joined |
| Blade | Close in 10 ms and open in 13 ms. Return over 22 ms at the end |
| Effort on an ordinary key | Interpolate 0.63 to 1.275 with velocity, starting at 0.78 through 46 and from 71 up. Pressure adds up to 24%, soft pedal removes up to 23%. Multiply by expression and breath. Limit to 1.36, then 1.38 after the 0–130% breath slider |
| Tension | 80–120% of the preferred lip frequency, squared in the spring. Same lips holds the current length correction |
| Opening | 45–165% of the normal gap including the ±30% controller adjustment |
| Vibrato | 4.85 Hz growing over 120 ms, up to 6.8% on stiffness against 3.5% on breath. Tremolo acts on effort at 6.2 Hz up to 58% depth |
| Renewal | Between tongued notes reduce support by 72% in 11 ms. Start to restore 22 ms before the blade releases, over 24 ms |
| Slur | Ease by 49% descending, 16% otherwise, in 11 ms, then recover over 28 ms. A downward wheel change of harmonic eases up to 49% using a 27 ms time scale |
| Fresh attack | Start support 17 ms before the end of the lead and rise over 16 ms. Add a 12% impulse over 16 ms, decaying over 44 ms from +9 ms |
| Release | Taper over 87 ms less 50 ms times release velocity. Esc requests a 27 ms release |
| Refill | Draw at 2280 Pa from 15 ms after the taper through 1.55 s after release. A long hold restarts after a breath from below 13.5% to above 89% of the 4 L reserve |

The live controls can go further than the recital player. At full
velocity with the breath slider raised to 130%, a sweep of six lip
settings and thirteen notes reached 21.4 Pa beside the player. Live
playback uses 32 Pa full scale on both metals and in every seat.
It preserves the relative level across changes of control. The
microphone traces are in pascals on either page.

The live worker solves a millisecond at a time. It splits an order
at the exact sample of a controller event. A shared ring feeds
128-frame audio blocks. A message port carries the same pair of
signals on pages without shared memory. The two channels before
the room are bell and intake. The output pair after the room is
left and right. The queue starts at seven blocks on the shared
path or fourteen on the message path, growing on an underrun up
to 24. The displayed delay is that queue, before operating-system
and audio-device delay. Freezing the view retains the recent probes
while the solver continues.

### Reading the probes

* The recital has 576 bore cells and two acoustic steps per output
  sample at 48 kHz. Live playing has 288 cells and one step. The
  body clock is the same. Both use the same geometry, mode list,
  intake and listening points. The coarser grid can change how
  a note starts, especially near a boundary between registers.
* In a check of live playing, start from rest and wait 150 ms.
  Play keys 40 to 72 in ascending order, holding for 510 ms with
  310 ms between keys, velocity 0.63 and release 0.5. Keep the
  accumulated state. On the final 30% of each hold, compare the
  period from cup pressure autocorrelation and the RMS of the
  change of outlet flow per second. Across both metals the largest
  differences between the two grids were 1.64 cents and 0.46 dB.
  This is one touch and one order of notes. Soft attacks on the
  longest tubes can be more sensitive to the preceding note.
* **Embouchure** looks across the 12 mm slit. The opening is exaggerated
  vertically. At 1/400 speed a 220 Hz vibration takes about 1.8 s
  on screen. Use **Next lip closure** to see where contact starts.
* On wide screens the labels on **Trombone** carry two traces.
  Compare the green dashes of the hand target with the amber line
  of actual travel over 600 ms. The other label shows 24 ms of
  volume flow at the bell. The dot marks the current instant, at the
  centre during the recital and at the right edge when playing live.
  Each scale follows its local peak.
* **Two positions** unrolls the air column on a fixed four-metre
  ruler. The height at each tap is its root mean square pressure
  over 52 ms. The largest of these values sets the vertical scale,
  with a floor of 0.1 kPa to keep the trace quiet during rests.
  The moving dot is the end of the tube. Pulling a slide 30 cm
  lengthens both straight runs, moving that dot about 60 cm.
* **Bore** uses 81 pressure taps along the tube and nine in the vocal
  passage. In [the opening A](https://frankensim.org/trombone/?view=bore&t=2.78#studio),
  drag a finger along the pressure curve. The marker travels down
  the slide, back to the tuning bow and out to the rim. Use the
  arrow keys for one tap at a time. Home goes to the mouthpiece and
  End to the rim. Distance in millimetres follows that tap as the
  cells stretch. In **Pulse** the middle trace follows the selected
  tap. At recital speed it shows the local RMS pressure over 52 ms.
  Pause to see the signed wave sampled at 12 kHz. In live play the
  trace always has that resolution. The colours describe the gas
  inside the tube.
* **Bell modes** applies the axial and radial components of each
  computed mode to the surface. Magnification is for viewing only.
  The RMS display retains the cross terms between modes. Selecting
  one mode isolates its contribution to motion in the picture.
  The white hoop stays at rest. **Rim** shows movement along the
  axis and change in radius at the wire. **Stem** plots both from
  the socket to the rim, each divided by its labelled absolute
  peak. Ticks are 100 mm apart. Colour shows motion perpendicular
  to the resting surface. Motion along the axis slides the straight
  wall along itself but displaces air at the flare. At each station
  the local tangent follows the chord through its neighbours. Project
  each mode onto the outward normal before computing RMS. The colour
  scale runs to the largest absolute normal displacement on the wall, with
  a denominator floor of 50 nm for the sum and 0.5 nm for an
  isolated mode. The indicated gain limits the largest displayed
  component to 13 mm. The readings are always unscaled.
* **Power** includes pressure drop times jet flow, pressure drop
  times lip displacement flow and cup pressure times the sum of
  those flows. Products are formed before averaging over each
  millisecond. Lip closure is the fraction of that interval with
  a positive contact force.
* **Spectrum** reads one ear at a time. A 4096-sample window
  gives 11.72 Hz bin spacing. History advances in 384-sample steps.
  Level uses 20 µPa RMS as reference. Changing seats changes both
  the sound and its spectrum.
* During a recital the motion stream has 6 kHz source probes, 500 Hz
  body data and 250 Hz fields. Strength uses 52 ms windows at 125 Hz.
  On inspection the page can request a second at a time at 48 kHz,
  1 kHz and 12 kHz respectively. Pictures use scaled differences
  and interpolation. They never drive the audio. The outlet’s
  16-sample decimator delay is removed from the recital picture only.
  Sound retains that delay and the travel to the listeners.

## Replaying a take from source

Start in the repository root, with a new absolute directory in
`OUT` on a drive with room for both raw solutions. The development
tools use Python with NumPy and SciPy, Node with TypeScript support,
FFmpeg, Pandoc and the Instrument Lab’s Vite installation. All time stepping
of the physical device is in the Rust module. The recording is not
an input to any of these commands.

```sh
set -e
: "${OUT:?choose a fresh output directory}"
: "${RCH_TARGET_BASE:?set the build root}"
mkdir "$OUT"
export CARGO_TARGET_DIR="$RCH_TARGET_BASE/rch_target_frankensim_check"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=2
tools=apps/instrument-lab/tools
RCH_BUILD_SLOTS=1 RCH_ENV_ALLOWLIST=RUSTFLAGS RUSTFLAGS="-Ctarget-feature=+simd128" \
  timeout 3560 rch exec --require-remote -- env CARGO_BUILD_JOBS=1 \
  CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_LTO=fat \
  CARGO_PROFILE_DEV_CODEGEN_UNITS=1 CARGO_PROFILE_DEV_PANIC=abort \
  CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
  cargo build --manifest-path crates/fs-valve-column-live/Cargo.toml \
  --locked --offline --features intake --lib -j 1 --target wasm32-unknown-unknown
wasm-strip -o "$OUT/device.wasm" \
  "$CARGO_TARGET_DIR/wasm32-unknown-unknown/debug/fs_valve_column_live.wasm"

timeout 300 python3 -B "$tools/trombone-reduce.py" "$OUT/horn"
timeout 3400 python3 -B "$tools/mouth_field.py" "$OUT/horn/brass.txt" "$OUT/horn/beam.json"
timeout 1800 python3 -B "$tools/trombone-room.py" room \
  "$OUT/horn/beam.json" "$OUT/room" --space recital
for metal in brass gold
do
  timeout 3450 node "$tools/trombone-solve.mjs" \
    "$OUT/device.wasm" "$OUT/horn" "$metal" "$OUT/$metal"
done
timeout 3030 python3 -B "$tools/trombone-pack.py" \
  "$OUT/brass" "$OUT/gold" "$OUT/room" "$OUT/horn" \
  "$OUT/device.wasm" "$OUT/book" --pa 16
timeout 300 node "$tools/trombone-build.mjs" "$OUT/site/trombone" "$OUT/book"
```

Each metal directory now contains `stalls.wav`, `bell.wav`,
`player.wav` and `balcony.wav` as well as the raw probes. Serve
`site` at the web root and open `/trombone/` or `/trombone/?play=1`.
Static data objects are named by SHA-256. The generated book names
both device cards, the module, the phrase table, modes, field,
impulse responses and audio blocks.

For a shorter rehearsal, append `from=0 to=12 study` to the solve
and choose a fresh destination. This preserves the start from rest
and the raw acoustic samples, omitting the spatial pictures.
Starting later creates a fresh body at the first requested order.
Use a continuous run for an entrance that depends on the preceding
breath or on waves still in the tube.

* `frames.f32` has nine interleaved little-endian values per output
  frame. In order they are outlet flow (mL/s), cup and mouth pressure
  (Pa), lip projection and half-opening (mm), jet and displacement
  flow (mL/s), contact (N) and the arriving wave in flow units.
* `intake.f32` has one signed outlet flux in m³/s per frame.
* `gesture.f32` contains body readings, drive and orders. The
  accompanying `grasp.f32` gives palm position in metres then force
  in newtons, signed compression in millimetres and two flexor
  tensions in newtons per digit. Both files have one row per ms.
* `seen.f32` has pressure along the bore and tract, followed by
  wall coordinates in µm. Read `layout.json` for counts and clocks.
  `score.json` supplies the common score and positions.
