# Playing Scarlatti’s K. 146

The [performance map](guitar-k146.tsv) follows the [Narciso Yepes
recording](https://www.youtube.com/watch?v=vHQbhvevnm0) by ear, with a
cross-check against Staupe’s keyboard MIDI. Each row covers three beats.
Read A twice (34 bars), then B twice (36 bars). The two clocks give absolute
milliseconds from the beginning of the recording, including the opening
silence. No audio from that performance goes into the instrument.

The score uses A = 444 Hz. In 120 ms windows the prominent partials
between 215 and 800 Hz in the recording centre about 15 cents above
the A440 study in each of A1, A2, B1 and B2. That difference could
include a change of tape speed. It is a choice of pitch for the
performance, not a measurement of the original tuning fork. The live
player uses A = 440 Hz. Only the static tension changes. Both settings
use the same line mass, bending stiffness, scale and sample clock.

Read each token as pairs of decimal digits in sounding MIDI pitch. For
example, `555962` asks for G3, B3 and D4 together. A leading `~` asks the
fretting hand to change pitch on the same wire. The 1,476 pitches include
1,162 plucks, 178 hammer-ons and 136 pull-offs. The clock locates a
gesture. Individual notes can fall to either side of it, and the nail
can only leave when the string slips free.

## Player

[The player](../../../apps/instrument-lab/tools/guitar_player.py) chooses
strings, shading, attack order and articulation. Compare the spread of the
opening chords on their return. The wrist shifts the plucking position,
and the thumb and three nails approach at different angles. Eight pauses
and endings bring the little-finger side of the hand across the strings.
These are playable interpretations. The recording does not identify every
finger, contact point or force.

In the opening turn, leave the index planted on D while the middle
finger of the other hand comes back twice to the still vibrating string.
Play the inner C with a light brush, keep it under the passing D and
take it again under E. The ring finger returns to the first E just
as the middle finger plays D. The second E rings on. In D major
the same gesture quiets the open B over A. This is a fingering
inferred from the falling upper partials, with no corresponding
return in B7 where the left hand plays the ornaments. The unloaded
pad aims 1 mm below the resting line and takes 20 ms each way.
At the end of bars 1 and 3 in both A sections, shift to VII. Take
A on IV and F♯ on II. The right index and middle fingers move toward
the sound hole and let F♯ sing above the shorter A.

Let D lead the opening chord. Brush the inner B more lightly.
At the repeat of C, lift after 113 ms the first time through A
and 134 ms the second time. Near the close of A, bring the hand
toward the bridge. Take the last open D with the thumb 81 mm
from the saddle on the ordinary setting. Give it about a third
of a second before turning the hand onto its edge.

On 18 sustained notes the fretting finger rocks along the neck.
Compare the closing F♯ of A1 bar 1 with A2 bar 1. The first lean starts
earlier the first time. The player specifies fingertip travel and
turning times. The pressure of the pad, its shear stiffness, the
lengths on either side and slip govern the change in tension.
The fast turns are played straight.

In bar 9 of both B statements, shorten the high F♯ over the open A.
The ring finger lands 9.4 mm behind the fret. As the little finger
reaches for the low G, the ring finger slips 6 mm toward the bridge
over 20 ms. The last 5 ms overlap the lift. The pad loses pressure
and the grip releases a lengthwise vibration.
The fingering is one possible reading of the short sound between
the notes. We do not know which contact made it in the recording.

In B7, keep the turn on the first string and let the fretting hand
strike F♯, release it to E and come back to F♯. In the descents to
open D on the wider instrument the thumb reaches across to the
re-entrant tenth string while the index and middle fingers carry the
bass. This leaves the low D free to ring.

The repeated G in A2 passes from IV at V to the open third. The thumb
and index can overlap the two notes. In A8, D goes from V at V to the
open fourth. Contrast these pairs with the repeated A in B6 and B8,
where the two fingers pluck the same string. The middle, index and ring
fingers of the left hand stagger at V to sustain A, E and C under the
next note. Take the low C on VI at X before the open A. In A6 let the
thumb brush the open fourth lightly under A. The solo D in A8 gets the
full stroke. The string choices, overlap and stroke depths are a reading
of the performance.

Listen to the last four notes of B27 and B31. The fingers alternate
between the third and second strings so F♯ can sound under G. In the
next bar the plucking hand moves toward the sound hole. The middle
and ring fingers take high E and D in turn. As C falls to B, the
left little finger keeps the lower D sounding at XII on string IV.

[The hand](../../../apps/instrument-lab/tools/guitar_hands.py) assigns
overlapping stops to distinct fingers, with time for preparation. In a
pull-off the lower stop can already be in place. The nominal link lengths,
thumb masses, joint restraints, pad, nail and callus dimensions describe an
assumed adult. The other segment masses use published [finger data, table
1](https://ms.copernicus.org/articles/11/357/2020/ms-11-357-2020.pdf#page=4).
Flexor lever arms use [Franko et al., Fig. 2](https://orrinfrankomd.com/wp-content/uploads/2016/02/Flexor-Moment-Arm-J-Biomechanics-11.pdf#page=4).
These sources concern different hands. Joint targets are prescribed,
contact deflections are integrated, and tendon loads are model estimates.
In the anatomical cutaway, the [flexor pulleys](https://pmc.ncbi.nlm.nih.gov/articles/PMC9483560/)
and [extensor bands](https://teachmeanatomy.info/upper-limb/misc/extensor-mechanism/)
illustrate the paths across the moving joints. Their shapes are inferred.
The pulleys do not add forces on top of the measured moment arms.

In Release, try stepping back through the opening D. The wire can
roll and slip against the hard nail. See the contact model of
[Pavlidou and Richardson](https://www.ioa.org.uk/system/files/proceedings/m_pavlidou_and_be_richardson_the_string-finger_interaction_in_the_classical_guitar_theoretical_model_and_exper.pdf#page=1).
Here the [strip](../../../crates/fs-tribo/src/flexural_detent/rounded.rs)
has one bending mode and a rounded tip. As the tip springs back,
the direction of the force turns around the wire. The dark mark
shows rotation inferred from the twisting stiffness on either side
of the finger. This estimate omits travelling torsion waves. The
arrow includes force from the soft pad while it remains in contact.
The nail density of 1,330 kg/m³ comes from the material table at
[55% relative humidity](https://en.inrs.fr/dam/jcr%3A67f7facc-350e-4875-a4d9-d301ed3a29c2/19-OTTOSSON-LINDELL-FingertipModel_F.pdf#page=9).
The effective span includes some give at the nail bed. We assume
a polished edge with friction coefficient 0.20 across all six builds.

Play by hand uses the same [anatomy card](../../anatomy/human/hand.json)
and [loaded digit](../../../crates/fs-biomech/src/digit.rs) as the score.
The [reach planner](../../../apps/instrument-lab/src/guitar-gesture.js)
moves free fingertips and the wrist between contacts. A chord change
releases the old stops before seating the new ones. Adjacent nails can
play together. A thumb reaching for a distant bass must finish its last
stroke first. Actual nail escape starts the follow-through, so the
gesture and the sound share the sample clock. The free hand model
allows 2.7 m/s at the wrist and 2.98 m/s at a fretting fingertip,
including its arc above the wire. The 24 ms minimum change of finger
position and the speed limits are player assumptions.

A hammer uses the same pad and crown as an ordinary stop. For an
accent of 0.4 to 2.1 on the stroke control, the player aims for
2.24 to 3.26 mm of travel beyond the string clearance in 5.76 to
3.04 ms. The hand can ask for more travel to support a high fret.
On a pull-off, the player starts across the fingerboard towards the
next string, then lifts. This is the intermediate stroke described by
[Bradford Werner](https://www.thisisclassicalguitar.com/muting-sustaining-slurs/).
We assume a 10 ms quadratic arc. Travel depends on stroke depth and
digit. The pad sinks into the short length behind the fret. The
nearer the pad is to the next fret, the less load reaches the one
under the sounding string. As that string rolls and slips, its motion
relative to the fingertip determines which part of the pad bears on it.
When the string comes off the fret, the bend under the fingertip
becomes part of the new vibration. The finger can still touch the
wire for a few milliseconds. In Hands, Next hammer and Next pull
pause one sample into the gesture. At 1/400 speed the page advances
120 samples a second in silence.

## Instrument

The [1964 Esteso geometry](../geometry/guitar-esteso-1964-zimmer2024/specimen.tsv)
adapts the [construction plan](https://doi.org/10.5281/zenodo.11383935) by
Stefan Zimmer and Robert Mores, HAW Hamburg, 2024, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original has
six strings. The wider neck and bridge fittings for ten are adaptations.
The measured resonances provide an independent check on the six-string
calculation. They do not identify the instrument in the recording.

The [setup](../descriptions/guitar/setup.json) takes the bass action at
XII (2.6 mm) and the height under VI at the saddle (8 mm above the top)
from the g20 and g40 entries in Robert Mores’ [2021 archive](https://doi.org/10.5281/zenodo.4604577),
HAW Hamburg, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
These are two entries for a single 1964 Faustino Conde. Keep the 650 mm
nominal scale of the drawing. The archive gives a speaking length of
652 mm. The nut slots, fret plane and fall to 2 mm action on I are
assumptions. The centre of each wire sets the lever of its transverse
and axial force relative to the local midplane of the top.

The transmitted-light photographs and bracing drawing suggest a flat
strip under the bridge and two pieces across the centre joint. The
model reads the marked heights at the joint and sound hole as totals
including the plate. It assumes 0.8 mm cross-grain joint strips, a
30 mm wide, 0.7 mm thick cross-grain backing under the bridge and a
1.6 mm ring between radii 46 and 63 mm with the grain of the top.
These spruce parts move with the plate. Their offset from its midplane
couples bending and stretch. Glue thickness is neglected.

In the construction views, the back follows the lengthwise arch and
transverse camber used for the shell. The braces follow the surveyed
centrelines, with rounded profiles and tapered ends inferred from the
photographs. The heel uses the widths in the neck drawing. The marquetry,
label, tuning machines and string ties are illustrations. The six-string
uses the coloured stops seen in the bridge photograph. The ten-string
adds two rollers per side and uses looped ties. For the close-up winding,
the line mass is apportioned between a cylindrical core and a single
close helix, assuming 1,150 and 8,900 kg/m³ respectively.

The bridge section excludes the saddle. Its 2.4 mm slot holds a
removable insert, rounded along the top and notched at each string.
The surface used to draw it also determines the distributed mass on
the soundboard. The model assumes that the insert moves with the foot
without adding glued bending stiffness. For the ordinary saddle we
use 1,900 kg/m³ as an approximate [cortical bone density](https://bone.wiki/images/c/c7/Thephysicalmeasurementofbone.pdf#page=198).
The gold study uses the density of the same alloy as the body.

On the outside of the wooden top and back, the model bonds an 84 μm
finish, leaving the bridge footprint bare. This assumes a sealer and
coat like those on the [spruce test strips in Stephens, Tables 3–6](https://www.savartjournal.org/articles/25/article.pdf#page=7).
Both layers use the [spirit varnish A1 fit in Lämmlein et al., Table 2](https://doi.org/10.1016/j.rinma.2020.100137)
with an assumed Poisson ratio of 0.30. The calculation holds the
storage and loss moduli at their 1 kHz values. Thickness and recipe
on the actual instrument are unknown.

The sixth is tuned to D. The [wound bass data](../descriptions/guitar/wound-basses.tsv)
include Woodhouse’s effective bending stiffness and fitted losses for EJ46C
strings, with EJ46 diameters as proxies. The three trebles use the same
set’s nominal line masses, measured stiffnesses and fitted losses from
[corrected Table I](https://euphonics.org/wp-content/uploads/2022/03/Guitar_II.pdf#page=2).
Their diameters for contact and drawing use EJ45 gauges as proxies.
The extra C2, B♭2, A♭2 and G♭2
use [La Bella 10MT gauges and loads](https://www.stringsbymail.com/la-bella-10mt-ten-string-yepes-modern-tuning-guitar-strings-full-set-790.html).
Their bending stiffness extrapolates the nearest documented wire at a
fixed core fraction. Neither the winding construction nor the original
room is known. The listening positions are calculated from the moving
instrument surfaces and sound hole. Studio and hall include wall reflections.

The two directions of vibration need not have quite the same effective
length. A fretted wire can roll across the crown while the groove at
the saddle restrains it. See [Woodhouse, §4.3](https://euphonics.org/wp-content/uploads/2022/03/Guitar_II.pdf#page=19).
The player's distance behind the fret sets the short twisting length.
We assume an equivalent round rod with Poisson ratio 0.40 for nylon,
including the wound wires. The gold case uses the alloy card. We have
no direct measurements of torsional rigidity for this set.

The windings contribute more to the mass than to the resistance to
stretch. For the six regular wires, use EA = μ(2Lf)² with the first
longitudinal resonance of each D’Addario Pro Arte hard-tension string
from [Carruth, String Theory, chart 9](https://www.iuliusguitars.com/wp-content/uploads/2025/03/Carruth_StringTheory.pdf#page=11).
Use the La Bella column for the extra basses, scaling EA by the ratio
of squared diameters to the corresponding E or A proxy. Assume the
650 mm scale for the measurements and the same loss factor in stretch
as in bending. These are proxies for the selected constructions.
The homogeneous gold wires retain EA = 16 EI / d².
The calculation includes the extra length used to reach a fret and
the stretch of both transverse waves. A changing pull acts 11 mm
above the plate, so it can rock the bridge. The smooth fret passes
the axial load from a rocking finger. See [Debut, Antunes and Vaz de
Carvalho on vibrato](https://www.sea-acustica.es/archivo/publicaciones/52_01.pdf).
The longitudinal waves travel the full scale through that guide.
The grip and the striking pad feel and drive the passing wave.
[Pakarinen, Penttinen and Bank](https://pubmed.ncbi.nlm.nih.gov/18247641/)
distinguish the resonances from the speed-dependent sound of a
finger crossing successive winding turns. The basses of the
[EJ46C set](https://www.daddario.com/products/ej46c-pro-arte-composite-classical-guitar-strings-hard-tension)
have a round copper winding. The visible turns and grip share a
pitch inferred from line mass and diameter. Assume a filled nylon
core (1,150 kg/m³) and a close helix of copper (8,900 kg/m³).
This neglects core porosity and silver plating. Treat one edge
of the pad as catching in a groove. On breaking free it can skip
turns until the elastic energy runs out or the load would reverse.
Use the hand card’s 0.69 static friction and a [dry sliding estimate
of 0.5](https://doi.org/10.1016/j.wear.2012.11.030). Neither comes
from a measurement on these strings. A quiet lift relaxes the pad
over the same 10 ms during which the stopped string rises.
There are no individual intonation adjustments. On the basses in
solid gold, even the stretch from seating the string can make stopped
notes audibly sharp.

## From the saddle to the listener

Three direct microphones sit one metre from the saddle, one facing
the top and two turned 45° toward the bass and treble sides. Studio
and Recital hall put the central microphone in two hypothetical rooms.
Both use an omnidirectional receiver with the same scale of 2 Pa per
unit of playback amplitude. The recital hall opens first. I chose it
for the decay between the runs and the space after the final bass.

| Space | Inside dimensions (m) | Saddle location (m) | Image order | Flight budget |
| --- | --- | --- | --- | --- |
| Studio | 4.8 × 5.6 × 3.1 | 2.1, 1.9, 1.12 | 1–18 | 208 ms |
| Recital hall | 7.5 × 9.2 × 4.8 | 3.55, 3.1, 1.12 | 1–20 | 446 ms |

The ticks in Spectrum mark travel from the saddle to the first 24
images, with one or two reflections. Each sees the whole radiating
surface. For higher orders, 98 directions approximate the outgoing
field. Each path keeps its distance and angle of incidence. The walls
use the stiff solution for real admittance at the assumed diffuse
absorption of each face. Air at 20 °C and 50% relative humidity
disperses and attenuates the waves. Diffuse scattering is omitted.
The teal trace shows the direct central pressure at the same instant
as the gold trace.

The direct rays keep all 96 damped poles and eight combinations of
bridge forces for the transient. For each room, `modal_arrivals.py`
propagates the observation through the free motion of the shell. Six
force projections account for waves still in flight. One delayed
observation of all the poles keeps the subsequent decay. Only the
reflected field uses a 16 kHz grid. The solver reads the forces and
motion at 48 kHz, including in live play. In a six-second opening check
on ten-string spruce, RMS pressure error relative to summing the full
surface paths at 48 kHz was −56.8 dB in Studio and −55.2 dB in Recital
hall. This compares numerical reductions of the same model. The room
dimensions, wall absorption and microphone position remain assumptions.

To resume at any second, the recital downloads losslessly compressed
solver states and the motor commands used to reach them. Saving the
joint angles once keeps a different browser's trigonometry from
changing the attack between two checkpoints. The browser computes
the pressure from the state and those movements. In Play by hand,
your gestures replace the recital commands.

## Playing from a MIDI controller

The following map is **uncalibrated**. Each range is a control choice for
the live player. The browser reads MIDI 1.0 and MPE on all inputs. The
default lower zone uses channel 1 for the whole zone and channels 2–16
for individual notes. RPN 6 changes the zones. Each input keeps its own
channel state. Pedals can also come from a separate controller.

| Input | What the player does |
| --- | --- |
| Note on | Looks for the key on an open string or at frets 1–12. D2–E5 on six strings, C2–E5 on ten. The gold experiment retains these keys and sounds an octave lower. |
| Velocity, CC 2 breath, CC 11 expression | Together set stroke depth and hence the speed of the stroke. The depth control supplies the scale. The player limits the result to 0.4–2.1 mm. The control pairs include their low bytes, CC 34 and 43. |
| Release velocity | The damping hand waits 0–42 ms longer for a gentler release. A stroke already underway gets time to finish. |
| CC 64 sustain | At half travel and above, keep the note. Below half travel, allow up to 90 ms of additional ringing before damping. |
| CC 66 sostenuto | Catch only the keys down at the instant the pedal goes down. |
| CC 67 soft | Reduce depth by up to 42% and move the next stroke up to 18 mm toward the neck. |
| CC 68 legato or the Legato button | Overlap single notes on one device and channel to hammer or pull on the same string. Hold the first key and release the second to return. A released lower key leaves the sequence. |
| Pitch wheel, RPN 0 | Pull an ideal tensioner on the selected string. Use the configured bend range, starting at 2 semitones on the main channel and 48 on an MPE member. Limit total travel to ±2 semitones. For a bend of b semitones multiply axial load by 2^(b/6). Bending stiffness remains in the string equation. |
| CC 1 and 33 modulation | Rock the fretting finger at 5.5 Hz by up to ±1.65 mm. On open strings the ideal tensioner oscillates at that rate by up to ±1.3% of the original load. |
| Channel and per-key pressure | Add up to 0.65 mm of travel as the fretting finger descends and holds. Pressure at attack also increases stroke depth. |
| CC 74 timbre | Shift the next point of attack by up to 47.5 mm either side of the chosen hand position. The near-bridge setting scales the whole position by 0.51. Moving the hand after the nail leaves the string has no effect on that stroke. |

Notes within 8 ms form one grip. The ordinary chord search keeps at most four stops
within four consecutive frets, checks the thumb and finger spans and
staggers pads sharing a fret. A string can carry only one note. The hand
gives up pedal-held notes first, then older keys. If the full grip is
impossible, the display reports the keys left out. The thumb rolls
successive bass attacks. A new key can replace an unfinished reach.
When changing the whole grip, the first stroke of a planted hand
gets time to clear the string. The hand can miss notes in a run that
exceeds its reach or speed. CC 120 and 123 stop the affected notes. CC 121
returns continuous controls and pedals to rest. Mute clears all inputs.

For a slur, both fingertips must be able to reach their stops from
one wrist position. The hand can stretch past four consecutive frets
if the distances permit. When a reach fails or the first finger is
still on its way, the player can take another nail stroke instead.
In Open, hold a string and use the arrow keys or Solo fret for the
same change. Separate MIDI devices can share a grip but cannot take
over each other’s held notes for a slur.
