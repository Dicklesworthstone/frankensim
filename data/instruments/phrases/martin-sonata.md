# Hearing the bass in Andrés Martín’s Sonata

[Studio](https://frankensim.org/double-bass/) · [Playing instructions](martin-sonata.score) ·
[Build and checks](../../../apps/instrument-lab/DOUBLE_BASS.md)

## What is being played

The study covers all three movements, *Emptiness*, *Anger* and *Scream*.
The source for the music is the supplied audio of [Martín’s recital](https://www.youtube.com/watch?v=u17C1gPB7z0).
The clock in the score starts at the beginning of that file. The page starts
13 seconds later and ends at 603 seconds, before the applause. The headings
in the menu are listening landmarks of our own. This is a transcription by
ear. It has 915 main gestures, 13 extra plucks and 13 extra strikes, some
with more than one finger. Voicing in the rapid broken chords and the boundaries of the tremolos
are particularly uncertain. No score edition was used.

Try the very opening. The player starts a low A, then shifts up the adjacent
E string while the A is still sounding. Listen for a very different attack in
the low B passage. At the plucks under a long note late in the third movement
a free finger can release another string without lifting the bow. The two
voices share one bridge. The fast register changes, bow weight in the
tremolo and roughness of the low register are particularly sensitive
to the choice of gesture. A pitch tracker that follows only one note
often reports an octave or a gap in these parts. Listen to both voices.

## Specimen and player

The [construction table](../geometry/double-bass-johannsson-shell/README.md)
maps an outline to [Jóhannsson’s dimensions](https://www.hansjohannsson.com/resources/mesbass.html).
The 1.13 m body has a 116.0666 litre cavity. With the fitted bridge it has
17,787 shell triangles and 114 ties including the bridge feet, soundpost
and bar. Geometry is inferred.
The top, back and ribs come from that table. The model adds blocks and
linings, a composite neck and extended board, four winding gears as loads,
endpin, socket, tailpiece and the four afterlengths. Fittings and the
overhand bow setup are construction choices. The decorative carving,
varnish and maker’s plate are visual.

The [bridge template](../../../apps/instrument-lab/tools/double_bass_bridge.py)
keeps the nine original seating points. The open kidneys and pierced heart
are an original cut informed by [a Wilfer bass](https://seele.ocnk.net/product/1523)
and a [Despiau No. 12 blank](https://www.thomann.co.uk/despiau_no.12_bass_bridge_3_4.htm).
The maple grain runs across the bridge. We chose a 20 mm foot tapering
to 5 mm at the slots, in the range of [workshop practice](https://www.talkbass.com/threads/whats-the-effect-of-bridge-thickness-to-the-sound-of-the-bass.440059/).
Each triangle uses the mean of its three thicknesses. The cut weighs
81 g at the wood card density. Across the 85 mm string spread the crown
follows a 95 mm arc with a 3 mm fall toward the treble. The board follows
the taper and cant of the four lines. Its cut allows for each winding’s
radius and 0.3 mm of relief at the nut. The stopping model uses a linear
clearance of 7.5 mm per metre of reach. It neglects that small relief
and the extra clearance of the thinner experimental gold wires.

The [recital card](../descriptions/double-bass/recital.json) names the
sources and surrogates. The [solo set](https://www.daddario.com/products/kaplan-solo-bass-string-set-34-scale-medium-tension)
and its reported nominal tensions set the mass per metre. I hear the bottom
E beneath B, E and A, so the bottom string is tuned down a tone from F♯.
This is a playing hypothesis. Pitch numbers are sounding, A4 at 440 Hz.
The gauge and flexure estimates use the Spirocore pack. Winding and twist
use a [wound monochord experiment](https://www.phys.unsw.edu.au/jw/reprints/Bavuetal.pdf)
as a surrogate. None of these claims a measurement on Martín’s bass.

The performer picks an adjacent pair for a chord and plans reachable
stops across phrases. The planner assigns timing, desired draw, lean,
vibrato and contact distance. It allows an open string to ring while the
left hand moves. A short rehearsal tests changes in bearing from the
same state of motion and heating, judging release at the support. The
chosen commands then drive an uninterrupted performance. Pad travel,
grip torque and the hair load follow the shared player. The visual figure
uses the solved hands and inverse kinematics. Its stance and face are
illustrative. No marker data or microphone signal controls the body.

The early answers cross from A onto E. The hand can already be waiting
there. During a pause the arm lifts the whole bow and can reset nearer
the frog. Separate strokes reserve travel according to their length and
the available lever arm. The extended board lets the left hand climb as
far as 38 semitones. The deliberate changes of bow speed, distance from
the bridge, weight and vibrato within each draw are player choices.

In *Scream*, listen for an abrupt low chord at 398.70 in the recording
(385.70 on the page). The player catches E and B together, then rolls
onto the E. The long ascent at 452.20 starts on B♭3 with the hand
450 mm down the neck. The same fingertip slides up the A string to
C♯5. The two quick turns immediately after it stay on that string.
The first stop has to leave that finger room to make the whole shift.
The last descent settles a quarter of a semitone below F1 by ear.
The final light stroke reaches 14 mm from the bridge.

A second gesture on a free course is marked `p` for a brush or `s` for
a descending strike. Compare the short blows at 371.37 and 371.69
seconds of the source, just before the second movement ends, to the
three fingers descending in succession at 559.61. The pass uses one
flexing chain per active digit. The striking pad follows a turning
parabola when unloaded. The string sees the pad reaction and a unilateral
backing constraint. The guide is rigid. A direct impact of a palm on
the wood would be a different event. The free fingertips in the view
follow the pad positions at contact. Their approach and return, and
the path of the shoulders around the upper bout, are kinematic.

## From hand to hall

1. The shared Rust span model advances the contact twice per 48 kHz sample.
   The two edges on the contact display are quadrature stations within
   the ribbon. They share the draw, with independent local stick and slip.
   The model resolves transverse propagation, winding twist, flexure, heat
   and contact with compliant fingers. It averages fibres into bundles.
2. Four notches exchange signed force and velocity in two directions each.
   Power delivered to the mount is the sum of the eight products in watts.
   The shell, beam attachments, cavity compression, openings, internal air
   modes and exterior air load enter one reduced body. At 80 Hz a test checks
   reciprocity, positive real mobility and transfer out of every port. A
   decoupled port must fail it. This checks the mount only. It does not close
   an energy ledger for the full human and room.
3. Structural windows span 15 Hz to 6.6 kHz. Above and below measured wood
   bands the same coefficients are assumed. Joint loss uses the cello study’s
   fitted 19 per second. The exterior uses 613 interior sources. The wooden
   model keeps 1,275 modes. The largest opening participation is at
   66.07 Hz. As a check on the scale, [Brown’s measurements, §6.1.2](https://awbmusic.com/wp-content/uploads/2021/06/2004_Acoustical_Studies_on_the_Flat_backed_and_Round_backed_Double_Bass.pdf#page=88)
   put the main air resonance near 65 Hz on other basses. That frequency
   was not a tuning target. The 1,575 dry shell modes have individual
   relative residuals below 4 × 10⁻⁹. This does not prove the basis complete.
4. The offline receiver propagates the force history through the vibrating
   surface and openings to six points in the occupied Worcester model.
   The stereo pair spans 42 cm at 2.4 m. Each other seat is one pressure
   probe. Reflections and scattering are approximate. Listener head
   diffraction and the acoustics of the original venue are outside the
   model. All channels use the same 2 Pa full scale, rounded once to signed
   24-bit PCM. Five-second FLAC pages divide the stream after the solve.
   The site never receives the reference audio.

## Reading the views

* Contact keeps the two-bit state of each quadrature site at every 96 kHz
  step. The probe selector gives the two tangential tractions, slip, two
  normal loads, temperature rise, the two components of notch force, or
  the passing pad force and wire speed. The strip always refers to hair.
* Bridge flex comes from the full displacement basis sampled 100 times per
  second. Click a triangle for its principal strain in the plane. The
  display exaggerates deformation and undersamples fast motion.
* Modes retains the lowest 32 shapes. Modal velocities are observed at
  2 kHz and summed before taking a 24 ms trailing RMS. A solo isolates a
  contribution to motion. It leaves all voices in the acoustic solve.
* Power averages products at the mechanical clock over each millisecond.
  Outgoing sound power is a diagonal modal estimate over 10 ms. It
  omits cross terms and is a different quantity from the signed power
  exchanged at the supports.
* Pressure shows a direct far-field approximation along 13 azimuths
  at 15 degree intervals, with travel time and inverse-distance spreading
  from a reference distance of one metre. A separate forward calculation
  uses the two openings alone. These 8 kHz visual traces omit reflections.
  Higher frequencies and close-range interference are outside that view.
  The seats and the spectrum use the separate 48 kHz hall solution.
* The field files use signed 16-bit square-root coding of motion and
  pressure for display. The audio has its own lossless pages.

## 14K gold

The PX0314 card in `data/matdb/seed-v1/gold-14k-px0314` replaces the
structural material, fittings and tailpiece. The projected mass and stiffness,
wire section at 97% of the cold-worked proof stress, torsion and shielded
thermal contact change. The human, bow, air and room keep their properties.
The gold run uses its own rehearsal, 1,035 mounted modes and a strongest
opening response at 73.92 Hz. At 80 Hz the Frobenius norm of the eight-port
mobility is 0.000621 m/(N s) on gold and 0.02982 m/(N s) on wood.
Long decays propagate beyond the finite
receiver response as free oscillator motion. This is a numerical experiment.
Strength in service, affordability and the ability to hold the instrument
are untested.

The executable checks cover G1 pinned line frequencies and dispersion,
G3 mounted response, replay on a moving span, arithmetic alignment of the
score and recorded commands, and browser playback across page boundaries.
This is an estimate. No blind listening or equivalence to a named double
bass is claimed.
