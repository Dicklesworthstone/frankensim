# Hearing the bass in Andrés Martín’s Sonata

[Studio](https://frankensim.org/double-bass/) · [Playing instructions](martin-sonata.score) ·
[Build and checks](../../../apps/instrument-lab/DOUBLE_BASS.md)

## What is being played

The first study covers all three movements, *Emptiness*, *Anger* and *Scream*.
The source for the music is the supplied audio of [Martín’s recital](https://www.youtube.com/watch?v=u17C1gPB7z0).
The clock in the score starts at the beginning of that file. The page starts
13 seconds later and ends at 603 seconds, before the applause. The headings
in the menu are listening landmarks of our own. This is a transcription by
ear. Voicing in the rapid broken chords and the boundaries of the tremolos
are particularly uncertain. No score edition was used.

Try the very opening. The player starts a low A, then shifts up the adjacent
E string while the A is still sounding. Listen for a very different attack in
the low B passage. At the plucks under a long note late in the third movement
a free finger can release another string without lifting the bow. The two
voices share one bridge. In the first study some entries on the two lowest
strings are faint, a wide shift can leave an open string ringing, and the
upper replies can break into separate attacks. These are differences heard
in complete comparisons of both materials with the recital.

## Specimen and player

The [construction table](../geometry/double-bass-johannsson-shell/README.md)
maps an outline to [Jóhannsson’s dimensions](https://www.hansjohannsson.com/resources/mesbass.html).
The 1.13 m body has a 116.0666 litre cavity, 17,777 shell triangles and
114 ties including the bridge feet, soundpost and bar. Geometry is inferred.
The top, back and ribs come from that table. The model adds blocks and
linings, a composite neck and extended board, four winding gears as loads,
endpin, socket, tailpiece and the four afterlengths. Fittings and the
overhand bow setup are construction choices. The decorative carving,
varnish and maker’s plate are visual.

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
   model keeps 1,270 modes, with strongest opening participation at 65.79 Hz.
   Small individual eigenpair residuals do not prove the basis complete.
4. The offline receiver propagates the force history through the vibrating
   surface and openings to six points in the occupied Worcester model.
   The stereo pair spans 42 cm at 2.4 m. Each other seat is one pressure
   probe. Reflections and scattering are approximate. Listener head
   diffraction and the acoustics of the original venue are outside the
   model. All channels use the same 2 Pa full scale, rounded once to signed
   24-bit PCM. Five-second FLAC pages divide the stream after the solve.
   The site never receives the reference audio.

## 14K gold

The PX0314 card in `data/matdb/seed-v1/gold-14k-px0314` replaces the
structural material, fittings and tailpiece. The projected mass and stiffness,
wire section at 97% of the cold-worked proof stress, torsion and shielded
thermal contact change. The human, bow, air and room keep their properties.
The gold run uses its own rehearsal, 1,032 mounted modes and a strongest
opening response at 73.92 Hz. Long decays propagate beyond the finite
receiver response as free oscillator motion. This is a numerical experiment.
Strength in service, affordability and the ability to hold the instrument
are untested.

The executable checks cover G1 pinned line frequencies and dispersion,
G3 mounted response, replay on a moving span, arithmetic alignment of the
score and recorded commands, and browser playback across page boundaries.
This is an estimate. No blind listening or equivalence to a named double
bass is claimed.
