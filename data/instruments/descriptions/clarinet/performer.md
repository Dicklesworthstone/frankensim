# Live clarinet player

The playable Tosca page (`/clarinet/?play`) uses the 24-port B-flat specimen,
4C mouthpiece and Forestone reed. Try holding concert A4 (D on the Tosca
keyboard). The left thumb covers hole 18 while its edge depresses the
register lever for vent 24. In **Keywork**, select hole 18. Ease **Grip**
toward zero and watch the thumb lift. The aperture and the tone can change
even while you hold the same note. **Player** hides or reveals the hands
without changing the solve. **Anatomy** shows the flexor in red, the
extensor in teal, collateral ligaments in brown and the fingertip cushion
in gold. In **Full instrument**, choose **Left hand** or **Right hand**
to watch a single hand and its index contact force. Drag to see the
opposed thumb. Switch to **Anatomy** in the same pose.

In **Keywork**, hole 18 shows the thumb-hole lift and force in gold and
the force on the register key in teal. Compare concert D3 (hole only),
F♯4 (both free), G♯4 (register key only) and A4 (both loaded). The
thumb rocks across the two surfaces while the nail follows the last
bone. **Last touch ×⅛** lets you inspect the change frame by frame.

Select **hole 5** in **Keywork**. On the Tosca keyboard, compare D
(concert A4), Q (D5) and S (G4). On D the right ring finger presses
the ring. On Q that finger lifts but the other fingers hold the bridge
down. On S the bridge rises too. The teal label reports fingertip
force or height above the closed seat. Gold reports the travel of the
metal ring from that same position.

In **Left hand**, alternate A and S on the Tosca keyboard to see
F♯4 and G4. The index rolls between two throat keys. In **Right hand**,
press 1 for the low range and hold K for D4. The teal marker shows
the side load. The gold marker tracks the ring when it carries force,
including the brief interval when both contacts are loaded.

In **Inspect the seal** select a sector and step back from first contact.
One finger can already feel the rim while air still escapes at the
opposite edge. The eight clearances come from the same tissue columns
as the sector forces. The skin and the exposed cushion show departures
from the mean clearance around the seat, starting in the bellward
direction. The profile blends into the centre of the pad. The drawing
also respects the raised edge of a moving metal ring and the recessed
seat on bare hole 11. See the columns for the actual numerical values.

**Last touch ×⅛** replays the most recent landing or release. Drag to
inspect the original poses in 2.67 ms steps. **Back to live** rejoins
the sound. The audio keeps running during inspection. If a large stroke
falls between display refreshes, the live view picks an actual sample
near the middle of the travel within that interval. It uses free clearance
at a hole so compressing or unloading tissue does not count as a lift.
This can put the picture up to one refresh behind the sound. If live
frames are over 100 ms apart, the next shows the current pose. Replay
keeps the 128-frame observations from up to 120 ms before a crossing
of 30 mN at a finger or 1 mN at the tongue through 141 ms from the
crossing. Opening replay during contact lets that window finish even
if another finger lands. These thresholds only locate the clip.

In **Embouchure**, hold D and press Space to follow the tongue, jaw and
lower lip through another attack. When a note button has keyboard focus,
Enter and Space instead play that button until release. The tongue
label shows clearance in millimetres until contact and then force in
millinewtons. The lip label points to the middle of the reed support.
The cutaway shows the slot and bore pressure at the blade's natural
scale. Amber shows compression and cyan shows rarefaction. If a complete
tongue stroke falls between two paints with no large finger movement,
the display shows the strongest recorded touch for one refresh. The
replay retains the original samples.

### Playing a phrase

Hold H (concert C♯5), press Q (D5), then release H. Try it three ways.

* **4 Legato** keeps the tongue away from the reed through this join.
* **5 Portato** brushes it with the tip on one breath.
* **6 Staccato** makes a firmer separation. Lift Q to stop the reed with
  a second touch as the breath subsides. Change to 4 while holding Q
  to release with the air alone.

**Tongue** or Space repeats a note without lifting any finger. The
player prepares the first attack and large register or paddle transfers
with a seal while the hand settles. Ordinary touches use a smooth rise
and fall in muscle effort sampled every millisecond. The commands are
estimates for this player. The solver supplies contact, flow and sound.

**Replay tongue ×⅛** opens the mouth section at the most recent
contact. **Peak** freezes the strongest observed load of that touch.
The amber trace shows sampled tongue force. Each mint bar spans the
smallest to largest of 16 gap observations at 6 kHz. Tap a bar or
scrub to compare the reed, the hand, the breath and the tongue at
one instant. Time zero is the first sample above 1 mN. This window
retains up to 120 ms of approach and 240 ms from first contact.
Force and duration are estimates at 375 Hz. A following finger
landing does not overwrite the tongue capture.

Hold the first note through startup. **Breathing** shows changes in lung volume during
play, scored intakes and quiet recovery after release. The sections
show estimated anatomy. They do not reconstruct the soloist's body.

**Play Tosca live** performs the complete solo on that same instrument.
Grip and Rest gap remain live. Press a key to take over, or press Escape
to release. The browser sends gestures to the voice at audio-frame
boundaries, including changes inside a 128-frame block. The original
concert and its material comparisons keep their own player and recordings.
The live edition feathers the opening leap and repeated notes. It takes
a breath between the two Gs, then carries D into E with a light touch of
the tongue. Listen for the rise into the turn on high A and the smaller
second swell across the tied G. The pressure gestures in `liveBreath`
are performance choices informed by listening to Kevin Granero. They
drive the blowing pressure and the jaw together. The displayed key is
the intended concert note. A leaking seal can change what you hear.

In **Play Tosca live**, follow the air through the long C sharp at
8 s. The player enters gently, then leans into the note. At 42.5 s
the high G swells twice. A light tongue brush and sustained pressure
carry the line through the quieter middle. The release makes room
for a quarter-second draw before the three short accents. At the
default grip the intake model draws about 0.41 L there and 0.49 L
between the two earlier Gs. These volumes come from the simulated
flow. The score specifies the breathing windows.

Listen between the two Gs at 17.5 s. The player draws air beside the
mouthpiece, and the hand readout briefly shows the intake in L/s. The
five breaths use complete intervals of zero blowing pressure between
phrases. A tongued separation under pressure keeps the breath going.
Taking over at the keyboard cancels the scored inhalation.

The solver adds up the volume spent through the reed. The player's
squared-sine intake gesture can replace at most that much air, with a
1,500 Pa effort ceiling. Any deficit carries to the next breath. We assume
two 10 × 5 mm openings through 5 mm of lip, a contraction factor of 0.65,
a 3.5 cm² oral passage 45 mm long and a matched airway behind it. These
are playing assumptions. We have no measurements of Granero's anatomy.
The tongue isolates the reed while air enters beside it.

[Forgacs, Nathoo and Richardson](https://thorax.bmj.com/content/26/3/288)
motivate upper-airway turbulence as a source of audible breath. We
extrapolate the voice card's Oldham–Ukpoho duct spectrum to the incoming
jet. Lip inertance, flow resistance and oral compliance determine its
acoustic motion. The resulting volume acceleration reaches the close and
axial microphones after propagation through air. The room hears the axial
signal. There is no sampled breath or separate breath gain.

In **Reed**, hold A4 and vary **Rest gap**. This offsets the player's
existing fitted lip gesture by up to 30 µm in either direction. The
command stays within the 400–650 µm range of this setup. The displayed
rest setting follows the compliant jaw. The instantaneous gap also
depends on the pressure and reed motion. The section magnifies blade
travel sixfold. The lip surface illustrates the support patch.

## Scope of the model

- The live build advances 12 coordinates at 6 kHz. Seven fingertips cover
  open holes, two little fingers operate banks of levers, and three rolls
  operate the register, throat and side keys. The right thumb has a fixed
  rest. A little finger unloads before crossing between paddles. A shared
  ring can hold a vent closed even if an adjacent finger lifts.
- Each digit uses a flexion synergy about a curved grip. Three joint
  excursions project to fingertip motion and tendon excursion. The
  14, 10 and 5 mm flexor moment arms are representative approximations
  informed by [Franko et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3124620/).
  Thumb and roll geometry, segment lengths, reflected masses, activation,
  tendon limits, damping, ligament stiffness, web coupling, spring loads
  and duplicate paddle positions are engineering estimates. The display
  fixes four knuckles and a thumb base to each palm. It solves for three
  rigid links from each base to the moving fingertip cushion, using the
  distal excursion to couple the bends. The thumb chain includes its
  metacarpal. Skin and cutaway share the same joint centres. Subdivision
  joins the webs and palm, and the nails follow the distal skin. The
  right thumb rests under the instrument with an assumed 1 mm compression.
  The left thumb bridges the hole ring and a moving register button.
  The difference in height between those two sites, including the free
  gaps and compressed pad thicknesses, sets the thumb's tilt. The skin
  and gold cutaway cushion use the same contact planes and rounded key
  profile. The hole's lift stops at 3.9 mm even when the thumb rises
  farther. The display measures clearance from the closed ring crest,
  follows the high edge as the ring tilts, and approximates the button
  as an ellipsoid.
  On holes 5, 6, 8, 14 and 16 the fingertip follows its own mean free
  gap above the closed ring crest. The display blends the rounded pad
  into the contact patch over the last ring radius of approach. Skin and
  exposed pulp clear the tilted wire using its current hinge pose, even
  when a different finger operates the bridge. Hole 11 is bare. This
  geometric fit adds no force or stiffness to the contact solver.
  For the two index fingers the rendering places extended paddle faces
  on opposite flanks of the cushion. The projection along the bore uses
  the roll displacement, 1.4 mm rest clearance and 2.2 mm lever travel.
  The radial coordinate still follows the primary finger. The opposed
  extensions illustrate the two contacts in the reduced model. Their
  shape and position are estimates, not measured specimen keywork.
  These reconstructed poses, tendon routes and skin folds illustrate the
  reduced model. They lack measured hand scans and whole-hand collision
  dynamics. The rendering has no feedback path into the voice.
  The [digital flexor sheath](https://pmc.ncbi.nlm.nih.gov/articles/PMC3478697/)
  and [extensor apparatus](https://pmc.ncbi.nlm.nih.gov/articles/PMC11558498/)
  inform the cutaway. A2 and A4, the paired superficial flexor slips
  and the central slip follow the articulated bones. The solver uses
  one resultant pull in each direction per coordinate.
- The six principal fingers use a brief flexor burst followed by a
  sustained hold. Rapid changes recruit more extension in free fingers.
  Antagonistic tendons pull against passive joint and web resistance.
  Recruitment changes over 32–42 ms with a minimum-jerk profile, starting
  at its current value on reversal. The live solo anticipates a change
  by an additional 20 ms. Contact time emerges from the dynamics.
  The strength and duration of this gesture are assumed. There is no
  random timing offset or frequency correction.
- Each contact uses 48 tetrahedra on 27 nodes, with a 4.5 mm pulp
  layer bonded to 1.5 mm of skin. The compressible neo-Hookean model
  uses estimated shear and volumetric coefficients of 7.4 and 18 kPa
  in pulp, 29 and 55 kPa in skin, density 1000 kg/m³ and mass damping
  1650/s. Four substeps per hand update give 24 kHz. The bone fixes one
  face. The other meets an effective octagonal rim of radius 5 mm with
  0.18 mm tilt amplitude. This common patch approximates a range of
  hole sizes. The sum of unilateral impulses per unit time loads the
  finger or lever. Amber sectors show the eight rim loads. Solid
  paddles can also load the centre. Spread is mean radial displacement.
  Mean remaining rim gap drives the open fraction of a direct hole.
  A 2.2 mm touch stroke acts on spring-loaded keys with inelastic stops.
  Lift is converted to each chimney's own travel.
- **Inspect the seal** unwraps the eight edge points clockwise from
  the right of the load diagram. Each column shows the two current
  layer depths and the gap to the white seat, on one scale per pose.
  Select a sector for dimensions and load. **First load** recalls the
  selected finger's most recent upward crossing of 1 mN between captured
  poses. Step either way at 128 samples per pose (2.67 ms). This is a
  display threshold. The solver resolves contact at its own substeps.
  The other fingers remain synchronized to the same frame. The voice
  continues to respond to the keyboard or MIDI. Choose **Live** to return.
  These are local depths along the backing normal on the study mesh
  in `fs_biomech::pulp::layered`. Material estimates are in
  `data/anatomy/human/contact_patch.rs`.
- For scale, [Hofmann and Goebl](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2016.01140/full)
  reported mean forces of 0.64 N for exercises and 1.21 N for expressive
  playing on a different instrument. These are contextual comparisons.
  Grip sets tendon demand, with no force target taken from those means.
- A 3.5 g effective jaw mass, 950 N/m spring and 3.6 N·s/m damper
  respond to the rest command. The distributed reed support carries
  static preload. A separate deep lip volume uses the same mesh and
  materials as a proxy about that loaded state. Its uniform dynamic
  traction integrates to 0.035 times the lip load above a 12 ms moving
  baseline in equivalent tip-gap coordinates. The basal reaction and
  damping act on the jaw. Tissue Δ shows the change in thickness.
  These are assumed parameters. Lip load is the integrated reaction
  at the reed.
- The upper incisor seats as a rigid body on the curved beak. The
  mandible pivots at an estimated joint 85 mm behind the lower incisor.
  We map the change in jaw opening to incisor travel about a 0.47 mm
  reference. The lower lip folds over the teeth onto the moving reed.
  The surface follows the reed's longitudinal bend and transverse
  thickness, with compression and spread from the lip probes. The
  corners part with the fraction of peak intake capacity, up to 5 mm
  total separation. This is an illustration of intake flow. The jet
  calculation uses the nominal area throughout the breath.
- A 1.5 g tongue tip moves through 2 mm of clearance under a 450 N/m
  actuator. An additional 800 N/m compressive contact and critical damping
  determine the force transmitted to the reed. These are estimates for a
  lumped tip. The rendered tongue body illustrates a cross-section of
  the acoustic tract. The tongue surface follows the moving underside
  of the reed at the midline, with the free gap from the tip model.
  Teeth and palate are landmarks. There is no
  separate bite solve or three-dimensional tongue contact field.
- The player starts with 5 L above an assumed 1.2 L residual. The volume
  budget follows reed flow, scored inhalation and quiet recovery after
  150 ms at rest. After the acoustic tail, the voice continues stepping
  until it is within 1 mL of full or a new gesture takes over.
  Recoil is linear about 1.4 L of reserve, using
  [respiratory system compliance](https://www.openanesthesia.org/keywords/lung-mechanics/)
  of 100 mL per cm H₂O. Respiration estimates the muscle pressure
  required to sustain the requested pressure against recoil and airway
  resistance (150 Pa per L/s). An 8 kPa effort ceiling falls over the last
  litre and limits available pressure. The diaphragm accounts for 60%
  of the change over 300 cm². These are assumed adult parameters. The
  lobe and airway shapes illustrate volume change without resolving
  regional ventilation, rib joints or gas exchange.
- The model omits individual muscle recruitment, whole-hand collision
  and subject-specific reach limits. It cannot certify that a particular
  performer could execute every passage.

## Hand surface and rig

The playing view uses a cropped, reoriented hand and forearm from the
[MakeHuman core assets (CC0)](https://static.makehumancommunity.org/about/license.html).
The [hm08 mesh and default rig](https://github.com/makehumancommunity/makehuman/tree/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data)
come from `3dobjs/base.obj`, `rigs/default.mhskel` and
`rigs/default_weights.mhw`. The vertex colours sample the hand region of
`middleage_lightskinned_male_diffuse.png` from the
[core skin material](https://github.com/s20220526/makehuman-assets/blob/8cf9645b975a98eea056b140df11a1d278da0d10/base/skins/middleage_caucasian_male/middleage_caucasian_male.mhmat).
The cloth, folds and microrelief are procedural.

`toscaPalm.json` stores 21 rest segments as endpoint pairs in millimetres.
The axes point toward the little finger, along the hand and toward the
back of the hand. Each vertex contains xyz, packed sRGB and pairs of
bone index and weight. Faces index the vertices from zero. Nail entries
select faces in that same mesh. The runtime reflects the rig to make
the second hand, reverses winding, blends the bone transforms and
subdivides both hands. It then fits the distal skin to the local key
plane using the solved compression and lateral bulge. This final step
constrains the displayed pad at its own seat. It does not solve contact
against every rod or neighbouring finger.

## Checks against playing

With 75% grip, no lip offset and the live score, sampling once per
128 frames gave 61 contact intervals over the six main fingers. Taking
the mean and peak within each positive-force interval, then averaging
intervals, gave 0.76 N and 1.32 N. The peaks are low compared with the
3.05 N mean maximum reported by Hofmann and Goebl for Weber excerpts.
The pieces, instruments, sampling and aggregation differ. Several
simultaneous landings fall in one 2.67 ms block, which cannot resolve
the order of those fingers.

In [Palmer et al.](https://www.mcgill.ca/spl/files/spl/PalmerKoopmansMP09.pdf)
the maximum height of fingertip markers increased with tempo. In a
legato C4–B♭3–A3–G3–F3 descent at 2400 Pa the three arriving right
fingers averaged 5.7, 7.8 and 9.2 mm maximum clearance during the
preceding note for 441, 250 and 150 ms between commands. This tests
the direction of the tempo effect. The model measures from the contact
surface, whereas the study tracked attached markers on a different
clarinet. Extension was informed by this study. Independent motion
capture of a player performing this solo remains unavailable.

## Playing from a MIDI controller

On the live page choose **MIDI** to allow inputs. A returning visitor
with permission can tap **Start MIDI** or play a screen key to start
the audio clock. All connected inputs listen on all 16 channels.
Presses from touch, typing and controllers share a single player. The
most recent held key leads. Release it to return to the previous one.
Try holding A4 with a steady CC2 value and varying the force of the
next strike. In **Keywork** watch the thumb seat on hole 18. Then
use **Last touch ×⅛** to review its approach and compression.

These are performance choices for the 4C. All continuous controller
values below use the interval 0–1 unless a raw byte is specified.
The slider sets a baseline and its readout includes the controller.

| Input | Player command | Calibration |
|---|---|---|
| Notes 50–82 | Concert D3–B♭5 selects a fingering and voicing. Overlap in Legato to slur. Repeat to tongue, even across keyboards. | Chart lookup, extra fingerings fitted to this setup |
| Strike velocity v | Multiply Grip by 0.9 + 0.2 v, limited to 100%. Default breath is 2100 + 900 v Pa. Portato requests 8 + 16 v mN and Staccato 65 + 95 v mN between notes. | Uncalibrated |
| Legato footswitch CC68 | At byte 64 or above, hold Legato over the selected stroke. Release the switch to return to it. | Player choice |
| Breath CC2 or expression CC11 | Latest value on the channel replaces v for breath only. Member precedes zone manager, then a separate controller. CC34 and CC43 supply the low bits. | Uncalibrated |
| Channel or polyphonic pressure | Add up to 300 Pa. A note value takes precedence over channel pressure. Zone pressure adds to the member. | Uncalibrated |
| Soft pedal CC67 | Reduce breath by up to 450 Pa. Final effort is bounded to 2100–3000 Pa, up to 2350 Pa for B♭5. | Uncalibrated |
| Pitch bend, range RPN 0 | Close the resting reed gap by 15 µm per requested upward semitone. Downward bends open it. | Uncalibrated |
| Slide CC74 | Add 15 × (raw byte − 64) / 64 µm. Sum slide and bend across member and manager with the manual trim, within ±30 µm. | Uncalibrated |
| Modulation CC1 and CC33 | Scale the 4.5 Hz gesture up to 18 µm of gap excursion and 2.7% breath variation. The Vibrato button selects full depth. | Uncalibrated |
| Release velocity r | Ease off over round(26 × (1.5 − r)) blocks of 128 samples at 48 kHz. Staccato halves this ramp and rounds to a block. A note-on of zero velocity releases at r = 0. | Uncalibrated |
| Sustain CC64 | Hold from byte 64 upward. Below that, multiply r by 1 − 2 × pedal travel to soften the release. | Uncalibrated |
| Sostenuto CC66 | Catch only keys already depressed when the pedal passes byte 63 on the way down. | Uncalibrated |

MPE starts with channel 1 managing channels 2–16, with bend ranges of
2 and 48 semitones respectively. RPN 6 changes the zones. Bend changes
the lip command, so the reed and bore determine the pitch actually
reached. A separate input that sends no notes can supply breath and
pedals. Once it plays a note its controls belong to its own keyboard.
CC120 and CC123 release the addressed channel. CC121 resets its
controllers. Esc clears held notes while retaining the zone setup.
The shared `monophonicMidi` reader handles input identity, priority,
zones, pedals and lifetime. The Tosca adapter supplies physical ranges.
The tests use MIDI 1.0 byte sequences and simulated ports.

## Browser interface and checks

Build the separate live module in `crates/fs-wind-live` with
`cargo build --offline --locked -j 2 --target wasm32-unknown-unknown`.
The optimized dev artifact is `target/wasm32-unknown-unknown/debug/fs_wind_live.wasm`.
Run `TOSCA_PLAYER_WASM="$PWD/target/wasm32-unknown-unknown/debug/fs_wind_live.wasm" node --test ../../apps/instrument-lab/tests/tosca-live.test.mjs`
to test that candidate before packaging as `src/clarinet/wind-grip.wasm`
in the instrument lab. Keep the concert Wasm and its hash unchanged.

After `wind_init`, call `wind_player(effort)` with a finite value in
[0, 1] to opt into articulated playback. This fifteenth default-grid
export returns null on refusal. Later calls retain the hand and return
a read-only offset to 563 f32 values. Copy before another
export call. Row order matches the finger selector. Each of the first 12 rows contains
inward displacement (m), contact and flexor forces (N), three angular
excursions (rad), skin and pulp compression (m), current and previous
one-based lever IDs, slide fraction and extensor force (N). At offset 144
come 12 rows of spread and mean rim gap (m), then eight sector forces (N).
Offset 264 holds basal lip reaction (N), compression and spread (m).
Offset 267 holds reserve (m³), mean outward flow (m³/s), elastic recoil
and signed muscle pressure (Pa), and diaphragm excursion (m). Offset 272
holds tongue displacement (m), speed with sign (m/s) and contact (N).
At offset 275 come 12 sets of eight triples in sector order. The
entries are pulp depth, skin thickness and seat clearance, all in m.
G3 checks that their means recover both compressions and the gap.
The worklet appends these to the ordinary 495 probes followed by the
audio timestamp (s), inward flow (m³/s), score frame (−1 outside the
solo) and run number.
The input masks are the supported
live fingerings. Arbitrary independent pad combinations are outside this
player's contract.

The live G2 tests check the sounding register and all 24 final apertures.
G3 covers thumb roll, pressure loss, lip response, a short tap and
sample equality across the two audio delivery paths.

In buffered mode the standalone player shares a bank of 512-frame pages
between the worker and audio thread when the document is cross-origin
isolated. The worker publishes a page only after both microphone channels
and the accompanying observations are ready. The reader returns the slot
after its last frame. Both slot release and incoming gestures wake
the producer. Only the dedicated worker waits, in steps of at most
5 ms. It checks a 128-entry gesture queue at each page boundary
and after waking, even while browser events are delayed.
Manual notes still start with eight pages and hold
at most twelve. The score adds fourteen pages. Embedded or non-isolated
players transfer the pages over a message port, which can stall during
a long draw. Direct mode runs the same voice on the audio thread.

The G4 browser check holds a key across 240 ms of main-thread work in
isolated playback. This tests delivery under a rendering stall. Neither
queue can compensate for a solver that consistently runs slower than
the device clock.
