# Duduk · Only I Will Remain

## What to listen for

Start on the apricot low E. In the first two seconds you can hear the
longest air column speak. Watch the right hand as the player opens the
lower holes for A. Choose **Reed** and **Next contact**. One press of +
advances the blade by about 21 microseconds. The contact force can be
positive while part of the slit still passes air. The two edges of this
reed sit lower than its centre.

Choose **Breath** and **Tongue**. Press **Next**, then **Watch 1/32×**.
The tongue reaches the blades while the player is already blowing. Look
for the switch from clearance in millimetres to contact in millinewtons.
At release, the reed can move freely. Press **Listen** to hear how long
it takes that note to speak. These steps use the first touch and the
first sample clear of the reed, measured at 2 ms intervals.

Around 4:15, choose **Inhale** in the same menu and press **Next**.
The player charges
the cheeks before closing the back of the mouth. Follow the fall in stored
volume while the nose takes air in. The flow past the seal falls to zero
even though the flow through the reed continues. Listen again at normal
speed. During **The long breath** the player rocks between A and B♭ by
rolling one pad across a rim. The twelve marks in **Hands** show which
parts of that rim touch the finger.

Choose **High cry** at 2:00, then **Spectrum**. Watch the lowest bright
band jump from A to G. Touch the jump to pause there, then switch to
**Hands** and step through the exchange. The left index rolls away
while the middle finger stays down. The right ring and little fingers
stay up. In **The long breath** the same plot shows
what happens when a finger rolls partway across a hole instead.

## Where the pressure changes sign

Pause on the first A, choose **Modes** and step through a vibration.
The turquoise trace connects 32 pressure samples from reed to foot.
The gold line shows how much of one ideal standing wave is present.
Try order 3. Its first pressure node lies a third of the way along the
tube. Watch the pressure on opposite sides of that node change in
opposite directions. The air column in the simulation has open side
holes, a reed and a radiating end, so its nodes can fall elsewhere.

The eight bars project the signed pressure onto cosines with an odd
number of quarter waves, using half weight at the endpoints. Their
coefficients are in pascals. Curves and bars start at ±2,500 Pa.
Choose a smaller range to see weak motion, especially on the gold
body. The readout gives the signed coefficient even beyond that
range. Choosing an order changes only the drawing. These ideal shapes
do not predict the resonant frequencies of the fingered instrument.

## Reading the spectrum

**History** shows two seconds at the reed end of the air column.
Each column ends at the indicated time and uses 4,096 pressure samples
at 48 kHz, under a Hann window. Columns are 16 ms apart. The colour
scale is logarithmic in peak pascals. The dot and readout use the
strongest band between 100 Hz and 6 kHz at the cursor. The estimate
uses the neighbouring bins to refine the frequency and amplitude of a
single resolved tone. Two close tones or a changing note can blur
together, and a prominent overtone can outrank the fundamental.
**Bars** uses a shorter 2,048-sample window over the first 2 kHz.
Both views follow the inlet pressure, so changing seats leaves them
unchanged. In **Play it** the right edge follows the last audio packet
played. Neither view changes the sound.

## The performance

The 31 phrases in `duduk.tsv` are a reading by ear of the solo in
[Arsen Petrosyan's performance at Royan](https://www.youtube.com/watch?v=2BOvIMEXAYE).
The orchestral lines are left out. The low part from about 4:08 to 5:23
is especially hard to separate in the recording. The eight refills,
fingerings, energy of each attack, lip rolls and release gestures are
interpretive choices. The score uses the film clock. A pitch name
requests a fingering and an effort. The oscillator has no pitch input.

Each body gets one continuous 424-second run from rest with the same
sequence of commands. No recorded sound enters the model. The three
instruments can play quite different notes under the same hands.

### Bending a held note

Choose **The catch**, then **Hands** and **Right index**. At 0:16.34
the player lifts that pad for C♯. Watch it drift back towards the rim,
then lift again before the release. Compare the effective gap with the
curve in **Spectrum**. The score asks for a fraction of finger travel.
The twelve clearances around the rim determine how much air gets out.
The player also shades long B and D notes and uses the thumb lever
on low F♯. Lip roll and breath continue to change during these gestures.

### How to get across a leap

At 2:01.7 the player rolls the left index finger off its hole for G.
Try stepping across that instant in **Hands**. The command to raise
the index takes 92 ms. Compare **Depth** with the twelve marks around
the hole. The pad can unload while it still covers the rim. In
**Late lift**, watch the middle finger too. Here the player sounds
F♯ on the way up. A brief lift in **High cry** would add a note.

Listen to the high A falling to D around 2:12. The thumb starts to
close while the other fingers move into place. If it seals too soon,
an open middle hole gives a short F♯ on the way down. The player
prepares those fingers early and keeps blowing through the change. As
the thumb comes down the ring finger yields briefly. The lips
relax as the first turn begins. In **Crown** the ring finger brushes
the rim twice more. In **Short crown** the middle finger lifts just
once. Loop each passage and follow the marks around the hole. The
positions, forces and time at which the pads touch come from the solve.
On the shorter A body these same fingerings can let the upper note
fall silent before the D.

## Two bores and a change of material

The A layout follows the Simon specimen in [Maugeais & Dalmont,
What makes the duduk special](https://doi.org/10.1051/aacus/2024037).
The drawing and published dimensions give a 442 mm column and a 12 mm
bore. The 9 mm hole diameters come from the figure. The 5 mm chimneys
come from the wall thickness. The cylinder includes the reed region.
This idealisation omits the undercuts and the detailed internal shape of
the cane. The model uses the paper's fitted 480 Hz resonance and damping
for the loaded reed, an 18 mm slit width and a 0.30 mm unloaded gap.
One moving coordinate measures the relative opening of the two blades.

The low E is a new design for this line. It extends the column to 490 mm.
The ten holes are 164, 184, 200, 228, 264, 284, 322, 356, 405 and 426 mm
from the tip. The last has a spring-loaded lever under the right thumb.
On the A body the thumb supports the barrel and a knee covers the low
hole. The finger layout, player and room are estimates. The instrument
in the film was not measured.

The gold experiment exchanges the wall, key inertia and vibrating stock
for 14K alloy at the same dimensions. It retains the participating lip
mass and the external damping. The blade stiffness changes with Young's
modulus, and blade mass changes with density at an assumed 0.15 mm scrape
thickness. Try the same phrase on both low bodies. A much stiffer blade
can simply stop oscillating under the available breath. Wall motion here
is a radial compliance. Shell radiation, bending, yield and manufacture
are outside this experiment. Grain, binding and the shape of the bridle
are visual interpretations.

## Try the same breath on two openings

The [bridle](https://www.duduk.com/duduk-faq/) regulates the opening of
the double reed. In **Play it**, select **Reed** and hold A3 (keyboard F).
Move the bridle to 270 µm, then 330 µm. Press Reset and repeat on G4
(keyboard C). Leave Air and Lip alone. Which note speaks more easily
with the narrower opening? Watch the gap trace as the blades meet.

The slider sets the distance between the unloaded blades. In the model
this changes the spring's rest position. Breath pressure and lip muscle
commands stay the same, while contact forces, airflow and the sound can
all change. The range is a trial of ±10% around 300 µm. The study gives
the nominal gap. We have no calibration from the position of the loop
along this cane to its tip opening. For a hand adjustment we assume
at least 150 ms to cross the full range. The three performances use
the nominal setting throughout.

On a fresh key press the player builds pressure over 21 ms. At medium
velocity the tongue moves forward for about 17 ms, or 23 ms on E3, F♯3, G3
and A3. The tip has mass and must cross a gap before it can press on
the reed. The player starts a quiet note with the jaw slightly open
and lets the lips take up their load over the first 154 ms. The player
can increase the initial blowing fraction by up to 45% on those four
low notes, 13–35% on shaded notes and 35% elsewhere, up to the limit
of the Air control.

Hold F and tap T. Listen for a second stroke while the fingers stay
still. This lighter stroke lasts about 22 ms at medium velocity.
The player eases the breath as the tongue lands, then gives the air a
small push as it leaves.
**Slur** lets you slide between keys in one breath. **Tongue each**
adds a stroke to the change. The breath, jaw and lip goals move across
in 43 ms. When several holes change, the player cues the lower digits
from the foot upwards at 2 ms intervals and rolls the highest changing
pad across the rim. These intervals are between muscle commands.
The pads have different distances to travel. As a check on the time
scale, [measurements of flute key motion](https://pubmed.ncbi.nlm.nih.gov/19739765/)
put individual strokes in the tens of milliseconds. The timing here
is an estimate for the unkeyed holes. A short isolated tap gets 186 ms
of breath before release.
Playing the next note sooner can shorten that hold. At the low end
of Air there may be too little pressure to start the blades. Try raising
Air gradually with a key down, then dipping it back to the same setting.

### Playing from a controller

In Play it, select Connect MIDI in a browser with Web MIDI support.
Permission already granted? The player checks for connected inputs when
you enter. The 18 fingerings from E3 to A4 share one reed. Hold A3, add
B♭3, then lift it to roll back onto A. The newest held note leads,
including notes held on the screen. Pressing a sounding note again
requests a fresh stroke. With **Tongue each** selected, raise CC68 to
64 or more to slur a group of overlapping notes. Lower it to resume
separate attacks. Escape releases the player.

Velocity changes the tongue stroke, jaw opening, pad lift and breath.
A separate breath controller (CC2) can use any channel. It takes over
the air from velocity and also works with touch and typing. Pressure adds air and lip
support. Pitch bend rolls the lips and moves a partly lifted finger.
The wheel (CC1) varies the jaw opening by up to ±2.5% and pressure by
±1.5%. The sounding interval depends on what the reed and air column
do. These gestures are estimates. The [control table](https://github.com/Dicklesworthstone/frankensim/blob/main/data/instruments/descriptions/duduk/midi.tsv)
also covers pedals, expression, release velocity and MPE.

## What the hands and mouth solve

Every 2 ms the score specifies movement goals. At 4 kHz the player
integrates each digit's curl and spread, tendon tensions, passive joint
restraints, finger contact, lip motion and the thumb mechanism. The
three links share a curl coordinate. The palms stay anchored. Finger
geometry uses an index-finger template after [Pollard &
Gilbert](https://publications.ri.cmu.edu/tendon-arrangement-and-muscle-force-requirements-for-humanlike-force-capabilities-in-a-robotic-finger),
scaled for other digits. Each rim samples twelve clearances. Their sum
sets the effective opening. Air pressure loads the finger in return.
Adjacent fingers can press on each other. The skin and the exposed
pad in **Anatomy** follow the same curved fingertip. The wrists,
forearms and sleeves show one way to reach this grip. They contribute
no force to the fingers. The knee view follows the clearance of the
last hole on the short body. On the long one, compare the moving key
cup with the right thumb on the opposite end of its lever.

The fingertip uses four layers in series over rigid bone. Nominal
moduli follow [the fingertip contact study, table 2](https://doi.org/10.1371/journal.pone.0269722).
Thickness, rate dependence and stiffening under compression are estimates.
The skin surface illustrates that compression. The simulation does not
resolve a three-dimensional strain field.

The lower lip stiffness estimate comes from [facial soft tissue
measurements](https://pubmed.ncbi.nlm.nih.gov/25186433/). It also serves as
a proxy for the upper lip. A finite population of motor units supplies
the slow squeeze, with twitch times informed by [Blair's lower lip
study](https://pubmed.ncbi.nlm.nih.gov/3338522/). The lower teeth follow
the moving jaw. Both lips bear against the teeth and the blades. A rise
in pressure inside the mouth pushes the lips apart. The player braces
against this load with an estimated 25 ms response time. Try stepping
through the attack with **Lips and cheeks** to see the forces change.
The tip of the tongue moves independently of the seal at the back of the mouth.
In the performance the tip braces each pickup, then leaves the rest of
the phrase to the lips, air and fingers.

The oral reservoir uses
a moving wall with a combined area of 24 cm² and 17 mm of travel.
The cheeks round as the pressure rises, even between refills.
In **Lips and cheeks** the labelled volume divided by that area gives
the outward travel of each cheek. The labels above and below the reed
show the two contact forces in newtons. Change to **Mouth 3D** to look
inside the seal. These views use the same jaw rotation, tissue motion
and blade separation. The skin, muscle contours and tooth shapes are
illustrative adult anatomy.
Air in that extra space compresses at the pressure of the last oral
cell. Both the wall motion and the changing pressure take up some of
the flow that would otherwise reach the reed.
[Cine MRI of circular breathing](https://pubmed.ncbi.nlm.nih.gov/25234541/)
informs the sequence. The volume, muscle forces, timing and separate
quasi-steady nasal intake are estimates.

The player starts with five litres available above residual volume. Two
lung compartments exchange air through a shared airway. The trace in
**Breath** shows their sum. As the player spends this reserve the
available pressure falls. The gold blades often stand farther apart,
so the same gestures can cost more air. In **Play it**, hold a note and
press B. Follow the cheeks emptying as air comes in through the nose.
Releasing the key also lets the player recover between phrases.

Listen for a short intake under the first B♭, near 4:16. The incoming
air excites the same jet and short duct model used for an opening beside
the lips. Here that duct approximates both nasal passages. The rate of
nostril motion limits the rise of flow. As the lungs fill, the player
eases off in time to stop at capacity. Expansion of the chest cancels
the slow inward flow in the compact source approximation. The faster
fluctuation radiates from the face. This is an estimate of breath noise
without a measured nasal tract or head directivity.

## From the column to the listener

The recital and **Play it** use the same 304 axial cells in
`fs-wind-live`. Each 48 kHz sample takes six steps in the recital and
five in the browser so the live player can respond to your gestures.
Reed forces, flow through the slit, displaced air,
the airway and the returning wave share a feedback loop. The tip is
recorded at 48 kHz, the duct and airway at 1 kHz, and the hands and
lips at 500 Hz. The power display shows local work rates. It leaves out
other energy stores and losses.

Each ear receives the delayed contributions of all ten holes, the
open end and the intake at the player's face. The room is an estimated
14.4 × 22.1 × 8.7 m box. Image
sources model reflections arriving within 0.9 seconds. The three close
pairs sit 1.15 m in front of the player, spaced 1 m apart. **Audience**
moves the centre pair back to 6 m. The two microphones of each pair
are 17 cm apart. **Direct** keeps the close centre pair and removes
reflected paths. All tracks use the same scale of 2 Pa at
full scale. The moving radiation map shows the eleven instrument ports
alone and uses a 350 Hz filter only for display. **Play it** runs the low E solver in the browser
and uses a direct microphone. It has no stored instrument samples.
