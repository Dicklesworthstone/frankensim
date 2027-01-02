# A folded double reed for the K.292 studio

This is a design study at concert pitch. The measured starting point, this
design and the instrument played by George Sakakeeny are distinct. The
historical specimen and existing D2 studies are unchanged.

## Two coordinate systems

Tabular distances run in millimetres from the *narrow end of the bocal*.
`profile::folded::Route` and the solver use metres from the *tip of the reed*.
Add 45 mm once. The last 10 mm of the binding overlap the crook. Traverse the
wing, descend the small boot channel, turn through π, ascend the other
channel and cross into the long joint. The 55.12 mm return arc leaves
35.09 mm between axes. The air travels 2.599088 m. The bell stands about
1.291 m above the start of the bend.

* [Original dimensions](../bassoon-heckel1-murry-rachor-grenserh3-bocal/dimensions.tsv)
  carry a source and a measurement status per item.
  [Specimen and citations](../bassoon-heckel1-murry-rachor-grenserh3-bocal/specimen.tsv)
  identify the Hichwa–Rachor survey of the Murry Heckel and the borrowed
  Grenser H3 bocal. The latter starts at 4.2 mm and reaches 9.224444 mm.
* `bore.tsv` uses the survey rod diameters. The original septum spacing of
  1 mm becomes 53 mm of air path. Add the extra 52 mm to the return
  stations. Multiply axial distances by 1.04, then add 22 mm to the
  crook. These two alterations were fitted in scale trials against A440
  after the short column played sharp. Retain the receiver step.
* `ports.tsv` is an authored 24-branch design. It combines the adjacent
  double drilling, omits a duplicate boot key, and adds a whisper nipple and
  two small register holes. Positions and diameters around D, E, B♭ and F♯
  were adjusted in playing trials. The last column is a key name, never a
  frequency. A bare hole has zero pad diameter. The chimney is the acoustic
  length. On the wing and boot, oblique cuts bring the outer openings closer
  to the fingers. Pad radii, exit angles, spring rates and the visible
  linkages are engineering estimates. The plan view of an assembled
  bassoon in [Ishibashi and Idogawa, Fig. 9](https://www.jstage.jst.go.jp/article/ast1980/8/4/8_4_139/_pdf#page=4)
  is a visual cross-check.
* `outside.tsv` gives the radial section seen by the gas and the artist.
  It estimates the stock outside each leg of the boot up to the common web.
  The coupling uses one independent thick ring per interior pressure station
  from the crook onwards. It omits mutual web flexure, bending of the whole
  instrument, pad holes through the rings and radiation from the solid.
  The distributed gas mixture reuses the Noreland profile in
  [description.tsv](../../descriptions/bassoon/description.tsv) at the same
  fractional distances down the new bore.

## Exciter and player

[studio.tsv](../../descriptions/bassoon/studio.tsv) stores the parameters.
The equivalent paired mode comes from Grothe's plastic reed experiment,
Table 3.2. [The derivation](../../descriptions/bassoon/description-d2.tsv)
explains the factor of two for the relative blade motion. It gives 26 mm²
pressure area, 9.3 mm effective width, 247 N/m, 3.64 mg and Q = 4.3. The
unloaded clearance of 1 mm falls by 0.355 mm at the assumed 0.135 N mean
lip load and 0.65 lever ratio. The assumed chamber areas at 0, 15, 27 and
42 mm are 11, 36, 39 and 24 mm². The slit edge, bow, skew, jet recovery
and losses use the shared models for an opposed pair. The edge closes
from the corners. The visible 14.5 mm blank includes inactive margins.

The original free jet is available through `folded --free-jet`. The studio
uses a contraction followed by mixing and expansion in the channel.
[Grothe §4.1, equations 4.13–17 and §4.2](https://d-nb.info/1068447982/34)
motivate the distinction between the contracted area fraction and the
overall discharge coefficient. In units of one velocity head at the
geometric throat the loss is `(1/Cc - 1)² + ζ`. The outlet carries
`(A/S)²` velocity heads for instantaneous opening area A and downstream
area S. Apply this law once, in place of both free discharge and the
old recovery credit. Keep the viscous and unsteady terms at the edge.
Cc = 0.5 assumes a sharp contraction, ζ = 0.5 is an estimated distributed
loss and S = 28 mm² represents the expansion. The signed extension on
flow reversal estimates dissipation without resolving a reverse jet.

The firmer support position shortens the effective length to 81 percent.
A pitch name selects a fingering and initial wind, grip and support. Pressure
acts through thorax and airway dynamics. The tongue and lips apply loads.
Ten controls have individual muscle, tissue, button, spring and stop dynamics
from [studio-touch.rs](../../descriptions/bassoon/studio-touch.rs). The
other branches follow finite travel commands. There is no complete linkage
graph or contact solve between adjacent digits. The body drawn in the studio
uses a fixed grip and joint lengths to display those contacts.

## Material experiment

The maple proxy borrows density 700 kg/m³ and a transverse modulus of
2 GPa from [Rodgers–Masino bridge stock](../../../matdb/seed-v1/maple-bridge-rodgers-masino1990-shell/properties.tsv).
Hoop stiffness, radial Poisson ratio and loss are estimates. The crook and
return use an isotropic copper alloy proxy. The key mechanism refers 4 g
to a moving button.

The gold case uses the [PX0314 card](../../../matdb/seed-v1/gold-14k-px0314/properties.tsv)
throughout, including the crook and bend. The density ratio 13,600/8,600
also scales the load at keyed contacts. Bare fingers, spring preloads, air
and human tissue stay the same. The same tube assembled in solid gold would
be exceptionally heavy. A support bears the static weight in this thought
experiment. There is no prediction of what a player could lift.

A solid foil at equal bending stiffness overloaded the air column. Instead,
assume each blade consists of two bonded skins separated by a light core of
negligible mass. Use [wet cane](../../../matdb/seed-v1/cane-arundo-wetdry-obataya-jws1999/properties.tsv)
as the reference section. If its thickness is one, each skin has thickness
t = 1078/13600. Their centroid spacing d satisfies
`80 GPa × (2 t³ + 6 t d²) = 5.82 GPa`. This gives d = 0.3884, a clear
space of 0.3092, total thickness 0.4677 and twice the reference mass.
The numerical law keeps bending stiffness and external damping, changes
material loss and inertia, and uses the thinner edge in the slot. This is
a section calculation only. Bond shear, local buckling, yield under impact,
fatigue and manufacture of these skins have not been established.

## What reaches the listener

The host exports 24 hole volume flows, the bell and the mouth corners,
each in m³/s. For each ear, the room solver places the 26 sources using the
folded geometry, propagates their separate pressure contributions and sums
them coherently. The hall uses the room example's Wigmore dimensions and
estimated reflection coefficients. The right and left positions are 170 mm
apart. They have no head shadow. The camera cannot affect the result.
The recorded duet never enters this computation.
