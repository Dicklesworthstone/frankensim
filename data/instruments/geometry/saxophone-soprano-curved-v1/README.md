# Curved soprano in B♭

A design for the studio, with a measured straight soprano as a check. The
acoustic axis runs 714.45 mm from the reed to the rolled rim. The 44 mm
mouthpiece precedes the origin of `bore.tsv` and `ports.tsv`. The centreline
in `path.tsv` starts at the reed. Positive x points from the player to the
room, y points up and z runs across the stage. An angle in the path is a
tangent measured from the downward vertical towards x. The angle varies
linearly with arc length in each bend. Hole angles turn from the forward
normal towards z in the local section. Path length, radii and hole stations
feed both the three-dimensional picture and the physical model.

## Evidence and design choices

* [Chen et al., Acoustics Australia 37 (2009)](https://www.animations2.physics.unsw.edu.au/jw/reprints/ChenetalAA.pdf)
  give a straight soprano's length of about 710 mm, half-angle 1.74°,
  entrance diameter 9.2 mm, chamber 2.25 cm³ and measured equivalent
  reed compliance of 1.2–1.9 cm³ of air. The inlet frustum preserves the
  chamber volume and joins the entrance without a step.
* The starting layout is a scaled set of measured dimensions for a
  Selmer Super Action 80 Series II alto from the
  [McGill Woodwind Instrument Analysis Toolbox](https://caml.music.mcgill.ca/doku.php?id=wiat%3Awiat).
  The archive is `wiat-0.1.0.zip`, SHA-256
  `d9c803a379bd446f4d686b6fa35d792e2ce3c3a07c3cee5543e87b34fa725a46`.
  Scale linear dimensions by 2^(−7/12) and align the virtual apices.
  For an alto station x in mm use (x + 184) × 2^(−7/12) − 151.46 + 17.
  The straight 17 mm length at the socket is a **tuning choice**. With no
  socket the playing test was about a semitone sharp. The body taper, bow,
  bell and shoulder are a small set of frusta. The exterior turn and flare
  direction, cup diameters and angular positions are drawn for this design.
* Two separate register vents have about 2 mm diameter and 6 mm chimney
  length. The upstream vent, the heights and locations of the two highest
  palm holes and the high F♯ are design adjustments made in register trials.
  The second F♯ fingering was left out. The 24 remaining ports fit the wind
  owner's existing bit mask. An open hole is a one. The thumb moves a
  floating lever. When left G opens, the stroke moves from body to neck.
  See [UNSW's explanation of the linkage](https://www.phys.unsw.edu.au/jw/saxacoustics.html).
  The C♯ and lower F♯ bars seat against whichever linked key closes first.
* `fingerings.tsv` gives concert MIDI number, written name and requested
  openings in hexadecimal. A written D5 sounds as concert C5. A note name
  goes to the player and score display. It never sets a resonator frequency.
* Material and contact choices live in
  [the description](../../descriptions/saxophone/soprano.tsv) and
  [the touch card](../../descriptions/saxophone/soprano-touch.rs).
  The tube uses a 0.55 mm gauge with CuZn30 elastic properties from
  [the C26000 card](../../../matdb/seed-v1/brass-c26000-cuzn30-dki-reference/properties.tsv).
  The wall loss and mouth-to-room gas gradient are estimates.

## Check on the passive horn

The `curved_duct_low_impedance_peaks` test drives a pulse into the closed
instrument in room air and loads the mouthpiece with the reed compliance.
The independent reference consists of measured straight-soprano peaks,
including the nonuniform spacing near the bell cutoff.

| Peak | Measured Hz | This model, 304 cells, Hz |
|---|---:|---:|
| 1 | 207 | 206.1 |
| 2 | 411 | 411.2 |
| 3 | 606 | 610.5 |
| 4 | 824 | 816.5 |
| 5 | 1,063 | 1,034.4 |
| 6 | 1,305 | 1,269.2 |

This comparison checks the scale and the first six low resonances. It
leaves the precise instrument used on the recording, open-fingering
impedances, keywork radiation, losses around tight bends and high-frequency
transverse fields unverified. A one-dimensional travelling pressure wave
follows the bore. The room sees the curved locations of the radiators.
