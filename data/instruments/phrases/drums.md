# Playing the drums: a shuffle, a kettledrum entry and a martillo

The page `frankensim.org/drums/` plays three short pieces. Each drum and
cymbal is one continuous solution that starts at rest. A description says
what the drum is, a reading says which strokes were played when, and a
declared player turns the reading into places, speeds and forces. No
recorded sound enters the instrument, and nothing is equalised, tuned or
given an envelope after the solve.

| Piece | Reading | Drums solved |
| --- | --- | --- |
| The half-time shuffle | [half-time-shuffle.tsv](drums/half-time-shuffle.tsv) | kick, snare with its wires, hi-hat, rack tom, floor tom |
| Bach, Christmas Oratorio BWV 248, opening chorus, bars 1–33 | [bach-timpani.tsv](drums/bach-timpani.tsv) | two kettledrums, in A and in D |
| The martillo | [martillo.tsv](drums/martillo.tsv) | macho and hembra |

The page opened on 22 December 2026 with the martillo. Bach followed on the 23rd,
both pieces in 14-karat gold, and then the shuffle, which came in gold on the 27th.

## The readings

Each row names a time on the recording, a voice, a gesture, a loudness from
0 to 100 and the place in the bar. The last column says how the time was
found: `m` for a measured onset, `i` for a time interpolated between
measured ones, `h` for a stroke that was heard without a measurable onset.
The recordings decided notes, times and relative loudness. They decided
nothing about timbre or level.

**The shuffle** follows [Bernard Purdie playing it
alone](https://www.youtube.com/watch?v=TW39i3ux28I&t=272s) from 4:32. There
is no published score behind the reading. It was made from measured onsets
and two separate hearings. One cycle holds 18 partials of about 0.138 s.
The backbeat falls on partial 9. Ghost strokes on the snare fall on 1, 4, 7,
13 and 16, and the kick on 17, 0, 2 and 8. The hi-hat opens on 2 and the
foot closes it on 3. A soft second stroke follows four of the five backbeats
by 155 to 160 ms. There the sound between 270 and 1000 Hz steps up by 10 dB
within 12 ms. No such step follows the second backbeat or the last accent of
the fill, and no stroke is played there.
The fill has twelve strokes about 60 ms apart, five on a rack tom and seven on
the snare. The count on the tom comes from the rise of the sound in 24 bands:
an even run of five stands on the rises, one of four falls between them. The
same test on a solved fill of four gave four. Two hearings of the recording,
slowed four times, did not settle it, on the recording or on the solved fill.
The four accents on the snare have the spectrum and the loudness of the
backbeats, so they are read as rimshots. The strokes between them are 9 to
12 dB softer.

Four strokes lead in: one on the snare, one on the rack tom and two on the
floor tom, the only two that drum gets. The snare stroke is not one more
backbeat. On the recording it has less below the drum's own note and 6 dB
more in the middle bands than the backbeats that follow. Four single strokes
were solved for it: a rimshot with the tip 3 cm and 6 cm from the middle of the
head, and a plain stroke 10 cm and 14 cm out. The rimshot at 6 cm came
nearest, 6.5 dB from the recording's difference over seven bands, against 8.3,
11.2 and 9.5 dB for the others. So it is played there, which is a reading of
where the stick falls and not a measurement.

The foot does not play with the hand: below 700 Hz, where the hi-hat has
nothing, the kick on partial 0 and 2 begins within 6 ms of the cymbal, but
the one on 17 comes 10 to 18 ms before it and the one on 8 up to 33 ms
before it. Each kick has its own time and its own loudness, that of its
first 80 ms between 40 and 110 Hz. The same detector run on the solved kick
gave its delay, 3 ms.

**The Bach** follows the [recording of the J. S.
Bach-Stiftung](https://www.youtube.com/watch?v=7dtiCWAkaQA), with every bar
checked against the engraving of the Bach-Gesellschaft (1856). Only the
timpani play here. The choir's and the orchestra's bars are heard as the
drums ringing on. The roll in bars 5 to 8 has 12.8 strokes a second. Its
level falls 12 dB after the first accent and rises again in the last bar,
as measured in the band of the drum's own note. The loudness of every stroke
was then checked against a solved take in that band, over the first 120 ms.
Voices and strings can only add to the recording there. Where the take was
louder than everything on the recording together, the stroke had been read too
loud and was lowered to that level. That lowered 14 strokes, by 1.6 to 11 dB.
Six others moved by less than 2 dB: five in bars 1 to 4, where the drums lead
and both directions count, and the downbeat after the roll, which was raised
because the roll had covered it. The second stroke of the piece is the
softest: the recording hardly shows it.

**The martillo** is the traditional pattern, four bars at 80 to the minute
and eight in double time, with a two-stroke ending. Its times come from a
[lesson by World Drum Club](https://www.youtube.com/watch?v=ciUPB6K5mfI).
A metronome ticks there on every beat, 80.0 to the minute. Its ticks carry no
drum tone and are not in the reading. The loudness of each stroke is measured
there too: its sound from its arrival to the next stroke, at most 0.3 s,
weighted over frequency as loudness meters do (the K weighting of ITU-R
BS.1770), against the median open stroke on the high drum. The muted edge
strokes lie 2.7 dB under that stroke in the middle, the fingertips of the left
hand 5.5 dB and the thumb 9.4 dB. The low drum's open strokes lie 0.5 dB above
it. Within a gesture the strokes differ by up to 14 dB. One thumb stroke is
covered by the stroke before it and takes the median.

## The player

[The player](../../../apps/instrument-lab/tools/drums_player.py) writes
every number it uses with a label.

- **Speed.** The loudness of a stroke becomes a speed on the assumption that
  loudness doubles every 10 dB and that pressure is proportional to speed.
  One professional's stick tip was measured at 1.0–1.9 m/s for *piano*, 3.5–5.2 for *mezzo-forte* and
  7.2–10 for *forte* ([Dahl
  2011](https://vbn.aau.dk/ws/files/65339564/Dahl_J_AST_review_submi.pdf)).
  The top speeds of the timpani stick (4 m/s on the drum in D) and the finger
  (4 m/s) are estimates.
- **The two kettledrums' speeds.** A player hears how a drum speaks in a room and
  strikes a weak one harder. In this studio the front pair hears the 110 Hz of the
  drum in A weakly and the 147 Hz of the drum in D strongly. The level of each drum
  over the first 120 ms was read in the solved piece as a line over speed, 22.0 dB
  for ten times the speed on the drum in A and 19.5 on the one in D. The drum in A is
  then struck at the speed that makes equal loudness in the reading equal there: at
  2.7 to 5.6 m/s, against up to 4.0 on the drum in D. The recording had no part in it.
- **The kit's speeds.** Each kind of stroke was solved at several speeds, and its
  level measured against a rimshot of 7 m/s, the median backbeat. The rimshot's
  pressure grows as the speed to the power 1.24, the tom's 1.2 and the pedal
  beater's 1.47. The floor tom has a line of its own from two lone strokes, 67.4
  dB at 5 m/s and 73.1 dB at 8 m/s (A-weighted over 60 ms): a power of 1.4. The
  ghost strokes follow no single power: over nearly slack
  wires a stroke twice as fast is 4 dB louder at half a metre a second and 8 dB
  at two, so the player reads their speed off the solved line itself. In a whole
  shuffle, among the other strokes, a ghost stands 1.4 dB higher than alone,
  which is counted in. The speeds come from those lines, so that the reading's
  differences in loudness are heard as such. In the lead-in the rimshot
  arrives at 5.7 m/s, the rack tom's stroke at 7.4 and the floor tom's two at
  8.4 and 8.2. After it the rimshots arrive at 5.6 to 7.1 m/s, the ghosts at 1.0
  to 3.7, the five strokes on the tom at 2.5 to 5.8, the soft strokes between
  the fill's accents at 1.9 to 2.1, and the beater at 2.0 to 3.2.
- **The hi-hat's speeds** are read off solved lines too, one for each way the
  foot holds the pair, on the grid of the performance and inside a short
  passage. On the closed pair twice the speed is 7 to 8 dB more, on the
  half-open and the open one 6. The stick arrives at 1.6 to
  6.8 m/s on the closed pair, at 2.1 to 2.3 on the half-open and at 3.7 to 8.9
  on the open one.
- **The hi-hat's places.** The tip lands 13 cm from the middle on the closed
  pair and 15 cm on the open one, of 17.8 cm to the edge (estimates). On the
  open pair the place decides the level: strokes solved at 15 and 16 cm are
  strong and those from 16.5 cm outward weak. Drummers also play the open
  hi-hat with the [shoulder of the stick on its
  edge](https://drummagazine.com/lesson-how-to-get-that-tasty-16th-note-hi-hat-feel/).
  On the recording the open strokes have the colour of the tip.
- **Quiet strokes.** The loudness of every ghost stroke and of every stroke
  on the hi-hat is measured on the recording: the sound of the first 45 ms,
  less what rang before it, against the median backbeat. The ghosts are read
  between 150 Hz and 5 kHz and the hi-hat between 3 and 12 kHz, where each
  stands clear of the others. The ghosts lie 3 to 23 dB under the backbeat.
- **The backbeat is a rimshot.** The stick lies across the drum, and one blow
  meets the head with the tip and the steel hoop with the shaft. The tip lands
  3 cm from the middle. The shaft then still stands about a millimetre above
  the hoop, half a millimetre more or less from stroke to stroke. No
  measurement was found of how a player joins the two, so both numbers are
  estimates. A stick that always kept its slope would leave the shaft 1.2 mm
  higher for every centimetre that the tip lands farther from the hoop. Solved
  that way, one backbeat of five came out 12 dB weaker than the others, which
  no drummer plays. So the hand is taken to bring tip and shaft down together
  wherever the tip lands. The stick is a tapered hickory rod that flies free
  and bends: 43 g, with bending lines at 417, 913 and 1606 Hz. The drum
  gives way under the blow. Shell, hoops and rods are one stiff body of 4.5 kg
  that rocks on its stand, and the struck head tightens where it slopes, first
  under the stick and then outward.
- **What the drummer sets** before playing stands in one file,
  [session-kit.tsv](../descriptions/drums/session-kit.tsv), which this player
  and the playable kit both read. The heads' tensions give the pitches at the
  rods that Rodrigo Recabarren [publishes](https://tune-bot.com/artists/) for a
  kit of these sizes. Each strand of the snare's wires is pulled with 5 N and
  so presses on the head with 0.225 N for each metre of its length. That pull
  is fitted, on a recording of another drum (VCSL, CC0). The pillow in the bass
  drum is fitted too, on four strokes of the Salamander kit's. The beater has a
  felt as hard as that of a piano hammer in the middle of the keyboard
  ([Chaigne and Askenfelt 1994](https://doi.org/10.1121/1.408549)), a choice:
  no measurement of a drum beater's felt was found.
- **The beater.** The axle of a pedal stands about 20 cm above the floor and
  its beater is about as long. On a bass drum of 18 inches it therefore lands
  above the middle of the head: 7 cm, an estimate.
- **Which hand.** Every stroke names its limb, and the page draws the player
  from it. The timpanist's hands are planned ahead over the whole piece: the
  plan avoids repeating a hand quickly, crossing the hands and moving more
  than needed. The weights of the three are choices. In the shuffle's fill
  the hands alternate, and the right one leads, a choice: every accent on the
  snare then falls to the left hand, which plays the backbeats too. No hand
  has to repeat a stroke within 120 ms.
- **Two hands on the bongos.** Flesh stiffens as it is pressed, so a slow blow
  is also a long and dull one, and loudness does not follow speed by one rule.
  The whole piece was therefore solved as a rehearsal, and the level of every
  stroke in it was read as on the recording. That gives each of the five
  gestures its own line from speed to level.
  Three fingers never land quite together, and a hand that lands unevenly
  speaks softer, because the later blows meet the head as it already swings
  back. On the solved drums the most uneven stroke, whose fingertips land 1 ms
  apart, loses 4 dB that way. The loudness in the reading is that of the
  teacher's whole stroke, so the hand here comes down as much faster as its own
  landing costs. The fingertips arrive at 1.2 to 2.7 m/s, the thumb at 1.0 to 1.8, the
  right hand at 1.9 to 3.4 on the high drum and 1.5 to 1.9 on the low one. The timpani stick needs no such curve:
  twice the speed gives 6 to 7 dB on the solved drums.
- **Place.** One school's rule is to strike a kettledrum [about four inches in
  from the rim](https://sites.google.com/salineschools.org/bands/tactical-timpani-3/striking-area)
  and to test each drum for its best spot. Another teacher gives no distance
  and has players [find it by
  ear](https://theinstrumentalist.com/june-2017/five-ways-to-improve-timpani-sound/).
  This player looks for it on the solve. Single strokes were solved at six
  places, 6 to 11 cm from the rim, and the sound of the drum's own series was
  compared with all the rest below 1 kHz. The drum in A is clearest 8 cm in.
  Ten centimetres in, the stick stirs a motion at 357 Hz, with one nodal line
  and one circle, 4 dB more strongly, and that is heard as a woody knock. The
  drum in D changes by half a decibel from 11 to 9 cm. It is struck 10 cm in,
  the distance used by Rhaouti, Chaigne and Joly (1999). The places on the
  other instruments are estimates.
- **The timpani stick.** A thin leather over a wooden head, for a performance
  by an orchestra on instruments of Bach's time. The head, its size and the
  weight of the stick are those of one maker's [baroque
  stick](https://www.thomann.co.uk/kaufmann_barock_timpani_mallet_125.htm).
  The leather's stiffness comes from measurements of [sole
  leather](https://nvlpubs.nist.gov/nistpubs/jres/35/jresv35n4p257_A1b.pdf)
  (Weir 1945), pressed between the round side of the head and the film.
  Deerskin is softer; no curve for it was found. Leather that has been worked
  gives back 56 % of the energy put into it (Liu, Latona, DiMaio and Cooke,
  [JALCA 102, 2007](https://journals.uc.edu/index.php/JALCA/article/view/1690),
  Fig. 6, cycles 2 to 5, measured in tension), and the contact loses that
  share of a stroke at 2.5 m/s. Without a loss the stick chattered on the
  film, eleven touches in one stroke where there is now one, and each stroke
  began with a tick at 5 to 8 kHz as strong as the drum. The dent the stick
  makes is smaller than a cell of the grid. `unresolved_dimple`, in the
  crate `fs-vkplate`, adds the give that the grid leaves out, computed from
  the film's tension and the size of the face. In the performance the waves that
  leave the dent are under way too, so the stick no longer rings against single
  points of the grid. In the first 20 ms the part above 6 kHz lies 31 to 47 dB under
  the whole (nine strokes in ten). In 34 loud strokes recorded on kettledrums of the
  [VCSL library](https://github.com/sgossner/VCSL) it lies 25 to 63 dB under it, in the
  middle half of them 31 to 46. The stick weighs 11 g at its head in so short a blow, by
  its outline on the maker's photographs.
- **Scatter.** No two strokes land on one spot at one speed. A stick
  strays by 12 mm, read off a printed picture of [one professional's captured
  roll](https://arxiv.org/html/2608.19055v1) on a 14-inch snare drum, whose hits
  cover 118 mm of the head with both sticks together. A hand, a timpani stick
  and the beater stray by 4 mm and every speed by 4 %, which are assumptions. In a roll nobody aims single strokes. Ten
  recorded rolls on five kettledrums of the
  [VCSL library](https://github.com/sgossner/VCSL) were followed stroke by
  stroke. The time from one to the next strays by 6.2 ms and the level by
  2.6 dB. Five milliseconds on every stroke give the first. The level is
  shared between 15 % in speed and 8 mm in place, an estimate.
- **The open hi-hat.** With the foot up the upper cymbal stands 8 mm above the
  lower one. The [manual of an electronic
  hi-hat](https://www.manualslib.com/manual/141913/Roland-Vh-12.html?page=9)
  names about 10 mm, and drummers write of up to half an inch.
- **The foot.** No measurement of the force on a closed hi-hat was found. It was
  chosen by how long a closed stroke rings. The recording's 45 tight strokes
  have fallen by 20, 18, 22 and 26 dB after 96 ms in the bands 2 to 4, 4 to 7,
  7 to 10 and 10 to 15 kHz. A room lengthens such a fall, so the foot was
  chosen on strokes heard at the listener's place in the drums' own room. The
  player presses with 60 N. A stroke of 3 m/s then falls by 17, 13, 17 and
  11 dB: still too slowly, most of all in the top band, and more force was no
  cure. The value holds for this grid only: on one of 5.5 mm in place of 7.7 the
  same force damps far more. Half-open strokes are held with 20 N, and with
  80 N the foot claps the pair together by itself. That clap lies 22 dB under a
  rimshot, where the recording has 12 to 18.
- **When the foot moves.** In the [Groove MIDI
  Dataset](https://magenta.tensorflow.org/datasets/groove) (CC BY 4.0) ten
  drummers' pedals were recorded with every stroke. In the middle one of 3,587
  openings the pedal is moving 80 ms before the open stroke. Here the foot
  begins to lift 80 ms before an open stroke and to press 70 ms before the
  next closed one.
- **Fingers.** The right hand lands with three fingers side by side, 18 mm
  apart. Each pad is a cylinder of 8 mm radius that touches along 24 mm. Its
  stiffness is computed from the layers of a
  [measured fingertip](../../../crates/fs-biomech). The tissue under the
  contact must also be set moving at first touch, as water must when a blunt
  body enters it (Campbell and Weynberg 1980). A finger is a chain of links on
  hinges, so the pad that lands does not carry the weight of the whole finger.
  From the lengths and masses of a [measured hand](../../anatomy/human/hand.json)
  the moving share is 2.7 g for a finger and 3.4 g for the thumb, the middle
  case of a range.
- **Curved pads.** The right hand's fingers are stretched and pressed together,
  so their undersides count as straight, an estimate. The left hand is loose,
  and its pads are round along their length too. The radii are 30 mm for a
  fingertip and 70 mm for the side of the thumb. On a public-domain
  [hand surface](../../anatomy/human/hand_envelope.json) they measure 23 to 38
  and 60 to 74 mm. A round pad meets the head a little at a time, which makes
  the light strokes of the left hand softer than those of the right.
- **Where the fingers land.** The still picture of the lesson shows the hand
  and not where the pads touch. Method books say that the outer part of the
  finger strikes the edge of the drum. Both distances are fitted. On the large
  drum, open strokes were solved at six places and compared with six recorded
  strokes on another drum of that size (VCSL, `BongoL_Hit`): the nearest lies
  5.3 cm in from the edge. On the small drum four places were solved. At
  1.4 cm in, where the last link of the finger lies on the head up to its joint
  at the rim, the upper notes stand nearest to those of the recorded lesson.
- **The left hand.** The thumb lies at the player's side of the high drum's
  rim, and three fingertips land left of its middle, 18 mm apart. These places
  are read, within about 1 cm, from the still picture of the lesson that the
  recording belongs to. The thumb strikes and stays under the next edge stroke
  and fingertips, and lifts before an open stroke. The hand behind it, four
  fingers and the edge of the palm, then rests on the head with about 9 N. A
  relaxed forearm and hand weigh 9.3 N at the palm of a player of 75 kg
  ([de Leva 1996](https://doi.org/10.1016/0021-9290(95)00178-6)). The resting
  hand is a sprung mass of 0.15 kg with the measured softness of a fingertip.
  Its weight on the head and its size are estimates.
- **The hand comes back gently.** It touches the skin 50 ms before the thumb
  strikes, with 1.2 N, and leans on it within 30 ms behind the thumb. Both times
  are estimates. A hand that drops onto the skin with its whole weight makes a
  thud of its own, nearly as loud as the thumb's stroke, and the soft touches
  between the accents then sound like more accents.

The timpanist does not damp the drums with a hand. A player would, between
the entries.

## The drums

The kit uses the sourced cards of
[descriptions/kit](../descriptions/kit/). Values in them that were
identified from recordings of a kit are labelled there. Where the two hi-hat
cymbals close on each other, their rims lose part of the blow. No measurement
of bronze on bronze was found. The loss is borrowed from glass spheres falling
on brass (Sandeep 2020), which rebound at 0.80 of 1.74 m/s and at 0.76 of
2.43 m/s.

The cymbals of the hi-hat rest on felt: the lower one on a cup, the upper one
between the two felts of the clutch. Neither a stiffness nor a loss was found
for a hi-hat's own felts. Wool felt loses the same share of every cycle from 50
to 160 Hz, with a loss tangent of 0.1 in small motions and 0.4 in large ones
([Dunlop 1990](https://doi.org/10.1121/1.399742)). The hi-hat takes 0.25, the
middle, and keeps it from 5 Hz to 5 kHz, which is an assumption. The stiffness,
101 kN/m under the lower cymbal and 202 kN/m about the upper one, is an
estimate. On felts without a loss the closed pair bobbed 27 times a second
after the foot came down, and the rims parted and met again. With it they stay
together, and the stroke of the foot is short.

A cymbal loses most of its high sound to the air: waves that run through the
bronze faster than sound send it out. In the performance every wave the grid
can carry pays that loss, by the formula for an endless sheet. In the upper
cymbal the waves outrun sound from 15 kHz up, in the lower one from 12.

The shuffle is solved in 14-karat gold as well. The heads, the snare's wires
and both cymbals of the hi-hat keep their size and thickness, and the shells
no longer take sound out of the air inside. A gold head is 9.8 times as heavy
as the plastic one. The player tunes each head again by its note near the
lugs, which takes about seven times the pull, and leaves the note of the whole
drum to come out. The reading and the strokes stay as they were.

The snare changes most. Its strokes are 5 dB quieter, and 1 % of their power
lies above 1 kHz, where the plastic drum has 24 %. In place of a crack there is
a knock with one note, at 201 Hz. The kick goes on sounding: 150 milliseconds
after its peak it has fallen by 7 dB, the plastic one by 21. The hi-hat is 8 dB
quieter. These are means over the strong strokes that have a quarter of a
second to themselves, at the left overhead.

The kettledrums use Fleischer's measurements of a 73 cm orchestral drum
(Heft 1/08, 2008): head radius, volume, the 0.2 mm film and its tension at
each pitch. The bowl has the measured depth and profile of the same drum
(Fleischer's Fig. 23), taken as rigid, and the air in it is solved with the standing
waves of that shape up to 1400 Hz. No pitch or partial is entered. Solved on a
grid of 12 mm, the drum in A sounds at 111.7, 169.5 and 224.0 Hz, near
1 : 1.52 : 2.01. The drum in D sounds at 148.1, 225.9 and 299.1 Hz, near
1 : 1.53 : 2.02. An ideal film without air would give 1 : 1.34 : 1.66.

A bowl has no wide wall round its rim, so low notes pass round it and the film
loses less sound than it would in a wall. What it loses is taken from a
boundary-element solution of a film that closes one end of a cylinder in open
air (`revolved_head_radiation`, in the crate `fs-bem`). The film also gives a
little at its edge. As on the bongos, that one number is fitted: with it the
partials above the third fall about as fast as those of the recorded
kettledrums. The three lowest partials can be compared with this very drum.
Fleischer timed them with the same bowl and a Mylar head ([Heft 1/08, Fig.
78](https://www.unibw.de/lrt4/veroeffentlichungen/pauke_1_08_endversion.pdf/@@download/file/Pauke_1_08_Endversion.pdf);
read here from the printed chart). The times are those in which a partial falls
by 60 dB:

| Tuned to | Partial | Solved | Measured |
| --- | --- | --- | --- |
| A | lowest | 3.7 s | 3.0 s |
| A | second | 6 to 8 s | 8.4 s |
| A | third | 9.2 s | 5.4 s |
| D | lowest | 1.5 s | 1.0 s |
| D | second | 2.7 s | 2.4 s |
| D | third | 4.6 s | 3.7 s |

The solved times are medians over the strokes that have the drum to themselves,
read without the room. If each shape of the film is charged its loss at one
frequency only, the lowest partials take 2.1 and 0.8 s, less than on the real drum.
With the loss at every frequency, as solved here, they ring longer than
this drum: the A by a fifth, as the same drum did with the maker's other bowl (3.7 s),
and the D by half.
The solved bowl is rigid and its stand gives nothing; a real one may take a share.

None of these times is an input. A higher note leaves the skin faster, so the
lowest partial of the drum in D is gone first, in the solve and on
the real drum. That pitch is at the top of this drum's range, and a player with
more drums would give it to a smaller one.

The performance and the drums played live read the same cards in
`descriptions/drums`. Three of their rows matter here: `vessel.stands free`
(the bowl stands in open air), `film.edge_loss 1.5e-8` (the fitted number
above, in m²/N) and `numerics.dent face` (the film's dent under the stick is
worked out over the whole face of the stick). The performance is solved with four
rows that the live drums do not have, and each card names them in its head: the
lighter stick, the waves that leave the dent, the film's stretch where it happens
and not as one mean, and the loss to the open air at every frequency.

In 14-karat gold the film is 9.8 times as heavy. The player tunes it to the
note of the plastic drum: single strokes were solved at one tension after
another until the main notes agreed, at 13.3 kN/m for the A and 23.7 kN/m for
the D, five times the pull on the plastic film. In the solved piece the main
notes of the gold and the plastic drums are within three cents of each other.
The other partials do not follow. The air moves the heavy film much less, so
the gold drum in A sounds at 111.6, 153.0 and 192.0 Hz and the one in D at
148.0, 203.2 and 254.9 Hz, both near 1 : 1.37 : 1.72, close to the film without
air. The plastic drum has a clear pitch because its film is light. The gold
one also rings longer: its main note in A takes 9 to 10 seconds to fall by 60 dB,
the plastic drum's 3.7.

The bongos use head and shell sizes from a museum catalogue. Each shell
narrows towards its open mouth, to 0.83 of the head's width, as a photograph
of a pair shows. Their heads are white moulded plastic, like those of the pair
in the recorded lesson. One maker prints the makeup of such a head: a film of
0.25 mm on one of 0.36 mm ([Evans
Tri-Center](https://www.prestomusic.com/instruments-accessories/products/8812469--evans-tri-center-bongo-drum-head-pack-7-1-4-and-8-5-8-inch)).
It is solved as one film of 0.61 mm with the measured stiffness, weight and
loss of polyester, and without the patch at its centre. The film also gives a
little at its edge. That one number is fitted: with it the solved open strokes
fade about as fast as those of twelve recorded strokes on two public-domain
bongos in the [VCSL library](https://github.com/sgossner/VCSL), which are other
drums than the pair in the recording. The four screws pull each head a little
unevenly, as on a drum tuned by ear. The pulls are drawn at random, with a
spread estimated from [a measured
tom](http://www.robtoulson.rt60.co.uk/rt_docs/RS2010_PRandRT_ClearingThe%20Drumhead.pdf).
The tension of a hand drum is its player's to choose. Here both heads have the
same tension, 10.7 kN/m. The smaller drum's lowest partial then lies at 342 Hz,
near F4 and inside the range [one maker
advises](https://www.lpmusic.com/faq/) for it. The recording's pitches were
not copied.

The recorded take and the bongos played live read the same cards. In both, the
head feels the air of a drum that stands free (`vessel.stands free`) and the
screws pull unevenly (`film.pulls`).

The shell of a bongo is open below. Head and mouth radiate into one room, so
below the resonance of the air column they work against each other and lose
less sound than either would alone. `paired_radiation`, in the crate
`fs-vkplate`, solves that pair for any two compact openings. Its tests use
prescribed flows with an exact answer and a vented loudspeaker.

The air also sways from side to side through the open mouth, and that motion
leaves the shell too. `opening_waves` loads each such shape with the open air,
by four numbers fitted to a boundary-element solution of a thin can that is
open at one end. Without it these waves would ring between the head and a lid
that is not there, and an open stroke would keep a thin, string-like tail.

## Where the drums stand and where they are heard

One file, [places.tsv](../descriptions/drums/stage/places.tsv), holds the
place and the tilt of every piece, the player at each set and the listening
places. The solver and the page both read it, so the picture and the sound
share one geometry. A listening place is a pair of points, one for each
channel. All the pieces of a performance are heard at the same pairs, and
their pressures are added. The page scales each listening place by one gain
for the whole performance and states the pressure that full scale stands
for. The sets that can be played have one gain each: full scale stands for
125 Pa on the kit, 25 Pa on the kettles and 8 Pa on the bongos.

Each piece of the kit is solved in open air. Its pressure is recorded at the
listening places, at their mirror images under the floor and in 32 distant
directions. So is each kettledrum. A [separate stage](../../../apps/instrument-lab/tools/drums_room.py)
then follows every direction from wall to wall of the room that the page
draws, 8.4 by 6.6 m and 3.5 m high. Each wall takes away what the published
absorption of its covering says, frequency by frequency
([diffuse-absorption.tsv](../../acoustics/diffuse-absorption.tsv)). Behind
the wooden slats two walls have heavy cloth and two have plywood. The ceiling
is hung with acoustic tile. By Eyring's formula and that table, sound in this
studio falls by 60 dB in 0.27 to 0.40 seconds between 125 Hz and 4 kHz. The
lining is a choice: five were declared, and this one was picked by listening
beside the recording.

The straight sound and the echoes of the first 60 milliseconds have to pass
whatever stands in their way: the other drums and cymbals, the seated player
and, on the way back up from the floor, the drum they came from. Long waves
close behind a drum or a leg. Short ones lose most of their strength there.
[How much](../../../apps/instrument-lab/tools/passed_bodies.py) follows from
the outline of each body by the law of Fresnel and Kirchhoff. The snare's echo
from the floor, for one, reaches the left overhead 14 dB weaker between 2.4
and 9.6 kHz than it would across an empty stage. What a body throws back is
not followed.

No finished sound enters the room, and no reverberation is added: every
reflection starts from the pressure a drum was solved to send that way. The
place "Overheads, no room" plays the same strokes over the bare floor.

Drums shake one another. The bass drum, the snare and the tom are solved
alone first. Their sound at every other drum, straight and by way of the
floor, then presses on both of its heads while that drum is solved again. The
snare's wires answer it, and the floor tom, struck only in the lead-in, hums
on through the rest.

## Playing them live

"Play the drums" solves every stroke as it is played, with the same equations
and descriptions as the performances but on coarser grids, so that a browser
keeps up. "Compare the same strike" then solves the last stroke twice from
rest and changes one thing: the grid, the time step, the air inside the drum,
the snare wires, or everything at once. Both results can be heard at one
gain. A bongo's enclosed air sets that drum's time step, so its comparisons
run at twice its own clock.

"Listen from above" moves the microphone of each kettledrum and bongo to a
place straight above the middle of its head, at the same distance as before.
Nothing else changes, and the drums are solved again. A mode of the head whose
parts swing against each other, left against right for instance, sends nothing
straight up: the parts cancel there. A kettledrum's note is made of such
modes. One stroke on the left kettle, over 0.6 s from 60 ms after the stroke:
in front its strongest tones are 170 Hz at 68 dB and 111 Hz at 64 dB; from
above neither is among the seven strongest, and the loudest left is 396 Hz at
53 dB. The small bongo's main tone, where the whole head moves as one, goes from
57 to 60 dB, and its second one, near 715 Hz, falls from 56 to 33 dB. No room
is added to the drums played live; in a real one the walls send back some of
what is missing.

Every piece is solved in a thread of its own, about 21 milliseconds ahead of
the speakers. It writes its samples into memory that the browser's sound
thread reads, so drawing the picture cannot hold the sound up. A browser that
does not share memory gets the same samples as messages. The page counts
every sample that comes too late and then lets the drums work further ahead,
up to 43 milliseconds. The step waits for the end of a chord. Lead that was
needed only while drums were still being built is given back in the next pause.
Where a cymbal is solved at under twice the speed it
sounds at, they all start at 43 milliseconds: with 21 its first stroke lost
about 20 milliseconds of sound on a busy Mac, in most of the trials.

A live cymbal is drawn from the travel of its grid points. Its edge lies
beyond the last of them, so a curved surface is laid through the points around
each drawn place. A plate that only tilts is then drawn exactly. The value of
the nearest points alone would draw the edge of a tilting crash up to 14 % of
its travel wrong.

A drumhead is drawn at rest along its edge, because the shell holds it there.
The outermost cells of the solver's grid reach a little past that edge and do
move. That motion is part of the solution and is not drawn.

The playable kit is set up from the same file as the performance,
[session-kit.tsv](../descriptions/drums/session-kit.tsv), and its gold twin
from [another](../descriptions/drums/session-kit.gold-14k.tsv). The slider
"Pull on each wire" changes the pull on the snare's strands from 3 to 8 N.

A coarse grid slows short bending waves down, by 9 % where six points share a
wavelength. The bending energy of the hi-hat, the splash and the ride has one
more term of its series, which leaves 1.5 %. The hi-hat of the
performance has it too.

The ride comes in two models on the same 88 points. The lighter one holds the
plate's waves up to 9 kHz and plays at once. The fuller one holds them up to
19 kHz. It is built beside the other, and takes over between two strokes if the
device solves it at least twice as fast as it sounds. On a slower device the
lighter one stays.

The ride's key and its MIDI notes strike it at 0.6 of its radius, on the side
that faces the drummer. That side is a choice: on the far side the drummer
would have to fold over the kit. One stroke solved at six places round that
circle kept every octave from 125 Hz to 8 kHz within 5 dB.

A sound device takes its samples in steps, which can be 3 milliseconds long or
10 and more, and the page's clock moves in the same steps. A stroke is
therefore timed from the moment of the key, the touch or the MIDI message, and
from the front of the device's step. On a simulated clock with steps of 10
milliseconds, fewer than 1 stroke in 200 falls more than 2 milliseconds off the
rhythm of the hand. The price is 3 to 5 milliseconds more delay there.

A pedal that reports its position is followed from one report to the next. A
pedal that only switches, and the O key, move the foot in 0.12 s.

A live hand has no score to read ahead. A stick or mallet is drawn over
its last stroke for 4 s, a slow bar, and then goes back to the snare, or to its
kettle, in 0.7 s. It sets off for the next stroke when the key is struck, 21 to
43 ms before the sound. Both times are choices and change no sound.

The playable splash is the model that the notes of the recorded kit name, an
8-inch Paiste PST 5. A test [weighed one](https://www.bonedo.de/artikel/einzelansicht/paiste-pst5-medium-becken-2014er-version-test.html)
at 155 g and gives its alloy as 92 % copper and 8 % tin. No thickness was
found. The cymbal keeps an assumed shape and is made as thin as that weight
asks: 0.9 mm in the bell, then 0.47 mm thinning to 0.41 mm at the rim. What
the metal itself loses, 60 dB in 2.4 seconds at every frequency, is fitted on
the two quiet strokes of that recording, less what the solved shell gives to
the air and to its felts. The bell is small and stiff, and 12 of the live
grid's 220 shapes ask for twice as many time steps as all the others. They are
given more inertia, so that 48,000 steps a second hold them. Crash analysis
calls this [selective mass scaling](https://doi.org/10.1002/nme.1293). The
other shapes move as before.

The open key of the larger bongo strikes half way in, where the martillo's
player strikes that drum. Beside a recorded lesson a blind listener gave it 76
of 100 for likeness in both orders, and a stroke at the edge 64 and 83.

No two strokes of one key are alike: place and speed stray as the player's do
in the performance. A drum struck with the mouse or a finger is struck exactly
where it is touched.

One stroke on each piece, half a second, measured with that panel on 26
December 2026, the bongos, struck at the edge, on 30 December, the floor tom,
the crash and the two rides on 31 December. The level is the finer solution's against the live one, at the place where the live drums are heard:

| Piece | Live: points, clock | Finer: points, clock | All of it | Grid alone | Time step alone | More air shapes alone |
| --- | --- | --- | --- | --- | --- | --- |
| Kick | 293, 12 kHz | 1893, 48 kHz | +0.9 dB | 0.0 dB | 0.0 dB | 0.0 dB |
| Snare | 113, 16 kHz | 465, 96 kHz | +0.3 dB | −0.1 dB | +0.1 dB | 0.0 dB |
| Rack tom | 357, 12 kHz | 2129, 48 kHz | +1.0 dB | +0.3 dB | 0.0 dB | −0.1 dB |
| Floor tom | 261, 12 kHz | 2617, 48 kHz | +0.7 dB | +0.8 dB | 0.0 dB | −0.1 dB |
| Hi-hat | 136, 24 kHz | 828, 144 kHz | +5.5 dB | +2.4 dB | +2.1 dB | |
| Crash | 68, 48 kHz | 1136, 96 kHz | | +0.8 dB | | |
| Ride | 88, 48 kHz | 1312, 96 kHz | | 0.0 dB | | |
| Lighter ride | 88, 48 kHz | 1312, 96 kHz | | +1.5 dB | | |
| Splash | 220, 48 kHz | 400, 96 kHz | −0.2 dB | −1.2 dB | +1.0 dB | |
| Left kettle | 697, 12 kHz | 1933, 48 kHz | −0.2 dB | −0.2 dB | 0.0 dB | +0.2 dB |
| Right kettle | 697, 12 kHz | 1933, 48 kHz | −0.3 dB | 0.0 dB | 0.0 dB | −0.2 dB |
| Macho | 221, 48 kHz | 1049, 144 kHz | −1.5 dB | −1.4 dB | 0.0 dB | 0.0 dB |
| Hembra | 221, 48 kHz | 1049, 96 kHz | −0.4 dB | −0.4 dB | 0.0 dB | 0.0 dB |

Level says nothing about pitch or colour. The page's table "How much does the
live grid change the sound?" gives both, by octave, from
[liveDetail.json](../../../apps/instrument-lab/src/drums/liveDetail.json). It
shows what a coarse grid does:

- The kick, the snare and the rack tom leave out the wave of extra stretch that
  runs through a struck head, and the whole head tightens at once instead.
  With the wave put back the rack tom would need one and a half times as long.
- The floor tom keeps that wave, on 261 points, and loses under 1 % of its
  sound in gaps when played hard on a busy Mac. 437 points without the wave
  lost up to 42 %. The choice brings its octaves at 250 and 500 Hz and at 4
  and 8 kHz 1 to 3 dB nearer to the finer solution; the one around 2 kHz lies
  3 dB farther off and is 12 dB too weak.
- A crash and a ride need short waves that their live grid cannot carry. The
  page holds those on a second, finer grid, as modes that the stick's landing
  sets off. The crash then lies within 2 dB of the finer solution in every
  octave from 63 Hz to 8 kHz, and so does the fuller ride from 125 Hz to
  8 kHz. With all its waves up to 9 kHz on that second grid, the crash's own
  grid carries only what they do to one another. It has 68 points since 31
  December and had 128 before. Over 36 strokes no octave changed by more than
  0.1 dB on average, or 0.5 dB with the kit in gold, and it takes three quarters
  of the work. The ride's own grid carries as little. It has 88 points since 31
  December, and no octave changed by more than 0.1 dB on average; before, the
  fuller model had 176 and the lighter one 260. That paid for a faster clock in
  the lighter ride. At 24,000 steps a second no wave of its plate could swing
  faster than 6.6 kHz, and it was 6.5 dB too weak at 8 kHz. At 48,000 steps it
  lies within 2.1 dB of the finer solution in every octave from 125 Hz to
  8 kHz, for less work than before. Both rides were measured over the first
  tenth of a second of a stroke, the other pieces over 0.4 s.
- The splash runs at 48,000 steps a second. Shapes of its plate that would need
  a faster clock are slowed to one that this rate can follow. It lies within
  3.5 dB of the finer solution in every octave up to 4 kHz and is 4.5 dB too
  weak at 8 kHz.
- The hi-hat has no second grid, because its two cymbals press on one another,
  and it takes 24,000 steps a second. Its octave at 8 kHz is
  18 dB too weak and the one at 2 kHz 6 dB too strong, so played live it
  sounds softer and darker than the finer solution. The coarse grid and the
  long time step each cost it about 2 dB of its level.
- The larger bongo has as many points as the smaller one, and follows the waves
  of the air inside it up to 2,400 Hz. Played hard on a busy Mac it loses 0 to
  1 % of its sound in gaps, about as little as the smaller one. 261 points and
  air up to 4,000 Hz take almost as long to solve as they sound, and lost 2 to
  33 %. Over twelve strokes its octaves lie 2.3 dB from the finer solution on
  average (1.9 dB with 261 points) and its pitch 4 cents (25). The octave
  around 1 kHz is 3.5 dB too strong and the one around 4 kHz 4.6 dB too weak.

## Limits

- The kick, the snare and the toms hear one another. Each drum is first solved
  alone; its sound at every other drum is that of a free body with two ends,
  at the drum's true place, straight and off the floor. It arrives there as a
  plane wave that passes through the drum as if it were not there. For the
  mean push on a head that is right within about 1.5 dB up to 160 Hz; higher
  up a head that faces the wave would feel up to 6 dB more, and one turned
  away less. What a drum sounds back in answer is not passed on again. The
  cymbals, the kettledrums and the bongos do not hear their neighbours.
- The room's walls absorb by published values for diffuse sound, and its
  reflections are mirror-like. Echoes later than 60 milliseconds cross the
  stage as if it were empty.
- **Two heads, one loss.** What the two heads of a kit drum push out together
  leaves the drum as sound. The solve charges that loss at one frequency, the
  struck head's own, and it grows with the frequency. Set beside a
  boundary-element solution of a closed cylinder, the loss is 2.3 times too
  small at the kick's second note, 152 Hz, and 2.4 times at the floor tom's,
  195 Hz. Both ring too long. In the kick that second note stands as strong
  as the first, at 77 Hz; a real bass drum has one note on top. With the
  right loss in its place the same solved kick has one too.
- **The enclosed air rings too long.** Every shape in which a film moves loses
  its sound to the open air at one frequency too, that shape's own. The gas
  shut in under the film moves the same shapes at higher frequencies, where far
  more is owed. A separate calculation of a kettledrum gives the gas's lowest
  note of one nodal line, at 575 Hz, a hundredth of its loss that way. In the
  performance such notes stand out of the drum in A after a strong stroke, as a
  thin ring.
- **The closed hi-hat is more hiss than stick.** Over the first 60 ms its
  strokes in the shuffle, taken without the other drums, stand 10 dB below
  their own 5 to 8 kHz from 1 to 3 kHz, and 5 dB below it from 3 to 5 kHz.
  Four recorded closed strokes (Salamander) stand 4 to 5 dB and 2 dB below. Eight
  others (VCSL) stand 5 to 13 dB and 0 to 4 dB below, the lowest when struck
  hardest. One cause is known. Where the two rims press on each other
  they also rub, and the solve stops that slip dead. Real metal gives way
  sideways first, by far less than a hair, and hands the energy back. So the
  solved pair rubs its waves away: around 2.5 kHz a lone stroke falls by about
  610 dB a second, and by 375 when the rims are solved as slippery. The finer
  the lattice, the faster it falls, which is the mark of a law without a limit.
  Slippery rims do not mend the first 45 ms, though. A second cause is how the
  shut pair is heard: the solve adds the sound of both cymbals as if each let
  the other's through. Heard by its outer faces alone, as a closed body is, a
  lone pair gains 4 to 6 dB from 1 to 2 kHz and 2 to 3 dB from 2 to 3 kHz. The
  performance does not have that yet. The open hi-hat does not have this fault.
- The sound of each head is solved as if a wide rigid wall surrounded its rim.
  For all three features it is then turned into that of one free body with two
  ends ([free_body.py](../../../apps/instrument-lab/tools/free_body.py)): low
  notes pass round the shell, and the two heads add or cancel. How the edge
  bends the sound comes from a boundary-element table of a rigid cylinder with
  closed ends, for every depth and direction that the drums need. A
  kettledrum's bowl is an end that stands still, a bongo's open mouth one that
  moves with its air. In the kettledrums and the bongos the film's motion feels
  the air of a free body, that of a cylinder in place of the bowl; in every kit
  drum it still feels the air of the wall's law.
- Shells and bowls do not bend. The kit's shells take a little sound out of the
  enclosed air, by a published table for wood on a hard floor that names no
  method of measurement. A head is held at its edge without a bending moment,
  so the strip that bends over the shell's edge adds no loss.
- **The coated heads** of the toms and the snare lose more than the bare film
  they are made of. Their
  loss tangent, 0.07 at every frequency, is fitted on one stroke on each tom of
  two recorded kits (Salamander, A. Holm, CC BY-SA 3.0; VCSL, CC0), by how far
  they have fallen after 90 ms. It is not measured on a head, and those strokes
  do not tell 0.05 from 0.07. The snare takes the value from the toms; on it
  the loss changes little.
- **The pillow in the kick** takes sound out of the drum's air as a layer of
  fleece as deep as the pillow does, spread level. For a drum one fifth full
  that is right within a factor of 0.6 to 1.25 in each wave's rate of loss.
- Hoops hold a tension that differs from rod to rod by 6 %, an estimate.
- Outside the rimshots a stick is one mass with a contact law, and so is a
  finger. In a rimshot the stick bends, but the hoop stands still, the hand
  exerts no force during the blow and the stick's own sound is left out. By an
  estimate that sound lies 20 dB under the drum's up to 3.5 kHz and 5 to 9 dB
  under it above.
- The player is drawn after the fact. The arms, legs and head follow the
  score and the solved strokes, and no force of theirs enters the solution.
  The seat, the lean and the spread of the knees are choices, set so that
  legs, hands and sticks pass beside the drums.
- The solution lays a rimshot's shaft over the hoop along the radius through
  the tip. So close to the centre that radius can point straight at the player.
  The stick is drawn at least 40 degrees out to its own hand's side. Six of the
  shuffle's ten rimshots are turned that way, and the shaft then meets the hoop
  up to 9 mm farther from the tip than it was solved.
- The grid used for the page's performances is stated with each take. A
  coarser grid lowers the pitch. The drum in A falls 14 cents when the
  spacing goes from 24 to 36 mm.
