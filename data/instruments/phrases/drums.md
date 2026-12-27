# Playing the drums: a shuffle, a kettledrum entry and a martillo

The page `frankensim.org/drums/` plays three short pieces. Each drum and
cymbal is one continuous solution that starts at rest. A description says
what the drum is, a reading says which strokes were played when, and a
declared player turns the reading into places, speeds and forces. No
recorded sound enters the instrument, and nothing is equalised, tuned or
given an envelope after the solve.

| Piece | Reading | Drums solved |
| --- | --- | --- |
| The half-time shuffle | [half-time-shuffle.tsv](drums/half-time-shuffle.tsv) | kick, snare with its wires, hi-hat, rack tom |
| Bach, Christmas Oratorio BWV 248, opening chorus, bars 1–33 | [bach-timpani.tsv](drums/bach-timpani.tsv) | two kettledrums, in A and in D |
| The martillo | [martillo.tsv](drums/martillo.tsv) | macho and hembra |

The page opened on 22 December 2026 with the martillo. Bach followed on the 23rd,
both pieces in 14-karat gold, and then the shuffle.

## The readings

Each row names a time on the recording, a voice, a gesture, a loudness from
0 to 100 and the place in the bar. The last column says how the time was
found: `m` for a measured onset, `i` for a time interpolated between
measured ones, `h` for a stroke that was heard without a measurable onset.
The recordings decided notes, times and relative loudness. They decided
nothing about timbre or level.

**The shuffle** follows [Bernard Purdie playing it
alone](https://www.youtube.com/watch?v=TW39i3ux28I&t=273s) from 4:33. There
is no published score behind the reading. It was made from measured onsets
and two separate hearings. One cycle holds 18 partials of about 0.138 s.
The backbeat falls on partial 9. Ghost strokes on the snare fall on 1, 4, 7,
13 and 16, and the kick on 17, 0, 2 and 8. The hi-hat opens on 2 and the
foot closes it on 3. One hearing reported a soft second snare after each
backbeat. The other did not, no onset was found there, and it is left out.
The fill has four strokes on a rack tom and seven on the snare.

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
drum tone and are not in the reading. The loudness of each stroke is measured there too: the sound of its first
60 ms, less what still rang before it, against the median open stroke on the
high drum. The fingertips of the left hand lie 5 dB under that stroke, the
muted edge strokes 5.5 dB and the thumb 8 dB, and they differ from stroke to
stroke. One thumb stroke is covered by the stroke before it and takes the
median.

## The player

[The player](../../../apps/instrument-lab/tools/drums_player.py) writes
every number it uses with a label.

- **Speed.** The loudness of a stroke becomes a speed on the assumption that
  loudness doubles every 10 dB and that pressure is proportional to speed.
  One professional's stick tip was measured at 1.0–1.9 m/s for *piano*, 3.5–5.2 for *mezzo-forte* and
  7.2–10 for *forte* ([Dahl
  2011](https://vbn.aau.dk/ws/files/65339564/Dahl_J_AST_review_submi.pdf)).
  The top speeds of the timpani stick (4 m/s) and the finger (4 m/s) are
  estimates.
- **The kit's speeds.** The shuffle was solved once as a rehearsal, and the
  level of each gesture was measured against its speed. It grows as the speed
  to the power 1.24 for the backbeat, 1.0 for the ghost strokes, 1.25 for the
  pedal beater and 0.9 for the closed hi-hat. The speeds come from those
  curves, so that the reading's differences in loudness are heard as such. The
  accents arrive at 1.8 to 5.2 m/s, the ghost strokes at 0.25 to 4.1, the four
  strokes on the tom at 2.9 to 4.0, the stick on the closed hi-hat at 1.4 to
  4.7, on the open one at up to 9.9, and the beater at 1.1 to 2.1. No stick is
  asked for more than the 10 m/s measured for *forte*; the unevenness of 4 %
  comes on top.
- **Why the hi-hat is played gently.** Two cymbals held together by 120 N
  part under a stroke above about 6 m/s and ring on. So the closed hi-hat's
  speeds were set by whole strokes, 110 ms of each, and not by their first
  instant.
- **Quiet strokes.** The loudness of every ghost stroke and of every stroke
  on the hi-hat is measured on the recording: the sound of the first 45 ms,
  less what rang before it, against the median backbeat. The ghosts are read
  between 150 Hz and 5 kHz and the hi-hat between 3 and 12 kHz, where each
  stands clear of the others. The ghosts lie 3 to 26 dB under the backbeat.
- **The backbeat is a plain stroke.** On the recording it is a rimshot: the
  stick lies across the drum, and one blow meets the head with the tip and
  the steel hoop with the shaft. The solver has that stroke. Its stick is a
  tapered hickory rod that flies free and bends: 43 g, with bending lines at
  417, 913 and 1606 Hz. But its hoop stands still, and a real one rings.
  Beside the recording the solved rimshot was heard as a hollow knock, so the
  backbeat here lands on the head alone, 3 cm from the middle.
- **What the drummer sets.** The wires are nearly slack, at 0.09 N for each
  metre of strand. Between 0.06 and 0.25 N the solved rattle lasts from 250
  down to 100 ms. The bass drum's beater has a felt as hard as that of a
  piano hammer in the middle of the keyboard ([Chaigne and Askenfelt
  1994](https://doi.org/10.1121/1.408549)). Both are choices; no measurement
  of a drum beater's felt was found.
- **The beater.** The axle of a pedal stands about 20 cm above the floor and
  its beater is about as long. On a bass drum of 18 inches it therefore lands
  above the middle of the head: 7 cm, an estimate.
- **Which hand.** Every stroke names its limb, and the page draws the player
  from it. The timpanist's hands are planned ahead over the whole piece: the
  plan avoids repeating a hand quickly, crossing the hands and moving more
  than needed. The weights of the three are choices. In the shuffle's fill
  the hands alternate. No hand has to repeat a stroke within 120 ms.
- **Two hands on the bongos.** Flesh stiffens as it is pressed, so a slow blow
  is also a long and dull one, and loudness does not follow speed by one rule.
  Each of the five gestures was therefore played on the solved drums alone, at
  six speeds, and its level was read at the player's ears. The first half of
  the piece was then solved as a whole, and each gesture's speed was corrected
  by what its middle stroke was still off. The speed of a stroke is the one
  that gives the loudness in the reading. The fingertips arrive at 1.6 to
  3.6 m/s, the thumb at 1.2 to 2.2, the right hand at 2.0 to 3.5 on the high
  drum and 1.5 to 2.0 on the low one. The timpani stick needs no such curve:
  twice the speed gives 6 dB on the solved drum.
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
  film, eleven touches in one stroke where there are now two, and each stroke
  began with a tick at 5 to 8 kHz as strong as the drum. The dent the stick
  makes is smaller than a cell of the grid, 14 mm. `unresolved_dimple`, in the
  crate `fs-vkplate`, adds the give that the grid leaves out, computed from
  the film's tension and the size of the face. With it the tick is gone: in
  the first 20 ms the part above 6 kHz lies 52 to 62 dB under the whole. In
  loud strokes on recorded kettledrums it lies 30 to 50 dB under it, so these
  strokes have rather too little edge.
- **Scatter.** No two strokes land on one spot at one speed. The spread,
  4 mm and 4 %, is an assumption. In a roll nobody aims single strokes. Ten
  recorded rolls on five kettledrums of the
  [VCSL library](https://github.com/sgossner/VCSL) were followed stroke by
  stroke. The time from one to the next strays by 6.2 ms and the level by
  2.6 dB. Five milliseconds on every stroke give the first. The level is
  shared between 15 % in speed and 8 mm in place, an estimate.
- **The foot.** The hi-hat pedal is pulled with 120 N for a tight stroke,
  25 N for a loose one and not at all for an open one. These are estimates.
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

The kettledrums use Fleischer's measurements of a 73 cm orchestral drum
(Heft 1/08, 2008): head radius, volume, the 0.2 mm film and its tension at
each pitch. The bowl has the measured depth and profile of the same drum
(Fleischer's Fig. 23), taken as rigid, and the air in it is solved with the standing
waves of that shape up to 1400 Hz. No pitch or partial is entered. Solved on a
grid of 14 mm, the drum in A sounds at 111.1, 168.6 and 222.9 Hz, near
1 : 1.52 : 2.01. The drum in D sounds at 147.6, 225.0 and 298.1 Hz, near
1 : 1.52 : 2.02. An ideal film without air would give 1 : 1.34 : 1.66.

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
| A | lowest | 2.1 s | 3.0 s |
| A | second | 6 s | 8.4 s |
| A | third | 8.6 s | 5.4 s |
| D | lowest | 0.8 s | 1.0 s |
| D | second | 1.9 s | 2.4 s |
| D | third | 3.3 s | 3.7 s |

None of these times is an input. A higher note leaves the skin faster, so the
lowest partial of the drum in D is gone within a second, in the solve and on
the real drum. That pitch is at the top of this drum's range, and a player with
more drums would give it to a smaller one.

The recorded take and the drums played live read the same cards in
`descriptions/drums`. Three of their rows matter here: `vessel.stands free`
(the bowl stands in open air), `film.edge_loss 1.5e-8` (the fitted number
above, in m²/N) and `numerics.dent face` (the film's dent under the stick is
worked out over the whole face of the stick).

In 14-karat gold the film is 9.8 times as heavy. The player tunes it to the
note of the plastic drum: single strokes were solved at one tension after
another until the main notes agreed, at 13.3 kN/m for the A and 23.7 kN/m for
the D, five times the pull on the plastic film. In the solved piece the main
notes of the gold and the plastic drums are within two cents of each other.
The other partials do not follow. The air moves the heavy film much less, so
the gold drum in A sounds at 111.3, 152.4 and 191.2 Hz and the one in D at
147.6, 202.6 and 254.2 Hz, both 1 : 1.37 : 1.72, close to the film without
air. The plastic drum has a clear pitch because its film is light. The gold
one also rings longer: its main note in A takes 9 seconds to fall by 60 dB,
the plastic drum's 6.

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

No finished sound enters the room, and no reverberation is added: every
reflection starts from the pressure a drum was solved to send that way. The
place "Overheads, no room" plays the same strokes over the bare floor.

Drums shake one another. The bass drum and the tom are solved first, and
their sound at the snare drum, straight and by way of the floor, then
presses on both of its heads while the snare is solved. The wires answer it.

## Playing them live

"Play the drums" solves every stroke as it is played, with the same equations
and descriptions as the performances but on coarser grids, so that a browser
keeps up. "Compare the same strike" then solves the last stroke twice from
rest and changes one thing: the grid, the time step, the air inside the drum,
the snare wires, or everything at once. Both results can be heard at one
gain. A bongo's enclosed air sets that drum's time step, so its comparisons
run at twice its own clock.

Every piece is solved in a thread of its own, about 21 milliseconds ahead of
the speakers. It writes its samples into memory that the browser's sound
thread reads, so drawing the picture cannot hold the sound up. A browser that
does not share memory gets the same samples as messages. The page counts
every sample that comes too late and then lets the drums work further ahead,
up to 43 milliseconds.

The playable kit is set up from one file,
[session-kit.tsv](../descriptions/drums/session-kit.tsv), and its gold twin
from [another](../descriptions/drums/session-kit.gold-14k.tsv); the recorded
shuffle is older and was solved with the settings named above. The heads'
tensions give the pitches at the rods that Rodrigo Recabarren
[publishes](https://tune-bot.com/artists/) for a kit of these sizes, and they
differ from rod to rod by 6 %, an estimate. Each strand of the snare's wires is
pulled with 5 N and so presses on the head with 0.225 N for each metre of its
length. That pull is fitted, on a recording of another drum (VCSL, CC0). The
pillow in the bass drum is fitted too, on four strokes of the Salamander kit's.
The slider "Pull on each wire" changes the wires' pull from 3 to 8 N.

The cymbals of the playable hi-hat rest on felt: the lower one on a cup, the
upper one between the two felts of the clutch. Neither a stiffness nor a loss
was found for a hi-hat's own felts. Wool felt loses the same share of every
cycle from 50 to 160 Hz, with a loss tangent of 0.1 in small motions and 0.4 in
large ones ([Dunlop 1990](https://doi.org/10.1121/1.399742)). The hi-hat takes
0.25 and keeps it from 5 Hz to 5 kHz, which is an assumption. The stiffness,
101 kN/m under the lower cymbal and 202 kN/m about the upper one, is an
estimate. A coarse grid also slows short bending waves down, by 9 % where six
points share a wavelength. The bending energy of the hi-hat and the splash has one more term
of its series, which leaves 1.5 %.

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

No two strokes of one key are alike. A stick lands about 12 mm from where it is
aimed, a hand or a timpani stick 4 mm, and every speed varies by 4 % (standard
deviations). The stick's figure is read off a printed picture of [one
professional's captured roll](https://arxiv.org/html/2608.19055v1) on a
14-inch snare drum, whose hits cover 118 mm of the head with both sticks
together. The others are assumptions. A drum struck with the mouse or a finger
is struck exactly where it is touched.

One stroke on each piece, half a second, measured with that panel on 26
December 2026. The level is the finer solution's against the live one, at the
place where the live drums are heard:

| Piece | Live: points, clock | Finer: points, clock | All of it | Grid alone | Time step alone | More air shapes alone |
| --- | --- | --- | --- | --- | --- | --- |
| Kick | 293, 12 kHz | 1893, 48 kHz | +0.9 dB | 0.0 dB | 0.0 dB | 0.0 dB |
| Snare | 113, 16 kHz | 465, 96 kHz | +0.3 dB | −0.1 dB | +0.1 dB | 0.0 dB |
| Rack tom | 357, 12 kHz | 2129, 48 kHz | +1.0 dB | +0.3 dB | 0.0 dB | −0.1 dB |
| Floor tom | 437, 12 kHz | 2617, 48 kHz | +1.2 dB | +0.4 dB | 0.0 dB | −0.1 dB |
| Hi-hat | 136, 24 kHz | 828, 144 kHz | +5.5 dB | +2.4 dB | +2.1 dB | |
| Crash | 128, 48 kHz | 1136, 96 kHz | | +1.2 dB | | |
| Ride | 260, 24 kHz | 1312, 96 kHz | +2.0 dB | +0.9 dB | +1.1 dB | |
| Splash | 220, 48 kHz | 400, 96 kHz | −0.2 dB | −1.2 dB | +1.0 dB | |
| Left kettle | 697, 12 kHz | 1933, 48 kHz | −0.2 dB | −0.2 dB | 0.0 dB | +0.2 dB |
| Right kettle | 697, 12 kHz | 1933, 48 kHz | −0.3 dB | 0.0 dB | 0.0 dB | −0.2 dB |
| Macho | 221, 48 kHz | 1049, 144 kHz | +1.5 dB | +1.6 dB | 0.0 dB | 0.0 dB |
| Hembra | 261, 48 kHz | 1049, 96 kHz | −2.1 dB | −2.1 dB | 0.0 dB | −0.1 dB |

Level says nothing about pitch or colour. The page's table "How much does the
live grid change the sound?" gives both, by octave, from
[liveDetail.json](../../../apps/instrument-lab/src/drums/liveDetail.json). It
shows what a coarse grid does:

- The kick, the snare and the toms leave out the wave of extra stretch that
  runs through a struck head, and the whole head tightens at once instead. A
  floor tom played live is 7 dB too weak in the octave around 500 Hz and 17 dB
  too weak at 8 kHz, a third to a half of it for this reason. With the wave
  put back the browser would need one and a half times as long.
- A crash and a ride need short waves that their live grid cannot carry. The
  page holds those on a second, finer grid, as modes that the stick's landing
  sets off. The crash then lies within 2 dB of the finer solution in every
  octave from 63 Hz to 8 kHz. The ride does up to 4 kHz and is 7 dB too weak
  at 8 kHz: at its 24,000 steps a second no wave of the live plate can swing
  faster than 6.6 kHz, so above that it has the held modes alone.
- The splash runs at 48,000 steps a second. Shapes of its plate that would need
  a faster clock are slowed to one that this rate can follow. It lies within
  3.5 dB of the finer solution in every octave up to 4 kHz and is 4.5 dB too
  weak at 8 kHz.
- The hi-hat has no second grid, because its two cymbals press on one another,
  and it takes 24,000 steps a second like the ride. Its octave at 8 kHz is
  18 dB too weak and the one at 2 kHz 6 dB too strong, so played live it
  sounds softer and darker than the finer solution. The coarse grid and the
  long time step each cost it about 2 dB of its level.

## Limits

- Only the snare drum hears its neighbours, the bass drum and the toms. The
  sound arrives as a plane wave and passes through the drum's body as if it
  were not there. The snare does not shake the others in return, and the
  kettledrums and the bongos do not hear each other.
- The room's walls absorb by published values for diffuse sound, and its
  reflections are mirror-like. The drums and the player in it cast no shadow.
- The sound of each head is solved as if a wide rigid wall surrounded its rim.
  For all three features it is then turned into that of one free body with two
  ends
  ([free_body.py](../../../apps/instrument-lab/tools/free_body.py)): low notes
  pass round the shell, and the two heads add or cancel. A kettledrum's bowl is
  an end that stands still, a bongo's open mouth one that moves with its air.
  The body is replaced by a rigid sphere of the same surface. Against a
  boundary-element solution of three closed cylinders the lowest shapes come
  out within 4 dB, 1.3 dB in the middle case. In the kettledrums and the bongos
  the film's motion feels the air of a free body, that of a cylinder in place
  of the bowl; in every kit drum it still feels the air of the wall's law.
- Shells and bowls do not bend. In the recorded shuffle the hoops hold a
  uniform tension. A head is held at its edge without a bending moment, so the
  strip that bends over the shell's edge adds no loss.
- Three things are in the drums played live and not yet in the recorded
  shuffle. Their shells take a little sound out of the enclosed air, by a
  published table for wood on a hard floor that names no method of measurement.
  How a drum's edge bends the sound comes from a boundary-element table of a
  rigid cylinder with closed ends, in place of the sphere. And their heads and
  bass drum lose sound as the next two points say.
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
- Outside the rimshots a stick is one mass with a contact law, and so is a
  finger. In a rimshot the stick bends, but the hoop stands still, the hand
  exerts no force during the blow and the stick's own sound is left out. By an
  estimate that sound lies 20 dB under the drum's up to 3.5 kHz and 5 to 9 dB
  under it above.
- The player is drawn after the fact. The arms, legs and head follow the
  score and the solved strokes, and no force of theirs enters the solution.
- The grid used for the page's performances is stated with each take. A
  coarser grid lowers the pitch. The drum in A falls 14 cents when the
  spacing goes from 24 to 36 mm.
