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
as measured in the band of the drum's own note.

**The martillo** is the traditional pattern, four bars at 80 to the minute
and eight in double time, with a two-stroke ending. Its times come from a
[lesson by World Drum Club](https://www.youtube.com/watch?v=ciUPB6K5mfI).
The loudness of each stroke is measured there too: the sound of its first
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
  to the power 1.24 for the backbeat, 1.21 for the ghost strokes, 1.25 for the
  pedal beater and 1.0 for the hi-hat. The speeds come from those curves, so
  that the reading's differences in loudness are heard as such. The backbeat
  arrives at up to 5.3 m/s, the ghost strokes at 0.8 to 2.3, the stick on the
  hi-hat at 2.2 to 7.1 and the beater at 1.4 to 2.5. The recording was limited
  when it was mixed: its ghost strokes lie only 8 dB under the backbeat. Here
  they lie 16 dB under it, which is a choice.
- **Which hand.** Every stroke names its limb, and the page draws the player
  from it. The timpanist's hands are planned ahead over the whole piece: the
  plan avoids repeating a hand quickly, crossing the hands and moving more
  than needed. The weights of the three are choices. In the shuffle's fill
  the hands alternate. No hand has to repeat a stroke within 120 ms.
- **Two hands on the bongos.** Loudness does not follow speed by one rule. In
  a solved take the level of each gesture was measured against its speed: it
  grows as the speed to the power 4.4 for the soft fingertips, 3.7 for the
  thumb, 2.9 and 2.6 for the open and muted strokes on the high drum and 1.5
  on the low one. The speeds come from those curves, so that equal loudness
  in the reading gives equal loudness from the drum. The fingertips then
  arrive at 1.6 to 2.6 m/s, the thumb at 2.0 to 2.7, the right hand at 3.3 to
  4.4 on the high drum and 3.1 to 3.7 on the low one. The timpani stick needs
  no such curve: twice the speed gives 6 dB on the solved drum.
- **Place.** The timpani sticks land 10 cm in from the rim on the player's
  side, the distance used by Rhaouti, Chaigne and Joly (1999). The other
  places are estimates.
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
  began with a tick at 5 to 8 kHz as strong as the drum. On a grid of 14 mm
  that band now lies 26 dB under the drum in front of it. It is still too
  strong: in the first 20 ms the part above 6 kHz is 14 to 22 dB under the
  whole, and 30 to 50 dB under it in loud strokes on recorded kettledrums.
- **Scatter.** No two strokes land on one spot at one speed. The spread,
  4 mm and 4 %, is an assumption.
- **The foot.** The hi-hat pedal is pulled with 120 N for a tight stroke,
  25 N for a loose one and not at all for an open one. These are estimates.
- **The left hand.** Its two fingertips land 18 mm and 2 ms apart. Its thumb
  strikes the macho, then presses it with 5 N, stays under the next edge
  stroke and fingertips, and lifts before an open stroke. The resting hand
  is a sprung mass with the measured softness of a fingertip. The forces,
  places and the 2 ms are estimates.

The timpanist does not damp the drums with a hand. A player would, between
the entries.

## The drums

The kit uses the sourced cards of
[descriptions/kit](../descriptions/kit/). Values in them that were
identified from recordings of a kit are labelled there.

The kettledrums use Fleischer's measurements of a 73 cm orchestral drum
(Heft 1/08, 2008): head radius, volume, the 0.2 mm film and its tension at
each pitch. The bowl is a cylinder of the same volume, taken as rigid. No
pitch or partial is entered. Solved on a grid of 24 mm, the drum in A sounds
at 108.8, 166.9 and 220.6 Hz, near 1 : 1.53 : 2.03. An ideal film without
air would give 1 : 1.34 : 1.66.

In 14-karat gold the film is 9.8 times as heavy, and the player tunes it to
the same note. The air then moves it much less. In the solved piece the drum
in A sounds at 108.3 and 148.6 Hz, 1 : 1.37, close to the film without air:
the plastic drum has a clear pitch because its film is light.

The bongos use head and shell sizes from a museum catalogue and the
stiffness of new parchment ([Cucos and Budrugeac
2019](https://ijcs.ro/pub/IJCS-10-02_Cucos.pdf)). The loss in the hide is an
estimate, because no measurement of dry hide was found, and it is the
largest unknown of these two drums. The tension of a hand drum is its
player's to choose. Here both hides have the same tension, 12 kN/m. The
smaller drum's lowest partial then lies near F4, inside the range [one maker
advises](https://www.lpmusic.com/faq/) for it. The recording's pitches were
not copied.

The shell of a bongo is open below. Head and mouth radiate into one room, so
below the resonance of the air column they work against each other and lose
less sound than either would alone.
`paired_radiation`, in the crate `fs-vkplate`,
solves that pair for any two compact openings. Its tests use prescribed
flows with an exact answer and a vented loudspeaker.

## Where the drums stand and where they are heard

One file, [places.tsv](../descriptions/drums/stage/places.tsv), holds the
place and the tilt of every piece, the player at each set and the listening
places. The solver and the page both read it, so the picture and the sound
share one geometry. A listening place is a pair of points, one for each
channel. All the pieces of a performance are heard at the same pairs, and
their pressures are added. The page scales each listening place by one gain
for the whole performance and states the pressure that full scale stands
for.

The drums also radiate towards a rigid floor, and its reflection reaches
the listener. For a cymbal the reflection is left out: what a cymbal sends
down is taken to be lost in the rug and among the drums. That is a
simplification.

## Limits

- Each drum is a separate solution. The drums do not set one another
  ringing, so a tom does not make the snare's wires buzz.
- There is no room beyond the floor.
- A listening point treats a head as a source in a rigid wall. That
  overstates the lowest notes of a drum whose rim has no wall around it.
- Shells and bowls are rigid. Hoops hold a uniform tension. A head is held
  at its edge without a bending moment, so the strip that bends over the
  shell's edge adds no loss.
- A stick or a finger is one mass with a contact law. Its shaft does not
  bend and does not strike the rim.
- The player is drawn after the fact. The arms, legs and head follow the
  score and the solved strokes, and no force of theirs enters the solution.
- The grid used for the page's performances is stated with each take. A
  coarser grid lowers the pitch. The drum in A falls 14 cents when the
  spacing goes from 24 to 36 mm.
