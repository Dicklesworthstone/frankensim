# Trumpet · Trumpet Voluntary

## Where this draft stands

FrankenSim's own blocks computed the piece on the page: a finite-amplitude wave line, a valve of two flaps, an open end, and the body
that plays them. They are compiled into one program. A server ran it for the piece, and the browser runs the same file when you play the
trumpet yourself.

Nothing in the sound is recorded, sampled, equalised or corrected. The recording named on the page decided the notes, their times, how
strongly each is played against its neighbours and how the long ones swell. It decided nothing about the level or the tuning as a whole, and
about the tone only what is named below. Five passing notes follow its pitch and brightness, and one short high F its pitch. The weight of
the lips on nineteen quick notes and five low Fs, and its course during five notes, follow its tone. And where listeners chose between two
ways of playing or two places in the church, its tone was what they compared: that settled the breath, the church, the seat where the page
opens, and the lips of the opening call.

## What to look for

Choose **Lips** and a speed of 1/400. The lips swing forward and apart together, and the jet lasts for only part of each vibration.
Then open **Tube** and tick **Compare with air that cannot steepen**. The solid line is real air. Its front stays steep on the way to
the bell, and the dashed line spreads out.

**Resonances** shows why one tube gives many notes. The lips pick a peak, and the valves move all of the peaks down. **Tone** compares
the harmonics inside the bell with those that leave it. Tick **Compare with a real trumpet** there, and the same note of a recorded
trumpet stands behind the solved one. Then choose the air that cannot steepen, and see which harmonics go.

**Metal** shows the bell moving, 2,000 times too large. Stop on a D and tick **Compare with 14K gold**. Then do the same on the low F.
The two metals trade places.

**Next tongue stroke** in **Mouth** stops where the blade of the tongue meets the ridge behind the teeth. The breath pressure builds
behind it before the note. **Next breath** in **Lungs** shows how little time the piece leaves: most breaths are over within half a
second. **Bones and tendons** in **Hands** shows the pull of both tendons of each valve finger, in newtons.

**Inside** in **Player** takes the clothes and the skin away and opens the head along its middle, so that one breath can be followed
from the lungs through the windpipe and over the tongue to the lips. Solved there are the volumes of the lungs, the descent of the
diaphragm, the gap over the tongue, the turn of the jaw and the three valve fingers. The rest is drawn by eye from common anatomy and
fits no measured person: the section of the head, the voice box, the windpipe, the ribs and the muscles of the arms. The ribs swing
with the solved volume of the lungs. The voice box, the windpipe and the muscles of the arms do not move. The clothes are drawn too, with
their folds.

## The instrument

Nobody has published the whole bore of one modern B-flat trumpet with its measured resonances. This bore is a reconstruction:

- It starts from the 34-station profile `trumpet-open.head`, the example trumpet of the openwind 0.12.4 package. Its maker is not
  stated there.
- The leadpipe is the mean of 13 pipes measured by J. Buick and others, *Distinguishing between similar tubular objects using pulse
  reflectometry: a study of trumpet and cornet leadpipes*, Meas. Sci. Technol. 13 (2002), figure 8.
- The radius was then changed smoothly, by a few percent, to bring the first twelve resonances and their heights near those that
  J.-F. Petiot and others measured on a real B-flat trumpet (2025, figure 6). The sound of a trumpet had no part in this fit. How near
  they are is in the table below.
- The lips reach 1 mm into the cup, so the air column starts there. This is a choice.
- The tuning slide was pushed in until the open tube tunes near A4 = 440 Hz. The air column with all valves up is 1.378 m long. A
  player does the same before a concert.
- The valve loops come from `trumpet-bach-strad37-authored-v1`. That geometry was drawn from photographs and published dimensions and
  was not measured.

The resonances of the open tube beside those of the measured trumpet. The tube is tuned higher, by 46 cents over resonances 2 to 8, and
that is taken out of the first row. From the eighth resonance up its peaks are too tall, by 1.7 to 3.8 dB, and from the tenth up they
lie low.

| Resonance | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pitch, cents from the measured | +18 | −4 | −14 | +3 | +5 | +11 | −3 | +3 | −12 | −20 | −27 | −14 |
| Height, dB from the measured | −0.3 | −1.0 | −0.1 | −1.3 | −1.2 | −2.6 | +0.5 | +3.4 | +3.8 | +2.6 | +1.7 | +2.5 |

The curves in **Resonances** are computed from the published description of the tube with `apps/instrument-lab/tools/duct_answer.py`:
soft sound, rigid walls, and the losses of air that rubs and exchanges heat along the wall. The open end is the one of the solve.

A valve opens two holes in the tube while its piston travels 16.5 mm. Part of the way down, the straight path and the loop both leak,
and the solve carries that state. The piston holds three passages of its own: a straight one, one into the loop and one out of it. Each
is about 17 mm long, opens and shuts at both ends as the piston moves, and holds air that the solve carries too. The two passages of a
loop are taken from the loop's length, so the tuning stays.

## The bell, in brass and in gold

The bell is an elastic shell of revolution, 0.48 mm thick, from the end of its bow to the rim, with a 2.4 mm wire in the rim. Two
braces hold it, 167 and 388 mm from the rim. Its shapes of vibration were solved first, with stretching, bending and the shell's own
weight. During the piece the pressure of the air inside pushes on each shape, and the moving wall pushes air back into the tube.

| | Brass | 14-karat gold |
|---|---|---|
| Stiffness (Young's modulus) | 110 GPa | 80 GPa |
| Density | 8,525 kg/m³ | 13,600 kg/m³ |
| Bell from the bow to the rim | 185 g | 295 g |
| The bell sliding on its braces | 590 Hz | 398 Hz |
| Next rings | 3,640 and 6,231 Hz | 2,455 and 4,202 Hz |
| Rim's travel on the piece's held Ds (587 Hz), rms | 7.5 µm | 0.8 µm |
| Rim's travel on its held low Fs (349 Hz), rms | 1.6 µm | 3.4 µm |
| Moving mass of a piston | 45 g | 70 g |
| Piston half way down and half way up after the finger starts | 14 and 20 ms | 16 and 25 ms |

The brass card is C26000 from MIL-HDBK-698A and the gold card is `gold-14k-px0314`, both in `data/matdb`. The wall is Bach's 0.019 inch.
The rim wire is an estimate. The joints and the hands take energy with a loss factor of 0.1, as in the bells that T. R. Moore and
others measured (J. Acoust. Soc. Am. 138, 2015). Both metals have the same shape,
thickness, braces, springs and loss, so that only the numbers of the metal differ.

Measured on steady notes blown more softly than the piece, the metal changes the pitch by less than a cent, and the whole sound by 0.4 dB
at the most. In the piece the brass bell takes about 0.5 to 1.5 dB more than the gold one from the harmonics of a held D above the sixth,
more the higher they lie. On the other notes over 0.45 s no harmonic up to the eighteenth differs by more than 1 dB. That is a small
difference, and it is what these equations give. The page does not enlarge it.

A trumpet of solid gold would weigh about 1.7 kg and not 1.1 kg, an estimate from the drawn parts. The left arm would carry that. The
silver plating of the brass trumpet is drawn and not solved, and so are the enamel plate in the tuning slide's brace and the engraving.
How the two metals pass heat and how rough they are changes nothing that can be heard here, and that is left out. Only motions that are
the same all round the bell are solved. The rim can also bend into an oval, and a bell that is not perfectly round would excite that. It
is missing.

## The solve

One run of 80.6 s starts from rest and takes 192,000 steps a second. It holds:

- lungs as a pressure behind the open glottis, then a throat and mouth, and the narrow place over the tongue;
- two lips as one pair of flaps, each free to move along the breath and across it, after S. Adachi and M. Sato, J. Acoust. Soc. Am. 99,
  1200 (1996), doi:10.1121/1.414601;
- a jet through the slit between them, with viscous drag when the slit is nearly shut and turbulent noise when it flows;
- waves in both directions along the tube, each travelling at a speed set by its own pressure, with friction and heat loss at the walls.
  That loss grows as the square root of frequency, and the solve follows this within 1.4 % from 60 Hz to 16 kHz;
- three valves with their loops, the elastic wall of the bell, and the load of the open air at its mouth.

## Beside a trumpet in a dead room

The University of Iowa recorded a Bach Stradivarius 37 in an anechoic chamber, every semitone at three loudnesses, with one microphone 1.5 m
away (theremin.music.uiowa.edu, Electronic Music Studios). Mezzo-forte and fortissimo are used here. No church and no organ stand between
that trumpet and the listener, so the solved tone can be checked against it. A bell sends its high harmonics ahead in a beam. That beam
was solved for this bell in open air and taken out of the recorded notes, for a microphone straight ahead. Which way it stood is not
stated, but the recorded notes carry the marks of the beam as it is within about 10 degrees of the axis.

Each of the tune's 53 notes of 0.25 s and more, the trills left out, was then set beside the recorded note of the same name, at the loudness
that comes nearest. In the middle case that is louder than the recorded fortissimo, by 1.2 to 1.6 times the step that leads there from
mezzo-forte, depending on how many harmonics are counted. No such note was recorded: each harmonic is carried on along that step. Over the
first twelve harmonics they differ by 2.0 dB (rms, in the middle case; harmonics more than 45 dB under the strongest count a fifth). The
recorded trumpet's own notes differ by 1.3 dB from one semitone to the next, and by 2.1 dB over three semitones.

What is left has much the same shape on most notes. The third harmonic is about 3 dB too weak and the fourth 2 dB. The first is about 2 dB
too strong and the ninth 3 dB. Other mouthpieces, lips of other masses and forms, other shapes of the mouth and a tube a few per cent wider
in any one place were tried, and none of them takes this away. In gold the difference is 2.1 dB.

The page draws this in **Tone**, there as it was recorded, with the beam in both. Its films keep eleven harmonics of each note. Over
those the solved trumpet and the real one differ by 2.2 dB in brass and by 2.3 dB in gold, and notes of the real one three semitones apart
by 2.0 dB. In the air that cannot steepen the difference is 7.3 dB. Beside the recorded fortissimo itself, with nothing carried on, it is 4.2 dB
in brass and in gold, and 7.5 dB in that air. The levels used are in
`data/instruments/measured-tones/trumpet-bach37-iowa.json`, and a test of the page repeats the comparison.

These recordings enter the performance in four places only: how loud the notes are against each other (Lung pressure, in the table
below), how heavy the lips may be on two held notes of the opening, how heavy they are on five notes of the tune, and how far apart they
rest on the low F of the tune.

## The player

The note list `trumpet-voluntary.tsv` has 174 notes, read by eye and ear from the recording. Its columns are the onset in seconds, the
note in concert pitch, how it begins (T tongued, S slurred, R trilled with one embouchure), when it stops, its strength in decibels
against the player's normal breath, the course of the breath inside the note (seconds after the onset and decibels, or decibels in equal
parts), how far a note opens under its later strength, and what practice settled for its start.

The times are measured on the recording, where the church and the organ blur them. So each time is read in the same way on the recording
and on solved takes in the solved church, whose true times are known, and only the difference corrects the list.

A slur passes from one note to the next where the partials that only the first note has are as strong as those that only the second has.
That moment was read for 54 slurs, on the recording and on the solved piece at three places in the church. Eighteen slurs that missed it
at all three places, most of them by 6 ms or more, were moved. In the middle the slurs now lie within 1.3 ms of the recorded ones, and
half of them within 4 ms. The turn at 40.8 s has the recorded lengths: an E5 of 35 ms, an F5 of 98 ms, an E5 of 28 ms that hardly
speaks, and the D5 it falls on. The one at 51.3 s strikes its F5 twice, touches a D5 for 28 ms and strikes the F5 again.

Seven joins, at 24.0, 42.5, 48.2, 49.7, 54.7, 60.1 and 71.8 s, were solved both ways, tongued and slurred. Slurred, each follows the
recording's course of loudness more closely (0.7 to 6 kHz, in steps of 10 ms), by 0.4 to 1.6 dB (rms), so all seven are slurred. AI
models that can hear were of two minds about them: they chose the slur in 56 of 104 judgements.

A note before a rest or a tongued note stops where the recording's does. The second to eighth harmonics are followed from the note's
loudest 40 ms until they have fallen by 5 and by 9 dB, on both channels of the recording and on the solved take with the organ under it.
Where the take was off to the same side of both channels, and by 18 ms or more, the stop was moved by 80 % of the difference. That was
done twice, and 42 stops moved. For two thirds of 118 notes the 5 dB point now lies between 21 ms before the recording's and 26 ms after
it, while the recording's own channels differ by 35 ms (rms). A rest longer than 0.1 s is usually left to the breath, which lets the note
fade. The F5 at 51.9 s stays full to its end in the recording. There the last column says `shut=1`: the tongue stops the note, and the
breath waits behind it. The stop of the B♭4 at 52.3 s was read again where the page opens, and lies 61 ms earlier for it. Sixteen AI
models heard that phrase both ways beside the recording. Six put the shorter note nearer, none the longer one, and ten could not choose.

The strengths are the player's gestures. Long notes are read from harmonics 3 to 10 of the recording. Short ones are read a second time
between 4 and 12 kHz, where the organ lies about 8 dB under the trumpet. Each note is compared only with itself or with other notes of the
same name, so the recording's tone and tuning do not enter. (Five passing notes are the exception, see below.) How many decibels a trumpet
gains for one decibel more breath was measured on the solved trumpet, note by note (3 dB on A4, 6 dB on G5), and turns each reading into
breath. That was measured at 13 Pa of breath for each hertz. A trumpet blown harder gains less: 1.8 to 3.4 dB in the opening call at 11.7 Pa
and its light lips, 2.1 to 3.3 dB in the tune at 17.5 Pa. So a decibel in the list is about half of one in the sound. A church flattens a
swell. The solved church does this to a level note by 0.42 - 2.2 exp(-t / 0.30 s) dB, t seconds after the onset, and that much is taken off
the readings.

A note of 50 to 120 ms ends before the church has filled, so ten quick notes of the opening call, from F4 to D5, are blown harder than
that reading says, by 0.2 to 3.8 dB. Each gets what its loudest 12 ms lacked below 2.5 kHz beside the recording's, both weighed against
the held notes around them, as the mean of two places 4 m from the bell. About half of it reaches the listener. With 1.8 times as much,
AI models that can hear called the fast notes heavy.

How hard whole phrases are played is read last, after the seventh second. The recording's organ is laid under the solved take, and each
note is weighed between 1.3 and 9 kHz on the recording and on the take in the same way. The middle difference over all notes and over
the notes of one name is thrown away, so again neither tone nor tuning enters. What is left is split into the course of the phrase,
smoothed over 1.2 s, and the single note. Each is followed only in part (0.8 to 0.9 of the one, 0.5 to 0.6 of the other), because the
organ and the church blur the reading.

With today's breath both were read once more, as the mean of six to ten places in the church: the slow course of 23 held notes, and the
weight of each note beside its neighbours. Only what the places agree on was followed. That changed the weight of 48 notes in one pass
and of 35 in the next. What is left is 0.9 dB (rms) in the phrases and 0.7 dB in the single notes. A note of the recording stands 1.3 dB
off its neighbours (standard deviation), a note here 1.0 dB.

An ear follows accents more than weights, so the loudest 40 ms of each note's first 0.3 s were compared last with those of the notes
within 1.6 s of it, in four bands from 350 Hz to 7 kHz, as the mean of six places in the church with the organ under the solved
trumpet. Eighteen notes stood out from their phrase, or stayed behind in it, by 1.8 dB or more and by more than twice what the places
differ. Their breath was moved by 80 % of the difference, that of two notes by a little less. In a second pass whole notes were weighed
the same way, from start to stop, and 22 notes were moved once more. After that the accents and the weights both missed the recording's by
0.9 dB (rms).

Last the weights were read beside the player, on the bell's sound alone and at each of two microphones 1.7 m above the boards, against
both channels of the recording. The boards and the walls lift the C5 at that place. Three C5s are blown more softly for it, by about 5 dB
in the list. At a place 0.5 m lower and 117 degrees off the bell's axis, 119 notes were then weighed against the notes within 1.6 s of
them, and 20 notes were blown harder or softer for it, by 1.2 to 3.4 dB in the list. Where the page opens they now miss the recording's
weights by 1.2 dB (rms), and the recording's own two channels lie 1.7 dB apart. E♭5 and G5 come 1.7 and 1.2 dB too weak there and E5 1.5
dB too strong.

In the opening call no organ hides anything, so its 18 notes were read more finely at that place. Each was compared with the recorded one in
four bands from 300 Hz to 8 kHz, after the middle difference over all 18 had been thrown away, and 14 strengths were moved for it. In the
flourish at 4.7 s the low F has gained 6 dB in the list, and the B♭4 after it, which had covered it, lost 7. Inside the three held notes the
breath follows the recorded course of three groups of harmonics (1 to 3, 4 to 8, 9 to 18), each weighed against its own mean in the note.
AI models that can hear put the call with these strengths nearer to the recording than with the first reading in 31 of 48 answers. The first note
of the piece is blown in more gently than that reading asks, by 9 dB in the list at its start. A start gentler still by 1 dB, and by
2.5 dB after 0.14 s, was heard in short stretches around that note and put nearer in all 24 answers. The note also ends 5 dB softer, and
the B♭4s at 2.3 and 2.9 s stop 26 and 12 ms sooner. Over the whole call the changes together were put nearer in 13 of 24, which does not
decide. The high F at 3.6 s comes in more gently than its reading as well, by 5 dB in the list at its start, and where its breath dips,
after 0.33 s, it dips by 6 dB and not by 11. In a short stretch around that note this was put nearer in 17 of 24 answers over three
hearings, and 21 of the 24 were marked as a guess. The same way in was tried on the B♭4s at 0.9 and 1.6 s and won nothing there.

Two more places of the call were settled by listening. The pair of quick B♭4s at 2.1 and 2.3 s is blown 5 dB in the list more gently than
its reading asks. Of 64 answers 38 were marked as a guess. Of the others 19 put the gentler pair nearer and 7 the reading's. The short high
F at 4.3 s is blown 4 dB in the list harder than its reading, with lips 0.72 times as heavy. This was put nearer in 30 of the 32 answers that
were not marked as a guess, out of 64. The harder breath alone and the lighter lips alone were hardly noticed. The harder breath with the
lighter lips was then tried on 19 quick notes of the tune. There it was put behind in 63 of 64 answers, none of them marked as a guess.
Two more quick notes of the call, the D5 at 3.2 s and the E♭5 at 5.8 s, are blown 4 dB in the list more gently than their readings ask. From
the place where the page opens they were brighter than the recorded ones (see The last choice). The two notes below that D5, the F4 at
2.6 s and the B♭4 at 2.9 s, are blown 4.6 and 4.2 dB more gently as well, and the F4 stops 24 ms sooner. Of sixteen AI models five put
the call with these two notes nearer to the recording, none the call without them, and eleven could not choose.

A trumpet that is blown harder sounds brighter, so the tone also tells how hard a note was blown. From 47 s on, the breath of 20 single
notes follows how bright each one is in the recording beside other notes of its name. The same was tried before 47 s and dropped,
because the AI models that listened put it behind. Between 47 and 60 s the weights of 13 notes and the tongue's release before 12 were
then read once more by the ways above. The D5 at 25.1 s is blown 4 dB in the list more gently than its weight asks (see The last choice).

Quick notes that only lead to the next one are touched and not played out, and the trumpeter's lips do not climb all the way to them.
Five such notes, at 4.8, 4.9, 5.9, 40.9 and 71.1 s, were solved in their places with several strengths and with lips a little slack or
tight for them. Kept was what comes nearest to the recorded note in pitch and in the weight of its fourth to eighth harmonics. So for
these five the recording's pitch and brightness do enter, as the measure of how little the player gives them. Two of them have slacker
lips now, by 22 and 24 cents, and two have tighter ones, by 6 and 8 cents.

The first two belong to the climb F4, B♭4, D5 at 4.7 s, which takes three tenths of a second. It was worked out as one figure, together
with the high F before it. That F stands 27 cents over its name in the recording, in both channels, and the lips are 31 cents tighter for
it. The B♭4 lies 43 cents under its name there. Asked for 38 of them, the solved one fell by 126, so the lips are only 24 cents slacker,
and at the bell it sounds about 25 cents low. It has 1.2 times the mass of the call's other quick notes of its name, and the D5 has 0.66
times. The F4 and the B♭4 open with 20 % more breath. Two ways of playing the figure were set beside the recording: this one, and one
with lips of the usual mass, hardly any extra breath and no change of tension on the F and the B♭4. AI models that can hear put this one
nearer in 21 of 32 answers, and in 10 of the 12 that were not marked as a guess.

The opening call is played with lighter lips than the tune. About a third as much of them moves (0.35 times), which is 0.06 g at B♭4 for
both, the weight of a strip 7 mm wide, 2 mm tall and 2 mm thick from each lip. The breath and the tension that suit such lips were found on
the solved trumpet alone: each note is in tune, and at the bell about as loud as heavier lips make it with 20 Pa for each hertz. They need
11.7 Pa for that, and they speak without the push of breath that opens a note of the tune. The call is blown a tenth harder, at 12.9 Pa (see
The church). Lips as light as these play the low F a third of a semitone flat, so the call's two low Fs keep the heavier ones, with 26.9 Pa
and a push of 3 %, or of 20 % in the climb at 4.7 s. That the call has light lips and the tune has not was
chosen by listening. AI models that can hear put the call with light lips nearer to the recording in 18 of 24 judgements (its low Fs were up to
1.5 dB weaker in that trial), and the whole piece with light lips in 24 of 108. With the starts of the tune practised again for light
lips it was 11 of 64.

Both low Fs of the call have lips of their own. The one at 2.6 s is lighter and darker in the recording than the other one. Its
lips are 45 % heavier than a low F's usual ones, 1.3 % tighter, and reach 31 % farther into the cup (`mass`, `hold` and `reach` in the last
column, each a part of the usual value). The amounts come from what sets the two low Fs of the recording apart, harmonic by harmonic. So the
recording decides how this F differs from the other, and the tone of a low F stays the model's. Of 24 answers about the opening, 21 put the
call with this F nearer to the recording. The other one, at 4.7 s, begins the flourish and lasts 37 ms. On a low F's usual lips its
vibrations differed in length by 31 cents from one to the next, and in the recording's two channels by 7 and 8. With lips 20 % heavier that
reach as far into the cup as the first one's they differ about as little as the recorded ones.

Two held notes of the call have heavier lips than its quick ones. In the B♭s at 0.9 and 1.6 s 1.6 times as much moves, with more
breath, so that they stay as loud and are less bright. How much heavier these lips are was chosen by listening, among 1.3, 1.45 and 1.6
times, when all lips of the call were still as heavy as the tune's. The held high F at 3.6 s has the call's light lips. They were called
nearer to the recording than lips 1.3 times as heavy in 19 of 24 answers, each of them marked as a guess. All three notes are brighter than
the brightest fortissimo that the University of Iowa recorded in a dead room, from 3 to 5 kHz by 0.1, 3.2 and 3.9 dB and from 5 to 8 kHz by
0.6, 5.4 and 5.9 dB. With 11.7 Pa for each hertz the last two stand about 1 dB over it at the most. The harder breath was kept by listening.
Where the page opens, the first two are 0.3 and 0.6 dB darker than the recorded ones, and the F is as bright as the recorded F (their
harmonics from 5 to 10 kHz against those from 0.3 to 3 kHz, the mean of both microphones against the mean of the recording's two channels).

The tune's four low Fs, at 15.7, 16.4, 17.2 and 53.1 s, are played with lips that rest twice as far apart as on the rule in the table
below, and reach 30 % farther into the cup. The wider gap was looked for beside the trumpet in the dead room, because the low F was the
note farthest from it. With steady breath its first seven harmonics are 6.5 dB off (rms) on the rule and 4.5 dB off with the wider gap. In
the piece the three held low Fs differ from the real trumpet's over twelve harmonics by 3.3 dB in the middle case, and by 3.7 dB on the
rule at 17.5 Pa for each hertz. Their first harmonic was about 7 dB too strong all the same when the gap was chosen. The same change was
tried on five other notes at the tune's breath, and none of them came nearer. That it is kept was decided by listening. With the
recording's own organ under both, AI models that can hear put these Fs nearer to the recording than the same Fs on the rule in 34 of 48
answers, and in 29 of the 39 that were not marked as a guess. The note lies about 10 cents lower for it. The three between 15.7 and 17.8 s
have lips 1.3 times as heavy again. That number is fitted to the recording, where these notes sound darker (see The last choice).

On the rule some notes of the tune are duller than the notes beside them, and some are brighter. It shows when each is set against the same
note of the trumpet in the dead room at its loudest, harmonic by harmonic, and what all the notes have in common is thrown away. From the
ninth to the eleventh harmonic the D5 and the F5 lay 3 dB too low there, and the low F, the E♭5 and the E5 lay 2 to 3 dB too high. So these
five have a part of the rule's moving mass of their own in the tune: 0.85 on the D5, 0.92 on the F5, 1.10 on the E5, 1.12 on the E♭5 and
1.13 on the low F. With it they lie within 1 dB of the other notes there. The trills keep the mass they have in the table below. The
amounts were fitted beside the dead room, and listening decided whether they stay. AI models that can hear were of two minds about the D5
(nearer to the recording in 34 of 64 answers) and put the tune with the other four nearer in 40 of 64. The F5 was asked about once more by
itself, and there it was 38 of 64. The D5s at 19.4 and 72.6 s, each just before a trill, are played with the rule's whole mass. Around those
two trills both ways were heard against a tune that has the rule's mass on every note. This way was put nearer in 22 of 40 answers, the
lighter lips in 15 of 40. Two more D5s are blown more gently than their weight in the recording asks, because of these lips: at 69.8 s by
2 dB in the list and at 71.3 s by 3 dB (10 of 16 answers each). Over the whole tune, the lips by name, the gentler notes and the gentler
starts together were put nearer than the tune without them in 30 of 64 answers, which does not decide between the two.

The quick notes of the tune's lower B♭ ask for lighter lips than its held ones. The fourteen tongued ones under 0.36 s were set beside the
eight notes before and after each, in both channels of the recording and in the solved take alike. On the rule they lacked 3 to 4 dB between
1.3 and 3.6 kHz and 4 dB above 5 kHz, in the middle case. In the dead room, too, the B♭4 on the rule lies 2 dB under the other notes from the
fifth to the eighth harmonic. So 0.80 times as much of the lips moves in these fourteen, and 0.85 times in the quick A4s at 54.7 and 58.6 s.
Five of the B♭s, at 14.5, 24.4, 59.3, 70.6 and 72.3 s, also get more breath, by 1.5 to 6 dB in the list. These amounts are fitted to the
recording. AI models that can hear put the tune with them nearer than with the rule in 80 of 128 answers. Guessing gives that many about one
time in three hundred. Most of the answers were marked as guesses, so the difference is a small one. Twelve other notes, ten of them held,
were tried in the same way with lips 0.85 to 1.40 times as heavy, and put nearer in 49 of 96 answers. They keep the rule.

On one long note the lips change while it sounds. In the recording the D5 at 20.8 s begins bright and then darkens: from its first third of a
second to its last, what lies between 4.5 and 9 kHz falls by 4.5 dB in one channel and by 6.0 dB in the other, against what lies between 0.3
and 2 kHz. Solved with one setting of the lips it falls by 1.3 and 1.2 dB at the two microphones. So the moving part of the lips goes from
0.75 times the note's usual mass at the start to about 1.1 times it in the second half, and the fall becomes 5.3 and 4.6 dB (`loose` in the
last column: parts of the mass at seconds after the onset). The pitch stays where it was. The course is fitted to the recording. AI models
that can hear put the note with it nearer in 26 of 32 answers. Of these 32, 23 were marked as a guess; the other nine were 7 to 2 for it. The
same was tried on nine other long notes and put nearer in 55 of 112 answers, and those kept one setting. A flatter course, from 0.84 to 0.98
times the usual mass in the first 0.4 s, is kept on the four notes of the climb from 12.2 to 14.5 s (see The last choice).

The last column comes from practice. The player starts a note at its own place in the piece, after the notes before it, with other
settings each time: a stronger or longer push of breath (`puff`, a part of the note's breath, and `back`, seconds), another tension of
the lips behind the tongue (`aim`), another gap between them there (`near`, a part of the note's usual gap), and a release that comes
sooner or later before the sound (`early`, seconds). Every setting is tried with six courses of the player's unsteadiness. The one kept
speaks soonest, on its own pitch from the first buzz and no louder than the note it opens. This is judged on the solved flow at the bell
and the solved lips. The recording takes no part in it. Six starts were practised again with today's breath. The light lips of the
call need no push, so there only its low Fs have one. These light lips wait behind the tongue 3 % slacker than practice chose, and 5 % slacker on
E♭5. The recorded notes begin a little flat and rise, and with the tighter lips the solved ones began sharp and sank. On a note of a trill
the column can say `ahead=1`: its lips run ahead of the finger (see the table below).

How a tongued note comes in is then read from the recording. A trumpeter strikes some notes and lets others grow, and a listener hears
at once when every note opens alike. Each tongued note was solved in its place with ten strokes: a push of breath between 0.4 and 1.5
times the first setting, and between the lips a quarter, half or all of the usual gap. From 15 ms before the written start to 60 ms
after it, four bands between 0.7 and 9 kHz are each weighed against their own later level in the same note, on the recording and on the
solved takes in the same way. So neither the tone nor the level is fitted, only how the note comes in. The stroke that comes nearest is
kept. From 24 to 32 s, AI models that can hear preferred the first setting with 0.6 times its push on every note.

Then the whole piece was solved once more with every push a little stronger, and once with the held notes opening about 4 dB softer. That
gives each note's own answer. Its push, or the strength a held note opens with, was moved by 80 % of what the third to the sixteenth
harmonic still lacked beside the recording between 14 and 44 ms after the start. Some of these changes were taken back: where the note
then spoke late or too hard, and on seven notes, the first two of the piece among them, where the AI models preferred the gentler
stroke. On 73 notes the beginnings then differed from the recording's by 2.5 dB (rms).

A held note comes in more softly beside the player than in front of the bell, because there the church answers the bright beam more
strongly than the straight sound arrives. So the openings were read again beside the player, 1.7 m above the boards: the level from
10 to 50 ms after the written start against that of the 0.3 s after it, between 0.7 and 6 kHz. From the 17th second on, 19 held notes
open stronger for it, by 80 % of what they lacked beside the recording. Before that AI models that can hear preferred the softer openings
in 11 of 16 judgements, so those stayed. Where the page opens, the 44 notes of 0.28 s and more begin 0.6 dB softer than the recorded
ones in the middle case. Six notes are blown in more gently than these readings ask, by 3 to 5 dB in the list at the start: the ones at
15.7, 16.4, 26.5, 53.1, 74.3 and 75.2 s. Ten starts were tried this way and heard in eight short stretches, where they were put nearer in
30 of 64 answers. The six lie in the five stretches where at least half of the answers were for them, 25 of 40 together. They were picked
by these same answers, so that count says less than it seems to. The B♭4 at 23.7 s was one of the 19 and has been set back: its breath now
starts 1 dB under its strength in the list and no longer 5.7 dB over it. Five of eight AI models put the gentler one nearer, none the
stronger one, and three could not choose.

Three D5s of the tune, at 41.1, 46.4 and 72.6 s, enter more softly still and then swell. Their breath starts 2.5 to 4.5 dB under its
strength in the list, has it back after 0.14 to 0.19 s, stands 1.3 to 3.5 dB over it at 0.23 to 0.33 s and falls again. For the one at
41.1 s three ways of entering were set beside the recording: an even one, a bright one, which is how the recorded note reads, and this
soft one. AI models that can hear put the soft one nearer than the even one in 26 of 32 answers, and in 17 of the 21 that were not marked
as a guess, and the bright one in 5 of 32. So here the ear and the reading do not agree, and the ear was followed. The soft entry was then
tried on fourteen other long notes. Together they were put nearer in 62 of 128 answers, so it is no rule. Four of the fourteen leaned
towards it and were heard again by other listeners. Only the D5 at 46.4 s won again, 18 of 24 answers over both hearings. The D5 at 72.6 s
was tried in its own phrase and heard twice, 40 of 64. The E5 and the C5 that follow the long D5 at 41.1 s swell as the recorded ones read.

The B♭4 at 47.9 s swells too, as both channels of the recording do there. Its breath stays 5.5 to 8 dB under its strength in the list for
the first 0.14 s, passes it at about 0.19 s and ends 3 dB over it. Seven of eight AI models put it nearer than the same note with an even
course, and the eighth could not choose. The D5 at 49.4 s enters in the same way: its breath starts 6 dB under its strength and has it
after 0.16 s. Sixteen models heard it. Thirteen put it nearer, one put the even note nearer, and two could not choose.

Last comes the question when a note has found its pitch. On the solved flow at the bell each vibration is compared with the one before
it. A note has settled when the two are alike (a correlation above 0.93) and as long as the written note asks, within 45 cents. Half of
all the notes are there 10 ms after they begin, and nine in ten after 18 ms. Four tongued starts, at 16.4, 17.2, 51.5 and 57.2 s, were
practised with this alone as the aim. They take 6 ms, and in the first practice above they had taken 20 to 64 ms. The recording takes no
part in this. AI models that can hear put the five places with these starts, and with two quick F5s held to the recorded length, nearer
to it than the first practice in 24 of 40 judgements. Six starts between 2.5 and 6 s were practised in the same way, but from 4 to 12 s
the models preferred the first practice's all 12 times, so those stayed.

How far apart the lips wait behind the tongue decides how steady the first buzz is. Eighteen notes of the tune were solved both ways.
Waiting at a fifth to a half of the note's own gap, the lips still have to move apart while the note begins, and over its first ten
vibrations the pitch wanders by 90 cents (rms, mean of the eighteen). Waiting at the note's own gap it wanders by 39. So these eighteen
notes, and most others, start from their own gap (`near=1`). Three of them have a gentler push or a later release for it, so that none
starts much louder than it goes on. The starts of the four low Fs were practised again with their wider gap, and have more push.

While the tongue lets go and the lips settle, a trumpet also gives noise between its partials. Before the organ enters it can be read on
the recording: what the first 60 ms of a note hold between the partials from 1.2 to 4.8 kHz, against the loudest 40 ms of the same note.
Twelve starts of the opening were practised with this in view, with more or less push behind the tongue and the lips nearer together or
farther apart. Ten later starts, noisier than others of the solved piece, were practised the same way, without the recording. At the
mean of six places in the church the noise of the fourteen tongued starts of the opening then differed from the recording's by 1.9 dB
(rms). That was before the call had its light lips.

The trumpet plays the first six seconds alone. There the recording also shows, note by note, when the tongue lets go, how the breath
swells and falls, where it stops and how the pitch moves. These readings are taken from the recording and from the solved take alike,
the differences correct the player, and the phrase is solved again until little is left. Three such passes brought the starts within
4 ms (rms) of the recorded ones. The strokes of the paragraph above were chosen after that. From the seventh second on an organ plays
under the trumpet, and these finer readings are left out. Later the arrival of each tongued note was read once more, at the bell and in
both channels of the recording. On 14 notes of the call and 12 of the tune the tongue's release was moved for it.

| What | Value | Kind |
|---|---|---|
| Lung pressure | 21 Pa for each hertz of the note in the tune, times 1.22 on the low F and 0.92 to 1.02 on the others. In the opening call 12.9 Pa, times 0.98 to 1.17, and 26.9 Pa on its two low Fs. 21.2 kPa at the most | choice, made by listening from the player's side (see The church and The last choice). N. H. Fletcher and A. Tarnopolsky (1999) found a threshold near 7 Pa for each hertz and up to 3.9 times that at the loudest. The factors make the level at the bell climb with pitch as in the University of Iowa's recordings of a trumpet in a dead room |
| Moving mass of both lips | 0.17 g at B♭4 in the tune and 0.06 g in the opening call, falling as one over frequency. In the tune the F4, the E♭5 and the E5 have 1.10 to 1.13 times that, the D5 0.85 and the F5 0.92 times. Fourteen quick B♭4s of the tune have 0.80 and two quick A4s 0.85 times. The low Fs at 15.7, 16.4 and 17.2 s have 1.3 times. On the D5 at 20.8 s the mass goes from 0.75 to 1.2 times the note's own, and on the four notes from 12.2 to 14.5 s from 0.84 to 0.98 times. The call's low Fs keep the tune's rule. Five of its notes have 1.2 to 1.6 times as much as others of their name, the D5 at 4.9 s has 0.66 and the F5 at 4.3 s 0.72 times | choice, the call's made by listening. The rule is Adachi and Sato's, and the tune's mass is close to theirs. The five notes' own parts are fitted to a trumpet recorded in a dead room, those of the quick notes and the tune's low Fs and both courses to the recording |
| Lips' own frequency against the note | 0.95 to 1.02 in the tune, 0.99 to 1.05 in the opening call | chosen on the model alone, where a note starts at once over a wide range of breath |
| Opening of the lips at rest | 0.045 mm to each side at D5, wider for low notes. On the tune's low F twice what that rule gives, 0.20 mm | chosen on the model alone. The low F's was found beside a trumpet in a dead room and kept by listening |
| Breath as the tongue lets go | 35 % above the note's own where nothing else is written, gone after 0.04 s. None in the opening call, but 3 % on its low F at 2.6 s and 20 % on the F4 and the B♭4 of the climb at 4.7 s | chosen on the model alone; without it the high F of the tune speaks 75 ms late, and light lips speak at once. How much stronger or weaker it is on each tongued note is read from the recording |
| Opening of a held note | grows to full strength in 0.08 s, from 1.9 dB under it where nothing could be read | read from the recording, note by note; the time is one value for all |
| Breath inside a short tongued note | on notes under 0.28 s. At the onset a part of it is still to come, 10 % in the tune and 3 % in the opening call, and is there 0.03 s later. From 0.02 s after the onset to the end it falls by 14 % | read from the recording, the fall as one value for all: there such a note is brightest 0.03 to 0.06 s after its start and then loses 2 to 4 dB above 3 kHz. Between 54 and 61 s its harmonics from 6 to 10 kHz need 16 and 17 ms in the two channels to come within 3 dB of their level. The solved ones need 11 ms with 3 % still to come, and 17 ms with 10 %. By ear the two are even: AI models that can hear put the tune with 10 % nearer in 30 of 64 answers. The call with 10 % was put nearer in 9 of 24, so there it stays at 3 % |
| Vibrato | about 4 a second on notes over 0.45 s. The jaw moves the lips' tension, and the breath follows a little. On 28 notes each crest and trough has its own time and size, elsewhere they are 6 cents either way and differ from one another by 28 % in size and 10 % in length | times and sizes are read from the recording, with the slow drift of the pitch under them. How far a tension bends each note (2.0 to 3.7 cents for one percent, up to 5.0 with the light lips of the call) was measured on the model alone. So was how the breath follows: on each pitch in the way that lets the tone from 0.7 to 10 kHz pulse least. The church blurs a swing of pitch, so the lips swing farther than a listener hears. How much farther was set note by note and swing by swing, until two microphones beside the player, 1.7 m above the boards, heard the swing that the recording's two channels have. In the middle case it was 4.0 and 5.1 cents there (rms, 3 to 9 swings a second), and 4.4 and 5.2 in the recording. Where the page opens, the 27 long notes of the tune swing by 6.6 cents in either microphone, and by 5.3 and 6.5 in the recording, all four read from the second to the fifth harmonic. The low F at 17.2 s is left to the general rule. In the recording its pitch rises a little, and lips asked for that rise (9 cents) vibrate here in groups of three unequal cycles, which sounds rough |
| Letting a note go | the breath begins to fall when 60 % of the note has passed, but no sooner than 0.22 s before the written end, or 0.16 s on a note whose swell is read. It is gone 0.06 s after the end | chosen so that a held note loses its sound above 2.5 kHz nearly as late as in the recording |
| Lean at the start of a held note | 3.6 % more breath, strongest 0.12 s after the onset | read from the recording, one value for all notes over 0.45 s. There a held note stands 2.8 dB over its middle from 5 to 11 kHz for its first 0.2 s, and has settled after 0.4 s |
| Breath in a trill | one breath through the whole trill, stronger than on other notes, and stronger and weaker over several notes. The valves change the note. It is 12 % stronger in the first way of the next row, and 17 % stronger in the second | rule; the breathing muscles do not follow ten notes a second. The extra breath belongs to the closer lips of the next row. How much it is was read from the recording. With the 17 % those two trills weigh as much beside the rest of the piece as they do there, within 1.5 dB in the mean of the two, in four bands from 0.35 to 9 kHz. With both values the five trills stand 0.7 dB over the notes around them (0.7 to 6 kHz), and in the recording's two channels 0.6 and 0.3 dB |
| Lips in a trill | one setting for C5 and D5 alike, tuned to 532 Hz, a little over the C5, and leaning towards each of the two by 3 %. There are two ways. In the trills at 19.7, 66.1 and 72.9 s the lips go with the finger: the lean takes 30 ms, and its middle comes 10 ms before the new note. In those at 8.1 and 25.4 s they run 28 ms ahead of the finger, and the C5 that the trill comes to rest on is slurred, with lips and breath of its own. In both the lips stand less than half as far apart at rest as on other notes (0.45 times), and 1.3 times as much of them vibrates | the opening and the mass were chosen among settings by what the solve does after each change of note. The pitch was chosen by listening, among 532, 548 and 571 Hz: AI models that can hear put 548 Hz nearer to the recording than 571 in 42 of 48 judgements, and 532 nearer than 548 in 41 of 72. It also decides which note of the trill is the darker one. In the recording the D5 is 8 dB weaker than the C5 from its fourth to its eighth harmonic, here 6 dB. The second way was found from the course of the tone inside one note of the trill: in the recording a C5 opens there by 7 dB between 4.3 and 8.5 kHz and closes again before the D5; with lips 28 ms ahead it opens by 5 dB and closes again too, and with 10 ms that band stays nearly flat. Which trill is played which way was chosen by listening. AI models that can hear put the second way nearer to the recording in 18 of 24 judgements at 8.1 and 25.4 s, and in 3 of 24 at the other three |
| Breath between notes | rises for the next note only when the tongue is home | rule; a breath that comes back earlier lets out a false note before the real one |
| Unsteadiness | the breath wanders by 4 % (standard deviation) about what is asked for, between 0.5 and 4 times a second. So does the tension of the lips, and the player's ear takes seven eighths of that out of the pitch. The jaw wanders by 16 % of its vibrato | choice. Healthy adults holding a constant force wander by 1.9 ± 0.5 %, usually below 5 % (Dideriksen and others, 2012, PMC3378401), nearly all of it below 4 to 5 Hz (Tracy, 2007, PMC2148254). No such measurement of a trumpeter was found |
| Unevenness of the lips | their own pitch varies by 0.55 % (standard deviation) between 15 and 240 times a second, all through the piece | the size is fitted to a measurement of other players. In healthy brass players one period of a held note differs from the next by 0.4 % (median; Morris and others, 2018, *Movement Disorders*, PMC5839997). With even lips the solved held notes give 0.1 %. The rates are a choice. Asked whether held notes stand still, 0 for no and 2 for yes, four AI models that can hear gave three passages of this performance 0.5 and the recording 0.7, too few marks to tell the two apart. Played side by side, listeners still find the solved held notes straighter than the recorded ones. The same study found a strength that varies by 2.0 % from period to period, and here it is 1.0 %. An opening of the lips that wavers too brought it to 2.0 %, but the listeners heard no gain, so it was left out |
| Tongue against the ridge | as hard as the breath behind it needs | rule |
| Stroke of the tongue | lets go in 24 ms and shuts in 22 ms. The gap over it opens to 5.5 mm, so the tip moves at about 25 cm/s | measured on players: in MRI films the tongue tips of accomplished horn players cover some 15 mm in about 60 ms (Iltis and others, 2015, *Quant. Imaging Med. Surg.*, article 6069). In speech a "t" lets go at 10 to 16 cm/s at the most (Isaieva and others, 2020, PMC8321019) |
| Harder stroke, in the opening call (to 7.2 s) and the lyrical verse (40.5 to 50.6 s) | shuts and lets go in 12 ms, which is 46 cm/s. In the verse it takes 20 ms to let go, except on the high G. It lets go 4.5 ms later than the list says, because the list's times belong to the slower stroke | choice, faster than the films above show. With the slower stroke all through, four AI models that can hear each put these two passages behind a version whose tongue let go in 2 ms. With this one they were not of one mind about any of the nine passages |
| Stroke of a piston | 16.5 mm | from the drawn geometry |
| Spring under a piston | 2.2 N at rest, 40 % more when down | estimate; no measurement was found |
| Moving mass of a piston | 45 g | estimate from the drawn parts |
| Drag of a piston | 0.5 N s/m | estimate for light oil in a 15 µm gap |
| Finger bones, tendons and pads | `data/anatomy/human/` | the lab's shared adult, sources there |
| Rise and fall of a finger's muscles | 10 and 16 ms | the values of the lab's shared key player |
| Greatest pressure of the breathing muscles | 22.8 kPa | measured on trumpet players: 234.6 ± 53.9 cm of water, which is 23.0 kPa, when they breathe out as hard as they can (J. A. Fiz and others, 1993, *Chest* 104, pages 1203 to 1204; read from the abstract). The player asks for 21.2 kPa at the most |

The body acts before the solve. Muscles turn the fingers, the tongue and the jaw, and their motion sets the valves and the opening
over the tongue. The lungs spend the air that the solved jet uses. No push of the solved lips on the player's jaw is returned. The
force of the mouthpiece on the lips is not computed, and the page shows none.

`apps/instrument-lab/tools/trumpet_player.py` holds this player. It turns the list of notes into orders, one row a millisecond: what the
lungs are to press, and where the tongue, the lips and the fingers are to go. `tools/trumpet-solve.mjs` beside it hands the orders to
FrankenSim's compiled engine, whose own body carries them out. The trumpet itself is `data/instruments/descriptions/trumpet/recital.txt`,
or `recital-gold.txt`, and `recital-film.json` lists the places whose pressure the page draws. The whole piece takes 239 s that way on one
core of a server.

A second program, written in Python from the same equations, checks the first. Both were given an earlier list of the piece's notes, with a
tongue that let go in 2 ms. Every stroke of a valve (162) and every release of the tongue (121) came within 1 ms. At the bell the 147 notes
longer than 0.07 s agreed within 0.12 dB in level, 0.4 cents in pitch and 0.18 dB in their partials. The starts agreed less well, because
one of the tongues let go 0.2 ms later: in steps of 10 ms the level of the first 60 ms differed by 0.6 dB in the middle case, and by more
than 4 dB on one note in ten.

## The church

The four seats lie in a church of 26 by 64 by 22 m. The player stands on a bare wooden platform, 26 by 12 m, and turns across the
church. The bell is 1.5 m above the boards and 8 m from the wall behind the platform. It points at the side wall 10 m away and 8 degrees
towards the floor. The other side wall is 16 m behind it. Its beam is the field of this bell in open air, solved on two grids with 64 and
96 cells to the mouth's radius, which together tell what no cell at all would give (`tools/mouth_field.py`). Below 140 degrees that lies
within 0.25 dB up to 5 kHz, and 0.7 dB up to 10 kHz, of the same reading from 96 and 160 cells. A trumpet sends its high harmonics
straight ahead, so a listener to the side hears a darker trumpet and less of each tongue stroke.

The page opens beside the player: two microphones 1.5 m from the bell and 1.2 m above the boards, on the side of the wall behind the
platform and a little behind the bell, 103 degrees off its axis. A second pair stands 1.8 m from the bell and 38 degrees off its axis. A
third stands 4.2 m straight ahead and 2.0 m high, a little above the beam. The fourth lies 10 m down the nave, also to the side.

The size of the church, the place of the listener and the strength of the breath are choices. AI models that can hear made them, by
nearness to the recording. The place and the breath belong together, because a trumpet sounds darker from its side and wants more breath
there. A model hears a stretch of the recording, then the same stretch solved in two ways, equally loud and under letters drawn at
random, and says which of the two is nearer. A model that hears no difference guesses. To test the method, the recording's own second
microphone was put against the solved trumpet. All 24 answers named the recording.

The right microphone was heard beside the recording's right channel. Beside the left one the mean of the recording's two channels was
played, which is 1.6 to 4 dB duller above 1.4 kHz than its left channel. The counts in this section hold such answers wherever they hold
the left microphone. Two of them, both about 21 Pa in the trills, were taken beside the left channel itself, and the text says so there.

The breath, the angle and the height were chosen first, in a church of 18 by 44 by 16 m with the same surfaces. Then came the size of the
church, then the breath of the tune once more, and last the angle and the tune's breath together, heard in another way (see The last choice).

The opening call, the first six seconds, is played by the trumpet alone in the recording too. Its breath was asked while it still had
the tune's lips, and the light lips were then given the breath that makes each note as loud. Six stretches of it and four models give
24 answers. Guessing gives a count of 16 to 8, or a clearer one, one time in seven.

| Breath in the call, for each hertz, beside the player | Put nearer than 20 Pa |
|---|---|
| 17.5 Pa | 4 of 24 |
| 18.7 Pa | 12 of 24 |
| 21.4 Pa | 10 of 24 |
| 23 Pa, against 20 Pa heard from 75 degrees | 0 of 24 |

These breaths, and the angles in the next table, were heard 1.7 m above the boards.

| Place at 1.5 m, 20 Pa for each hertz, in the call | Put nearer than 106 degrees |
|---|---|
| 60 degrees | 8 of 24 |
| 75 degrees | 8 of 24 |
| 90 degrees | 10 of 24 |

In the tune an organ plays under the recorded trumpet. The solved trumpet plays alone, as on the page. Nine passages of about eight
seconds, one of them the call, and four models give 36 answers.

| The whole piece | Put nearer to the recording |
|---|---|
| 20 Pa in the call and 17.5 Pa in the tune, against 20 Pa throughout | 34 of 36 |
| the same, heard from 120 degrees, against 106 degrees, both 1.7 m above the boards | 15 of 27 |

When both players' harmonics were laid over one and the same organ, 22 of 36 answers put the tune nearer at 20 Pa, which guessing gives one
time in four. A trumpeter plays a call louder than the tune that follows, and in the
recording the low harmonics of the call stand about 4 dB higher over the tune than in the solved piece at one breath.

In the tune the angles sound much alike. The height matters more. The boards mirror the sound, so a microphone near the bell hears each
note twice, once straight and once off the floor. On some harmonics the two add up, on others they cancel, and which ones depends on the
height. In the trills the bell sends out the first harmonics of C5 and D5 within 1 dB of each other. At 1.7 m above the boards and 106
degrees that church makes the C5's 7 dB stronger than the D5's, at 1.2 m and 117 degrees 1 dB stronger. A trill goes to and fro between
these two notes, so at the one height every lower note sticks out, and at the other hardly. Most of this is the floor: the straight sound
and its one echo off the boards alone put the C5 7 dB above the D5 at 1.7 m and 2 dB below it at 1.2 m. In neither channel of the
recording is the C5's the stronger one.

So other heights were heard as well, each against the place 1.7 m high at 106 degrees. That place and the one 1.9 m high lay on the side
of the nave, the others on the side of the wall behind the platform, so most of these counts compare the two sides as well as the
heights. Each count of the tune and of the call holds both microphones, eight passages of the tune with the recording's organ under them
and three stretches of the call without it. In the trills only the right microphone was heard.

| Place at 1.5 m | Trills | Tune | Call |
|---|---|---|---|
| 1.2 m high, 88 degrees | | 40 of 64 | 6 of 24 |
| 1.2 m high, 103 degrees | 16 of 16 | 35 of 64 | 9 of 24 |
| **1.2 m high, 117 degrees** | **12 of 16** | **37 of 64** | **13 of 24** |
| 1.2 m high, 131 degrees | | 37 of 64 | 8 of 24 |
| 1.8 m high, 106 degrees | 11 of 16 | | |
| 1.9 m high, 107 degrees | 10 of 16 | 30 of 64 | |

Only the place at 117 degrees is put nearer in all three, so the choices that follow were made there.

Closer to the bell the floor's echo is weaker beside the straight sound and cancels less of it. Several such places were heard against the
one at 117 degrees. These two were heard in the trills, the tune and the call, in both microphones:

| Place closer to the bell | Trills | Tune | Call |
|---|---|---|---|
| 1.0 m away, 1.8 m high, 121 degrees | 15 of 40 | 41 of 72 | 8 of 24 |
| 1.2 m away, 2.0 m high, 107 degrees | 15 of 40 | 30 of 64 | 15 of 24 |

Neither is put nearer in all three.

Last the church itself was changed around that place, with the same performance in both versions. The first four rows were heard against
the church of 18 by 44 by 16 m with bare boards, the last against the one of 26 by 64 by 22 m. The carpet's trills were heard in the left
microphone only.

| Church | Trills | Tune | Call |
|---|---|---|---|
| 18 by 44 by 16 m, a heavy carpet on the platform | 10 of 16 | 41 of 64 | 9 of 24 |
| the same, chairs and music stands on the boards | | 22 of 48 | 13 of 24 |
| the same, draperies of velour on the wall behind the platform | 21 of 40 | 41 of 64 | 8 of 24 |
| **26 by 64 by 22 m, the same surfaces** | **27 of 40** | **41 of 64** | **13 of 24** |
| the same, a carpet on the wall behind the platform | 22 of 40 | 37 of 64 | 8 of 24 |

Cloth near the player brings the tune nearer and takes the call farther away. The larger church brings the tune nearer and leaves the call
as it is. In both churches the two walls nearest the bell are 8 and 10 m from it. In the larger one the ceiling, the other side wall and the
end of the nave are farther off and answer later and more weakly, so the sound drops at once when a note stops. What is left then fades
slowly, because the sound travels farther from one wall to the next. The recording does the same. After a note of the call its octave from
2.8 to 5.6 kHz stands 7.2 dB under the note between 40 and 80 ms, and 8.7 dB between 130 and 200 ms. In the church of 26 by 64 by 22 m,
where the page opens, these are 6.2 and 8.8 dB. When the size was chosen, with the call as it was played then, they were 4.9 and 8.4 dB
in this church and 3.1 and 7.0 dB in the one of 18 by 44 by 16 m.

In the church of 26 by 64 by 22 m, at 117 degrees, the tune was then heard with more breath, in both microphones.

| Breath in the tune, for each hertz | Trills | Tune |
|---|---|---|
| **19.25 Pa, against 17.5 Pa** | **21 of 40** | **69 of 128** |
| 21 Pa, against 19.25 Pa | 30 of 64 | 19 of 64 |
| 21 Pa, against 17.5 Pa | 45 of 52 | |

Between 17.5 and 19.25 Pa the answers are close to guessing. Beside the trumpet in the dead room the harder breath is a little nearer, 2.1
dB off and not 2.3, so the tune was given 19.25 Pa for the choices that follow. At 21 Pa the trills are nearer than at 17.5 Pa in the right
microphone (19 of 20) and in the left one (26 of 32, beside the recording's left channel). Against 19.25 Pa, beside the true left channel
too, 48 of the 64 answers were marked as a guess and the other 16 were even, so the trills keep the tune's breath. The call was heard with
12.9 and with 14 Pa, each against 11.7 Pa. It was put nearer with 12.9 Pa in 28 of 48 answers. Guessing gives as many or more one time in
six. With 14 Pa it was put nearer in 9 of 24. So the call is blown at 12.9 Pa.

With this breath the place was also heard 1.5 m above the boards, against the one at 1.2 m. The higher one was put nearer in 1 of 40
answers about the trills, 15 of 64 about the tune and 13 of 24 about the call, so the page opens at 1.2 m. Steps of 5 cm change which
harmonics the floor's echo takes away. At 1.15 m the tune was put nearer in 25 of 64 answers, and 1.55 m from the bell in 30 of 56.

The place and the church belong together. For a listener 1.7 m high at 106 degrees, with the recording's organ under both, a church of 26
by 64 by 22 m with the same surfaces was put nearer than the smaller one in only 15 of 36 comparisons, and one of 22 by 54 by 19 m
panelled in wood in 11 of 36.

Readings of the opening agree with the church and with the place where the page opens. What the church holds 50 to 200 ms after a note lies
within 1.4 dB of the recording's from 300 Hz to 9 kHz. All the notes together stand within 2.3 dB of the recording's balance in five bands
from 300 Hz to 9 kHz, when the mean level is set equal. The recording's own two channels lie up to 3.0 dB apart in the first
reading and 3.4 dB in the second.

The times, strengths, starts and vibrato in the note list were read in smaller churches of the same kind. So were the figures in the table
of the player, except those for the place where the page opens.

The churches, places and breaths compared above were heard with the beam of a bell whose mouth is 61.0 mm in radius. This one's is 63.5 mm.
Where the page opens, its beam takes 0.1 dB at 1 kHz, 0.4 dB at 4 kHz and 0.7 to 1.0 dB at 12 kHz from what reaches the two microphones.
Asked at 117 degrees which of the two is nearer to the recording, the AI models chose the church with this bell's beam in 50 of 96 answers,
and called every one of them a guess. The last choice was heard with this bell's beam.

### The last choice

In the counts of the tune above, the recorded trumpet was heard with its organ and the solved one alone or over another organ. An organ
covers the high harmonics, so a listener who asks which of two versions is nearer leans towards the duller one. The angle and the tune's
breath were therefore asked again with everything alike. The recorded and the solved trumpet were both reduced to the harmonics of their
notes, and in the tune one and the same organ was laid under both. Each microphone was set beside the recorded channel of its own side. Eight
AI models listened to each set, twice to every stretch. One listener counts as one vote, for the version it named more often, and an answer
marked as a guess counts for nothing. A listener who came out even is left out of the count. The method has a limit: the noise of breath and
tongue and most of the church are gone from such clips.

| Heard | Against | Listeners | Answers that were not guesses |
|---|---|---|---|
| Tune at 17.5 Pa for each hertz, 117 degrees | 19.25 Pa, 117 degrees | 0 to 6 | 5 to 25 |
| Tune at 21 Pa, 117 degrees | 19.25 Pa, 117 degrees | 6 to 4 | 20 to 14 |
| Tune at 19.25 Pa, 103 degrees | 19.25 Pa, 117 degrees | 10 to 3 | 45 to 21 |
| Tune at 21 Pa, 103 degrees | 19.25 Pa, 117 degrees | 13 to 2 | 77 to 12 |
| Opening call, 103 degrees | the same call, 117 degrees | 0 to 4 | 0 to 12 |
| Opening call with the gentler B♭4s, the harder F5 and the gentler D5 and E♭5 told of above, 103 degrees | the call without them, 117 degrees | 5 to 1 | 31 to 12 |
| the same | the call with the B♭4s and the F5 only, 117 degrees | 5 to 1 | 18 to 6 |

At 103 degrees the left microphone, the darker one of the two before, gets 1.4 to 1.8 dB more between 2 and 9 kHz against the sound below 1.5
kHz. The right one stays within 0.2 dB, and the two come out about equally bright. So the page opens at 103 degrees, the tune is blown at 21
Pa for each hertz, and the call has its two gentler notes.

With that place and breath, eight more notes were changed where the recorded ones were darker: the four of the climb from 12.2 to 14.5 s, the
three low Fs after it, and the D5 at 25.1 s. In their three stretches the listeners stood 3 to 0, 4 to 1 and 3 to 0 for the changed notes.
These changes are fitted to the recording. Nine other notes were corrected in the same way, and because those stretches did not win they kept
what they had. Lips that settle through all 34 held notes of the tune were tried too. They were about even at 19.25 Pa (6 to 5) and lost at
21 Pa (3 to 11).

At the end the whole performance was heard this way with all of these choices and without them: 15 listeners to 1 for them in the tune, in
eight stretches from 6.4 to 76.5 s, with 88 answers to 7, and 5 to 1 in the call, with 32 to 14.

Six single notes were changed after that, at 2.6, 2.9, 23.7, 47.9, 49.4 and 52.3 s, each chosen in its own phrase as told above. The whole
performance with them and without them was then heard in the same way. Three listeners to 1 were for them in the tune, with 14 answers to 7,
and 2 to 0 in the call, with 5 to 1. The other ten of the 16 came out even, so as a whole the difference is small.

The walls are brick, the floor in front of the platform carries pews with people in them, and the ceiling is plaster on lath. Each
absorbs as table 15.1 of D. E. Hall's *Musical Acoustics* says (2nd edition, as printed at
hyperphysics.gsu.edu/hbase/Acoustic/revmod.html). The platform takes the table's values for a wooden platform floor. It is flat, so it
mirrors and does not scatter.

None of the other surfaces is flat. Piers stand 25 cm out of the walls, beams 30 cm out of the ceiling, and people sit 45 cm above the
floor. These depths are choices. A surface of two levels returns two arrivals in the mirror direction and scatters the rest, and the
church follows both: the mirrored paths one by one, the scattered ones as rays. For the scattered part the energy is computed, and the
fine detail of the wave is not. In each octave from 125 Hz to 8 kHz the rays leave the bell as its solved beam does there. The playable
trumpet sounds in the same church.

Two microphones stand 42 cm apart at each seat. The table gives the time in which the sound falls by 60 dB, and how much weaker the
first 5 ms are than everything that follows. They hold the straight sound from the bell and the platform's first echo, except close by,
where that echo comes 5.4 ms after the straight sound. Two values are those of the left and the right microphone, and a minus sign means that
the first 5 ms are the stronger. When the recording's last note stops, it falls by 60 dB in 3.9, 2.6, 3.3, 2.4 and 2.2 s in the octaves around 375
and 750 Hz and 1.5, 3 and 6 kHz. All seats share one gain, so the seat down the nave is much quieter.

| Seat | 250 Hz | 1 kHz | 4 kHz | First 5 ms under the rest |
|---|---|---|---|---|
| To the side, 1.5 m (where the page opens) | 5.5 and 5.1 s | 3.9 s | 2.5 s | −4.8 and −5.1 dB |
| Close by, 1.8 m | 5.1 s | 3.6 and 3.7 s | 2.1 s | −6.8 and −4.9 dB |
| In front, 4.2 m | 5.6 and 5.3 s | 4.0 and 3.7 s | 2.1 s | −5.8 and −5.9 dB |
| In the nave, 10 m | 5.2 s | 3.9 and 3.8 s | 2.5 s | 9.3 and 9.4 dB |

## Playing it yourself

The playable trumpet is solved while you play, by FrankenSim's blocks compiled for the browser. It has the lips of the tune, and the same
tube, valves, bell and open end as the piece, in brass or in gold, and the same body: the lungs, the tongue and the valve fingers move by the
same equations. A key says which note, a touch or a MIDI controller also says how hard. The player behind the keys knows for each of 31
notes, E3 to B♭5 in concert pitch, how much breath and which tension of the lips it asks for. The lips still decide what sounds. Its tongue
is quicker than in the piece, 2 ms to let go and 7 to shut: a player starts the stroke before the beat, and a key gives no warning. Its lips
are as uneven as the piece's.

Two things are reduced. The piece takes four steps for each of its 48,000 samples a second and the playable trumpet takes two, because a
block of 128 samples must be ready within 2.67 ms. To measure what that changes, the whole piece was solved again at two steps, from the
same orders. Over the 144 notes longer than 0.07 s the pitch at the bell moves by 0.1 cents in the middle case and 1.1 cents at the most.
The level moves by 0.2 dB at the most. The partials move by 0.4 dB (rms over a note) in the middle case and 1.9 dB at the most.

The other is the turbulent noise of the jet between the lips. With it the engine needs 1.8 times as long, so the playable trumpet runs
without it. Over 8 held notes of the opening the noise adds 0.4 dB between 8 and 16 kHz (0.5 dB at the most) and changes the bands below
that by 0.14 dB at the most.

The gold bell has seven solved shapes under 7 kHz and the brass bell three. The playable gold bell keeps its three lowest, so that it
runs as fast as brass. Over 12 held notes of the opening the four left out move the pitch by 0.3 cents at the most and no partial by
more than 0.2 dB. Between brass and gold a single partial differs by up to 2.4 dB on the same notes.

Before it went on the page it had to play 1,807 keys in brass and the same 1,807 in gold: each of the 31 notes tongued at five strengths,
four times in quick succession at three, and slurred by 1, 2, 5, 7 and 12 semitones up and down at five. No held or slurred note settled
more than 27 cents off. Of the 372 quick ones two came out more than 40 cents off, the same two in both metals. One was a loud A♭4, more
than a whole tone too high. The other was a very soft E3 that needed 70 ms to find its pitch.

A tongued note needs time: the lungs have to press and the tongue has to move. At the bell it comes within 10 dB of its level 17 to 36 ms
after the key, 23 ms in the middle case. The browser adds the time in which it keeps sound ready. In Chromium on a Mac the sound came 36 to
58 ms after the key, in five trials. In a slur the lips cross to the new note in 30 ms, as in the trills of the piece, and the breath gives
way while they do: not at all in the softest slur and to 35 percent in the loudest. These numbers were chosen by trials on the model alone.
With more breath a loud slur stays on the resonance it comes from, and with less a soft one stops the lips. Half of the slurs stand within
60 cents of their new note after 20 ms, nine in ten after 60 ms. One of the 1,280 took longer than 0.2 s in brass, and two did in gold.

A MIDI controller's pitch wheel and vibrato turn the lips, and what the pitch then does depends on the tube. For each note it was measured
on the brass trumpet how far the lips can turn before they lose it, and the wheel goes 85 percent of that way. Fully down it takes a note
9 to 185 cents lower, the low ones the farthest, and fully up at most 86 cents higher. Full vibrato swings by 11 to 116 cents. All 31
notes kept sounding under the wheel, the vibrato and both together, at five strengths. A breath controller or an expression pedal sets the
breath while the key is down, and without breath the lips stop.

The breath runs out too. A C5 held at medium strength sounds for 35 seconds on one filling of the lungs, 4 litres. Then the lips stop, and
the player breathes in when the key is let go.

## What still differs from a trumpet

An AI model that can hear compared this performance with the recording, eight seconds at a time. No person has judged it yet. The model
names these differences, the most audible first:

- The trill is too regular, like a motor, and every note in it weighs the same. The trumpeter's runs lighter and more fluid.
- Held notes have a hard core that hardly changes, and they stop at nearly full strength. The trumpeter's open after the tongue, change
  colour as they swell and relax, and lose their edge towards the end.
- Quick notes are tongued too hard and weigh too much alike, most of all between 57 and 60 seconds and between 70 and 72. The trumpeter
  leans on some and lets others pass.
- The tone is narrower and more nasal than the recorded trumpet's. High notes can sound pressed. From 5 to 10 kHz, against its own middle,
  a held note stands 1.8 dB over the recorded one and a quick note 0.3 dB.
- Some low notes sound hollow, and some start roughly after a rest.

Such a list has a limit, and it was measured. At 39 places where a fault had been named, the model marked that one fault without being
told which sound was which: 0 for absent, 1 for a trace, 2 for plain. The recorded trumpeter was one of the sounds, reduced to the
harmonics of the notes and laid over the same organ as this performance, which was reduced in the same way. The trumpeter got 1.02 on
average and this performance 0.72, over 312 answers. So the model hears many of these faults in the real player too. Two kinds are plainly
worse here: notes whose ends are all alike and too definite, 1.33 here and 0.71 there, over 24 answers, and a trill counted out evenly, 1.62
here and 1.19 there, over 16. With the tune's breath at 19.25 Pa for each hertz the model was also asked, at six places with many quick
notes, whether they all begin in exactly the same way, as a machine would start them. The trumpeter got 1.18 and this performance 0.33, over
96 answers.
