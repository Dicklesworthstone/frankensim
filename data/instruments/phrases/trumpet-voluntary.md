# Trumpet · Trumpet Voluntary

## What this first draft is

The take on the page was computed by a study program written in Python. FrankenSim's own blocks for the same physics are written: a
finite-amplitude wave line, a valve of two flaps, an open end. They have not been compiled, and none of them made this sound. The
program and the blocks use the same equations and read the same device file. A take from the blocks will replace this one.

Nothing in the sound is recorded, sampled, equalised or corrected. The recording named on the page decided the notes, their times and
how strongly some of them are played. It did not decide tone, loudness or tuning.

## What to look for

Choose **Lips** and a speed of 1/400. The lips swing forward and apart together, and the jet lasts for only part of each vibration.
Then open **Tube** and tick **Compare with air that cannot steepen**. The solid line is real air. Its front stays steep on the way to
the bell, and the dashed line spreads out.

**Resonances** shows why one tube gives many notes. The lips pick a peak, and the valves move all of the peaks down. **Tone** compares
the harmonics inside the bell with those that leave it.

**Next tongue stroke** in **Mouth** stops where the blade of the tongue meets the ridge behind the teeth. The breath pressure builds
behind it before the note. **Next breath** in **Lungs** shows how little time the piece leaves: most breaths are over within half a
second. **Bones and tendons** in **Hands** shows the pull of both tendons of each valve finger, in newtons.

## The instrument

The bore from the rim of the cup to the bell is the 34-station profile `trumpet-open.head`, taken from the example trumpet of the
openwind 0.12.4 package. Its maker is not stated there. It stands in for a measured B-flat trumpet. Three departures were made:

- The lips reach 2.5 mm into the cup, so the air column starts there. This is a choice.
- The tuning slide was pushed in until the open tube tunes near A4 = 440 Hz. The air column with all valves up is 1.392 m long. A
  player does the same before a concert.
- The valve loops come from `trumpet-bach-strad37-authored-v1`. That geometry was drawn from photographs and published dimensions and
  was not measured.

A valve opens two holes in the tube while its piston travels 16.5 mm. Part of the way down, the straight path and the loop both leak,
and the solve carries that state.

## The solve

One run of 80.6 s starts from rest and takes 192,000 steps a second. It holds:

- lungs as a pressure behind the open glottis, then a throat and mouth, and the narrow place over the tongue;
- two lips as one pair of flaps, each free to move along the breath and across it, after S. Adachi and M. Sato, J. Acoust. Soc. Am. 99,
  1200 (1996), doi:10.1121/1.414601;
- a jet through the slit between them, with viscous drag when the slit is nearly shut and turbulent noise when it flows;
- waves in both directions along the tube, each travelling at a speed set by its own pressure, with friction and heat loss at the walls;
- three valves with their loops, and the load of the open air at the bell.

A wall that vibrates is not in the solve yet, so silver, brass and gold would sound the same. There is no 14-karat gold version on
the page for that reason.

## The player

The note list `trumpet-voluntary.tsv` has 173 notes, read by eye and ear from the recording. Its columns are the onset in seconds, the
note in concert pitch, how it begins (T tongued, S slurred, R trilled with one embouchure), when it stops, its strength in decibels
against the player's normal breath, and changes of strength inside a long note. The times are measured on the recording. The church and
the organ blur them by some hundredths of a second.

| What | Value | Kind |
|---|---|---|
| Lung pressure | 13 Pa for each hertz of the note; mostly 5 to 11 kPa, 15.4 kPa at the most | choice; N. H. Fletcher and A. Tarnopolsky (1999) found a threshold near 7 Pa for each hertz and up to 3.9 times that at the loudest |
| Moving mass of both lips | 0.17 g at B♭4, falling as one over frequency; 1.3 times that at F4 | choice; the rule is Adachi and Sato's, the mass is larger |
| Lips' own frequency against the note | 0.95 to 1.02 | chosen on the model alone, where a note starts at once over a wide range of breath |
| Opening of the lips at rest | 0.045 mm to each side at D5, wider for low notes | chosen on the model alone |
| Breath at the start of a tongued note | 45 % above the note's own, gone after 0.14 s | choice, from the shape of the recording's tongued notes |
| Vibrato | about 4 a second on notes over 0.45 s, 12 to 15 cents to each side, from the jaw | the rate is read from the recording's long notes; how far the jaw moves is a choice |
| Tongue against the ridge | as hard as the breath behind it needs | rule |
| Stroke of a piston | 16.5 mm | from the drawn geometry |
| Spring under a piston | 2.2 N at rest, 40 % more when down | estimate; no measurement was found |
| Moving mass of a piston | 45 g | estimate from the drawn parts |
| Drag of a piston | 0.5 N s/m | estimate for light oil in a 15 µm gap |
| Finger bones, tendons and pads | `data/anatomy/human/` | the lab's shared adult, sources there |
| Rise and fall of a finger's muscles | 10 and 16 ms | the values of the lab's shared key player |
| Greatest pressure of the breathing muscles | 22.8 kPa | from L. F. Black and R. E. Hyatt (1969), quoted from memory and still to be checked |

The body acts before the solve. Muscles turn the fingers, the tongue and the jaw, and their motion sets the valves and the opening
over the tongue. The lungs spend the air that the solved jet uses. No push of the solved lips on the player's jaw is returned. The
force of the mouthpiece on the lips is not computed, and the page shows none.

## The church

The three seats are 2.7, 4.0 and 6.3 m from the bell in a rectangular church of 11 by 24 by 9.5 m. The bell points down the nave, and
its beam is the field of the solved bell in open air. Sound falls by 60 dB in about 2.4 s at the third row. The walls, floor and vault
absorb as textbook tables say, and the sources of those tables still have to be entered. Pillars, benches and people are missing.
Two microphones stand at each seat, 42, 50 and 55 cm apart from front to back. All seats share one gain, so the nave is quieter.

## What still differs from a trumpet

- The low F sounds about 25 cents flat.
- Long notes keep their tone too evenly.
- The trill sounds more like separate notes than one.
- The church sounds smaller and harder than the one in the recording.
- The last listener comparison was made with an earlier take. This take has been compared with the recording by measurement only.
