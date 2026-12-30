# A free aluminium plate predicted before its measurements were read

Twenty-six predictions for a published experiment: the frequencies of the first 26 elastic modes of a flat aluminium plate
hung on two thin wires, driven by a loudspeaker and measured with a laser vibrometer. They come from
`frankensim frequency-deck` and were committed to `main`, in the commit that added this file, while the measured
values were still unread by whoever made them. The measured values and the score come after that. Nothing in the
predictions, the assumptions or the program changes in between.

This is a third case for `frankensim-rc-1109-root-3gc12.29.10`, and the first one that is not a heatsink.

## Prediction

| Mode | Nodal lines | Predicted (Hz) | Interval (Hz) |
|---:|:---:|---:|---|
| 1 | 1/1 | 47.108 | 44.050 to 49.709 |
| 2 | 0/2 | 64.315 | 60.358 to 67.821 |
| 3 | 2/0 | 90.755 | 85.334 to 95.887 |
| 4 | 1/2 | 116.369 | 109.478 to 122.611 |
| 5 | 2/1 | 128.267 | 120.719 to 135.135 |
| 6 | 0/3 | 187.925 | 177.095 to 198.180 |
| 7 | 2/2 | 223.684 | 210.832 to 235.566 |
| 8 | 1/3 | 231.065 | 217.813 to 243.336 |
| 9 | 3/0 | 244.311 | 230.341 to 257.534 |
| 10 | 3/1 | 285.830 | 269.547 to 301.151 |
| 11 | 2/3 | 357.676 | 337.391 to 376.602 |
| 12 | 0/4 | 366.665 | 345.869 to 386.433 |
| 13 | 3/2 | 381.969 | 360.326 to 402.172 |
| 14 | 1/4 | 417.394 | 393.774 to 439.744 |
| 15 | 4/0 | 480.072 | 452.936 to 505.965 |
| 16 | 4/1 | 513.853 | 484.833 to 541.220 |
| 17 | 3/3 | 537.380 | 507.091 to 565.759 |
| 18 | 2/4 | 541.572 | 511.037 to 570.237 |
| 19 | 0/5 | 609.887 | 575.455 to 642.929 |
| 20 | 4/2 | 622.682 | 587.611 to 655.775 |
| 21 | 1/5 | 650.138 | 613.467 to 684.787 |
| 22 | 3/4 | 734.138 | 692.885 to 772.904 |
| 23 | 4/5 | 770.355 | 727.041 to 811.063 |
| 24 | 4/5 | 793.907 | 749.286 to 836.161 |
| 25 | 5/0 | 796.442 | 751.478 to 839.479 |
| 26 | 5/1 | 828.668 | 781.906 to 873.079 |

"Nodal lines" counts the sign changes of the normal motion along lines parallel to the 0.350 m side and to the 0.400 m
side, from the mode shapes of the independent solve, each the median over the lines of the mesh. They are an aid for
matching modes and are not scored. Modes 23 and 24 have the same counts, 4 and 5: at least one of them is not a plain
grid of nodal lines, and the counts do not tell them apart.

The intervals follow the rule in `ASSUMPTIONS.md`, written before any solve of this plate. The plate's thickness is the
largest line: the source gives 2 mm with a tolerance of 0.1 mm, and the frequencies of bending modes scale with it. The
source also gives a mass that does not fit its own dimensions and density; `ASSUMPTIONS.md` says which values were used
and what the other reading would mean.

## How the results were kept apart

A second agent chose the paper, wrote `specification.md`, and put the measured values, its notes and the citation into
three files. It handed over the specification and the hashes of those files (`sealed.b3`), and nothing else. The agent
that made the predictions knew neither the paper nor its numbers.

Both agents ran on the same computer, so this rests on their logs. Nothing technical prevented a look. Both are also
language models trained on published text, and this paper may have been part of it. The predictions come from the solver
and from the rules written in `ASSUMPTIONS.md`, so a memory of the paper could only have acted through the choices
described there.

## The program

The frequencies are those of `frankensim frequency-deck plate-42x48x1.inp`, a debug build of commit
`e787e79a000f986ef2084e3ad34330db5cec834a`. That commit is candidate `e03b827da4` of the commits that bring
the `frequency-deck` command to `main`, with this folder added; it ran on the rch farm worker vmi1227854 on
2026-12-29, and `frequency-deck-answer.txt` is its answer. Until those commits are on `main`, the command and
`examples/frequency-deck/plate_decks.py`, which `case.py` imports to write the deck, are not in this
repository's history; the commit that scores this case names the commit that brought them.

The command counts the modes below a frequency exactly (Sylvester inertia) and gives each an interval that
holds an eigenvalue of the discrete model. The six rigid motions come first, so its modes 7 to 32 are this
table's 1 to 26. Its 26 frequencies and those of `case.py`'s own solve of the same elements on the same mesh
(scipy) agree within 1.7e-6 of each other. The mesh line of each interval comes from `case.py`'s solves on a
ladder of meshes, and the Poisson's ratio line from a second solve of the predicting mesh at 0.34.

To make the table again: `frankensim frequency-deck plate-42x48x1.inp`, then
`python3 case.py predict ladder.json <its answer> <new file>`. `python3 case.py ladder <new file>` repeats the independent
solves (about three minutes here); `python3 case.py deck 42 48 1 <new file>` writes the deck again, byte for byte.

| File | What it holds |
|---|---|
| `specification.md` | the experiment as the source describes it, without its results |
| `ASSUMPTIONS.md` | what was assumed, and the rule for the intervals |
| `plate-42x48x1.inp` | the deck `frequency-deck` solved: 2016 C3D20 bricks, 14565 nodes |
| `frequency-deck-answer.txt` | that command's answer |
| `case.py` | writes the deck, solves the same elements independently on a mesh ladder, and makes the table |
| `ladder-run.log` | the timings and three frequencies of each solve of the ladder |
| `ladder.json` | the independent solves: seven meshes at nu = 0.30 and the predicting mesh at nu = 0.34 |
| `predictions.csv` | the 26 predictions with their intervals and the per-mode lines of the rule |
| `sealed.b3` | BLAKE3 hashes of the three files that were kept back |
