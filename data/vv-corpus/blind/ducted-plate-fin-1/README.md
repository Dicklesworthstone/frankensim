# A heatsink predicted before its measurements were read

Fourteen predictions for a published experiment: the mean heat-transfer coefficient and the pressure drop of a plate-fin
heatsink in a closed duct, at seven air flows. They were committed while the measured values were still unread by whoever
made the predictions (`8caf8ce660`, 2026-12-23 10:30Z). The measured values and the score came after that. Nothing in the
predictions, the assumptions or the program was changed in between.

## Result: the predictions were too high

Two of the fourteen measured values lie inside their interval, eleven lie outside it by less than half its width, and one
lies further out, which the rule calls confidently wrong. The intervals were meant to hold 95 of 100. The error falls
steadily with the flow, from 16 % to 7 % for the heat-transfer coefficient and from 17 % to 7 % for the pressure drop. The
points share one rig and one set of assumptions, so this is one miss seen fourteen times, not fourteen separate ones.

| Re | Quantity | Predicted | Interval | Measured | Error | |
|---|---|---|---|---|---|---|
| 1037 | h, W/(m2 K) | 25.4 | 24.0 to 27.0 | 21.82 | +16.3 % | confidently wrong |
| 1037 | drop, Pa | 60.9 | 56.2 to 67.3 | 51.9 | +17.4 % | outside |
| 1200 | h, W/(m2 K) | 27.5 | 25.9 to 29.7 | 24.26 | +13.2 % | outside |
| 1200 | drop, Pa | 72.9 | 67.3 to 81.2 | 64.0 | +13.9 % | outside |
| 1350 | h, W/(m2 K) | 29.2 | 27.5 to 32.2 | 25.99 | +12.3 % | outside |
| 1350 | drop, Pa | 84.7 | 78.2 to 95.2 | 74.9 | +13.0 % | outside |
| 1500 | h, W/(m2 K) | 30.7 | 29.0 to 34.6 | 27.57 | +11.5 % | outside |
| 1500 | drop, Pa | 97.1 | 89.7 to 110.4 | 86.3 | +12.6 % | outside |
| 1650 | h, W/(m2 K) | 32.2 | 30.3 to 36.9 | 29.27 | +9.9 % | outside |
| 1650 | drop, Pa | 110.3 | 101.8 to 126.8 | 99.2 | +11.2 % | outside |
| 1800 | h, W/(m2 K) | 33.5 | 31.5 to 39.3 | 31.10 | +7.6 % | outside |
| 1800 | drop, Pa | 124.2 | 114.5 to 144.5 | 115.2 | +7.8 % | inside |
| 1934 | h, W/(m2 K) | 34.6 | 32.5 to 41.3 | 32.37 | +6.8 % | outside |
| 1934 | drop, Pa | 137.1 | 126.4 to 161.3 | 127.8 | +7.3 % | inside |

What this says about the solver: at these seven points it agrees with the textbook laws for laminar flow developing between
fins (`model.py`) within 0.2 % for the coefficient, so the miss is not in its arithmetic. Both describe perfect channels
that share all of the air equally. The measured heatsink ran hotter than that and resisted the flow less. Air passing around
the heatsink would act in this direction. The papers do not mention any, and it was not tested here, so the cause is open.

The mistake that can be named is in the intervals. They allowed 2.5 % for effects that only lower the coefficient, and up to
38 % on the film coefficient for effects that only raise it, because this solver had underpredicted the one measured
heatsink it was compared with before.

The authors' own correlations came closer. Read from their figures, the one for heat transfer (Teertstra, Yovanovich and
Culham, 2000) lies 4 to 7 % below the measurements; the one for the pressure drop lies 10 % above them at the lowest flow and
on them at the highest. Both assume the same even flow through the channels.

This is a second case for `frankensim-rc-1109-root-3gc12.29.10`. The first one, a heatsink in an open stream, belongs to
another agent.

| File | What it holds |
|---|---|
| `specification.md` | the experiment as the source describes it, without its results |
| `ASSUMPTIONS.md` | what the source leaves out, what was assumed instead, and the rule for the intervals |
| `predictions.csv` | the fourteen predictions with their intervals |
| `scenes/` | the seven scenes, for `frankensim cooling-cht` |
| `solves.jsonl` | every solve made for this case, the other grids and the ones that did not finish included |
| `case.py`, `model.py`, `predict.py` | write and run the scenes, the textbook model beside them, and the table |
| `sealed.b3` | BLAKE3 hashes of the three files that were kept back |
| `observations.csv`, `notes.md`, `citation.txt` | those three files: the measured values, how they were read from the figures, and the papers |
| `score.csv`, `score.py` | the comparison above and the script that makes it |

## How the results were kept apart

A second agent chose the paper, wrote `specification.md`, and put the measured values, its notes and the citation into
three files. It handed over the specification and the hashes of those files, and nothing else. The agent that made the
predictions knew neither the paper nor its numbers.

Both agents run on the same computer, so this rests on their logs. Nothing technical prevented a look. Both are also
language models trained on published text, and this paper may have been part of it. The predictions come from the solver
and from the rules written in `ASSUMPTIONS.md`, so a memory of the paper could only have acted through the choices
described there.

## The program

The solves ran in a debug build of `frankensim` made on 2026-12-23 at 05:54Z from the shared working tree, with changes
that were not on `main` at that time. SHA-256 of that program: `98394bbfc6cbdacc186870c898a9ca8e37372c1b425dcd5f85d61357b7525a2e`.

To make the table again: `python3 predict.py solves.jsonl <new file>`. To repeat one solve:
`frankensim --json cooling-cht scenes/P1.json`. The seven solves on the base mesh took 6 to 10 minutes each here, in a
debug build on a busy machine.
