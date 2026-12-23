# A heatsink predicted before its measurements were read

Fourteen predictions for a published experiment: the mean heat-transfer coefficient and the pressure drop of a plate-fin
heatsink in a closed duct, at seven air flows. They were committed while the measured values were still unread by whoever
made the predictions. The measured values and their score follow in a later commit, whatever they turn out to be.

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

## How the results were kept apart

A second agent chose the paper, wrote `specification.md`, and put the measured values, its notes and the citation into
three files. It handed over the specification and the hashes of those files, and nothing else. The agent that made the
predictions knows neither the paper nor its numbers.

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
