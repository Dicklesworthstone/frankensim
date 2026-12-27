# Blind prediction: two cast heat sinks in a small air channel

FrankenSim predicts the thermal resistance of two published heat sinks before the measured values enter the
repository (frankensim-rc-1109-root-3gc12.29.10). The predictor worked from a results-free specification
written by a separate reader. It has not seen the paper, its figures or the measured table. The reader
sealed the measured values; their sha256 hashes are on the bead. This folder, the predicted numbers and
their intervals are committed before anyone opens the sealed files.

| Case | Heat sink | Air speed (hot wire) | Heat |
|---|---|---|---|
| A | RF-7: 7 cast plate fins, 38 mm tall, in a 36 x 36 mm footprint | 3.7 m/s | about 24.35 W |
| B | PF-7: 7 x 7 cast in-line pins, 3.623 mm diameter, same footprint and volume | 3.3 m/s | about 24.35 W |

Quantity: R = (T_base - T_in) / Q in K/W.

## Files

- `ASSUMPTIONS.md`: every choice the predictor made, with its range and predicted direction. Fixed before
  the first run; its sha256 is on the bead.
- `make_heatsinks.py`: writes both bodies as closed STL shells (checked: every edge shared once each way,
  exact volume).
- `alsi12-cast/`: the material card folder (`frankensim material compile`), conductivity 145 +- 25 W/(m K),
  a predictor assumption.
- `gen_fsim.py`: writes the project files, one per case and variant.
- `run_all.sh`: runs everything with one binary and prints every step's output.
- `field_stats.py`: the heated face's area-weighted mean and hottest temperature from a run's field file
  (assumption 9 places the thermocouple between the two).
- `analyze.py`: the rule of `ASSUMPTIONS.md` as code; it reads the run log and writes `results/predictions.*`.
- `spec.md`: the results-free specification the reader wrote, the predictor's only source.
- `sealed/` and `hashes.txt`: what the reader sealed, the measured table and the source's identity, opened only
  after the prediction was on main. `shasum -a 256 -c hashes.txt` here checks them and `spec.md`.
- `score.py`: scores `results/predictions.json` against `sealed/results.tsv` by the rule of `ASSUMPTIONS.md`.
- `results/`: the run log, the predictions and the score.
- `after_score.py` and `results/after-score-rf7-ladder.log`: case A's mesh ladder, run after the score; see
  [After the score](#after-the-score).

## Run

From the repository root, with a built binary:

    bash examples/blind-heatsink-prediction/run_all.sh target/release/frankensim rf7-nominal pf7-nominal

or build and run in one step (this is how the prediction was run, on a remote Linux build machine):

    cargo run --release -p fs-cli --bin frankensim \
      --config 'target.x86_64-unknown-linux-gnu.runner=["bash","examples/blind-heatsink-prediction/run_all.sh"]' \
      -- rf7-nominal pf7-nominal

The `--config` value makes cargo hand the binary it has just built to `run_all.sh` (x86-64 Linux).

The script regenerates the STLs (about 5 MB for the pins, so they are not committed), compiles the card,
writes the project files, then validates, imports and runs each named case. A case is `rf7` or `pf7` followed
by a variant: `nominal`, `ladder` (mesh refinement ladder), `flow-low`, `flow-high`, `share-low`, `share-high`.

`gen_fsim.py` differs from the copy whose hash (6d371b2f...) went on the bead before any run in two spellings
only, both demanded by `frankensim validate` (canonical bytes): `:surface-offset-m 1e-4` is written `0.0001`,
and the file no longer ends with a newline. No value changed.

`make_heatsinks.py` differs from the copy hashed on the bead (39b49adf...) in one respect: every point now comes
from a pool that merges points closer than 1e-7 mm, and the closure check runs on the written text. A pin cell's
ring and the strip beside the cell block computed some points along two routes that printed differently in the
last digit, so the importer found 72 open edges in `pf7.stl`. `rf7.stl` is byte-identical; in `pf7.stl`
69 coordinates move by at most 1e-11 m and no volume changes.

## Prediction

Committed before anyone opened the sealed measured values. `analyze.py` applies the rule of `ASSUMPTIONS.md`
to the runs in `results/run.log` and writes `results/predictions.json` and `results/predictions.md` (each
item's low and high excursion and where it comes from).

| Case | R (K/W) | Outer interval | RSS band | Items without a number |
|---|---|---|---|---|
| A: RF-7 plate fins, 3.7 m/s | 1.489 | 0.580 to 2.155 | 0.914 to 1.820 | 11 mesh |
| B: PF-7 in-line pins, 3.3 m/s | 0.852 | 0.414 to 1.519 | 0.640 to 1.270 | 4 faces, 11 mesh |

R(B) / R(A) = 0.572.

What the intervals leave out, each counted as zero, as `ASSUMPTIONS.md` says of missing runs:
- Mesh (item 11), both cases: neither refinement-ladder run finished. RF-7's ladder was refused at rung 2
  (83,072 tets): the conduction solve's Krylov iteration stopped at a relative residual of 0.39 after 20,040
  iterations (tolerance 1e-8). PF-7's ladder ran last and was stopped after 282 s, all that was left of the
  job's hour once the build (1741 s) and the other cases had run; its own limit is 1,800 s. The nominal meshes
  have 1,298 tets for RF-7 and 46,008 for PF-7, so RF-7's mesh error is the larger unknown.
- Faces (item 4), case B: moving PF-7's surfaces outward by the declared offset collapses tet 18619 below a
  tenth of its volume, so the solver gives that term no number.

The engine's own verdict for both cases is INDETERMINATE: the model-form error is not measured. Not added, as
stated in advance: the inlet temperature envelope (`boundary-conditions`, 2.50 K), which moves the inlet and
the base together.

How it ran: one release binary built by rch on a remote Linux machine (Linux x86_64, 64 cores, runs pinned to
8 cores) from the clean source tree of commit `a7e80e8f5d`, which is this folder on top of the engine of main
plus 16 engine commits that were still being checked for landing (listed on the bead). A binary built from a
main without those commits gives other numbers. STL sha256: rf7 `583ce1469f3c51f9...`, pf7
`3c9662565198d7d8...`. Energy closure of the nominal solves: 8.9e-09 (RF-7) and 8.0e-09 (PF-7), relative.

`analyze.py` went on the bead as sha256 `0c3140f2...` before the runs returned. That copy stopped at PF-7's
geometry term, which has no number. The copy here (`ed0a9630...`) adds one branch: such a term counts zero and
is listed, the rule item 11 already had. Nothing else changed.

## Score

The sealed files were opened after 17:38:28Z on 2026-12-23, once both prediction commits (`030ed0cd2e`, the
inputs, and `12d6df6ec1`, the numbers) were on main. `shasum -a 256 -c hashes.txt` in this folder checks the
specification and both sealed files against the hashes the reader put on the bead before any run; all three
match.

| Case | Measured R (K/W) | Predicted R (K/W) | Error | Outer interval | Score | RSS band |
|---|---|---|---|---|---|---|
| A, RF-7 | 1.126 +- 0.070 | 1.489 | +32.2 % (+5.2 half-widths) | 0.580 to 2.155 | inside | 0.914 to 1.820 (inside) |
| B, PF-7 | 0.832 +- 0.058 | 0.852 | +2.4 % (+0.3 half-widths) | 0.414 to 1.519 | inside | 0.640 to 1.270 (inside) |

R(B) / R(A): measured 0.739, predicted 0.572.

Scored by the rule `ASSUMPTIONS.md` fixed before the first run, the outer interval, both cases are inside;
both are inside the RSS band too. For A that is a weak result: its interval spans a factor of 3.7, and its
nominal value is 32 % high, 5.2 times the measurement's own uncertainty. `ASSUMPTIONS.md` named this bias
before the run: the plate-gap card (Hausen, round duct) gives a lower coefficient than parallel plates do, "so
R(A) is biased high", and item 5 carried it as a one-sided excursion instead of moving the nominal value. B's
nominal value is 2.4 % high, within the measurement's uncertainty.

For scale, the source's own simulation, stated beside the measurements: RF-7 1.043 K/W, PF-7 0.760 K/W at 3.7
m/s and 0.809 K/W at its measured air speed.

Also open for A when it was scored: RF-7's nominal mesh has 1,298 tets, and the failed ladder left its error
unbounded. Answered after the score, below: the mesh explains none of A's error.

By the bead's rules nothing is tuned on this experiment afterwards. If the model changes, this score stays and
a new experiment is needed.

Limits: the source tabulates no measured values, so the reader digitized them from a vector figure; one run
per specimen; heat 24.0-24.7 W. The source is a preprint posted on 2026-12-15, after the training data of the
model that made the prediction. Source: arXiv:2612.24937; `sealed/identity.txt` holds its DOI and
`sealed/results.tsv` the full reference.

## After the score

Nothing here changes the prediction or its score. It answers the question the score left open for A: how much
of its error comes from the mesh.

The prediction's own `rf7-ladder` had been refused at rung 2: its Krylov solve stalled at a relative residual of
0.39. With a conduction solve that retried such a solve once with smoothed-aggregation AMG (frankensim-w6oy9,
commit 82b2f6371d, 2026-12-23), it runs to the end. That retry never reached main: main's conduction solve now
takes SA-AMG from the first attempt on meshes this size. Run again with main's binary and scripts (0a2e1b8714,
2026-12-27), the ladder solves all three rungs on that first attempt and gives the same numbers to within
2e-6 K: 332.059193, 332.430995 and 332.599242 K, extrapolated to 332.738304 K (the retry: 332.059194,
332.430995, 332.599242 and 332.738306 K). That run writes its project in format version 19, where the
prediction's is version 18, so its project hashes to `fd60f214...`. The retry's
input is the prediction's own: the same project hash
(`95363cd0...`), card and STL. Only the binary differs. `results/after-score-rf7-ladder.log` holds the run's
output, and `python3 after_score.py` prints the numbers below from the two logs, with `analyze.py`'s formula
for R.

| Rung | Unknowns | Hottest point |
|---|---|---|
| 0: the nominal mesh, 1,298 tets | 480 | 332.059 K |
| 1 | 2,735 | 332.431 K |
| 2: 83,072 tets | 17,765 | 332.599 K |
| extrapolated | | 332.738 K |

- A finer mesh raises R: 1.506 K/W on rung 2 against the predicted 1.489, +1.2 %. The extrapolated maximum puts
  the nominal mesh 0.679 K low, 0.027 K/W or 1.8 % of R. The engine marks the ladder pre-asymptotic (observed
  order 1.14 against a theoretical 2), so that extrapolation is rough; each rung moves the same way.
- So the mesh explains none of A's +32 % error: refining moves the prediction away from the measurement, by
  about a twentieth of the error (+33.8 % on rung 2). What is left is the cause `ASSUMPTIONS.md` named before
  the run, the plate-gap card's heat-transfer coefficient (item 5).
- The run also shows a fault in the rule fixed in advance. Item 11 takes the ladder's half-width, 0.174 K
  (0.0069 K/W), which bounds the error of the ladder's finest rung. R came from the nominal mesh, which sits
  0.679 K below the extrapolated value, about four times that. A next blind prediction should report R from the
  rung whose error it bounds, or bound the nominal mesh's own error.

PF-7's ladder has still not run to the end: in this job only 42 s of the hour were left for it.
