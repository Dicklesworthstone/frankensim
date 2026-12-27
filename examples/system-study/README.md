# Which part of a wall controls heat loss?

[wall.json](wall.json) describes a metre-high section with 50 mm of
insulation, 100 mm of masonry and a cold-side film. The two baths differ
by 20 K. [study.json](study.json) varies the insulation conductivity, film
resistance and position of a sensor. All three intervals are illustrative
assumptions in SI units.

From the repository root, run the nominal scene and then the study.

```sh
frankensim --json system examples/system-study/wall.json
frankensim --json study examples/system-study/study.json wall.db
```

The positive heat leaving the cold face is
`20 / (0.05 / k + 0.10 / 0.8 + R)` W per metre of wall depth. At the nominal
inputs this gives 13.37793 W/m. Moving the sensor within the masonry changes
its temperature reading while leaving that flow unchanged.

Read `result.statistics[0].effects` for the cold face. The first-order
index measures the share of variance explained by varying one input alone.
The total includes interactions, so the totals can add up to more than one.
Numerically integrating the resistance formula over the declared independent
uniform intervals gives the following comparison for heat flow.

| Input | First order | Total |
| --- | ---: | ---: |
| Insulation conductivity | 0.784 | 0.794 |
| Film resistance | 0.206 | 0.216 |
| Sensor position | 0 | 0 |

To see why the ranges matter, change just the insulation interval to
`[0.039, 0.041]`. Integrating the same formula gives first-order effects of
about 0.037 for insulation and 0.963 for film resistance. The tool estimates
how much each input matters over the specified range.

The estimates from a finite sample will differ. Each `_se` is the standard
error of the mean across separate designs. An estimate can lie outside
`[0, 1]`. Zero sampled variance leaves the indices undefined.

## Read the samples

Each entry in `result.samples` gives an `inputs` array in the order of the
study's input declarations and a `values` array in probe order. The first
entry's `values[0]` is the outward cold-face flow in W/m. The next two
values are the interface and sensor temperatures in K. Input paths are
arrays of object keys and zero-based array indices. The scene is resolved
relative to the study file.

| `method` | Set `samples` to N | Set `replicates` to R | Total solves |
| --- | --- | --- | ---: |
| `random` | Draws | Omit the field | N |
| `latin-hypercube` | Strata per input | 2 to 64 | R × N |
| `sobol` | Independent base pairs per repetition | 2 to 64 | R × N × (inputs + 2) |

The first two methods return means, standard errors and observed ranges.
Sobol uses the Jansen estimator. Each pair yields A, B and one copy of A
per input with that input taken from B. This file requests 4 × 128 × 5 =
2,560 solves. Each solve yields all three readings.

## Pause and resume

```sh
frankensim --json study examples/system-study/study.json partial.db --budget 3
frankensim --json study --resume RUN_ID partial.db
frankensim report COMPLETED_RUN_ID partial.db
```

Replace the placeholders with the `run_id` from the preceding command.
The first command deliberately exits with budget status. The second replays
the design from the ledger and solves only the missing rows. Each `--budget`
allows that many additional solves. The study's `wall_s` applies across
resumes. Each scene solve also retains its own budget. A refused sample
ends the study. The report names its zero-based row and input values and
keeps all earlier rows. Partial results carry no final statistics.
