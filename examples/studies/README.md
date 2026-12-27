# Assembly Design & Uncertainty Studies (`3gc12.11.12`)

Run a study with `frankensim study <file> <ledger.db>`. Use the returned
`study-...` id for `frankensim report` and `frankensim package`. Paused
design and sampling runs support `--resume`. Tangent studies run atomically.

| Study | Assembly | Kind / Solver | What emerges |
| --- | --- | --- | --- |
| `forced_oscillator_adjoint.fsim` | `forced_oscillator.fsim` | Design (`adjoint`, `trajectory_adjoint` + `verify_gradient`) | Drives final displacement toward `0.009 m` under the `mass_vel <= 0.32 m/s` cap, which stops the load at about 13.71 N. The report assesses the final velocity constraint separately from the assembly's maximum position limit. Missing uncertainty terms leave robustness indeterminate. |
| [`spring_two_loads.fsim`](spring_two_loads.fsim) | `forced_oscillator.fsim` | Design (`doe`, Latin hypercube) | Ranks eight spring stiffnesses under 10 and 25 N. Seek 5 mm at 50 ms under both loads. A maximum sampled velocity over 0.4 m/s in either case puts a spring behind feasible ones. The closest sampled spring by worst target error need not be a continuous optimum. |
| `srm1453_slab_adjoint.fsim` | `srm1453_slab.fsim` | Design (`adjoint`, stationary `step_sensitivity_adjoint` + `verify_gradient`) | Sizes NIST SRM 1453 board thickness `lx` in `[12.86, 13.88] mm` to hit `3.16 W`. At the selected point all eight error terms have a number and stay under the `3.35 W` limit, so the verdict is `pass`. |
| `hairspring_rate_study.fsim` | `balance_hairspring.fsim` | Design (`auto` -> `fs-dfo` `NelderMeadState` fallback) | Records adjoint refusal (`beat-frequency` non-smooth) and tunes hairspring blade thickness from `50 um` (`3.38 Hz`) to `4.0 Hz` (28,800 vph). |
| `srm1453_slab_uq.fsim` | `srm1453_slab.fsim` | Uncertainty (`fs-uq` `anytime-pass-prob` + card claims) | Propagates NIST SRM 1453 thermal-conductivity card uncertainty plus thickness and face-temperature tolerances under a `GaussianMixtureCs` anytime-valid stopping rule. |
| [`gas_piston_temperature_uq.fsim`](gas_piston_temperature_uq.fsim) | `gas_piston.fsim` | Uncertainty (`tangent`) | Estimates the spread of nitrogen temperature at 20 ms for a uniform ±60 N external load tolerance. The 310 K limit applies to the final reading only. Gas mass and material card inputs stay fixed. |
| `heatsink_fin_spacing_study.fsim` | `pires_fonseca_laminar_fin_cht.fsim` | Design (`auto` -> `fs-dfo` fallback on 3-D `VoxelChtDomain`) | Searches channel half-widths of 0.70 to 1.10 mm inside a fixed 1.36 mm half-pitch. The objective is the final peak temperature. The cap applies to the maximum over time. The measured Nusselt comparison at 0.93 mm does not validate temperature rankings at other widths. |
| `gas_cavity_modal_tuning.fsim` | `gas_piston.fsim` | Design (`modal`, `auto` -> `fs-dfo` fallback) | Tunes cylindrical N2 cavity length `h` in `[0.12, 0.30] m` to hit `13.5 Hz` modal resonance (`h ~ 0.1587 m`) with an optimum 8-term verdict table (`ruchardt_freq`). *(Not a clarinet tone-hole model; woodwind tone-hole `.fsim` lowering awaits `3gc12.12.5`.)* |
| [`lift_and_turn_linkage.fsim`](lift_and_turn_linkage.fsim) | written by the study | Linkage (`synthesize_four_bar`) | Finds four-bar linkages that lift a tray by 17 cm, move it aside by 14 cm and turn it by 80 degrees through two positions on the way. Each comes out as an assembly file. When `frankensim run` turns it, the tray passes every position. |

### From positions to a linkage that runs

A linkage study starts from three to five positions of a body, and from limits
on where the pivots may be, how long the links may be and how badly the linkage
may push (its transmission angle).

```bash
frankensim study examples/studies/lift_and_turn_linkage.fsim linkage.db
frankensim report study-<id> linkage.db
```

`report` writes a page with a drawing of each linkage and, for each, a
`study-<id>.linkage_1.fsim` that runs like any other assembly:

```bash
frankensim run study-<id>.linkage_1.fsim run.db \
  --materials examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk \
  --interfaces examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk
```

The run reports how far the crank and the rocker have turned. The top of the
file says which crank angle belongs to which position. The parts in it are
stand-ins: a heavy plate that keeps the crank turning, a thin bar for the
rocker, and a tray without mass. Put in your own parts, loads and drag.

With five positions the study finds every linkage there is, and "there is none"
is a proof. With three or four there are infinitely many. The study samples them,
improves the best, and says how closely it looked if it finds none.

### Reading the oscillator margin

At 50 ms, the closed-form step response for the 100 mm mass needs
14.83623 N to reach 9 mm. The velocity cap binds first at 13.70924 N and
8.31634 mm. A 29-evaluation run stopped at 13.34379 N, 8.09447 mm and
0.31147 m/s. Its nominal clearance of 0.00853 m/s applies to that point.

Carrying the analytic limiting load to a 99 mm mass raises velocity to
0.32293 m/s. At 101 mm it falls to 0.31713 m/s. A separate 13.5 N input
clears the cap in all three cases and costs about 0.127 mm of displacement
at 100 mm. These are three specified geometries. No manufacturing tolerance
or probability of compliance follows from them.

### Interpreting the fin search

The assembly also reports `base_power` in watts. To study heat supplied
by the fixed-temperature base, use this objective in the fin study.

```lisp
(objective :probe "base_power" :stat final :sense maximize)
```

Positive power enters one modeled half-pitch. During warm-up some of
that heat goes into storage. The initial sample depends on the distance
from the base to the first cell centre, so a maximum over time includes
a grid-dependent startup load. The temperature study below uses the
original `fin_peak_temp` objective.

In a six-evaluation run the optimizer selected the 1.10 mm upper bound.
The table shows the final `fin_peak_temp` at 20 s, which also equaled the
sampled maximum in these nine simulations. Only the channel half-width and
grid counts changed. The half-pitch stayed at 1.36 mm, so the fin thickness
changed too. Inlet speed stayed at 5.695713 m/s, base temperature at 313.15 K
and inlet temperature at 291.15 K.

| Half-width | Reynolds number | 12 × (4 + 2) × 8 | 18 × (6 + 3) × 12 | 24 × (8 + 4) × 16 |
| --- | ---: | ---: | ---: | ---: |
| 0.70 mm | 936.0 | 313.12664 K | 313.13457 K | 313.13848 K |
| 0.93 mm | 1200.1 | 313.10617 K | 313.12090 K | 313.12824 K |
| 1.10 mm | 1383.7 | 313.07569 K | 313.10069 K | 313.11317 K |

The apparent advantage of 1.10 mm over 0.93 mm fell from 0.03048 K to
0.02021 K to 0.01507 K. Doubling the resolution roughly halved the gap.
The probe takes the hottest cell centre. On finer grids the nearest centre
moves closer to the fixed 313.15 K base. The three grids leave the spacing
recommendation unresolved. The temperature cap remains indeterminate.
The [fixed-geometry measurements](../../data/vv-corpus/level-c/pires-fonseca-2024/digitized.tsv)
cover average Nusselt number. Pressure drop and fan power remain outside
this comparison.
