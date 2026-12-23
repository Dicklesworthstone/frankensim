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
