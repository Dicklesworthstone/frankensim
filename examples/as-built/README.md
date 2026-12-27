# Does the finished part fit?

The Physikalisch-Technische Bundesanstalt in Braunschweig measured the centres
of twelve balls on a plate, rotated the table 30 degrees and measured them
again. In [ball-plate.csv](ball-plate.csv), the first measurement stands in
for a design and the second for a finished part.

```sh
frankensim as-built examples/as-built/ball-plate.csv --tolerance 1um
frankensim as-built examples/as-built/ball-plate.csv --tolerance 0.8um
frankensim as-built examples/as-built/ball-plate.csv --tolerance 0.9um --uncertainty 0.1um
```

The usual least-squares fit minimizes the sum of squared deviations and
leaves one ball 1.186 µm from its target. Here every ball must fit.
One rigid alignment keeps all twelve within 0.8505 µm. The lower bound
rules out any alignment that brings them all within 0.8496 µm.

| Allowed distance | Measurement uncertainty | Decision | Why |
| --- | --- | --- | --- |
| 1 µm | 0 | Fits | A single alignment places every ball within tolerance. |
| 0.8 µm | 0 | Does not fit | The lower bound exceeds the tolerance. |
| 0.9 µm | 0.1 µm | Not decided | With measurement error, the bounds straddle the tolerance. |

## Use your own points

Give each point a row. The column names specify units. This header pairs
design coordinates in millimetres with measured coordinates in inches.

```csv
point,x_mm,y_mm,z_mm,measured_x_inch,measured_y_inch,measured_z_inch
```

When both sets of coordinates share a unit, you can leave it out of the
header. For `point,x,y,measured_x,measured_y` in millimetres, run
`frankensim run holes.csv --unit mm --tolerance 0.05 --uncertainty 2um`.
The tolerance is 0.05 mm. The uncertainty has its own unit. A coordinate
label that conflicts with `--unit` is refused.

For a flat pattern of holes you can omit both z columns. Supply the
allowed distance to the point in `--tolerance`. If the drawing gives a
zone diameter, use half that diameter. Specify an upper bound on each
measured point's position error with `--uncertainty`. Use `--json` to see
the rotation, translation and deviations along the design axes.

## Source

F. Keller, [Dataset for a reduced self-calibrating method for rotary table
error motions](https://zenodo.org/records/7642531), Physikalisch-Technische
Bundesanstalt, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The CSV pairs the original coordinates at table positions 1 and 2 in
`ballPlate_30_degrees.txt` and omits all other positions, ball diameters
and form deviations. The angles in the data identify the second column
as the table position and the third as the ball. The dataset README lists
these two columns in reverse order.
