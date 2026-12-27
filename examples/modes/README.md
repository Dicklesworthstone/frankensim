# Natural frequencies of a struck plate

An instrumented hammer struck a 260 × 246 × 1.5 mm aluminium plate at
different points while a sensor at one corner recorded its acceleration.
The plate had free edges. [plate.csv](plate.csv) gives acceleration divided
by force at twelve points, in real and imaginary parts, from 60 to 460 Hz.

```sh
frankensim modes examples/modes/plate.csv examples/modes/plate-theory.csv
```

The command estimates the modes from the responses before comparing
them with [plate-theory.csv](plate-theory.csv). You can omit the second
file. Add `--from 300 --to 400` to examine a narrower band.

To keep a run in your ledger, use
`frankensim run examples/modes/plate.csv examples/modes/plate-theory.csv modes.db`.
The second CSV supplies the comparison. The database name comes last.
Without a name, `run` uses `frankensim.db` in the current directory.

| Theory (Hz) | Measured (Hz) | Difference | Damping | Shape agreement (MAC) |
| ---: | ---: | ---: | ---: | ---: |
| 75.62 | 74.27 | -1.8 % | 0.559 % | 1.00 |
| 110.44 | 109.07 | -1.2 % | 0.221 % | 1.00 |
| 141.43 | 146.08 | +3.3 % | 0.471 % | 0.99 |
| 191.76 | 190.69 | -0.6 % | 0.353 % | 0.99 |
| 201.59 | 200.57 | -0.5 % | 0.060 % | 0.99 |
| 330.79 | 333.49 | +0.8 % | 0.350 % | 1.00 |
| 358.35 | 360.30 | +0.5 % | 0.123 % | 0.95 |
| 372.20 | 374.82 | +0.7 % | 0.067 % | 1.00 |
| 391.62 | 389.17 | -0.6 % | 0.168 % | 1.00 |
| 440.73 | 444.30 | +0.8 % | 0.099 % | 0.98 |


The modal assurance criterion (MAC) compares shapes across the twelve
points. Identical shapes give 1 even if their scale or overall phase
differs. The response has two strong local maxima near 389 Hz. Counting
the ten largest peaks alone would miss the 109 Hz mode.

The solver's stopping and pole selection thresholds were fitted to this
plate. This example checks that fit. For a different part, inspect the
rejected poles and the spread between the fits to even and odd frequency
lines. That spread measures sensitivity to sampling. It cannot quantify
shared errors such as an incorrect calibration or an added sensor mass.

## Sources and processing

- [Saullo G. P. Castro, *Impact hammer test of an Aluminium 6082 T6 plate,
  260 x 246 x 1.5 mm, free boundary conditions*](https://doi.org/10.5281/zenodo.7758683)
  (2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  At each point the acceleration spectrum was divided by the force spectrum
  using the full 3.84 s records without windowing or smoothing. The CSV
  retains the 60–460 Hz band at five significant digits.
- The 5 × 5 grid uses row-major numbering from 1. Point `p` lies
  `65 × ((p − 1) mod 5)` mm along the long side and
  `61.5 × floor((p − 1) / 5)` mm along the short side. The sensor sits
  at point 5. The CSV uses even-numbered points. The record for point 1
  starts partway through the impact.
- The theoretical values come from free-edge thin-plate theory with
  Young’s modulus 70 GPa, Poisson’s ratio 0.33, density 2700 kg/m³,
  thickness 1.5 mm and a 1 g corner sensor. The nominal thickness has
  a tolerance of 0.01 mm, about 0.7%. The calculated frequencies scale
  with thickness.

## Use your own measurements

Write one row per frequency. Begin with `frequency_hz`, followed by
`<point>_re,<point>_im` for each measurement channel. Use the same
response quantity throughout, such as displacement, velocity or
acceleration per unit force. Convert magnitude and phase to real and
imaginary parts first.

For an optional comparison, give each expected mode a row with its
frequency and, if available, its shape at the same points. The shape
comparison helps distinguish nearby modes.
