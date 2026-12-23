# Notes to observations.csv (withheld until the predictions are committed)

## Where the numbers come from

The same measured series of the solid-finned heatsink is printed in three places, always as a solid line without markers:

- A: 2022 accepted manuscript (OSTI 2417750), Fig. 2: (a) h, (b) pressure drop, both for Q = 100 W (stated in section 2.2).
- B: 2018/2019 accepted manuscript (OSTI 1611617), Fig. 3: (a) pressure drop, (b) Nusselt number. Heat input of the figure not stated.
- C: ASME HT2017-5076, Fig. 3 pressure drop, Fig. 4 Nusselt number. Heat input of the figure not stated.

That A, B and C are the same series is inferred: same geometry, same end Reynolds numbers, and pressure curves that agree within 0.3 Pa.
h is printed only in A. A says its data come from its reference [46], Shaeri and Bonner, Applied Thermal Engineering 116 (2017) 406-418. That 2017 article itself was not open and was not read.

Geometry, rig, insulation, instruments and definitions in the open specification are from B and C.

## Reading 1: by eye, on a threefold enlargement of A, done before any program was run

| Re | 1036 | 1200 | 1350 | 1500 | 1650 | 1800 | 1934 |
|---|---|---|---|---|---|---|---|
| h, W/(m2 K) | 21.72 | 24.19 | 25.9 | 27.48 | 29.25 | 31.0 | 32.29 |
| dp, Pa | 51.83 | 63.6 | 75.2 | 86.4 | 99.1 | 115.3 | 127.7 |

## Reading 2: program (tools/trace.py, tools/reduce.py): axis ticks and line located by centroid of dark pixels

| Re | 1037 | 1200 | 1350 | 1500 | 1650 | 1800 | 1934 |
|---|---|---|---|---|---|---|---|
| h, A Fig. 2(a) | 21.824 | 24.264 | 25.993 | 27.573 | 29.272 | 31.104 | 32.367 |
| dp, A Fig. 2(b) | 51.966 | 64.091 | 74.973 | 86.406 | 99.207 | 115.289 | 127.736 |
| dp, B Fig. 3(a) | 51.826 | 63.945 | 74.849 | 86.291 | 99.108 | 115.265 | 127.723 |
| dp, C Fig. 3 | 51.822 | 63.983 | 74.897 | 86.344 | 99.172 | 115.024 | 127.796 |
| Nu, B Fig. 3(b) | 1.768 | 1.974 | 2.120 | 2.254 | 2.396 | 2.550 | 2.655 |
| Nu, C Fig. 4 | 1.772 | 1.978 | 2.122 | 2.256 | 2.398 | 2.552 | 2.656 |

Values used: h from the program reading of A; pressure drop from the mean of the three program readings.
Eye minus program: h -0.02 to -0.10 W/(m2 K); pressure drop -0.41 to +0.29 Pa.
Line ends in Re: 1035.7 to 1039.1 and 1933.8 to 1935.0 over the six panels; 1037 and 1934 used.

Nu is not an extra observation: it is h W_ch / K_f. It is left out of observations.csv so that one temperature measurement is not counted twice.
Check: h W_ch / Nu gives K_f of about 0.027 W/(m K), a plausible film-temperature value for air.

## measurement_sigma (one standard deviation)

The source combines manufacturers' uncertainties by root sum of squares and does not say whether they are limits or 95 % figures. They are taken here as 95 % figures, so one standard deviation is half.

h:
- The source gives no figure for h. It gives "below 2.87 %" as the maximum for the Nusselt number, which is h W_ch / K_f. That maximum is used for h at every point: sigma = 1.435 % of h. This is slightly wide, because it is a maximum over all heatsinks and runs and contains the channel-width uncertainty.
- Reading: 0.06 W/(m2 K) (half a pixel of the figure).
- P2 to P6 only: 0.05 W/(m2 K), because the authors' drawn line between runs is not a measurement (half of the largest gap, 0.10, between the curve and a chord over 150 in Re, about one run spacing).

Pressure drop:
- 0.3 % of full scale. The full scale is not in the source; its transducer model number (Omega PX653-01D5V) is listed by sellers as 0 to 1 inch of water, 249 Pa. 0.3 % is 0.75 Pa, sigma 0.37 Pa.
- Reading: 0.15 Pa (largest standard deviation between the three renderings).
- P2 to P6 only: 0.33 Pa for the drawn line between runs (half of the largest gap, 0.65 Pa).

The parts are added by root sum of squares.

Not in sigma:
- Uncertainty of Re (at most 2.55 %, read as 95 %): an input uncertainty, given in the open specification. Along the measured curves it is worth about 0.8 % of h and 1.8 % of the pressure drop, one standard deviation.
- Heat loss of 4.2 to 9.3 %: h is defined with the full Q_input; stated openly.
- Run-to-run repeatability: the source says only that repeats over three months were excellent.
- Unstated systematic errors, such as leakage around the heatsink.

All points share the same instruments, so their errors are partly common and not independent.

## Facts about the source's own comparison (not to be shown before the predictions are committed)

The source compares this series with published correlations: largest difference 9.4 % for pressure drop and 8.0 % for Nusselt number (B, C), 7.4 % for h (A).
