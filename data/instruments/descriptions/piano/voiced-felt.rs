// Fitted force at 1 mm whole-face compression and loading exponent.
// The independent source is Russell & Rossing (1998), Testing the Nonlinearity
// of Piano Hammers Using Residual Shock Spectra, Acustica 84, 967–975,
// Table I (voiced Model D).
// https://www.acs.psu.edu/drussell/publications/pianohammer.pdf
//
// They measured the maximum of angular frequency times force spectrum
// magnitude on a stationary 9 mm flat anvil, f_peak = a v^b. A point mass
// m incident on F = K x^p reaches x_max = [(p+1) m v² / (2 K)]^(1/(p+1)).
// A geometrically similar unloading loop has f_peak = c(p) v / x_max,
// hence p = (1+b)/(1-b). Force at 1 mm = (p+1)m/2 (0.001 a / c)^(1+p).
// m is the RT-0425 mass at this station. Solve the flexible link in use.
//
// To reproduce c, integrate the unit peak force over dimensionless time
// t v / x_max. On loading dt/dy = 1/sqrt(1-y^(p+1)), F/Fmax = y^p,
// y = x/x_max. On unloading substitute q = p+0.7, use y decreasing from
// 1 to 0 and multiply dt by sqrt(0.75*(q+1)/(p+1)). This assumes the
// existing estimated crush loop in steinway-d-rt0425.preset.tsv. Maximize
// f |integral F exp(2 pi i f t) dt| over the main lobe. c values in order:
// .38409 .37292 .38409 .35750 .37841 .40237 .41569 .37841 .41569 .43006
// .44559 .60357 .57376. No note recordings or soundboard data enter the fit.
//
// These are effective exponents of an assumed hysteresis law, distinct
// from the paper's pulse-width exponents. Interpolate the log of force
// and p linearly in station. Hold the last specimen above F7. For rapid
// contacts of a single blow keep the loading history. Assume the facing
// can recover between throws. There is no additional rate or creep fit.
&[
    // MIDI, N at 1 mm, exponent
    (21, 193.55, 2.389831),
    (26, 162.19, 2.278689),
    (33, 99.25, 2.389831),
    (38, 157.26, 2.125000),
    (45, 139.19, 2.333333),
    (50, 153.71, 2.571429),
    (57, 150.61, 2.703704),
    (62, 211.53, 2.333333),
    (69, 192.80, 2.703704),
    (81, 354.93, 2.846154),
    (93, 583.80, 3.000000),
    (98, 1059.29, 4.555556),
    (101, 1232.32, 4.263158),
]
