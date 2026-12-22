// Independent single-string impact experiment for checking contact times.
// Chaigne & Askenfelt, Numerical simulations of piano strings (1992),
// Eq. (6) and Table I, pp. 55 and 59.
// https://www.speech.kth.se/qpsr/1992/1992_33_4_051-072.pdf
//
// F = K x^p in SI. Each simulated wire takes its share of the striker
// (4.9, 2.97, 2.2 g). Reconstruct the whole face at x = 1 mm with
// n = 2, 3, 3 wires on this scale. The paper neglects facing losses.
// Hold endpoints and interpolate log force and exponent between measured
// stations as an estimate only. Keep the assembly's own lengths, striker,
// shank, bridge and losses. This is not a fit to a particular piano.
fs_impact_strings::compression::CompressionSeries {
    samples: &[
        (36, 100.714_032_943_533_51, 2.3), // 2 * 4.0e8 * .001^2.3
        (60, 426.907_484_122_731_2, 2.5),  // 3 * 4.5e9 * .001^2.5
        (96, 3000.0, 3.0),                 // 3 * 1.0e12 * .001^3.0
    ],
    indentation_m: 0.001,
    crush_fraction: 0.0,
    unload_excess: 0.0,
    densification_strain: 0.8,
}
