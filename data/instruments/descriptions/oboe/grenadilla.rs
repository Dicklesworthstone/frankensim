// Plane stress normal to the grain, heart centred on the bore (estimate).
// Alkadri et al., Wood Science and Technology, Tables 9–10 and bulk density
// https://doi.org/10.1007/s00226-020-01215-z
// Ultrasonic moduli as proxies. Symmetrise the two mean cross compliances.
RingStock {
    density: 1250.,
    radial: 5.10e9,
    hoop: 4.05e9,
    cross: -0.5 * (0.42 / 5.10e9 + 0.31 / 4.05e9),
    // Use longitudinal loss at resonance as a proxy for the unknown
    // transverse loss. Bucur (2015), Table 6.9, Grenadille, Brémaud data.
    // https://gottsteintrust.org/upload/documents/projects-reports/210609051226_Voichita-Bucur-Gottstein-Report-20151.pdf#page=119
    loss: 0.00402,
}
