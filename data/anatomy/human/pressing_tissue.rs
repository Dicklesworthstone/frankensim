// Assumptions from the articulated press study (6529bb94ca), in SI.
// No fitted response or subject-specific indentation measurements.
const LIGAMENT: [f64; 3] = [0.047, 0.029, 0.017]; // N m/rad
const VISCOUS: [f64; 3] = [0.0028, 0.0014, 0.0006]; // N m s/rad
const SERIES: [f64; 4] = [24000., 20000., 18000., 15000.]; // N/m
const COUPLING: f64 = 0.64; // DIP/PIP flexion synergy

// Rounded index pad. Scale linear stiffness and depth with radius
// and cubic recruitment with inverse radius for geometrically similar pads.
const INDEX_RADIUS: f64 = 0.0085;
const INDEX_PAD: Relaxing = Relaxing {
    relaxed: 260.,
    transient: 260. * 1.8,
    cubic: 7.2e7,
    limit_m: 0.006,
    floor: 0.04,
    relax_s: 0.012,
    rate_s_m: 0.,
};

/// Short-contact reduction for a moving support (050185c7a7).
pub const PAD: SeriesPad = SeriesPad {
    skin_n_m: 6100.,
    pulp_n_m: 1450.,
    depth_m: 0.004,
};
const CURL: [f64; 3] = [1., 0.42, 0.21];
const TENDON: f64 = 9300.; // N/m
const REST: f64 = 0.0016; // m
