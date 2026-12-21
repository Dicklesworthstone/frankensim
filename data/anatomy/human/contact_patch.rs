// Two-layer study patch in SI units. All values are engineering estimates
// from the original grip study, not subject-specific measurements.
const RADIUS: f64 = 0.005;
const FAT: f64 = 0.0045;
const SKIN: f64 = 0.0015;
const DENSITY: f64 = 1000.;
const LOSS_RATE: f64 = 1650.;
// (shear modulus, first Lamé parameter) in Pa, backing to surface.
const ELASTIC: [(f64, f64); 2] = [(7400., 18000.), (29000., 55000.)];
