// Reduced unison benchmark from the original piano_vertical tests.
// These authored inputs are estimates, not a measured specimen or the
// full large-scale board description. Nominal modal mass is one kilogram.
use super::Striker;

pub const RATE: u32 = 24_000;
pub const STRIKER: Striker = Striker {
    mass_kg: 8.0e-3,
    thickness_m: 8.0e-3,
    area_m2: 1.0e-4,
    clearance_m: 1.0e-4,
    substeps: 48,
};
pub const SUPPORT: &[(f64, f64, f64)] = &[
    (95.0, 0.02, 1.0),
    (183.0, 0.025, 0.7),
    (297.0, 0.03, 0.5),
    (416.0, 0.035, 0.4),
];
pub const CONTACT_FRACTION: f64 = 0.12;
pub const MODAL_MASS_KG: f64 = 1.0;
pub const DRAG_PER_S: f64 = 25.0;
pub const DUPLEX_FREQUENCY_RATIO: f64 = 3.02;
pub const DUPLEX_STIFFNESS_RATIO: f64 = 4.0;
pub const DUPLEX_MODES: usize = 4;
pub const DUPLEX_DAMPING_RATIO: f64 = 0.5;
pub const FELT: [f64; 6] = [4.0e5, 0.2, 2.5, 3.2, 0.25, 0.8];
