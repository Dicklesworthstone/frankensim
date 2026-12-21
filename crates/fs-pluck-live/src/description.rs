//! K.208 packet dimensions, construction assumptions and observation setup.
//! The actual individual geometries and transfers arrive in the host packet.
use super::compact::{CompactSource, Reflections};

pub(super) const RATE: f64 = 48_000.;
pub(super) const BLOCK: usize = 128;
pub(super) const WIRES: usize = 112;
pub(super) const WIDTH: usize = 13;
pub(super) const LOW: usize = 128;
pub(super) const HARMONICS: usize = 80;
pub(super) const BAND_HZ: f64 = 16_500.;
pub(super) const STROKE: usize = 1920;
pub(super) const DAMPER_LIFT: f64 = 0.00075;
pub(super) const DAMPER_WIDTH_M: f64 = 0.008;
pub(super) const DAMPER_DRAG_N_S_M: f64 = 0.25;
pub(super) const BENDING_LOSS: f64 = 0.001;
pub(super) const RHO_KG_M3: f64 = 1.204;
pub(super) const VISCOSITY_PA_S: f64 = 18.1e-6;

/// Radiating baffle at z=0. Image paths use a common wall and ceiling
/// reflectance, a separate floor, and exposed fractions for the two side
/// walls, rear wall and ceiling. These are assumed room properties.
pub(super) fn room() -> Reflections<2> {
    CompactSource {
        size_m: [6.8, 9.4, 3.65],
        source_m: [2.86, 3.6, 0.],
        offsets_m: [[0.13, 0., 0.46], [0.31, 0., 0.46]],
        speed_m_s: 343.,
    }
    .prepare(
        RATE,
        4,
        BLOCK,
        RATE as usize,
        |[[left, right], [front, rear], [floor, ceiling]]| {
            let sides = (left + right) as i32;
            let walls = sides + (front + rear + ceiling) as i32;
            0.86_f64.sqrt().powi(walls)
                * 0.91_f64.sqrt().powi(floor as i32)
                * 0.65_f64.powi(sides)
                * 0.50_f64.powi(rear as i32)
                * 0.60_f64.powi(ceiling as i32)
        },
    )
    .expect("finite interior receivers and a one-second reflection budget")
}

/// Chamber receivers 2.60 m away, 210 mm apart across the outgoing ray.
/// Same surfaces as the recital. At live rates approximate the covered
/// fraction as absorbing. The bare part reflects with a constant loss.
pub(super) fn chamber() -> Reflections<2> {
    let x = 2.60 * ((1. - 0.35_f64.powi(2)) / 2.).sqrt();
    let d = 0.105 / 2_f64.sqrt();
    CompactSource {
        size_m: [6.8, 9.4, 3.65],
        source_m: [1.48, 5.70, 0.],
        offsets_m: [[x + d, x - d, 0.91], [x - d, x + d, 0.91]],
        speed_m_s: 343.,
    }
    .prepare(
        RATE,
        8,
        BLOCK,
        RATE as usize,
        |[[left, right], [front, rear], [floor, ceiling]]| {
            let sides = (left + right) as i32;
            let walls = sides + (front + rear + ceiling) as i32;
            0.93_f64.sqrt().powi(walls)
                * 0.91_f64.sqrt().powi(floor as i32)
                * 0.92_f64.powi(sides)
                * 0.84_f64.powi(rear as i32)
                * 0.90_f64.powi(ceiling as i32)
        },
    )
    .expect("interior chamber pair within one second of flight")
}
