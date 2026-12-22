//! Mean wind over and among plants, from the plants' own drag. Neutral air.
//!
//! [`CanopyWind`] is the settled wind of a wide, even stand: Harman and
//! Finnigan (Boundary-Layer Meteorology 123, 2007), as printed for neutral air
//! by Bonan and others (Geoscientific Model Development 11, 2018, equations
//! A15 to A33). Inside, the wind dies away exponentially below the tops; above,
//! it is a log law on a raised floor, with the extra mixing near the tops.
//! Nobody states a roughness or a displacement: both follow from the drag.
//!
//! [`winds_among`] gives each plant of an uneven stand its own wind. A plant on
//! the windward side stands in the open wind. Behind it, plants take momentum
//! out until the settled wind is left: `d(U^2)/dx = 2 (S^2 - U^2) / L`, where
//! `S` is the settled wind and `L` the canopy's drag length.
//!
//! Not covered: stable or unstable air, slopes, the speed-up over an edge, and
//! gaps so narrow that the wind skips them.

use crate::{FlatSiteLogLaw, KAPPA, Refusal, refuse};
use fs_math::det;

/// The most that friction velocity can be of the wind at the tops (A31).
const DENSE: f64 = 0.35;
/// Roughness length of the ground under the plants [m] (A32).
const FLOOR_Z0_M: f64 = 0.01;
/// How fast the extra mixing over the tops fades with height (`c2` in A15).
const FADE: f64 = 0.5;
/// Height at which the wind no longer shows which field it blows over [m]
/// (Wieringa, Quarterly Journal 112, 1986).
const BLENDING_M: f64 = 60.0;
/// Plant heights downwind over which lost momentum comes back, to one part in
/// e. Fitted to the wind 5 to 30 heights behind windbreaks in University of
/// Nebraska EC1763 (2006), figure 2: 12.5 at 25 to 35% density, 17.5 at 40 to 60%.
const RECOVERY_HEIGHTS: f64 = 15.0;

/// The settled wind over and inside a wide, even stand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopyWind {
    height_m: f64,
    /// Distance over which drag stops the air, `L_c` [m].
    drag_length_m: f64,
    /// Friction velocity over the wind at the tops.
    beta: f64,
    /// The tops' height over the displaced ground, `h - d` [m].
    above_m: f64,
    /// Strength of the extra mixing at the tops, `c1`.
    mixing: f64,
    u_star_mps: f64,
}

impl CanopyWind {
    /// The wind over plants `height_m` tall with `drag_index` square metres of
    /// drag area (coefficient times area) on each square metre of ground, where
    /// `open` is the wind of the country around.
    ///
    /// # Errors
    /// Whatever [`FlatSiteLogLaw::admit`] refuses, and `canopy-invalid`.
    pub fn settled(open: &FlatSiteLogLaw, height_m: f64, drag_index: f64) -> Result<Self, Refusal> {
        open.admit()?;
        if !(height_m > FLOOR_Z0_M && height_m < BLENDING_M && drag_index > 0.0)
            || !drag_index.is_finite()
        {
            return Err(refuse(
                "canopy-invalid",
                format!("plants {height_m} m tall with a drag index of {drag_index}"),
                "plants between 0.01 and 60 m tall, with some drag",
            ));
        }
        let half = 0.5 * drag_index;
        let drag_length_m = height_m / half;
        let bare = KAPPA / det::ln((height_m + FLOOR_Z0_M) / FLOOR_Z0_M);
        // A31 with the drag itself for its 0.3 times plant area: the plants and the ground carry the stress between them.
        let beta = (bare * bare + half).sqrt().min(DENSE);
        let square = beta * beta;
        // In a very sparse stand exp(-half / square) rounds to one.
        // Keep the small difference so the displacement tends to zero.
        let above_m = square * drag_length_m * -det::expm1(-half / square);
        let mut wind = Self {
            height_m,
            drag_length_m,
            beta,
            above_m,
            // Plants too sparse for a mixing layer over them leave the log law as it is.
            mixing: (1.0 - KAPPA / (2.0 * beta)).max(0.0) * det::exp(0.5 * FADE),
            u_star_mps: 1.0,
        };
        let reference = wind.speed(BLENDING_M);
        if !drag_length_m.is_finite() || !reference.is_finite() || reference <= 0.0 {
            return Err(refuse(
                "canopy-invalid",
                format!("unrepresentable wind profile for drag index {drag_index}"),
                "check the drag area and ground area in square metres",
            ));
        }
        wind.u_star_mps = open.speed(BLENDING_M) / reference;
        Ok(wind)
    }

    /// Mean wind at a height over the ground [m/s].
    #[must_use]
    pub fn speed(&self, z_m: f64) -> f64 {
        let over = z_m - self.height_m;
        if over < 0.0 {
            let decay = 2.0 * self.beta * self.beta * self.drag_length_m;
            return self.u_star_mps / self.beta * det::exp(over / decay);
        }
        let rise = over / self.above_m + 1.0;
        let mixed = self.mixing * (e1(0.5 * FADE * rise) - e1(0.5 * FADE));
        self.u_star_mps / KAPPA * (det::ln(rise) + mixed + KAPPA / self.beta)
    }

    /// Friction velocity at a height [m/s]: steady over the tops. Inside, the
    /// mixing length carries less and less of it down.
    #[must_use]
    pub fn friction_velocity(&self, z_m: f64) -> f64 {
        if z_m < self.height_m {
            self.beta * self.speed(z_m)
        } else {
            self.u_star_mps
        }
    }

    /// Displacement height of the log law far over the tops [m].
    #[must_use]
    pub fn displacement_height_m(&self) -> f64 {
        self.height_m - self.above_m
    }

    /// Roughness length of the log law far over the tops [m].
    #[must_use]
    pub fn roughness_length_m(&self) -> f64 {
        self.above_m * det::exp(self.mixing * e1(0.5 * FADE) - KAPPA / self.beta)
    }
}

/// The exponential integral `E1`, for a positive argument.
fn e1(x: f64) -> f64 {
    if x < 1.0 {
        const EULER: f64 = 0.577_215_664_901_532_9;
        let (mut sum, mut term) = (-EULER - det::ln(x), 1.0);
        for n in 1..24 {
            term *= -x / f64::from(n);
            sum -= term / f64::from(n);
        }
        return sum;
    }
    let mut tail = 0.0;
    for n in (1..=60).rev() {
        let n = f64::from(n);
        tail = n / (1.0 + n / (x + tail));
    }
    det::exp(-x) / (x + tail)
}

/// One plant in the way of the wind, which blows along `+x`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plant {
    pub place_m: [f64; 2],
    pub height_m: f64,
    /// Where on the plant the wind is wanted [m].
    pub centre_m: f64,
    /// Drag coefficient times the area it goes with [m^2].
    pub drag_area_m2: f64,
}

/// The mean wind that reaches a plant, and the friction velocity its gusts go by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantWind {
    pub speed_mps: f64,
    pub friction_mps: f64,
}

/// The wind at each plant's centre, sheltered by the others. The stand around a
/// plant is what grows within two of its heights, and what lies upwind of it is
/// what stands in a strip as wide as the plant is tall.
///
/// # Errors
/// As [`CanopyWind::settled`].
pub fn winds_among(open: &FlatSiteLogLaw, plants: &[Plant]) -> Result<Vec<PlantWind>, Refusal> {
    open.admit()?;
    // A neighbour can hide a bad plant in the weighted mean.
    for (i, plant) in plants.iter().enumerate() {
        if !(plant.place_m.iter().all(|x| x.is_finite())
            && plant.height_m > FLOOR_Z0_M
            && plant.height_m < BLENDING_M
            && (0.0..=plant.height_m).contains(&plant.centre_m)
            && plant.drag_area_m2.is_finite()
            && plant.drag_area_m2 > 0.0)
        {
            return Err(refuse(
                "canopy-invalid",
                format!("invalid plant at index {i}"),
                "use finite coordinates, a height between 0.01 and 60 m, a centre on the plant and positive drag area",
            ));
        }
    }
    plants
        .iter()
        .enumerate()
        .map(|(i, plant)| {
            let reach = 2.0 * plant.height_m;
            let (mut drag, mut tall, mut taken) = (0.0, 0.0, 0.0);
            for (j, other) in plants.iter().enumerate() {
                let [dx, dy] = [0, 1].map(|k| plant.place_m[k] - other.place_m[k]);
                if dx * dx + dy * dy <= reach * reach {
                    drag += other.drag_area_m2;
                    tall += other.drag_area_m2 * other.height_m;
                }
                if j != i
                    && dx > 0.0
                    && 2.0 * dy.abs() <= plant.height_m
                    && other.height_m > plant.centre_m
                {
                    taken += 0.5 * other.drag_area_m2 / (plant.height_m * other.height_m)
                        * det::exp(-dx / (RECOVERY_HEIGHTS * other.height_m));
                }
            }
            let ground = core::f64::consts::PI * reach * reach;
            let settled = CanopyWind::settled(open, tall / drag, drag / ground)?;
            let z = plant.centre_m;
            let left = det::exp(-2.0 * taken);
            let between = |open: f64, settled: f64| {
                let settled = settled.min(open);
                (settled * settled + (open * open - settled * settled) * left).sqrt()
            };
            Ok(PlantWind {
                speed_mps: between(open.speed(z), settled.speed(z)),
                friction_mps: between(open.u_star(), settled.friction_velocity(z)),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn country(z0: f64) -> FlatSiteLogLaw {
        FlatSiteLogLaw {
            scenario_effective_z0_m: z0,
            displacement_height_m: 0.0,
            reference_height_m: 10.0,
            reference_speed_mps: 6.0,
        }
    }

    #[test]
    fn the_exponential_integral_matches_its_tables() {
        for (x, tabled) in [
            (0.1, 1.822_924),
            (0.5, 0.559_774),
            (1.0, 0.219_384),
            (2.0, 0.048_901),
        ] {
            assert!(
                (e1(x) - tabled).abs() < 2e-6,
                "{x}: {} against {tabled}",
                e1(x)
            );
        }
    }

    /// Wind and stress must carry on smoothly from inside a closed stand to over it.
    #[test]
    fn a_closed_stand_has_one_wind_across_its_tops() {
        let wind = CanopyWind::settled(&country(0.05), 20.0, 2.0).unwrap();
        let [under, over] = [20.0 - 1e-6, 20.0 + 1e-6].map(|z| wind.speed(z));
        assert!((under / over - 1.0).abs() < 1e-6);
        let slope = |z: f64| (wind.speed(z + 1e-3) - wind.speed(z - 1e-3)) / 2e-3;
        assert!((slope(19.99) / slope(20.01) - 1.0).abs() < 0.02);
        assert!((wind.speed(60.0) / country(0.05).speed(60.0) - 1.0).abs() < 1e-12);
    }

    /// Nothing here is told a displacement or a roughness. The usual rule puts
    /// them near 0.6 and 0.1 of the plants' height (Menenti and Ritchie 1994).
    #[test]
    fn closed_woods_lift_and_roughen_the_wind_as_measured() {
        for index in [1.0, 1.5, 2.0] {
            let wind = CanopyWind::settled(&country(0.05), 20.0, index).unwrap();
            let [d, z0] =
                [wind.displacement_height_m(), wind.roughness_length_m()].map(|v| v / 20.0);
            println!("drag index {index}: displaced {d:.2}, roughness {z0:.3} of the height");
            assert!((0.6..0.92).contains(&d), "{d}");
            assert!((0.05..0.15).contains(&z0), "{z0}");
        }
    }

    #[test]
    fn g0_sparse_drag_retains_the_reference_wind() {
        let open = country(0.05);
        let wind = CanopyWind::settled(&open, 15.0, 1e-22).unwrap();
        assert!(wind.displacement_height_m().abs() < 1e-12);
        assert!((wind.speed(BLENDING_M) - open.speed(BLENDING_M)).abs() < 1e-12);
    }

    #[test]
    fn a_plant_on_its_own_stands_in_the_open_wind() {
        let plant = Plant {
            place_m: [3.0, 4.0],
            height_m: 15.0,
            centre_m: 10.0,
            drag_area_m2: 7.0,
        };
        let wind = winds_among(&country(0.05), &[plant]).unwrap()[0];
        assert!((wind.speed_mps / country(0.05).speed(10.0) - 1.0).abs() < 1e-12);
        assert!((wind.friction_mps / country(0.05).u_star() - 1.0).abs() < 1e-12);
        let flat = Plant {
            drag_area_m2: 0.0,
            ..plant
        };
        assert_eq!(
            winds_among(&country(0.05), &[flat]).unwrap_err().code,
            "canopy-invalid"
        );
        for invalid in [
            flat,
            Plant {
                centre_m: f64::NAN,
                ..plant
            },
            Plant {
                centre_m: 16.0,
                ..plant
            },
            Plant {
                place_m: [f64::INFINITY, 0.0],
                ..plant
            },
        ] {
            assert_eq!(
                winds_among(&country(0.05), &[plant, invalid])
                    .unwrap_err()
                    .code,
                "canopy-invalid"
            );
        }
    }

    /// Gardiner and Stacey (Forestry Commission Technical Paper 16, 1996) put
    /// model spruces, 15 m tall at full scale, in a wind tunnel behind open farm
    /// land and measured how hard the wind bent them, 1, 3 and 5 tree heights in
    /// from the edge, at three spacings (figure 3a, over the value at the edge).
    /// They give no drag area; 7 m^2 a tree is the one number chosen here. That
    /// wider spacing shelters less, and by how much, and how far in, is not.
    #[test]
    fn load_falls_off_behind_an_edge_as_in_the_wind_tunnel() {
        let tunnel = [
            (1.7, [0.34, 0.10, 0.09]),
            (3.5, [0.56, 0.31, 0.25]),
            (5.2, [0.80, 0.58, 0.52]),
        ];
        let mut wrong = 0.0;
        let mut deep = Vec::new();
        for (apart, measured) in tunnel {
            let rows = (150.0_f64 / apart) as i32;
            let mut plants = Vec::new();
            for row in 0..rows {
                for file in -12..=12 {
                    plants.push(Plant {
                        place_m: [f64::from(row) * apart, f64::from(file) * apart],
                        height_m: 15.0,
                        centre_m: 10.5,
                        drag_area_m2: 7.0,
                    });
                }
            }
            let winds = winds_among(&country(0.03), &plants).unwrap();
            // Mean of the squared wind, with gusts of 2.39 friction velocities.
            let load = |heights: f64| {
                let row = (heights * 15.0 / apart).round() as usize;
                let wind = winds[25 * row + 12];
                wind.speed_mps.powi(2) + (2.39 * wind.friction_mps).powi(2)
            };
            let got = [1.0, 3.0, 5.0].map(|h| load(h) / load(0.0));
            println!("{apart} m apart: {got:.2?} of the edge's load, measured {measured:.2?}");
            for (got, measured) in got.into_iter().zip(measured) {
                wrong += (got - measured).powi(2) / 9.0;
            }
            deep.push(got[2]);
        }
        println!("root mean square difference {:.3}", wrong.sqrt());
        assert!(wrong.sqrt() < 0.15, "{}", wrong.sqrt());
        assert!(deep[0] < deep[1] && deep[1] < deep[2]);
    }
}
