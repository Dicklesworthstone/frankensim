//! Who takes a microwave oven's output: the power balance of a cavity whose modes keep mixing.
//!
//! A magnetron feeds a metal box many of whose standing waves it excites, and a turntable or a
//! stirrer moves the food through them. Averaged over that motion the field is close to diffuse:
//! waves of the same strength from every direction. What each absorber takes is then its
//! absorption area times one power density, so the output is shared in proportion to those areas
//! (D. A. Hill et al., "Aperture excitation of electrically large, lossy cavities", NIST Technical
//! Note 1361 and IEEE Trans. EMC 36(3), 1994):
//!
//! - the food: `A/4` of every face the waves reach, times the diffuse mean of what enters it
//!   ([`diffuse_half_space_transmission`], or
//!   [`evaluate_diffuse_dielectric_stack`](crate::dielectric_component::evaluate_diffuse_dielectric_stack)
//!   for a stack they may cross);
//! - the walls, by their skin effect: `(4 pi / 3) mu_r delta S / lambda` (the note's `Q_1`);
//! - the feed, which radiates back what it receives as a matched antenna: `lambda^2 / (8 pi)`
//!   (the note's `Q_4`).
//!
//! An oven's rated output is what a litre of water takes in it (IEC 60705), so
//! [`ReverberantOven::source_w`] scales the source until [`litre_test_load_m2`] does.
//!
//! # No claim
//! The mean power is computed, not where in the oven it is strong: no hot spot of a standing wave
//! is resolved, and food comparable with the wavelength inside it (about 14 to 20 mm in wet food
//! at 2.45 GHz) resonates and takes more than its area. Four ovens measured with 0.1 to 0.8 l of
//! water (tests below) lie between 11 % under and 24 % over this balance, the largest gaps at the
//! smallest loads.

#![deny(unsafe_code)]

use core::f64::consts::PI;

use fs_math::det;

use crate::dielectric_component::{
    DielectricHeatingError, DielectricLayerProperties, FoodDielectricComposition, MU_0_H_PER_M,
    SPEED_OF_LIGHT_M_PER_S, attenuation_and_penetration_depth, diffuse_half_space_transmission,
};

/// An oven's metal box and the frequency its magnetron works at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReverberantOven {
    frequency_hz: f64,
    inside_m: [f64; 3],
    wall_resistivity_ohm_m: f64,
}

impl ReverberantOven {
    /// A box of `inside_m` (width, height, depth) with walls of a nonmagnetic metal of
    /// `wall_resistivity_ohm_m` (austenitic stainless steel about `7.2e-7`).
    ///
    /// # Errors
    /// [`DielectricHeatingError::InvalidInput`] on a value that is not positive and finite, or a
    /// box with a side shorter than a wavelength, whose field cannot be diffuse.
    pub fn try_new(
        frequency_hz: f64,
        inside_m: [f64; 3],
        wall_resistivity_ohm_m: f64,
    ) -> Result<Self, DielectricHeatingError> {
        let positive = |quantity, value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(DielectricHeatingError::InvalidInput { quantity, value })
            }
        };
        positive("frequency_hz", frequency_hz)?;
        positive("wall_resistivity_ohm_m", wall_resistivity_ohm_m)?;
        let wavelength_m = SPEED_OF_LIGHT_M_PER_S / frequency_hz;
        for side in inside_m {
            positive("oven inside dimension [m]", side)?;
            if side < wavelength_m {
                return Err(DielectricHeatingError::InvalidInput {
                    quantity: "oven inside dimension, shorter than one wavelength [m]",
                    value: side,
                });
            }
        }
        Ok(Self {
            frequency_hz,
            inside_m,
            wall_resistivity_ohm_m,
        })
    }

    /// Operating frequency [Hz].
    #[must_use]
    pub const fn frequency_hz(&self) -> f64 {
        self.frequency_hz
    }

    /// Wavelength in air [m].
    #[must_use]
    pub fn wavelength_m(&self) -> f64 {
        SPEED_OF_LIGHT_M_PER_S / self.frequency_hz
    }

    /// Absorption area of the six walls [m^2].
    #[must_use]
    pub fn wall_absorption_m2(&self) -> f64 {
        let [x, y, z] = self.inside_m;
        let inner_surface = 2.0 * (x * y + y * z + z * x);
        let skin_m =
            det::sqrt(self.wall_resistivity_ohm_m / (PI * self.frequency_hz * MU_0_H_PER_M));
        4.0 * PI / 3.0 * skin_m / self.wavelength_m() * inner_surface
    }

    /// Absorption area of the matched feed [m^2]: what comes back to the magnetron.
    #[must_use]
    pub fn feed_absorption_m2(&self) -> f64 {
        let wavelength_m = self.wavelength_m();
        wavelength_m * wavelength_m / (8.0 * PI)
    }

    /// Part of the source's power that a load of absorption area `load_m2` takes.
    #[must_use]
    pub fn load_share(&self, load_m2: f64) -> f64 {
        load_m2 / (load_m2 + self.wall_absorption_m2() + self.feed_absorption_m2())
    }

    /// Power the source must radiate [W] for the litre test to find `rated_w`, the test's water
    /// standing where waves reach `underside_share` as strongly from below as from above.
    ///
    /// # Errors
    /// As [`litre_test_load_m2`].
    pub fn source_w(
        &self,
        rated_w: f64,
        underside_share: f64,
    ) -> Result<f64, DielectricHeatingError> {
        let litre_m2 = litre_test_load_m2(self.frequency_hz, underside_share)?;
        Ok(rated_w / self.load_share(litre_m2))
    }

    /// Power density of the diffuse field on any face in it [W/m^2] when a source of `source_w`
    /// feeds this oven with loads of absorption area `loads_m2` in it: a face of area `A` that
    /// takes the fraction `a` of what comes in absorbs `A a` times this.
    #[must_use]
    pub fn irradiance_w_m2(&self, source_w: f64, loads_m2: f64) -> f64 {
        0.25 * source_w / (loads_m2 + self.wall_absorption_m2() + self.feed_absorption_m2())
    }
}

/// Absorption area [m^2] of a convex body of `lit_m2` of surface the waves reach and `volume_m3`,
/// by geometric optics: a ray that enters crosses the mean chord `4 V / S`, and what reaches the
/// far side is reflected back in as often as the surface returns it.
///
/// # Errors
/// [`DielectricHeatingError`] on invalid properties, or a surface or volume that is not positive.
pub fn body_absorption_m2(
    frequency_hz: f64,
    properties: DielectricLayerProperties,
    lit_m2: f64,
    volume_m3: f64,
) -> Result<f64, DielectricHeatingError> {
    for (quantity, value) in [("lit surface [m^2]", lit_m2), ("volume [m^3]", volume_m3)] {
        if !(value.is_finite() && value > 0.0) {
            return Err(DielectricHeatingError::InvalidInput { quantity, value });
        }
    }
    let enters = diffuse_half_space_transmission(frequency_hz, properties)?;
    let (_, depth_m) = attenuation_and_penetration_depth(
        frequency_hz,
        properties.eps_prime,
        properties.total_eps_double_prime(frequency_hz),
    )?;
    let crosses = det::exp(-4.0 * volume_m3 / lit_m2 / depth_m);
    // Detailed balance: per unit of diffuse power inside, 1/n^2 of `enters` leaves.
    let leaves = enters / properties.eps_prime;
    let absorbed = enters * (1.0 - crosses) / (1.0 - (1.0 - leaves) * crosses);
    Ok(0.25 * lit_m2 * absorbed)
}

/// Absorption area [m^2] of the water of IEC 60705's output test: 1 l between 10 and 20 C in a
/// glass vessel of 190 mm outside and 3 mm wall, waves reaching its underside `underside_share` as
/// strongly as its top.
///
/// # Errors
/// [`DielectricHeatingError::InvalidInput`] when `underside_share` is outside `[0, 1]`.
pub fn litre_test_load_m2(
    frequency_hz: f64,
    underside_share: f64,
) -> Result<f64, DielectricHeatingError> {
    if !(0.0..=1.0).contains(&underside_share) {
        return Err(DielectricHeatingError::InvalidInput {
            quantity: "underside_share",
            value: underside_share,
        });
    }
    const LITRE_M3: f64 = 1.0e-3;
    const INSIDE_M: f64 = 0.184;
    let face_m2 = 0.25 * PI * INSIDE_M * INSIDE_M;
    let side_m2 = 4.0 * LITRE_M3 / INSIDE_M;
    body_absorption_m2(
        frequency_hz,
        pure_water().evaluate(288.15, frequency_hz)?,
        face_m2 * (1.0 + underside_share) + side_m2,
        LITRE_M3,
    )
}

/// Water with nothing in it.
const fn pure_water() -> FoodDielectricComposition {
    FoodDielectricComposition {
        water_mass_fraction: 1.0,
        salt_mass_fraction: 0.0,
        freezing_temp_k: 273.15,
        mushy_half_width_k: 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dielectric_component::{MICROWAVE_2450_MHZ_HZ, evaluate_diffuse_dielectric_stack};

    /// Resistivity of austenitic stainless steel at 20 C [ohm m].
    const STAINLESS: f64 = 7.2e-7;

    fn water_in(litres: f64, across_m: f64) -> f64 {
        let volume = litres * 1.0e-3;
        let lit = 0.5 * PI * across_m * across_m + 4.0 * volume / across_m;
        let cold = pure_water()
            .evaluate(288.15, MICROWAVE_2450_MHZ_HZ)
            .expect("cold water");
        body_absorption_m2(MICROWAVE_2450_MHZ_HZ, cold, lit, volume).expect("water load")
    }

    /// G2: J. Housova and K. Hoke, "Microwave heating - the influence of oven and load parameters on
    /// the power absorbed in the heated load", Czech J. Food Sci. 20(3), 117-124 (2002), Figure 1:
    /// power into water over power into a litre of it, in four household ovens (values read off the
    /// figure, good to about 0.01). Nothing here is fitted. The vessel of the 0.6 to 1 l loads was
    /// 185 mm across; the beakers' widths are the paper's for 250 ml (49 to 66 mm, the widest here)
    /// and ordinary ones for the other volumes.
    #[test]
    fn small_loads_take_less_than_the_litre_as_four_ovens_measured() {
        const OVENS: [(&str, [f64; 3], [f64; 6]); 4] = [
            (
                "Moulinex 850 W",
                [0.330, 0.210, 0.343],
                [0.73, 0.88, 0.94, 0.94, 1.00, 1.00],
            ),
            (
                "Moulinex 650 W",
                [0.290, 0.175, 0.290],
                [0.84, 0.73, 0.92, 0.90, 0.99, 0.98],
            ),
            (
                "Whirlpool 900 W",
                [0.350, 0.228, 0.343],
                [0.81, 0.89, 0.92, 0.88, 1.01, 0.99],
            ),
            (
                "Samsung 650 W",
                [0.300, 0.190, 0.290],
                [0.80, 0.96, 0.91, 0.95, 1.03, 0.97],
            ),
        ];
        const LOADS: [(f64, f64); 6] = [
            (0.10, 0.050),
            (0.25, 0.066),
            (0.30, 0.077),
            (0.50, 0.086),
            (0.60, 0.185),
            (0.80, 0.185),
        ];
        let (mut worst, mut sum, mut count) = ((0.0_f64, 0.0_f64), 0.0_f64, 0.0_f64);
        for (name, inside_m, measured) in OVENS {
            let oven = ReverberantOven::try_new(MICROWAVE_2450_MHZ_HZ, inside_m, STAINLESS)
                .expect("measured oven");
            let litre = oven.load_share(water_in(1.0, 0.185));
            let mut last = 0.0;
            for ((litres, across), measured) in LOADS.into_iter().zip(measured) {
                let computed = oven.load_share(water_in(litres, across)) / litre;
                println!(
                    "case=load-share oven={name} litres={litres} computed={computed:.3} \
                     measured={measured:.2}"
                );
                let over = measured / computed - 1.0;
                worst = (worst.0.min(over), worst.1.max(over));
                sum += over;
                count += 1.0;
                assert!(computed > last, "{name}: more water must take more");
                last = computed;
            }
        }
        println!(
            "case=load-share-error least={:.3} most={:.3} mean={:.3}",
            worst.0,
            worst.1,
            sum / count
        );
        assert!(worst.0 > -0.12 && worst.1 < 0.35, "{worst:?}");
        assert!((sum / count).abs() < 0.10, "mean {}", sum / count);
    }

    /// G0: what the food, the walls and the feed take is what the source gives, and a litre of water
    /// takes the rated output.
    #[test]
    fn the_source_is_shared_out_whole_and_a_litre_takes_the_rating() {
        let oven =
            ReverberantOven::try_new(MICROWAVE_2450_MHZ_HZ, [0.368, 0.216, 0.381], STAINLESS)
                .expect("oven");
        for underside in [0.0, 0.5, 1.0] {
            let source = oven.source_w(1_000.0, underside).expect("source");
            let litre = litre_test_load_m2(MICROWAVE_2450_MHZ_HZ, underside).expect("litre");
            let i = oven.irradiance_w_m2(source, litre);
            assert!((4.0 * litre * i - 1_000.0).abs() < 1.0e-9);
            let all = 4.0 * i * (litre + oven.wall_absorption_m2() + oven.feed_absorption_m2());
            assert!((all / source - 1.0).abs() < 1.0e-12);
        }
        // An all but lossless box gives all its power to the food and the feed.
        let bright =
            ReverberantOven::try_new(MICROWAVE_2450_MHZ_HZ, [0.368, 0.216, 0.381], 1.0e-20)
                .expect("bright oven");
        assert!(bright.wall_absorption_m2() < 1.0e-9);
        assert!(oven.wall_absorption_m2() > 1.0e-5);
    }

    /// G0: a stack thick enough that nothing crosses it takes what a half space does, a thin one
    /// less, every layer's part adds up, and nothing is lost between absorbed, reflected and
    /// transmitted.
    #[test]
    fn a_thick_stack_takes_what_a_half_space_does() {
        let wet = FoodDielectricComposition {
            water_mass_fraction: 0.79,
            salt_mass_fraction: 0.011,
            freezing_temp_k: 272.0,
            mushy_half_width_k: 1.0,
        }
        .evaluate(298.15, MICROWAVE_2450_MHZ_HZ)
        .expect("potato");
        let half = diffuse_half_space_transmission(MICROWAVE_2450_MHZ_HZ, wet).expect("half space");
        let stack = |cells: usize, thickness: f64| {
            evaluate_diffuse_dielectric_stack(
                MICROWAVE_2450_MHZ_HZ,
                &vec![thickness / cells as f64; cells],
                &vec![wet; cells],
            )
            .expect("stack")
        };
        let thick = stack(48, 0.12);
        println!(
            "case=thick half={half:.4} stack={:.4} through={:.2e}",
            thick.absorbed_power_fraction, thick.transmitted_power_fraction
        );
        assert!((thick.absorbed_power_fraction / half - 1.0).abs() < 1.0e-3);
        assert!(thick.transmitted_power_fraction < 1.0e-5);
        let layers: f64 = thick.layer_absorbed_fractions.iter().sum();
        assert!((layers - thick.absorbed_power_fraction).abs() < 1.0e-10);
        // The same slab in more layers takes the same power.
        let fine = stack(64, 0.02);
        let coarse = stack(16, 0.02);
        assert!(
            (fine.absorbed_power_fraction - coarse.absorbed_power_fraction).abs() < 1.0e-9,
            "{} {}",
            fine.absorbed_power_fraction,
            coarse.absorbed_power_fraction
        );
        // Deep in the food the power falls off with the penetration depth.
        let (_, depth) = attenuation_and_penetration_depth(
            MICROWAVE_2450_MHZ_HZ,
            wet.eps_prime,
            wet.total_eps_double_prime(MICROWAVE_2450_MHZ_HZ),
        )
        .expect("depth");
        let ratio = thick.layer_absorbed_fractions[8] / thick.layer_absorbed_fractions[4];
        assert!(
            (ratio.ln() * depth / 0.01 + 1.0).abs() < 0.02,
            "{ratio} {depth}"
        );
    }

    #[test]
    fn a_box_smaller_than_a_wave_and_a_share_above_one_are_refused() {
        assert!(
            ReverberantOven::try_new(MICROWAVE_2450_MHZ_HZ, [0.05, 0.2, 0.3], STAINLESS).is_err()
        );
        assert!(ReverberantOven::try_new(f64::NAN, [0.3, 0.2, 0.3], STAINLESS).is_err());
        assert!(litre_test_load_m2(MICROWAVE_2450_MHZ_HZ, 1.2).is_err());
    }
}
