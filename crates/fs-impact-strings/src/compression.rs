//! Turn stationary whole-face compression data into a stress law for
//! independent contact sites. Examples include padded package stops,
//! sliding-door bumpers and drop-test anvils. The site forces sum to the
//! measured force under uniform compression, irrespective of subdivision.
use fs_material::{WoolFelt, visco::GeneralizedMaxwell};
use fs_math::det;

/// Samples in increasing station order, each with the normal force [N]
/// at a shared reference indentation and the loading exponent.
#[derive(Clone, Copy, Debug)]
pub struct CompressionSeries {
    pub samples: &'static [(u8, f64, f64)],
    pub indentation_m: f64,
    pub crush_fraction: f64,
    pub unload_excess: f64,
    pub densification_strain: f64,
}

impl CompressionSeries {
    /// Log force interpolation is independent of the chosen indentation
    /// unit when the exponents differ between neighbouring specimens.
    pub fn material(
        &self,
        station: u8,
        thickness_m: f64,
        face_m2: f64,
    ) -> Result<(WoolFelt, GeneralizedMaxwell), String> {
        let knots = self.samples;
        if knots.is_empty()
            || knots.windows(2).any(|k| k[0].0 >= k[1].0)
            || knots.iter().any(|&(_, f, p)| !f.is_finite() || f <= 0.0 || !p.is_finite() || p <= 1.0)
            || ![self.indentation_m, thickness_m, face_m2].iter().all(|x| x.is_finite() && *x > 0.0)
        {
            return Err("invalid compression samples or facing dimensions".into());
        }
        let j = knots.partition_point(|k| k.0 < station);
        let (lo, f, p) = knots[j.saturating_sub(1)];
        let (hi, g, q) = knots[j.min(knots.len() - 1)];
        let (force, exponent) = if lo == hi {
            (f, p)
        } else if station == hi {
            (g, q)
        } else {
            let s = f64::from(station - lo) / f64::from(hi - lo);
            (f * det::pow(g / f, s), p + s * (q - p))
        };
        let strain = self.indentation_m / thickness_m;
        let stress = force / face_m2;
        let law = WoolFelt::new(
            stress,
            strain,
            exponent,
            exponent + self.unload_excess,
            self.crush_fraction,
            self.densification_strain,
        ).map_err(|e| e.to_string())?;
        let elastic = GeneralizedMaxwell::new(exponent * stress / strain, vec![])
            .map_err(|e| e.to_string())?;
        Ok((law, elastic))
    }
}
