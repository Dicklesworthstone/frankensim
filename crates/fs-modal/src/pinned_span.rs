//! Uniform Euler–Bernoulli span between simple supports, in SI units.
//! The linear law is shared with the nonlinear Galerkin solver. The
//! transverse projections also apply to a wire strain gauge, a tensioned
//! conveyor belt or a beam with a finite area of sliding contact.
use core::f64::consts::PI;

/// Linear angular frequency [rad/s] of pinned sine mode `k` (1-based).
///
/// Uses the same Euler–Bernoulli dispersion as
/// [`prestressed_beam_omega_at_wavenumber`], with `κ = k π/L`.
/// Zero tension retains the pure bending spectrum; `ei == 0` gives the
/// flexible taut-string limit. Negative tension retains the linear Euler
/// compression boundary: zero stiffness gives zero frequency, and an unstable
/// mode gives NaN. Invalid geometry or data also returns NaN.
#[must_use]
pub fn prestressed_beam_omega(
    length: f64,
    tension: f64,
    lin_density: f64,
    ei: f64,
    k: usize,
) -> f64 {
    if !length.is_finite() || length <= 0.0 || k == 0 {
        return f64::NAN;
    }
    prestressed_beam_omega_at_wavenumber(
        k as f64 * core::f64::consts::PI / length,
        tension,
        lin_density,
        ei,
    )
}

/// Euler–Bernoulli angular frequency [rad/s] at spatial wavenumber `κ` [rad/m].
///
/// `ω² = (T κ² + EI κ⁴)/μ`, directly from
/// `μ u_tt = T u_xx - EI u_xxxx`. The caller owns boundary conditions and
/// selects its spatial spectrum; this function does not infer support types.
/// It is shared by pinned strings and the moving-end Galerkin reduction.
///
/// Combining the tension and bending frequencies with a scaled norm avoids
/// dividing by tension or squaring large frequencies. Thus the zero-tension
/// beam and small-stiffness string limits remain continuous. Compressed modes
/// retain the signed stiffness sum and the linear Euler threshold. Invalid
/// geometry, density or bending stiffness and nonfinite inputs return NaN;
/// unrepresentable arithmetic is not clamped. Both restoring terms may be zero.
///
/// This slender, small-slope model omits rotary inertia and transverse shear:
/// its formal high-wavenumber speeds are not a broadband material-speed claim.
/// The linear compression limit does not model postbuckling or nonlinear stability.
/// See Ducceschi and Bilbao, JASA 140 (2016), doi:10.1121/1.4962553.
#[must_use]
pub fn prestressed_beam_omega_at_wavenumber(
    wave_number: f64,
    tension: f64,
    lin_density: f64,
    ei: f64,
) -> f64 {
    if !wave_number.is_finite()
        || wave_number < 0.0
        || !tension.is_finite()
        || !lin_density.is_finite()
        || lin_density <= 0.0
        || !ei.is_finite()
        || ei < 0.0
    {
        return f64::NAN;
    }
    if wave_number == 0.0 {
        return 0.0;
    }
    if tension < 0.0 {
        let modal_load = if ei == 0.0 {
            tension
        } else {
            tension + (ei * wave_number) * wave_number
        };
        return wave_number * (f64::sqrt(modal_load) / f64::sqrt(lin_density));
    }
    // Separate square roots avoid overflowing T/μ or EI/μ while their
    // square roots are still representable.
    let root_mass = f64::sqrt(lin_density);
    let omega_tension = wave_number * (f64::sqrt(tension) / root_mass);
    if ei == 0.0 {
        return omega_tension;
    }
    let omega_bending = wave_number * (wave_number * (f64::sqrt(ei) / root_mass));
    let scale = omega_tension.max(omega_bending);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let ratio = omega_tension.min(omega_bending) / scale;
    scale * f64::sqrt(1.0 + ratio * ratio)
}

/// Uniform beam with axial preload (positive in tension).
#[derive(Clone, Copy, Debug)]
pub struct PinnedSpan {
    pub length_m: f64,
    pub line_mass_kg_m: f64,
    pub preload_n: f64,
    pub rigidity_n_m2: f64,
}

/// A mass-normalized sine mode. Both supports may move transversely.
#[derive(Clone, Copy, Debug)]
pub struct PinnedMode {
    pub k: f64,
    pub omega: f64,
    pub restoring_n: f64,
    scale: f64,
    mass: f64,
    participation: f64,
    parity: f64,
}

impl PinnedSpan {
    /// Displacement row for a point on a fixed span, in mode order.
    /// Its transpose applies a concentrated load. Evaluate the phase
    /// in station coordinates before dividing by length. A support carries
    /// its load directly, with no residual from sin(nπ) roundoff.
    #[must_use]
    pub fn point_row(self, station_m: f64, count: usize) -> Option<Vec<f64>> {
        if count == 0 || !(0.0..=self.length_m).contains(&station_m) {
            return None;
        }
        (1..=count)
            .map(|n| {
                let mode = self.mode(n)?;
                if station_m == 0. || station_m == self.length_m {
                    return Some(0.);
                }
                let value = mode.scale * (PI * n as f64 * station_m / self.length_m).sin();
                value.is_finite().then_some(value)
            })
            .collect()
    }

    /// Return a stable, nonzero mode. The direct evaluation keeps normal
    /// loads in force units for the loss law. Refuse a mode whose reaction
    /// cannot be represented, even when its frequency alone is resolvable.
    pub fn mode(self, order: usize) -> Option<PinnedMode> {
        let Self {
            length_m,
            line_mass_kg_m,
            preload_n,
            rigidity_n_m2,
        } = self;
        if !(length_m > 0. && line_mass_kg_m > 0. && rigidity_n_m2 >= 0. && order > 0) {
            return None;
        }
        let k = order as f64 * PI / length_m;
        let restoring_n = preload_n + rigidity_n_m2 * k * k;
        // For pure bending evaluate the material factor independently
        // of the order, as in the simply supported beam solution.
        let omega = if preload_n == 0. {
            k * k * (rigidity_n_m2 / line_mass_kg_m).sqrt()
        } else {
            k * (restoring_n / line_mass_kg_m).sqrt()
        };
        let mass = line_mass_kg_m * length_m;
        let scale = (2. / mass).sqrt();
        let participation = line_mass_kg_m * scale;
        let parity = if order % 2 == 1 { 1. } else { -1. };
        [
            k,
            omega,
            restoring_n,
            mass,
            scale,
            participation,
            participation * omega / k,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
        .then_some(PinnedMode {
            k,
            omega,
            restoring_n,
            scale,
            mass,
            participation,
            parity,
        })
    }
}

impl PinnedMode {
    /// Point observation and conjugate force projection at station x.
    pub fn shape(self, x_m: f64) -> f64 {
        self.scale * (self.k * x_m).sin()
    }

    /// Mass inner products with the two affine support lifts.
    pub fn support_lifts(self) -> [f64; 2] {
        [
            self.participation / self.k,
            self.parity * self.participation / self.k,
        ]
    }

    /// Right reaction per unit energy-coordinate displacement (omega*q).
    pub fn end_reaction(self) -> f64 {
        self.participation * self.omega / self.k * self.parity
    }

    /// Mean squared shape over a uniform contact fully inside the span.
    /// A point contact is the zero-width limit. At a node the finite
    /// footprint can still dissipate energy.
    pub fn mean_square(self, x_m: f64, width_m: f64) -> f64 {
        let width = self.k * width_m;
        if width.abs() < 1e-3 {
            // 1 - sinc(width) without cancellation close to a node.
            let z = width * width;
            let delta = z * (1. / 6. - z * (1. / 120. - z / 5040.));
            return (2. * (self.k * x_m).sin().powi(2) * (1. - delta) + delta) / self.mass;
        }
        (1. - (2. * self.k * x_m).cos() * width.sin() / width) / self.mass
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_travelling_belt_support_and_pressure_foot() {
        let belt = PinnedSpan {
            length_m: 4.,
            line_mass_kg_m: 2.,
            preload_n: 200.,
            rigidity_n_m2: 0.,
        };
        let cells = 4096;
        for n in 1..=6 {
            let m = belt.mode(n).unwrap();
            assert!((m.omega - 10. * n as f64 * PI / 4.).abs() < 1e-13);
            let [a, b] = m.support_lifts();
            assert!((m.end_reaction() - b * m.omega).abs() < 1e-13);
            let mut integrals = [0.; 3];
            for i in 0..cells {
                let u = (i as f64 + 0.5) / f64::from(cells);
                let v = m.shape(4. * u);
                integrals[0] += 8. * v * (1. - u);
                integrals[1] += 8. * v * u;
                integrals[2] += m.shape(1.7 + 0.6 * u).powi(2);
            }
            for (sum, target) in integrals.into_iter().zip([a, b, m.mean_square(2., 0.6)]) {
                assert!((sum / f64::from(cells) - target).abs() < 2e-7);
            }
            assert!((m.mean_square(1., 0.) - m.shape(1.).powi(2)).abs() < 1e-15);
            assert!(m.mean_square(0., 1e-12) > 0.);
        }
        assert!(belt.mode(0).is_none());
        assert!(
            PinnedSpan {
                preload_n: -1.,
                ..belt
            }
            .mode(1)
            .is_none()
        );
        assert!(
            PinnedSpan {
                length_m: 1e-110,
                line_mass_kg_m: 1e100,
                preload_n: 1e300,
                ..belt
            }
            .mode(1)
            .is_none()
        );
    }
}
