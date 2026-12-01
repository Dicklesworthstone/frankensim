//! Axial Strang splitting of the local Bessel wave law and the quadratic flux.

use super::{BurgersStation, admit, bad};
use crate::{Duct, DuctError, WallDiffusionInputs, bessel_wave_from_inputs};
use core::f64::consts::TAU;
use fs_fft::{C64, Fft, RealFft};
use fs_material::gas::GasState;
use fs_math::det;

#[cfg(test)]
mod tests;

const MAX_SAMPLE_STEPS: usize = 64 * 1024 * 1024;
const NONLINEAR_CFL: f64 = 0.5;

/// Periodic, one-way Bessel wall-loss diagnostic.
#[derive(Debug, Clone, PartialEq)]
pub struct BesselBurgersTrace {
    /// Rate of inlet and station samples [Hz].
    pub sample_rate_hz: f64,
    /// Accepted axial steps, including steps clipped at stations or joins.
    pub axial_steps: usize,
    /// Results in the requested station order.
    pub stations: Vec<BurgersStation>,
}

/// Propagate one period of inlet pressure with local Bessel wall losses.
///
/// The inlet length must be a power of two. The output is sampled in retarded
/// time. Each axial step uses the local Bessel wavenumber at the midpoint for
/// both linear half steps. The nonlinear step integrates the quadratic flux
/// in the radius-weighted pressure with the analytic cone exposure.
/// The DC coefficient is conserved. The input Nyquist cosine is split between
/// its positive and negative frequencies before either can acquire a phase.
///
/// As in the lossless diagnostic, this is a progressive plane-wave model.
/// Refine the input sampling to resolve the attenuated nonlinear harmonics.
///
/// # Errors
/// Refuses unsupported geometry, unrepresentable clocks or wall coefficients,
/// excess work, a nonlinear step beyond its spectral CFL bound, or cancellation.
pub fn march_bessel(
    duct: &Duct,
    gas: &GasState,
    inlet_pa: &[f64],
    sample_rate_hz: f64,
    stations_m: &[f64],
    max_axial_step_m: f64,
    mut cancelled: impl FnMut() -> bool,
) -> Result<BesselBurgersTrace, DuctError> {
    let bore = admit(duct, gas, inlet_pa, sample_rate_hz, stations_m)?;
    let n = inlet_pa.len();
    if !n.is_power_of_two() {
        return Err(bad(
            "Bessel Burgers inlet sample count must be a power of two",
        ));
    }
    if !(max_axial_step_m.is_finite() && max_axial_step_m > 0.0) {
        return Err(bad(
            "Bessel Burgers maximum axial step must be finite and positive",
        ));
    }
    let omega = TAU * (sample_rate_hz / n as f64);
    let peak = inlet_pa.iter().map(|p| p.abs()).fold(0.0, f64::max);
    let nonlinear_per_m =
        0.5 * (gas.gamma + 1.0) * (peak / (gas.density * gas.sound_speed.powi(3))) * omega;
    if !omega.is_finite() || omega <= 0.0 || !nonlinear_per_m.is_finite() {
        return Err(bad(
            "Bessel Burgers angular or nonlinear clock is unrepresentable",
        ));
    }
    let divisor = if peak > 0.0 { peak } else { 1.0 };
    let inlet: Vec<_> = inlet_pa.iter().map(|&p| p / divisor).collect();
    let mut field = SplitField::new(&inlet);
    let mut wall = BesselHalf {
        gas: WallDiffusionInputs::from_gas(gas),
        omega,
        key: None,
        factors: vec![C64::new(1.0, 0.0); n / 2 + 1],
    };
    let mut distance = 0.0;
    let mut piece_index = 0;
    let mut axial_steps = 0;
    let mut budget = MAX_SAMPLE_STEPS;
    let mut stations = Vec::with_capacity(stations_m.len());
    for &station in stations_m {
        if cancelled() {
            return Err(DuctError::Cancelled {
                completed_steps: axial_steps,
            });
        }
        while distance < station {
            if distance == bore.pieces[piece_index].end {
                piece_index += 1;
            }
            let piece = &bore.pieces[piece_index];
            let end = station.min(piece.end);
            let width = end - distance;
            let count = (width / max_axial_step_m).ceil().max(1.0) as usize;
            budget = budget
                .checked_sub(count.saturating_mul(n))
                .ok_or(bad("Bessel Burgers axial sample-step work limit exceeded"))?;
            let step = width / count as f64;
            for i in 0..count {
                if cancelled() {
                    return Err(DuctError::Cancelled {
                        completed_steps: axial_steps,
                    });
                }
                let left = (i as f64).mul_add(step, distance);
                let right = if i + 1 == count {
                    end
                } else {
                    ((i + 1) as f64).mul_add(step, distance)
                };
                if right <= left {
                    return Err(bad("Bessel Burgers axial interval is unrepresentable"));
                }
                let radius = piece.radius_at(f64::midpoint(left, right));
                // Keep the constant-radius step on one cached clock.
                let dx = if piece.left_radius == piece.right_radius {
                    step
                } else {
                    right - left
                };
                let exposure = if piece.left_radius == piece.right_radius {
                    dx * (bore.inlet_radius / radius)
                } else {
                    piece.exposure_between(left, right, bore.inlet_radius)
                };
                let half = wall.factors(radius, dx, gas.sound_speed)?;
                field.advance(half, nonlinear_per_m * exposure)?;
                axial_steps += 1;
            }
            distance = end;
        }
        let radius = bore.pieces[piece_index].radius_at(station);
        let pressure_pa = if station == 0.0 {
            inlet_pa.to_vec()
        } else {
            field.samples(peak * (bore.inlet_radius / radius))
        };
        let linear_delay_s = station / gas.sound_speed;
        if !linear_delay_s.is_finite() || pressure_pa.iter().any(|p| !p.is_finite()) {
            return Err(bad(
                "Bessel Burgers station pressure or delay is unrepresentable",
            ));
        }
        stations.push(BurgersStation {
            distance_m: station,
            linear_delay_s,
            pressure_pa,
        });
    }
    Ok(BesselBurgersTrace {
        sample_rate_hz,
        axial_steps,
        stations,
    })
}

struct BesselHalf {
    gas: WallDiffusionInputs,
    omega: f64,
    key: Option<(u64, u64)>,
    factors: Vec<C64>,
}

impl BesselHalf {
    fn factors(&mut self, radius: f64, dx: f64, sound: f64) -> Result<&[C64], DuctError> {
        let key = (radius.to_bits(), dx.to_bits());
        if self.key != Some(key) {
            for (i, factor) in self.factors.iter_mut().enumerate().skip(1) {
                let omega = i as f64 * self.omega;
                let k = bessel_wave_from_inputs(&self.gas, radius, omega)?.wavenumber;
                let phase = -0.5 * dx * (k.re - omega / sound);
                let log_gain = -0.5 * dx * k.im;
                if !phase.is_finite() || log_gain.is_nan() || log_gain > 0.0 {
                    return Err(bad(
                        "Bessel Burgers requires finite phase and non-growing wall modes",
                    ));
                }
                let gain = det::exp(log_gain);
                *factor = C64::new(gain * det::cos(phase), gain * det::sin(phase));
            }
            self.key = Some(key);
        }
        Ok(&self.factors)
    }
}

struct SplitField {
    plan: Fft,
    values: Vec<C64>,
    scratch: Vec<C64>,
    modes: Vec<C64>,
    trial: Vec<C64>,
    increment: Vec<C64>,
}

impl SplitField {
    fn new(inlet: &[f64]) -> Self {
        let n = inlet.len();
        let mut modes = RealFft::new(n).forward(inlet);
        let inv_n = 1.0 / n as f64;
        for mode in &mut modes {
            *mode = C64::new(mode.re * inv_n, mode.im * inv_n);
        }
        modes[0].im = 0.0;
        modes[n / 2] = C64::new(0.5 * modes[n / 2].re, 0.0);
        let padded = 2 * n;
        Self {
            plan: Fft::new(padded),
            values: vec![C64::default(); padded],
            scratch: vec![C64::default(); padded],
            trial: modes.clone(),
            increment: vec![C64::default(); modes.len()],
            modes,
        }
    }

    fn advance(&mut self, half: &[C64], clock: f64) -> Result<(), DuctError> {
        if !clock.is_finite() {
            return Err(bad("Bessel Burgers nonlinear step is unrepresentable"));
        }
        apply_half(&mut self.modes, half);
        if clock != 0.0 {
            self.nonlinear(clock)?;
        }
        apply_half(&mut self.modes, half);
        Ok(())
    }

    fn nonlinear(&mut self, clock: f64) -> Result<(), DuctError> {
        self.increment.fill(C64::default());
        let inv_n = 1.0 / self.values.len() as f64;
        let max_mode = (self.modes.len() - 1) as f64;
        for (stage, (weight, next)) in [
            (1.0 / 6.0, 0.5),
            (1.0 / 3.0, 0.5),
            (1.0 / 3.0, 1.0),
            (1.0 / 6.0, 0.0),
        ]
        .into_iter()
        .enumerate()
        {
            let input = if stage == 0 { &self.modes } else { &self.trial };
            reconstruct(&self.plan, &mut self.values, &mut self.scratch, input);
            let peak = self.values.iter().map(|v| v.re.abs()).fold(0.0, f64::max);
            if clock.abs() * max_mode * peak > NONLINEAR_CFL {
                return Err(bad(
                    "Bessel Burgers axial step exceeds the nonlinear spectral CFL bound",
                ));
            }
            for value in &mut self.values {
                *value = C64::new(0.5 * value.re * value.re, 0.0);
            }
            self.plan.forward(&mut self.values, &mut self.scratch);
            // The quadratic flux occupies at most twice the retained band.
            // Padding prevents its wrapped modes from entering that band.
            for i in 1..self.modes.len() {
                let gain = clock * i as f64 * inv_n;
                let flux = self.values[i];
                let re = -gain * flux.im;
                let im = gain * flux.re;
                let sum = &mut self.increment[i];
                *sum = C64::new(re.mul_add(weight, sum.re), im.mul_add(weight, sum.im));
                let mode = self.modes[i];
                self.trial[i] = C64::new(re.mul_add(next, mode.re), im.mul_add(next, mode.im));
            }
        }
        for (mode, sum) in self.modes.iter_mut().zip(&self.increment).skip(1) {
            *mode = C64::new(mode.re + sum.re, mode.im + sum.im);
            if !mode.re.is_finite() || !mode.im.is_finite() {
                return Err(bad("Bessel Burgers nonlinear mode is unrepresentable"));
            }
        }
        Ok(())
    }

    fn samples(&mut self, pressure_scale: f64) -> Vec<f64> {
        reconstruct(&self.plan, &mut self.values, &mut self.scratch, &self.modes);
        self.values
            .iter()
            .step_by(2)
            .map(|v| pressure_scale * v.re)
            .collect()
    }
}

fn apply_half(modes: &mut [C64], factors: &[C64]) {
    for (mode, factor) in modes.iter_mut().zip(factors).skip(1) {
        *mode = C64::new(
            mode.re.mul_add(factor.re, -(mode.im * factor.im)),
            mode.re.mul_add(factor.im, mode.im * factor.re),
        );
    }
}

fn reconstruct(plan: &Fft, values: &mut [C64], scratch: &mut [C64], modes: &[C64]) {
    let padded = values.len();
    let scale = padded as f64;
    values.fill(C64::default());
    values[0] = C64::new(scale * modes[0].re, 0.0);
    for (i, mode) in modes.iter().enumerate().skip(1) {
        let value = C64::new(scale * mode.re, scale * mode.im);
        values[i] = value;
        values[padded - i] = value.conj();
    }
    plan.inverse(values, scratch);
}
