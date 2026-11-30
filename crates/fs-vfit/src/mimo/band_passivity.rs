//! Outward enclosures of delayed multiport impedance on a finite band.

use super::DelayedMimoModel;
use crate::{model::PoleTerm, passivity::PassivityError};
use fs_ivl::Interval;

const MAX_INTERVALS: usize = 65_536;
type ComplexInterval = [Interval; 2];

/// Outcome for the continuous Hermitian part over the requested band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MimoBandVerdict {
    /// Every frequency in the band has a strictly positive Hermitian part.
    Certified,
    /// An outward enclosure proves a negative direction at this frequency.
    Violated {
        /// Angular frequency of the proved violation.
        omega_rad_s: f64,
    },
    /// The proof budget or binary64 frequency resolution was exhausted.
    Unresolved {
        /// An interval still needing proof.
        interval_rad_s: [f64; 2],
    },
}

/// Finite-band passivity proof for the coefficients as stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MimoBandPassivity {
    /// Proof outcome over the declared band.
    pub verdict: MimoBandVerdict,
    /// Frequency intervals evaluated, excluding at most one point check per interval.
    pub checked_intervals: usize,
}

/// Bound the restored delayed impedance by its midpoint value and a
/// derivative enclosure over each interval, then enclose its Hermitian
/// Schur pivots. A strictly positive pivot sequence proves positive
/// definiteness across that interval.
/// The phase enclosure uses the declared `fs-ivl` trigonometric error bounds.
///
/// The proof applies to the continuous impedance on `band_rad_s`. Marginally
/// semidefinite bands can exhaust the budget. The sampled hold law and the
/// response outside the supplied band require distinct evidence.
///
/// # Errors
/// Refuses invalid bands or budgets, non-finite or malformed coefficients,
/// and unstable poles. The interval allowance is at most 65,536, with at most
/// 128 ports and 256 stored pole terms.
pub fn certify_delayed_mimo_band_passivity(
    delayed: &DelayedMimoModel,
    band_rad_s: [f64; 2],
    max_intervals: usize,
) -> Result<MimoBandPassivity, PassivityError> {
    validate(delayed, band_rad_s, max_intervals)?;
    let n = delayed.model.ports;
    let reciprocal = exact_reciprocity(delayed);
    let zero = [Interval::point(0.0); 2];
    let mut matrix = vec![zero; n * n];
    let mut midpoint_matrix = vec![zero; n * n];
    let mut derivative = vec![zero; n * n];
    let mut pending = vec![band_rad_s];
    let mut checked_intervals = 0;
    while let Some(interval_rad_s) = pending.pop() {
        if checked_intervals == max_intervals {
            return Ok(MimoBandPassivity {
                verdict: MimoBandVerdict::Unresolved { interval_rad_s },
                checked_intervals,
            });
        }
        checked_intervals += 1;
        let [lo, hi] = interval_rad_s;
        let midpoint = lo.midpoint(hi);
        let omega = Interval::new(lo, hi);
        let center = Interval::point(midpoint);
        evaluate(delayed, center, &mut midpoint_matrix, &mut []);
        evaluate(delayed, omega, &mut matrix, &mut derivative);
        let offset = omega - center;
        for ((entry, point), gradient) in matrix.iter_mut().zip(&midpoint_matrix).zip(&derivative) {
            for i in 0..2 {
                let centered = point[i] + offset * gradient[i];
                entry[i] = entry[i].intersect(centered).unwrap_or(entry[i]);
            }
        }
        let enclosure = classify(n, reciprocal, &mut matrix);
        if enclosure == Some(true) {
            continue;
        }
        if enclosure == Some(false) || classify(n, reciprocal, &mut midpoint_matrix) == Some(false)
        {
            return Ok(MimoBandPassivity {
                verdict: MimoBandVerdict::Violated {
                    omega_rad_s: midpoint,
                },
                checked_intervals,
            });
        }
        if midpoint == lo || midpoint == hi {
            return Ok(MimoBandPassivity {
                verdict: MimoBandVerdict::Unresolved { interval_rad_s },
                checked_intervals,
            });
        }
        pending.push([midpoint, hi]);
        pending.push([lo, midpoint]);
    }
    Ok(MimoBandPassivity {
        verdict: MimoBandVerdict::Certified,
        checked_intervals,
    })
}

fn validate(
    delayed: &DelayedMimoModel,
    [lo, hi]: [f64; 2],
    max_intervals: usize,
) -> Result<(), PassivityError> {
    if !lo.is_finite()
        || !hi.is_finite()
        || lo < 0.0
        || lo >= hi
        || !(1..=MAX_INTERVALS).contains(&max_intervals)
    {
        return Err(PassivityError::InvalidModel {
            what: "delayed MIMO band or enclosure budget",
        });
    }
    validate_delayed_model(delayed)
}

pub(super) fn validate_delayed_model(delayed: &DelayedMimoModel) -> Result<(), PassivityError> {
    let model = &delayed.model;
    let n = model.ports;
    if !(1..=128).contains(&n) || model.poles.len() > 256 {
        return Err(PassivityError::InvalidModel {
            what: "delayed MIMO model dimension exceeds the supported limit",
        });
    }
    let entries = n * n;
    if delayed.delays.len() != entries
        || model.d.len() != entries
        || model.e.len() != entries
        || model.residues.len() != model.poles.len()
        || delayed.delays.iter().any(|&t| !t.is_finite() || t < 0.0)
        || model.d.iter().chain(&model.e).any(|x| !x.is_finite())
        || model.poles.iter().zip(&model.residues).any(|(term, r)| {
            r.len() != entries
                || r.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
                || match *term {
                    PoleTerm::Real { pole, .. } => !pole.is_finite(),
                    PoleTerm::Pair { pole, .. } => {
                        !pole.re.is_finite() || !pole.im.is_finite() || pole.im <= 0.0
                    }
                }
        })
    {
        return Err(PassivityError::InvalidModel {
            what: "delayed MIMO matrix shapes or finite coefficients",
        });
    }
    if !model.is_stable() {
        return Err(PassivityError::Unstable);
    }
    Ok(())
}

pub(super) fn exact_reciprocity(delayed: &DelayedMimoModel) -> bool {
    let model = &delayed.model;
    let n = model.ports;
    model.reciprocal
        && (0..n).all(|row| {
            (0..row).all(|col| {
                let i = row * n + col;
                let j = col * n + row;
                delayed.delays[i] == delayed.delays[j]
                    && model.d[i] == model.d[j]
                    && model.e[i] == model.e[j]
                    && model.residues.iter().all(|r| r[i] == r[j])
            })
        })
}

fn square(value: Interval) -> Interval {
    let magnitude = value.abs();
    let product = magnitude * magnitude;
    Interval::new(product.lo().max(0.0), product.hi())
}

fn mul([a, b]: ComplexInterval, [c, d]: ComplexInterval) -> ComplexInterval {
    [a * c - b * d, a * d + b * c]
}

fn add([a, b]: ComplexInterval, [c, d]: ComplexInterval) -> ComplexInterval {
    [a + c, b + d]
}

fn pole_inverse(omega: Interval, real: f64, imag: f64) -> ComplexInterval {
    let re = Interval::point(-real);
    let im = omega - Interval::point(imag);
    let norm_squared = square(re) + square(im);
    [re / norm_squared, -im / norm_squared]
}

// d/dω [1/(iω - p)] = -i/(iω - p)^2.
fn inverse_derivative([re, im]: ComplexInterval) -> ComplexInterval {
    [Interval::point(2.0) * re * im, square(im) - square(re)]
}

fn evaluate(
    delayed: &DelayedMimoModel,
    omega: Interval,
    matrix: &mut [ComplexInterval],
    derivative: &mut [ComplexInterval],
) {
    let model = &delayed.model;
    let zero = Interval::point(0.0);
    for (i, entry) in matrix.iter_mut().enumerate() {
        let slope = Interval::point(model.e[i]);
        *entry = [
            Interval::point(model.d[i]),
            if model.e[i] == 0.0 {
                zero
            } else {
                omega * slope
            },
        ];
        if let Some(gradient) = derivative.get_mut(i) {
            *gradient = [zero, slope];
        }
    }
    for (term, residues) in model.poles.iter().zip(&model.residues) {
        match *term {
            PoleTerm::Real { pole, .. } => {
                let inverse = pole_inverse(omega, pole, 0.0);
                let [re, im] = inverse;
                let [dre, dim] = inverse_derivative(inverse);
                for (i, (entry, r)) in matrix.iter_mut().zip(residues).enumerate() {
                    if r.re != 0.0 {
                        let a = Interval::point(r.re);
                        *entry = add(*entry, [re * a, im * a]);
                        if let Some(gradient) = derivative.get_mut(i) {
                            *gradient = add(*gradient, [dre * a, dim * a]);
                        }
                    }
                }
            }
            PoleTerm::Pair { pole, .. } => {
                let positive = pole_inverse(omega, pole.re, pole.im);
                let negative = pole_inverse(omega, pole.re, -pole.im);
                let d_positive = inverse_derivative(positive);
                let d_negative = inverse_derivative(negative);
                for (i, (entry, r)) in matrix.iter_mut().zip(residues).enumerate() {
                    if r.re != 0.0 || r.im != 0.0 {
                        let [a, b] = [Interval::point(r.re), Interval::point(r.im)];
                        *entry = add(*entry, add(mul([a, b], positive), mul([a, -b], negative)));
                        if let Some(gradient) = derivative.get_mut(i) {
                            let pair = add(mul([a, b], d_positive), mul([a, -b], d_negative));
                            *gradient = add(*gradient, pair);
                        }
                    }
                }
            }
        }
    }
    for (i, (entry, &delay)) in matrix.iter_mut().zip(&delayed.delays).enumerate() {
        if delay != 0.0 {
            let delay = Interval::point(delay);
            let phase = omega * delay;
            let rotation = [phase.cos(), -phase.sin()];
            if let Some(gradient) = derivative.get_mut(i) {
                // d/dω [exp(-iωτ) Z] = exp(-iωτ) [Z' - iτ Z].
                let [re, im] = *entry;
                *gradient = mul(rotation, add(*gradient, [delay * im, -delay * re]));
            }
            *entry = mul(rotation, *entry);
        }
    }
}

fn classify(n: usize, reciprocal: bool, matrix: &mut [ComplexInterval]) -> Option<bool> {
    let zero = Interval::point(0.0);
    let two = Interval::point(2.0);
    // Keep only the lower triangle of Z + Z^H. Its diagonal is real.
    for row in 0..n {
        let diagonal = row * n + row;
        matrix[diagonal] = [matrix[diagonal][0] * two, zero];
        for col in 0..row {
            let i = row * n + col;
            let [re, im] = matrix[col * n + row];
            matrix[i] = if reciprocal {
                [matrix[i][0] * two, zero]
            } else {
                [matrix[i][0] + re, matrix[i][1] - im]
            };
        }
    }
    for k in 0..n {
        let pivot = matrix[k * n + k][0];
        if pivot.hi() < 0.0 {
            return Some(false);
        }
        if pivot.lo() <= 0.0 || !pivot.hi().is_finite() {
            return None;
        }
        for row in (k + 1)..n {
            let [re, im] = matrix[row * n + k];
            let diagonal = row * n + row;
            matrix[diagonal][0] = matrix[diagonal][0] - (square(re) + square(im)) / pivot;
            for col in (k + 1)..row {
                let [other_re, other_im] = matrix[col * n + k];
                let [real, imag] = mul([re, im], [other_re, -other_im]);
                let entry = &mut matrix[row * n + col];
                entry[0] = entry[0] - real / pivot;
                entry[1] = entry[1] - imag / pivot;
            }
        }
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mimo::MimoModel;
    use fs_math::c64::C64;

    fn two_ports() -> DelayedMimoModel {
        DelayedMimoModel {
            delays: vec![0.0, 1e-4, 1e-4, 0.0],
            model: MimoModel {
                ports: 2,
                poles: Vec::new(),
                residues: Vec::new(),
                d: vec![1.0, 0.2, 0.2, 1.0],
                e: vec![0.0; 4],
                reciprocal: true,
            },
        }
    }

    #[test]
    fn delayed_band_enclosure_covers_a_strictly_passive_model() {
        let model = two_ports();
        let checked = certify_delayed_mimo_band_passivity(&model, [0.0, 20_000.0], 1).unwrap();
        assert_eq!(checked.verdict, MimoBandVerdict::Certified);
        assert_eq!(checked.checked_intervals, 1);
        assert_eq!(
            checked,
            certify_delayed_mimo_band_passivity(&model, [0.0, 20_000.0], 1).unwrap()
        );
    }

    #[test]
    fn delayed_band_enclosure_finds_a_negative_direction_between_samples() {
        let mut model = two_ports();
        let center = 101.25;
        let pole = C64::new(-0.001, center);
        model.model.poles.push(PoleTerm::Pair {
            pole,
            residue: C64::ZERO,
        });
        let mutual = C64::from_re(0.002);
        model
            .model
            .residues
            .push(vec![C64::ZERO, mutual, mutual, C64::ZERO]);
        for sample in [100.0, 101.0, 101.5, 102.0] {
            let z = model.eval_iw(sample);
            assert!(z[0].re > z[1].re.abs());
        }
        let checked = certify_delayed_mimo_band_passivity(&model, [100.0, 102.0], 128).unwrap();
        assert_eq!(
            checked.verdict,
            MimoBandVerdict::Violated {
                omega_rad_s: center
            }
        );
    }

    #[test]
    fn delayed_band_enclosure_checks_the_coefficients_before_using_reciprocity() {
        let mut model = two_ports();
        model.model.d[1] = 2.2;
        model.model.d[2] = 0.1;
        let report = certify_delayed_mimo_band_passivity(&model, [0.0, 1.0], 1).unwrap();
        assert_eq!(
            report.verdict,
            MimoBandVerdict::Violated { omega_rad_s: 0.5 }
        );
    }

    #[test]
    fn delayed_band_enclosure_never_promotes_an_exhausted_or_invalid_check() {
        let mut model = two_ports();
        model.model.d.fill(0.0);
        let report = certify_delayed_mimo_band_passivity(&model, [0.0, 1.0], 1).unwrap();
        assert_eq!(report.checked_intervals, 1);
        assert_eq!(
            report.verdict,
            MimoBandVerdict::Unresolved {
                interval_rad_s: [0.0, 0.5]
            }
        );
        assert!(
            certify_delayed_mimo_band_passivity(&model, [0.0, 1.0], MAX_INTERVALS + 1).is_err()
        );
        assert!(certify_delayed_mimo_band_passivity(&model, [1.0, 0.0], 1).is_err());
        model.delays.pop();
        assert!(certify_delayed_mimo_band_passivity(&model, [0.0, 1.0], 1).is_err());
    }
}
