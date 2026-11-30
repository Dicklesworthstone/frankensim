//! Block Loewner interpolation using all input and output directions.

use super::{LoewnerError, PencilProjection, project, projectors, realify};
use fs_la::eigen_complex::lu_complex;
use fs_math::{c64::C64, det};

const MAX_DIRECTIONS: usize = 256;

/// Real descriptor (C(sE-A)^{-1}B) from an independent block pencil.
///
/// Singular (E) is allowed. Direct and linear terms then stay in the
/// descriptor instead of being estimated from a second fitting method.
#[derive(Clone, Debug, PartialEq)]
pub struct MimoLoewner {
    ports: usize,
    states: usize,
    omega_scale: f64,
    response_scale: f64,
    e: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

impl MimoLoewner {
    /// Number of generalized states, including polynomial terms.
    pub const fn state_count(&self) -> usize {
        self.states
    }

    /// Evaluate all transfer entries in row-major order at (s=i,omega).
    ///
    /// # Errors
    /// Refuses nonfinite evaluations and singular projected pencils.
    pub fn eval_iw(&self, omega: f64) -> Result<Vec<C64>, LoewnerError> {
        let normalized = omega / self.omega_scale;
        if !normalized.is_finite() {
            return Err(LoewnerError::InvalidMatrixData);
        }
        let pencil: Vec<C64> = self
            .e
            .iter()
            .zip(&self.a)
            .map(|(&e, &a)| C64::new(-a, normalized * e))
            .collect();
        if pencil.iter().any(|&v| !finite(v)) {
            return Err(LoewnerError::InvalidMatrixData);
        }
        let lu = lu_complex(&pencil, self.states).map_err(|_| LoewnerError::SingularPencil)?;
        let mut solution = vec![C64::ZERO; self.states];
        let mut response = vec![C64::ZERO; self.ports * self.ports];
        for input in 0..self.ports {
            for (i, x) in solution.iter_mut().enumerate() {
                *x = C64::from_re(self.b[i * self.ports + input]);
            }
            lu.solve(&mut solution);
            for output in 0..self.ports {
                let row = &self.c[output * self.states..(output + 1) * self.states];
                let value = row
                    .iter()
                    .zip(&solution)
                    .fold(C64::ZERO, |sum, (&c, &x)| sum + x.scale(c));
                response[output * self.ports + input] = value.scale(self.response_scale);
            }
        }
        if response.iter().any(|&v| !finite(v)) {
            return Err(LoewnerError::InvalidMatrixData);
        }
        Ok(response)
    }
}

#[derive(Clone, Copy)]
struct Direction {
    sample: usize,
    port: usize,
    conjugate: bool,
    frequency: C64,
}

fn directions(omega: &[f64], ports: usize, offset: usize) -> Vec<Direction> {
    let mut result = Vec::new();
    for (sample, &w) in omega.iter().enumerate().skip(offset).step_by(2) {
        for port in 0..ports {
            for (frequency, conjugate) in [(w, false), (-w, true)] {
                result.push(Direction {
                    sample,
                    port,
                    conjugate,
                    frequency: C64::new(0.0, frequency),
                });
            }
        }
    }
    result
}

fn finite(value: C64) -> bool {
    value.re.is_finite() && value.im.is_finite()
}

/// Fit a real descriptor from full square matrices at positive, increasing
/// angular frequencies. Samples must share the same physical convention,
/// including any caller-applied delay extraction. The pencil is the
/// coordinate-direction case of Mayo and Antoulas (2007), DOI
/// 10.1016/j.laa.2007.03.008.
///
/// Returned singular value ratios describe the stacked pencil. The order cap
/// limits the generalized state count. This is a response cross-check with
/// independent coefficients, poles and residues. Stability, causality and
/// passivity require their own checks.
///
/// # Errors
/// Refuses malformed input, fewer than four samples, a zero-rank pencil,
/// and more than 256 conjugate directions on either side.
pub fn fit(
    omega: &[f64],
    data: &[Vec<C64>],
    ports: usize,
    max_order: usize,
    rank_tol: f64,
) -> Result<(MimoLoewner, Vec<f64>), LoewnerError> {
    if omega.len() < 4 {
        return Err(LoewnerError::TooFewSamples {
            samples: omega.len(),
        });
    }
    let dim = omega
        .len()
        .div_ceil(2)
        .checked_mul(ports)
        .and_then(|n| n.checked_mul(2))
        .ok_or(LoewnerError::InvalidMatrixData)?;
    if ports == 0
        || dim > MAX_DIRECTIONS
        || !(1..=MAX_DIRECTIONS).contains(&max_order)
        || !(0.0 < rank_tol && rank_tol < 1.0)
        || omega.len() != data.len()
        || omega.iter().any(|&w| !w.is_finite() || w <= 0.0)
        || omega.windows(2).any(|w| w[0] >= w[1])
        || data
            .iter()
            .any(|row| row.len() != ports * ports || row.iter().any(|&v| !finite(v)))
    {
        return Err(LoewnerError::InvalidMatrixData);
    }
    let omega_scale = omega[omega.len() - 1];
    let normalized: Vec<f64> = omega.iter().map(|w| w / omega_scale).collect();
    if normalized[0] <= 0.0 || normalized.windows(2).any(|w| w[0] >= w[1]) {
        return Err(LoewnerError::InvalidMatrixData);
    }
    let response_scale = data
        .iter()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.re.abs()).max(v.im.abs()));
    if response_scale == 0.0 {
        return Err(LoewnerError::SingularPencil);
    }
    let read = |dir: Direction, index: usize| {
        let v = data[dir.sample][index];
        let normalized = C64::new(v.re / response_scale, v.im / response_scale);
        if dir.conjugate {
            normalized.conj()
        } else {
            normalized
        }
    };

    let left = directions(&normalized, ports, 0);
    let right = directions(&normalized, ports, 1);
    let (nl, nr) = (left.len(), right.len());
    let mut lw = Vec::with_capacity(nl * nr);
    let mut ls = Vec::with_capacity(nl * nr);
    for &l in &left {
        for &r in &right {
            let index = l.port * ports + r.port;
            let v = read(l, index);
            let w = read(r, index);
            let denom = l.frequency - r.frequency;
            lw.push((v - w) / denom);
            ls.push((l.frequency * v - r.frequency * w) / denom);
        }
    }
    if lw.iter().chain(&ls).any(|&v| !finite(v)) {
        return Err(LoewnerError::InvalidMatrixData);
    }
    // Closely spaced samples can make the divided differences much larger
    // than the data. Scale the two pencil factors together before the SVD.
    let pencil_scale = lw
        .iter()
        .chain(&ls)
        .fold(1.0_f64, |m, v| m.max(v.re.abs()).max(v.im.abs()));
    for v in lw.iter_mut().chain(&mut ls) {
        *v = C64::new(v.re / pencil_scale, v.im / pencil_scale);
    }
    let lw = realify(&lw, nl, nr);
    let ls = realify(&ls, nl, nr);
    let PencilProjection {
        rank: states,
        y,
        x,
        ratios,
    } = projectors(&lw, &ls, nl, nr, max_order, rank_tol)?;

    // V carries sampled output rows, W carries sampled input columns.
    // Apply the pencil's two conjugate-pair transforms before projection.
    let sqrt2 = det::sqrt(2.0);
    // Scaling B with E and A leaves C(sE-A)^(-1)B unchanged.
    let left_scale = sqrt2 / pencil_scale;
    let mut b = vec![0.0; states * ports];
    for (pair, &l) in left.iter().step_by(2).enumerate() {
        for input in 0..ports {
            let v = read(l, l.port * ports + input);
            for state in 0..states {
                b[state * ports + input] += left_scale
                    * (y[(2 * pair) * states + state] * v.re
                        + y[(2 * pair + 1) * states + state] * v.im);
            }
        }
    }
    let mut c = vec![0.0; ports * states];
    for (pair, &r) in right.iter().step_by(2).enumerate() {
        for output in 0..ports {
            let w = read(r, output * ports + r.port);
            for state in 0..states {
                c[output * states + state] += sqrt2
                    * (w.re * x[(2 * pair) * states + state]
                        + w.im * x[(2 * pair + 1) * states + state]);
            }
        }
    }
    let e = project(&lw, nl, nr, &y, &x, states);
    let a = project(&ls, nl, nr, &y, &x, states);
    let model = MimoLoewner {
        ports,
        states,
        omega_scale,
        response_scale,
        e: e.into_iter().map(|v| -v).collect(),
        a: a.into_iter().map(|v| -v).collect(),
        b,
        c,
    };
    Ok((model, ratios))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(omega: f64) -> Vec<C64> {
        let s = C64::new(0.0, omega);
        let d = [0.4, -0.2, 0.1, 0.6];
        let e = [0.003, 0.0, 0.0, 0.002];
        let residues_a = [12.0, 3.0, 6.0, 1.5];
        let residues_b = [1.0, 2.0, -4.0, -8.0];
        (0..4)
            .map(|i| {
                C64::from_re(d[i])
                    + s.scale(e[i])
                    + C64::from_re(residues_a[i]) / (s + C64::from_re(11.0))
                    + C64::from_re(residues_b[i]) / (s + C64::from_re(77.0))
            })
            .collect()
    }

    #[test]
    fn recovers_a_nonsymmetric_full_matrix_with_an_affine_part() {
        let omega: Vec<_> = (1..=16).map(|i| f64::from(i * i)).collect();
        let data: Vec<_> = omega.iter().map(|&w| known(w)).collect();
        let (model, ratios) = fit(&omega, &data, 2, 12, 1e-10).unwrap();
        assert_eq!(model.state_count(), 6, "{ratios:?}");
        assert_eq!(model, fit(&omega, &data, 2, 12, 1e-10).unwrap().0);
        for w in [0.0, 1.5, 34.0, 80.0, 254.5, -18.5] {
            for (obtained, exact) in model.eval_iw(w).unwrap().into_iter().zip(known(w)) {
                assert!(
                    (obtained - exact).abs() < 1e-9,
                    "{w}, {obtained:?}, {exact:?}"
                );
            }
        }
    }

    #[test]
    fn refuses_matrix_shape_aliases_over_budget_and_zero_rank() {
        let omega = [1.0, 2.0, 3.0, 4.0];
        let zero = vec![vec![C64::ZERO; 4]; 4];
        assert_eq!(
            fit(&omega, &zero, 2, 8, 1e-10).unwrap_err(),
            LoewnerError::SingularPencil
        );
        assert_eq!(
            fit(&omega, &zero, 1, 8, 1e-10).unwrap_err(),
            LoewnerError::InvalidMatrixData
        );
        assert_eq!(
            fit(&omega, &zero, 65, 8, 1e-10).unwrap_err(),
            LoewnerError::InvalidMatrixData
        );
        assert!(fit(&[1.0, 2.0, 2.0, 4.0], &zero, 2, 8, 1e-10).is_err());
    }
}
