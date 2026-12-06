//! Reusable point observations on the original acoustic pressure geometry.

use super::{AcousticFeError, HelmholtzFe};
use fs_math::{c64::C64, dd::Dd};

/// Bounded inverse-map preparation for an observation specified in SI space.
///
/// The caller selects the original tetrahedron/material side. A successful
/// location lies in its closed reference simplex, and its mapped position
/// differs from the requested point by at most `absolute_tolerance_m` on each
/// Cartesian axis. This is a residual criterion, not a global injectivity or
/// point-containment certificate for the mesh.
#[derive(Clone, Copy, Debug)]
pub struct ProbeLocationLimits {
    /// Maximum Newton updates, from 1 through 128.
    pub max_iterations: usize,
    /// Maximum successively halved trial steps per update, from 1 through 64.
    pub max_backtracks: usize,
    /// Positive finite physical-position tolerance [m]. Choose it independently
    /// of the field discretization error; no unitless tolerance replaces it.
    pub absolute_tolerance_m: f64,
}

// Euclidean projection of a Newton TRIAL onto the four-coordinate simplex.
// Truncating the Newton direction at its first face can stall on curved
// boundaries; projected trials can continue tangentially. Every trial is
// evaluated against the unchanged physical target before it is accepted.
fn reference_trial(mut lambda: [f64; 4]) -> Option<[f64; 4]> {
    if lambda.iter().any(|x| !x.is_finite()) {
        return None;
    }
    if lambda.iter().any(|x| !(0.0..=1.0).contains(x)) {
        let mut sorted = lambda;
        sorted.sort_by(|a, b| b.total_cmp(a));
        let mut sum = 0.0;
        let mut threshold = None;
        for (i, &value) in sorted.iter().enumerate() {
            sum += value;
            let candidate = (sum - 1.0) / (i + 1) as f64;
            if candidate.is_finite() && value > candidate {
                threshold = Some(candidate);
            }
        }
        let threshold = threshold?;
        lambda = lambda.map(|x| (x - threshold).max(0.0));
    }
    let mut anchor = 0;
    for i in 1..4 {
        if lambda[i] > lambda[anchor] {
            anchor = i;
        }
    }
    lambda[anchor] = 1.0
        - (0..4)
            .filter(|&i| i != anchor)
            .map(|i| lambda[i])
            .sum::<f64>();
    lambda
        .iter()
        .all(|x| x.is_finite() && (0.0..=1.0).contains(x))
        .then_some(lambda)
}

/// Prepared local pressure observation in the original element and basis.
///
/// Each sample uses only the retained local shape weights. The input must
/// contain the original complex peak-pressure coordinates in solver order.
pub struct PreparedPressureProbe<'f, 'c> {
    geometry: &'f HelmholtzFe<'c>,
    element: usize,
    barycentric: [f64; 4],
    position_m: [f64; 3],
    weights: Vec<(usize, f64)>,
}

impl<'c> HelmholtzFe<'c> {
    /// Prepare a pressure readout on the original affine or quadratic map.
    ///
    /// The caller selects the original element and provides the physical
    /// target and inverse-map limits. A target outside the selected element,
    /// an unresolved inverse or cancellation returns a typed refusal.
    pub fn pressure_probe_at_position(
        &self,
        element: usize,
        position_m: [f64; 3],
        limits: ProbeLocationLimits,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<PreparedPressureProbe<'_, 'c>, AcousticFeError> {
        let (barycentric, position_m) =
            self.locate_pressure_point(element, position_m, limits, cancelled)?;
        let weights: Vec<_> = self
            .space
            .element_dofs(element)
            .into_iter()
            .map(|(dof, shape)| (dof, shape.eval(barycentric, self.order)))
            .collect();
        if weights.iter().any(|(_, value)| !value.is_finite()) {
            return Err(invalid("unrepresentable acoustic pressure stencil"));
        }
        if cancelled() {
            return Err(AcousticFeError::Cancelled);
        }
        Ok(PreparedPressureProbe {
            geometry: self,
            element,
            barycentric,
            position_m,
            weights,
        })
    }

    pub(super) fn locate_pressure_point(
        &self,
        element: usize,
        position_m: [f64; 3],
        limits: ProbeLocationLimits,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<([f64; 4], [f64; 3]), AcousticFeError> {
        if element >= self.tetrahedra().len()
            || position_m.iter().any(|x| !x.is_finite())
            || !(1..=128).contains(&limits.max_iterations)
            || !(1..=64).contains(&limits.max_backtracks)
            || !limits.absolute_tolerance_m.is_finite()
            || limits.absolute_tolerance_m <= 0.0
        {
            return Err(invalid(
                "physical acoustic probe location or limits outside admitted range",
            ));
        }
        let checkpoint = |cancelled: &mut dyn FnMut() -> bool| {
            if cancelled() {
                Err(AcousticFeError::Cancelled)
            } else {
                Ok(())
            }
        };
        let residual = |mapped: [f64; 3]| -> ([f64; 3], f64) {
            let difference = core::array::from_fn(|axis| position_m[axis] - mapped[axis]);
            let norm = difference.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            (difference, norm)
        };
        let mut barycentric = [0.25; 4];
        for iteration in 0..=limits.max_iterations {
            checkpoint(cancelled)?;
            let point = self.geometry_point(element, barycentric)?;
            let (difference, norm) = residual(point.position_m);
            if !norm.is_finite() {
                return Err(invalid("unrepresentable physical acoustic probe residual"));
            }
            if norm <= limits.absolute_tolerance_m {
                checkpoint(cancelled)?;
                return Ok((barycentric, point.position_m));
            }
            if iteration == limits.max_iterations {
                break;
            }
            let mut direction = point.barycentric_gradients.map(|gradient| {
                gradient
                    .iter()
                    .zip(difference)
                    .map(|(g, r)| g * r)
                    .sum::<f64>()
            });
            // Three independent reference coordinates keep the unit sum;
            // never normalize a candidate after evaluating its residual.
            direction[0] = -(direction[1] + direction[2] + direction[3]);
            if direction.iter().any(|x| !x.is_finite()) {
                return Err(invalid(
                    "unrepresentable physical acoustic probe Newton step",
                ));
            }
            let mut step = 1.0_f64;
            let mut accepted = false;
            for _ in 0..limits.max_backtracks {
                checkpoint(cancelled)?;
                if step <= 0.0 || !step.is_finite() {
                    break;
                }
                let mut candidate = core::array::from_fn(|i| barycentric[i] + step * direction[i]);
                candidate[0] = 1.0 - (candidate[1] + candidate[2] + candidate[3]);
                if let Some(candidate) = reference_trial(candidate) {
                    let trial = self.geometry_point(element, candidate)?;
                    let (_, trial_norm) = residual(trial.position_m);
                    if trial_norm.is_finite() && trial_norm < norm {
                        barycentric = candidate;
                        accepted = true;
                        break;
                    }
                }
                step *= 0.5;
            }
            if !accepted {
                return Err(invalid(
                    "physical acoustic probe inverse map did not make progress",
                ));
            }
        }
        Err(invalid(
            "physical acoustic probe exceeded its inverse-map iteration budget",
        ))
    }
}

impl PreparedPressureProbe<'_, '_> {
    /// Original tetrahedron selected by the caller.
    #[must_use]
    pub const fn element(&self) -> usize {
        self.element
    }

    /// Recovered reference point in the tetrahedron's stored corner order.
    #[must_use]
    pub const fn reference_barycentric(&self) -> [f64; 4] {
        self.barycentric
    }

    /// Recovered physical position [m].
    #[must_use]
    pub const fn position_m(&self) -> [f64; 3] {
        self.position_m
    }

    /// Interpolate the original pressure coordinate pairs `[re, im]` in Pa.
    /// The coordinate count and all contributing coefficients must be valid.
    pub fn pressure_pa(&self, amplitudes: &[[f64; 2]]) -> Result<C64, AcousticFeError> {
        if amplitudes.len() != self.geometry.ndof() {
            return Err(invalid(
                "pressure probe requires the original pressure field",
            ));
        }
        let mut pressure = [Dd::ZERO; 2];
        for &(dof, value) in &self.weights {
            let weight = Dd::from_f64(value);
            for (sum, coefficient) in pressure.iter_mut().zip(amplitudes[dof]) {
                *sum = *sum + Dd::from_f64(coefficient) * weight;
            }
        }
        if pressure
            .iter()
            .any(|p| !p.hi.is_finite() || !p.lo.is_finite())
        {
            return Err(invalid("nonfinite acoustic pressure observation"));
        }
        Ok(C64::new(pressure[0].to_f64(), pressure[1].to_f64()))
    }
}

fn invalid(what: &'static str) -> AcousticFeError {
    AcousticFeError::InvalidInput { what }
}
