//! Prepared tensor-product maps. Numerical lookup never re-reads card metadata.

use fs_evidence::ValidityDomain;

use super::{CurveAxis, MAX_AXES, MatDbError, invalid};

#[derive(Clone, Debug, PartialEq)]
pub(super) struct PreparedGrid {
    coordinates: Vec<Vec<f64>>,
    strides: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Interval {
    lower: usize,
    upper: usize,
    fraction: f64,
    spacing: f64,
}

impl PreparedGrid {
    pub(super) fn new(
        source: Vec<Vec<f64>>,
        axes: &[CurveAxis],
        validity: &ValidityDomain,
    ) -> Result<Self, MatDbError> {
        let mut coordinates = Vec::with_capacity(axes.len());
        for (nodes, axis) in source.into_iter().zip(axes) {
            let si: Vec<_> = nodes
                .into_iter()
                .map(|u| axis.origin + axis.scale * u)
                .collect();
            if si.is_empty()
                || si.iter().any(|u| !u.is_finite())
                || si
                    .windows(2)
                    .any(|w| w[0] >= w[1] || !(w[1] - w[0]).is_finite())
            {
                return Err(invalid(
                    "grid nodes must be strictly increasing and distinct in SI",
                ));
            }
            let (lo, hi) = validity.bounds()[&axis.name];
            if lo < si[0] || hi > si[si.len() - 1] {
                return Err(invalid(
                    "performance validity exceeds supplied grid support",
                ));
            }
            coordinates.push(si);
        }
        let mut strides = vec![1; axes.len()];
        for i in (1..axes.len()).rev() {
            strides[i - 1] = strides[i] * coordinates[i].len();
        }
        Ok(Self {
            coordinates,
            strides,
        })
    }

    pub(super) fn evaluate(&self, values: &[f64], x: &[f64], gradient: &mut [f64]) -> f64 {
        // Card admission bounds the rank. Singleton coordinates retain the
        // degenerate interval and have exactly zero partial derivative.
        let mut storage = [Interval {
            lower: 0,
            upper: 0,
            fraction: 0.0,
            spacing: 1.0,
        }; MAX_AXES];
        let intervals = &mut storage[..x.len()];
        for ((cell, nodes), &coordinate) in intervals.iter_mut().zip(&self.coordinates).zip(x) {
            if nodes.len() > 1 {
                let upper = nodes
                    .partition_point(|&u| u <= coordinate)
                    .clamp(1, nodes.len() - 1);
                let lower = upper - 1;
                let spacing = nodes[upper] - nodes[lower];
                *cell = Interval {
                    lower,
                    upper,
                    fraction: (coordinate - nodes[lower]) / spacing,
                    spacing,
                };
            }
        }
        let value = self.contract(values, intervals, 0, 0, None);
        for (axis, d) in gradient.iter_mut().enumerate() {
            *d = self.contract(values, intervals, 0, 0, Some(axis));
        }
        value
    }

    fn contract(
        &self,
        values: &[f64],
        intervals: &[Interval],
        dimension: usize,
        offset: usize,
        derivative: Option<usize>,
    ) -> f64 {
        if dimension == intervals.len() {
            return values[offset];
        }
        let cell = &intervals[dimension];
        if derivative == Some(dimension) && cell.lower == cell.upper {
            return 0.0;
        }
        let lower = offset + cell.lower * self.strides[dimension];
        let upper = offset + cell.upper * self.strides[dimension];
        // Exact original samples, including signed zeros, survive at every knot.
        // Gradients still use the declared right/final source cell at a knot.
        if derivative != Some(dimension) {
            if cell.fraction == 0.0 || cell.lower == cell.upper {
                return self.contract(values, intervals, dimension + 1, lower, derivative);
            }
            if cell.fraction == 1.0 {
                return self.contract(values, intervals, dimension + 1, upper, derivative);
            }
        }
        let a = self.contract(values, intervals, dimension + 1, lower, derivative);
        let b = self.contract(values, intervals, dimension + 1, upper, derivative);
        if derivative == Some(dimension) {
            (b - a) / cell.spacing
        } else {
            (1.0 - cell.fraction) * a + cell.fraction * b
        }
    }
}
