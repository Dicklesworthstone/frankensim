//! Fixed load stations on a reduced structure. Each row maps generalized
//! motion to one scalar displacement, and its transpose applies the physical
//! force. Rows can be signed and need not be distinct or orthogonal.

use super::ModalAcousticTimeModel;

struct Coordinate {
    map: HeldMap,
    q: f64,
    v: f64,
}

pub(super) struct HeldMap([f64; 6]);

impl HeldMap {
    pub(super) fn prepare(model: &ModalAcousticTimeModel, i: usize) -> Result<Self, &'static str> {
        let (a, b, c, d, f, g) = model.probe_linear_map(i);
        let map = [a, b, c, d, f, g];
        if !map.iter().all(|x| x.is_finite()) {
            return Err("unrepresentable held-force transition");
        }
        Ok(Self(map))
    }

    #[inline]
    pub(super) fn step(&self, q: f64, v: f64, force: f64) -> [f64; 2] {
        let [a, b, c, d, f, g] = self.0;
        [a * q + b * v + f * force, c * q + d * v + g * force]
    }
}

/// Mechanical projection of a time model on a fixed set of ports.
/// Takes a copy of the current modal state. The originating model and
/// its pressure observers are independent of subsequent motion here.
/// The caller sets physical bounds and checks cancellation between tiles.
pub struct ModalPorts {
    dt: f64,
    shapes: Vec<Vec<f64>>,
    modes: Vec<Coordinate>,
    load: Vec<f64>,
    candidate: Vec<[f64; 2]>,
    acceleration: Vec<f64>,
}

impl ModalPorts {
    /// One mass-normalized row per port, one entry per mode in model order.
    ///
    /// # Errors
    /// Refuses empty, mismatched or nonfinite projections and unrepresentable maps.
    pub fn prepare(
        model: &ModalAcousticTimeModel,
        shapes: Vec<Vec<f64>>,
    ) -> Result<Self, &'static str> {
        let n = model.states().len();
        if n == 0
            || shapes.is_empty()
            || shapes
                .iter()
                .any(|r| r.len() != n || r.iter().any(|a| !a.is_finite()))
        {
            return Err("invalid modal port projection");
        }
        let mut modes = Vec::with_capacity(n);
        for (i, state) in model.states().iter().enumerate() {
            modes.push(Coordinate {
                map: HeldMap::prepare(model, i)?,
                q: state.displacement_m_sqrt_kg,
                v: state.velocity_m_sqrt_kg_per_s,
            });
        }
        Ok(Self {
            dt: model.sample_period_s(),
            acceleration: vec![0.; shapes.len()],
            shapes,
            modes,
            load: vec![0.; n],
            candidate: vec![[0.; 2]; n],
        })
    }

    /// Displacement [m] at the given translational port.
    #[must_use]
    pub fn displacement(&self, port: usize) -> Option<f64> {
        Some(
            self.shapes
                .get(port)?
                .iter()
                .zip(&self.modes)
                .map(|(s, m)| s * m.q)
                .sum(),
        )
    }

    /// Velocity [m/s] at the same port as the force input.
    #[must_use]
    pub fn velocity(&self, port: usize) -> Option<f64> {
        Some(
            self.shapes
                .get(port)?
                .iter()
                .zip(&self.modes)
                .map(|(s, m)| s * m.v)
                .sum(),
        )
    }

    /// Hold the supplied forces [N] for one model period. Return the mean
    /// acceleration [m/s²] at every port. No allocation during the step.
    ///
    /// # Errors
    /// A bad load or nonfinite update leaves the last accepted motion intact.
    pub fn advance(&mut self, forces: &[f64]) -> Result<&[f64], &'static str> {
        if forces.len() != self.shapes.len() || forces.iter().any(|f| !f.is_finite()) {
            return Err("invalid port forces");
        }
        self.load.fill(0.);
        for (&force, row) in forces.iter().zip(&self.shapes) {
            if force != 0. {
                for (f, s) in self.load.iter_mut().zip(row) {
                    *f += s * force;
                }
            }
        }
        for ((m, f), candidate) in self
            .modes
            .iter()
            .zip(&mut self.load)
            .zip(&mut self.candidate)
        {
            *candidate = m.map.step(m.q, m.v, *f);
            *f = (candidate[1] - m.v) / self.dt;
            if !candidate[0].is_finite() || !f.is_finite() {
                return Err("nonfinite modal motion");
            }
        }
        for (a, row) in self.acceleration.iter_mut().zip(&self.shapes) {
            *a = row.iter().zip(&self.load).map(|(s, f)| s * f).sum();
            if !a.is_finite() {
                return Err("nonfinite port acceleration");
            }
        }
        for (m, &[q, v]) in self.modes.iter_mut().zip(&self.candidate) {
            m.q = q;
            m.v = v;
        }
        Ok(&self.acceleration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pinned_span::PinnedSpan;
    use crate::time::{ModalAcousticMode, ModalAcousticTimeBudget};

    const BEAM: PinnedSpan = PinnedSpan {
        length_m: 2.,
        line_mass_kg_m: 1.,
        preload_n: 0.,
        rigidity_n_m2: 16.,
    };

    fn model() -> ModalAcousticTimeModel {
        let modes = (1..=2)
            .map(|n| ModalAcousticMode {
                angular_frequency_rad_s: BEAM.mode(n).unwrap().omega,
                damping_ratio: 0.,
                pressure_per_modal_velocity: Default::default(),
            })
            .collect();
        ModalAcousticTimeModel::try_new(2000, modes, ModalAcousticTimeBudget::audible_reference())
            .unwrap()
    }

    #[test]
    fn g1_step_load_at_quarter_span_observed_at_three_quarters() {
        let rows = [0.5, 1.5, 2.].map(|x| BEAM.point_row(x, 2).unwrap());
        let mut motion = ModalPorts::prepare(&model(), rows.into()).unwrap();
        // At the other station the two residues times the 2 N input
        // are +1 and -2. A force applied at the pin has no modal work.
        let w = std::f64::consts::PI.powi(2);
        let mut integral = 0.;
        for i in 1..=500 {
            let a = motion.advance(&[2., 0., 100.]).unwrap();
            integral += a[1] / 2000.;
            assert_eq!(a[2], 0.);
            let t = i as f64 / 2000.;
            let q = |f: f64| (1. - (f * t).cos()) / (f * f);
            let v = |f: f64| (f * t).sin() / f;
            assert!((motion.displacement(1).unwrap() - (q(w) - 2. * q(4. * w))).abs() < 1e-14);
            assert!((integral - (v(w) - 2. * v(4. * w))).abs() < 2e-14);
        }
    }

    #[test]
    fn g3_split_load_and_swap_sensor_and_actuator() {
        let rows = vec![vec![1., -0.2], vec![0.5, 0.8], vec![1., -0.2]];
        let mut a = ModalPorts::prepare(&model(), rows.clone()).unwrap();
        let mut b = ModalPorts::prepare(&model(), rows).unwrap();
        for i in 0..100 {
            let f = if i < 9 { 1. } else { 0. };
            a.advance(&[0.25 * f, 0., 0.75 * f]).unwrap();
            b.advance(&[0., f, 0.]).unwrap();
            assert!((a.velocity(1).unwrap() - b.velocity(0).unwrap()).abs() < 1e-15);
        }
    }

    #[test]
    fn g0_bad_projection_or_overflow_cannot_partially_advance() {
        let model = model();
        assert!(BEAM.point_row(2.01, 2).is_none());
        assert!(ModalPorts::prepare(&model, vec![vec![1.]]).is_err());
        let mut x = ModalPorts::prepare(&model, vec![vec![0.25, -2.]]).unwrap();
        x.advance(&[1.]).unwrap();
        let before = (x.displacement(0), x.velocity(0));
        assert!(x.advance(&[]).is_err());
        assert!(x.advance(&[f64::MAX]).is_err());
        assert_eq!(before, (x.displacement(0), x.velocity(0)));
    }
}
